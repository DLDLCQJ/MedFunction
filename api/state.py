"""Shared application services container & end-to-end MedFunction S2T pipeline orchestrator.

Mirrors `CIcode-main/api/state.py` while keeping `run_medfunction_pipeline` free of FastAPI
imports so headless scripts and tests can execute the exact production pipeline directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from threading import Lock
from typing import Dict, Optional

from config import Settings, settings
from llm.chat import MedFunctionChatbot
from llm.client import LLMClient
from llm.report import generate_functional_report
from model.auditory_atlas import AuditoryPathwayMapper
from model.denoiser import V176FFRDenoiser, load_ffr_denoiser
from model.explainability import render_diagnostic_figures
from model.features import compute_signal_quality_summary
from model.predictor import MultiDomainPredictor, load_predictor
from model.preprocess import preprocess_ffr_bytes
from rag.vectordb import FFRRetriever

SAMPLE_CLINICAL_PROFILES: Dict[str, Dict] = {
    "typical": {
        "Gender": 0,
        "GA_w": 39.5,
        "Birth_weight": 3.25,
        "EEG_Age_day": 240.0,
        "DiffAge": 540.0,
        "cohort": "Demo Cohort (Term Infant)",
        "home_language": "Cantonese / English",
    },
    "at_risk": {
        "Gender": 1,
        "GA_w": 31.0,
        "Birth_weight": 1.48,
        "EEG_Age_day": 120.0,
        "DiffAge": 360.0,
        "cohort": "Demo Cohort (Preterm Infant)",
        "home_language": "Cantonese / English",
    },
}


@dataclass
class AppServices:
    cfg: Settings
    denoiser: V176FFRDenoiser
    denoiser_info: Dict
    predictor: MultiDomainPredictor
    predictor_info: Dict
    pathway_mapper: AuditoryPathwayMapper
    retriever: FFRRetriever
    llm: LLMClient
    chatbot: MedFunctionChatbot

    @property
    def model_info(self) -> Dict:
        return {
            "denoiser": self.denoiser_info,
            "predictor": self.predictor_info,
            "demo_mode": bool(self.denoiser_info.get("demo_mode") or self.predictor_info.get("demo_mode")),
            "device": self.denoiser_info.get("device", "cpu"),
        }


_services: Optional[AppServices] = None


def init_services(cfg: Settings = settings, prefer_faiss: bool = True) -> AppServices:
    global _services
    if _services is None:
        denoiser, denoiser_info = load_ffr_denoiser(cfg)
        predictor, predictor_info = load_predictor(cfg)
        pathway_mapper = AuditoryPathwayMapper()
        retriever = FFRRetriever(cfg, prefer_faiss=prefer_faiss)
        llm = LLMClient(cfg)
        chatbot = MedFunctionChatbot(retriever=retriever, llm_client=llm)
        _services = AppServices(
            cfg=cfg,
            denoiser=denoiser,
            denoiser_info=denoiser_info,
            predictor=predictor,
            predictor_info=predictor_info,
            pathway_mapper=pathway_mapper,
            retriever=retriever,
            llm=llm,
            chatbot=chatbot,
        )
    return _services


def get_services() -> AppServices:
    return init_services()


# PyTorch RNG contexts and matplotlib share process state; serialize inference while
# FastAPI runs the expensive pipeline in its worker pool, leaving health checks responsive.
_pipeline_lock = Lock()


def _serialized_pipeline(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with _pipeline_lock:
            return function(*args, **kwargs)
    return wrapped


@_serialized_pipeline
def run_medfunction_pipeline(
    raw_bytes: bytes,
    filename: str,
    clinical: Dict,
    session_id: str,
    svc: AppServices,
    *,
    count_a: Optional[int] = None,
    count_b: Optional[int] = None,
    default_tone: str = "G3",
) -> Dict:
    """Execute full Signal-to-Text (S2T) pipeline:
    Preprocess & QC -> V176 Denoising -> 18 FFR Biomarkers -> 4-Domain Prediction ->
    Auditory Pathway Attribution -> Diagnostic Plots -> RAG-Grounded Medical Report.
    """
    prep = preprocess_ffr_bytes(
        raw_bytes,
        filename,
        svc.cfg,
        count_a_override=count_a,
        count_b_override=count_b,
        default_tone=default_tone,
    )
    denoised = svc.denoiser.denoise(prep)
    subject_features, tone_records, denoising_summary = compute_signal_quality_summary(
        tones=denoised.tones,
        expected_f0s=denoised.expected_f0s,
        source_a=denoised.source_a,
        denoised_m=denoised.denoised_m,
        posterior_std=denoised.posterior_std,
        cfg=svc.cfg,
    )
    predictions = svc.predictor.predict(subject_features, clinical=clinical)
    pathway_summary = svc.pathway_mapper.summarize(
        domain_predictions=predictions["domains"],
        tone_records=tone_records,
        top_k=10,
    )
    figures = render_diagnostic_figures(
        denoised=denoised,
        tone_records=tone_records,
        predictions=predictions,
        pathway_summary=pathway_summary,
        cfg=svc.cfg,
    )
    report = generate_functional_report(
        predictions=predictions,
        qc=prep.qc,
        denoising_summary=denoising_summary,
        denoiser_telemetry=denoised.telemetry,
        pathway_summary=pathway_summary,
        clinical_info=clinical,
        model_info=svc.model_info,
        retriever=svc.retriever,
        llm_client=svc.llm,
    )

    svc.chatbot.set_report_context(session_id, report["markdown"])

    # Trim full contributor arrays from public API payload (keep top_contributors per domain + pathway top_biomarkers)
    public_domains = {
        k: {fk: fv for fk, fv in d.items() if fk != "all_contributors"}
        for k, d in predictions["domains"].items()
    }
    return {
        "filename": filename,
        "model_info": svc.model_info,
        "prediction": {
            "composite": predictions["composite"],
            "domains": public_domains,
            "subject_features": predictions["subject_features"],
        },
        "qc": prep.qc,
        "denoising": {
            "telemetry": denoised.telemetry,
            "summary": denoising_summary,
        },
        "pathways": pathway_summary,
        "figures": figures,
        "clinical": clinical,
        "report": report,
    }
