"""Bounded file upload and serialized research inference."""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from api.state import SAMPLE_CLINICAL_PROFILES, get_services, run_medfunction_pipeline
from api.validation import optional_number, validate_session_id
from model.preprocess import make_demo_ffr

router = APIRouter(prefix="/api", tags=["predict"])
logger = logging.getLogger(__name__)


def _run(*args, **kwargs):
    try:
        return run_medfunction_pipeline(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception:
        # Do not return local paths, checkpoint details or participant data in errors.
        logger.error("FFR inference failed; inspect configuration and input format.")
        raise HTTPException(500, "FFR inference failed. Check the server configuration and input format.") from None


@router.post("/predict")
async def predict_endpoint(
    file: UploadFile = File(...),
    session_id: str = Form(...),
    Gender: Optional[str] = Form(None),
    GA_w: Optional[str] = Form(None),
    Birth_weight: Optional[str] = Form(None),
    EEG_Age_day: Optional[str] = Form(None),
    DiffAge: Optional[str] = Form(None),
    cohort: Optional[str] = Form(None),
    home_language: Optional[str] = Form(None),
    count_a: Optional[str] = Form(None),
    count_b: Optional[str] = Form(None),
    default_tone: str = Form("G3"),
):
    validate_session_id(session_id)
    clinical = {
        "Gender": optional_number(Gender, "Gender", integer=True, maximum=1),
        "GA_w": optional_number(GA_w, "GA_w", minimum=1, maximum=50),
        "Birth_weight": optional_number(Birth_weight, "Birth_weight (kg)", minimum=0.01, maximum=15),
        "EEG_Age_day": optional_number(EEG_Age_day, "EEG_Age_day"),
        "DiffAge": optional_number(DiffAge, "DiffAge"),
        "cohort": (cohort or "").strip() or None,
        "home_language": (home_language or "").strip() or None,
    }
    if any(len(clinical[k] or "") > 200 for k in ("cohort", "home_language")):
        raise HTTPException(422, "Text metadata must be at most 200 characters per field.")
    na = optional_number(count_a, "count_a", integer=True, minimum=1)
    nb = optional_number(count_b, "count_b", integer=True, minimum=1)
    tone = default_tone.strip().upper()
    if tone not in ("G2", "G3", "G4"):
        raise HTTPException(422, "default_tone must be G2, G3, or G4.")
    svc = get_services()
    try:
        raw_bytes = await file.read(svc.cfg.max_upload_bytes + 1)
    finally:
        await file.close()
    if len(raw_bytes) > svc.cfg.max_upload_bytes:
        raise HTTPException(413, "Uploaded FFR file exceeds the configured size limit.")
    return await run_in_threadpool(
        _run, raw_bytes, file.filename or "infant_ffr.mat", clinical, session_id, svc,
        count_a=na, count_b=nb, default_tone=tone,
    )


@router.post("/predict/sample/{profile}")
def predict_sample_endpoint(profile: str, session_id: str):
    validate_session_id(session_id)
    if profile not in SAMPLE_CLINICAL_PROFILES:
        raise HTTPException(400, "Profile must be 'typical' or 'at_risk'.")
    svc = get_services()
    raw_bytes, fname = make_demo_ffr(svc.cfg, profile=profile)
    return _run(raw_bytes, fname, dict(SAMPLE_CLINICAL_PROFILES[profile]), session_id, svc)
