"""Central configuration for MedFunction (Infant FFR Denoising & Multi-Domain Neurodevelopmental Prediction).

All settings can be overridden via environment variables (or a `.env` file).
Signal acquisition, artifact QC, and V176 two-stage denoising defaults align with `codes/EEG/config/defaults.json`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EEG_DIR = BASE_DIR.parent / "codes" / "EEG"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _default_existing(path: Path) -> Optional[str]:
    return str(path) if path.exists() else None


# Canonical infant FFR stimulus categories & fundamental frequencies (Hz)
TRIAL_TYPES: Tuple[str, ...] = ("G2", "G3", "G4")
CANDIDATE_F0S: Tuple[float, ...] = (98.0, 196.0, 392.0)
TONE_TO_F0: Dict[str, float] = {"G2": 98.0, "G3": 196.0, "G4": 392.0}

# Exact 5 perinatal/clinical covariates matching `codes/EEG/ffr_proc/demo.csv`
CLINICAL_FIELDS: Tuple[str, ...] = (
    "Gender",
    "GA_w",
    "Birth_weight",
    "EEG_Age_day",
    "DiffAge",
)

CLINICAL_LABELS: Dict[str, str] = {
    "Gender": "Infant Sex (0=Female, 1=Male)",
    "GA_w": "Gestational Age at Birth (weeks)",
    "Birth_weight": "Birth Weight (kg)",
    "EEG_Age_day": "Postnatal Age at FFR EEG Recording (days)",
    "DiffAge": "Interval from EEG to Developmental Assessment (days)",
}

# Target infant early functional domains
FUNCTIONAL_DOMAINS: Tuple[str, ...] = (
    "language",
    "cognition",
    "memory",
    "communication",
)

DOMAIN_METADATA: Dict[str, Dict[str, str]] = {
    "language": {
        "name": "Early Language",
        "clinical_scale": "User-supplied language research outcome (document assessment and units)",
        "column": "Bayley_Language",
        "summary": "Phonemic discrimination, early receptive vocabulary, and expressive spoken-language trajectory.",
    },
    "cognition": {
        "name": "Early Cognition",
        "clinical_scale": "User-supplied cognitive research outcome",
        "column": "Bayley_Cognition",
        "summary": "Sensory-cognitive integration, neural timing efficiency, and auditory attention readiness.",
    },
    "memory": {
        "name": "Auditory & Phonological Memory",
        "clinical_scale": "User-supplied auditory memory research outcome",
        "column": "Bayley_Memory",
        "summary": "Subcortical phase-locking stability, echoic trace fidelity, and phonological sequence retention.",
    },
    "communication": {
        "name": "Early Communication",
        "clinical_scale": "User-supplied communication research outcome",
        "column": "Bayley_Communication",
        "summary": "Prosodic pitch tracking (F0), vocal-harmonic encoding, and dyadic communicative responsiveness.",
    },
}

CLASS_NAMES: Tuple[str, str] = (
    "Below fitted research decision threshold",
    "At or above fitted research decision threshold",
)


@dataclass
class Settings:
    # --- Paths ---
    base_dir: Path = BASE_DIR
    eeg_project_dir: Path = field(
        default_factory=lambda: Path(os.getenv("FFR_EEG_PROJECT_DIR", str(DEFAULT_EEG_DIR)))
    )
    auto_discover_v176: bool = _env_bool("FFR_AUTO_DISCOVER_V176", False)
    codec_checkpoint: Optional[str] = field(
        default_factory=lambda: os.getenv("FFR_CODEC_CHECKPOINT") or None
    )
    diffusion_checkpoint: Optional[str] = field(
        default_factory=lambda: os.getenv("FFR_DIFFUSION_CHECKPOINT") or None
    )
    predictor_bundle_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("FFR_PREDICTOR_BUNDLE", str(BASE_DIR / "assets" / "ffr_medfunction_bundle.joblib"))
        )
    )
    artifact_ceiling_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("FFR_ARTIFACT_CEILING_PATH", str(BASE_DIR / "assets" / "global_artifact_ceiling.json"))
        )
    )
    knowledge_dir: Path = field(
        default_factory=lambda: Path(os.getenv("FFR_KNOWLEDGE_DIR", str(BASE_DIR / "rag" / "knowledge_base")))
    )
    papers_dir: Path = field(
        default_factory=lambda: Path(os.getenv("FFR_PAPERS_DIR", str(BASE_DIR / "rag" / "papers")))
    )
    vectorstore_dir: Path = field(
        default_factory=lambda: Path(os.getenv("FFR_VECTORSTORE_DIR", str(BASE_DIR / "rag" / "vectorstore")))
    )

    # --- Infant FFR Acquisition & V176 Preprocessing (aligned with codes/EEG/config/defaults.json) ---
    sample_rate: float = float(os.getenv("FFR_SAMPLE_RATE", "20000.0"))
    epoch_len: int = int(os.getenv("FFR_EPOCH_LEN", "6400"))
    epoch_start_ms: float = float(os.getenv("FFR_EPOCH_START_MS", "-50.0"))
    response_start_ms: float = float(os.getenv("FFR_RESPONSE_START_MS", "0.0"))
    response_end_ms: float = float(os.getenv("FFR_RESPONSE_END_MS", "150.0"))
    eval_response_start_ms: float = float(os.getenv("FFR_EVAL_RESPONSE_START_MS", "25.0"))
    eval_response_end_ms: float = float(os.getenv("FFR_EVAL_RESPONSE_END_MS", "195.0"))
    min_ffr_hz: float = float(os.getenv("FFR_MIN_HZ", "80.0"))
    max_ffr_hz: float = float(os.getenv("FFR_MAX_HZ", "1500.0"))
    source_epochs: int = int(os.getenv("FFR_SOURCE_EPOCHS", "200"))
    target_epochs: int = int(os.getenv("FFR_TARGET_EPOCHS", "560"))
    min_retained_epochs: int = int(os.getenv("FFR_MIN_RETAINED_EPOCHS", "80"))
    block_size: int = int(os.getenv("FFR_BLOCK_SIZE", "20"))
    reject_artifact_epochs: bool = _env_bool("FFR_REJECT_ARTIFACTS", True)
    artifact_mad_threshold: float = float(os.getenv("FFR_ARTIFACT_MAD", "5.0"))
    artifact_peak_mad_threshold: float = float(os.getenv("FFR_ARTIFACT_PEAK_MAD", "7.5"))
    artifact_diff_mad_threshold: float = float(os.getenv("FFR_ARTIFACT_DIFF_MAD", "7.5"))

    # --- V176 Denoising Inference Budget ---
    denoiser_draws: int = int(os.getenv("FFR_DENOISER_DRAWS", "16"))
    denoiser_steps: int = int(os.getenv("FFR_DENOISER_STEPS", "16"))
    denoiser_seed: int = int(os.getenv("FFR_DENOISER_SEED", "2026"))
    device: str = os.getenv("FFR_DEVICE", "auto")

    # --- Downstream Multi-Domain Prediction ---
    bayley_risk_percentile: float = float(os.getenv("FFR_RISK_PERCENTILE", "16.0"))
    decision_threshold: float = float(os.getenv("FFR_DECISION_THRESHOLD", "0.5"))
    borderline_margin: float = float(os.getenv("FFR_BORDERLINE_MARGIN", "0.12"))

    # --- RAG ---
    embedding_model: str = os.getenv("FFR_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    rag_top_k: int = int(os.getenv("FFR_RAG_TOP_K", "4"))
    pubmed_email: str = os.getenv("FFR_PUBMED_EMAIL", "researcher@example.edu")

    # --- LLM (OpenAI-compatible: vLLM, Ollama, OpenAI, or template fallback) ---
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:8001/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "EMPTY")
    llm_model: str = os.getenv("LLM_MODEL", "google/gemma-2b-it")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "900"))
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "20.0"))
    llm_enabled: bool = _env_bool("LLM_ENABLED", False)
    max_upload_bytes: int = int(os.getenv("FFR_MAX_UPLOAD_BYTES", str(64 * 1024 * 1024)))

    def __post_init__(self) -> None:
        # Relative configuration paths are rooted in the app, independent of cwd.
        for name in ("eeg_project_dir", "predictor_bundle_path", "artifact_ceiling_path",
                     "knowledge_dir", "papers_dir", "vectorstore_dir"):
            path = Path(getattr(self, name)).expanduser()
            setattr(self, name, path if path.is_absolute() else self.base_dir / path)
        for name in ("codec_checkpoint", "diffusion_checkpoint"):
            value = getattr(self, name)
            if value:
                path = Path(value).expanduser()
                setattr(self, name, str(path if path.is_absolute() else self.base_dir / path))
        if self.sample_rate != 20000.0 or self.epoch_len != 6400 or self.epoch_start_ms != -50.0:
            raise ValueError("V176 requires 20000 Hz, 6400 samples, and epoch_start_ms=-50.")
        if self.denoiser_draws < 2 or self.denoiser_steps < 1:
            raise ValueError("Use at least two denoiser draws and one diffusion step.")
        if min(self.source_epochs, self.target_epochs, self.block_size, self.max_upload_bytes) < 1:
            raise ValueError("Epoch counts, block size, and upload size must be positive.")
        if not 0 < self.decision_threshold < 1 or not 0 <= self.borderline_margin < 1:
            raise ValueError("Invalid prediction threshold or borderline margin.")

    def resolve_v176_checkpoints(self) -> Tuple[Optional[str], Optional[str]]:
        """Resolve explicit or auto-discovered V176 codec & conditional DDPM checkpoints."""
        codec_cp = self.codec_checkpoint
        diff_cp = self.diffusion_checkpoint
        if not self.auto_discover_v176:
            return codec_cp, diff_cp

        ckpt_root = self.eeg_project_dir / "checkpoints"
        # Never independently choose the latest codec and diffusion from different runs.
        if not codec_cp and not diff_cp and ckpt_root.exists():
            for path in sorted(ckpt_root.glob("*_conditional_ddpm/diffusion_best.pt"), reverse=True):
                run = path.parent.name.removesuffix("_conditional_ddpm")
                codec = ckpt_root / f"{run}_joint_codec" / "codec_best.pt"
                if codec.exists():
                    return str(codec), str(path)
            matches = sorted(ckpt_root.glob("*_joint_codec/codec_best.pt"))
            if matches:
                codec_cp = str(matches[-1])
        return codec_cp, diff_cp

    def resolve_cohort_features_csv(self) -> Optional[Path]:
        """Locate V176 downstream denoised subject features CSV if present in `codes/EEG`."""
        res_root = self.eeg_project_dir / "results"
        if not res_root.exists():
            return None
        matches = sorted(
            res_root.glob("*_diffusion_test/downstream/language_projection/generated_subject_features.csv")
        )
        return matches[-1] if matches else None

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"


settings = Settings()
