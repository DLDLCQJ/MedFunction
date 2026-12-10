"""Multi-Domain Infant Neurodevelopmental Predictor (Language, Cognition, Memory, Communication).

Uses the 18 quantitative biomarkers extracted from V176-denoised infant FFR waveforms plus
5 perinatal/clinical covariates (`Gender`, `GA_w`, `Birth_weight`, `EEG_Age_day`, `DiffAge`).

Supports two seamlessly interoperable modes per functional domain:
  1. `cohort_trained`: Calibrated ensemble (Logistic Regression + Random Forest + SVM) trained
     via `python -m model.train` on labeled cohort data (e.g., `codes/EEG` Bayley_Language and
     any additional Bayley_Cognition / Bayley_Memory / Bayley_Communication outcome columns).
  2. `provisional_biomarker_prior`: Transparent neurophysiological biomarker-weighted model
     anchored to aggregate V176 cohort norms (`COHORT_FEATURE_NORMS`) when domain-specific
     supervised cohort labels are not yet loaded. Clearly disclosed in JSON, UI, and Report.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

from config import (
    CLASS_NAMES,
    CLINICAL_FIELDS,
    DOMAIN_METADATA,
    FUNCTIONAL_DOMAINS,
    Settings,
)
from model.auditory_atlas import classify_auditory_pathway
from model.features import (
    COHORT_FEATURE_NORMS,
    FEATURE_DISPLAY_NAMES,
    SUBJECT_FEATURE_COLUMNS,
)

# Hand-selected demonstration weights; neither fitted coefficients nor clinical evidence.
# Used ONLY for domains lacking a supervised cohort-trained classifier in the loaded bundle.
DOMAIN_BIOMARKER_PRIORS: Dict[str, Dict[str, float]] = {
    "language": {
        "ffr_mean__power_750_1200": -0.50,
        "ffr_mean__power_260_750": -0.45,
        "ffr_mean__harmonic_to_broadband_ratio": -0.42,
        "ffr_mean__snr_db": -0.42,
        "ffr_mean__autocorrelation_pitch_strength": -0.32,
        "ffr_mean__response_rms": -0.22,
        "ffr_mean__spectral_flatness": 0.38,
        "ffr_mean__baseline_rms": 0.30,
        "ffr_mean__peak_latency_ms": 0.30,
        "ffr_mean__zero_crossing_rate": 0.14,
        "GA_w": -0.30,
        "Birth_weight": -0.24,
        "Gender": 0.16,
    },
    "cognition": {
        "ffr_mean__peak_latency_ms": 0.52,
        "ffr_mean__snr_db": -0.46,
        "ffr_mean__power_750_1200": -0.42,
        "ffr_mean__power_260_750": -0.34,
        "ffr_mean__harmonic_to_broadband_ratio": -0.30,
        "ffr_mean__spectral_flatness": 0.38,
        "ffr_mean__baseline_rms": 0.30,
        "ffr_mean__response_area": -0.22,
        "ffr_mean__zero_crossing_rate": 0.18,
        "GA_w": -0.50,
        "Birth_weight": -0.42,
        "EEG_Age_day": -0.10,
    },
    "memory": {
        "ffr_mean__autocorrelation_pitch_strength": -0.58,
        "ffr_mean__harmonic_to_broadband_ratio": -0.52,
        "ffr_mean__spectral_flatness": 0.48,
        "ffr_mean__snr_db": -0.42,
        "ffr_mean__baseline_rms": 0.34,
        "ffr_mean__power_120_260": -0.32,
        "ffr_mean__power_260_750": -0.30,
        "ffr_mean__response_area": -0.24,
        "ffr_mean__peak_latency_ms": 0.24,
        "GA_w": -0.28,
        "Birth_weight": -0.20,
    },
    "communication": {
        "ffr_mean__power_120_260": -0.52,
        "ffr_mean__autocorrelation_pitch_strength": -0.48,
        "ffr_mean__power_80_120": -0.40,
        "ffr_mean__snr_db": -0.38,
        "ffr_mean__power_260_750": -0.34,
        "ffr_mean__spectral_flatness": 0.40,
        "ffr_mean__peak_to_peak": -0.30,
        "ffr_mean__baseline_rms": 0.28,
        "ffr_mean__peak_latency_ms": 0.26,
        "ffr_mean__harmonic_to_broadband_ratio": -0.28,
        "GA_w": -0.24,
        "Birth_weight": -0.20,
    },
}


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


def _risk_tier(prob_risk: float, threshold: float, margin: float = 0.12) -> str:
    if prob_risk >= threshold + margin:
        return "Elevated Risk"
    if prob_risk >= max(0.05, threshold - margin):
        return "Borderline / Monitor"
    return "Low Risk"



class MultiDomainPredictor:
    """Predicts Early Language, Cognition, Memory, and Communication outcomes from denoised infant FFR."""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.feature_columns: Tuple[str, ...] = SUBJECT_FEATURE_COLUMNS
        self.norms: Dict[str, Tuple[float, float]] = dict(COHORT_FEATURE_NORMS)
        self.trained_domains: Dict[str, Dict] = {}
        self.info: Dict = {}
        self._load_bundle()

    def _load_bundle(self) -> None:
        bpath = Path(self.cfg.predictor_bundle_path)
        if bpath.exists():
            bundle = joblib.load(str(bpath))  # Only load locally trusted model artifacts.
            if not isinstance(bundle, dict) or bundle.get("version") not in ("medfunction_v1", "medfunction_v2"):
                raise ValueError("Unsupported predictor bundle; retrain with model.train.")
            columns = tuple(bundle.get("feature_columns", ()))
            domains = bundle.get("domains", {})
            if (not columns or len(set(columns)) != len(columns)
                    or any(c not in SUBJECT_FEATURE_COLUMNS for c in columns)
                    or not isinstance(domains, dict) or not domains
                    or any(d not in FUNCTIONAL_DOMAINS for d in domains)):
                raise ValueError("Invalid predictor feature schema or domain heads.")
            for domain in domains.values():
                if not domain.get("models") or not 0 < float(domain.get("threshold", 0.5)) < 1:
                    raise ValueError("Predictor domain requires fitted models and a valid threshold.")
                for model in domain["models"].values():
                    if getattr(model, "n_features_in_", None) != len(columns):
                        raise ValueError("Predictor model feature count differs from bundle schema.")
            self.feature_columns = columns
            self.norms.update(bundle.get("feature_norms", {}))
            self.trained_domains = domains
            trained_keys = sorted(domains)
            self.info = {
                "bundle_loaded": True, "bundle_path": bpath.name,
                "trained_domains": trained_keys,
                "provisional_domains": [d for d in FUNCTIONAL_DOMAINS if d not in domains],
                "demo_mode": False,
                "bundle_version": bundle["version"],
                "training": bundle.get("training", {}),
                "note": "Cohort-fitted research models; external validation and probability calibration are not established.",
            }
            return

        self.info = {
            "bundle_loaded": False,
            "bundle_path": None,
            "trained_domains": [],
            "provisional_domains": list(FUNCTIONAL_DOMAINS),
            "demo_mode": True,
            "note": (
                "No trained predictor bundle loaded (`assets/ffr_medfunction_bundle.joblib`). "
                "Using illustrative formulas and inherited aggregate reference values; scores are not probabilities. "
                "Run `python -m model.train` to calibrate cohort-trained heads."
            ),
        }

    def _assemble_vector(
        self, subject_features: Dict[str, float], clinical: Optional[Dict]
    ) -> Tuple[np.ndarray, Dict[str, Optional[float]], Dict[str, float]]:
        clin = clinical or {}
        raw_map: Dict[str, Optional[float]] = {}
        z_map: Dict[str, float] = {}
        vec = np.zeros((1, len(self.feature_columns)), dtype=np.float64)

        for idx, col in enumerate(self.feature_columns):
            if col in CLINICAL_FIELDS:
                val = clin.get(col)
                fval = float(val) if (val is not None and val != "") else float("nan")
            else:
                fval = float(subject_features.get(col, float("nan")))

            mu, sd = self.norms.get(col, (0.0, 1.0))
            sd = sd if (np.isfinite(sd) and sd > 1e-8) else 1.0
            if np.isfinite(fval):
                raw_map[col] = fval
                vec[0, idx] = fval
                z_map[col] = float(np.clip((fval - mu) / sd, -4.0, 4.0))
            else:
                raw_map[col] = None
                vec[0, idx] = float("nan")
                z_map[col] = 0.0
        return vec, raw_map, z_map

    def _predict_cohort_domain(
        self,
        domain_key: str,
        vec: np.ndarray,
        raw_map: Dict[str, Optional[float]],
        z_map: Dict[str, float],
    ) -> Dict:
        meta = DOMAIN_METADATA[domain_key]
        dom = self.trained_domains[domain_key]
        models = dom.get("models", {})
        calibrators = dom.get("score_calibrators", {})
        weights = dom.get("ensemble_weights", {})

        probs: List[float] = []
        w_sum = 0.0
        model_probs: Dict[str, float] = {}
        for mname, est in models.items():
            cal = calibrators.get(mname)
            if hasattr(est, "decision_function"):
                raw_s = float(est.decision_function(vec)[0])
                p = float(cal.predict_proba([[raw_s]])[0, 1]) if cal is not None else _sigmoid(raw_s)
            else:
                raw_s = float(est.predict_proba(vec)[0, 1])
                p = float(cal.predict_proba([[raw_s]])[0, 1]) if cal is not None else raw_s
            w = float(weights.get(mname, 1.0))
            probs.append(p * w)
            w_sum += w
            model_probs[mname] = round(p, 4)

        prob_risk = float(np.clip(sum(probs) / max(w_sum, 1e-8), 0.0, 1.0))
        thr = float(dom.get("threshold", self.cfg.decision_threshold))
        pred_cls = 1 if prob_risk >= thr else 0

        # Explain the logistic member in its own fitted preprocessing coordinates.
        # These are not attributions of the calibrated nonlinear ensemble probability.
        coef_map = dom.get("linear_coefficients", {})
        logistic = models.get("logistic")
        logistic_z = z_map
        if logistic is not None:
            transformed = logistic[:-1].transform(vec).ravel()
            if len(transformed) != len(self.feature_columns):
                raise ValueError("Logistic attribution feature schema mismatch.")
            logistic_z = dict(zip(self.feature_columns, transformed.tolist()))
            coef_map = dict(zip(self.feature_columns, logistic.named_steps["model"].coef_.ravel().tolist()))
        contributors = self._build_contributors(coef_map, raw_map, logistic_z)

        return {
            "domain_key": domain_key,
            "domain_name": meta["name"],
            "clinical_scale": meta["clinical_scale"],
            "summary": meta["summary"],
            "predicted_class": pred_cls,
            "label": CLASS_NAMES[pred_cls],
            "score": round(prob_risk, 4),
            "risk_probability": round(prob_risk, 4),
            "score_kind": "cohort_model_probability_not_externally_validated",
            "attribution_method": "logistic_member_standardized_log_odds",
            "typical_probability": round(1.0 - prob_risk, 4),
            "threshold": round(thr, 3),
            "risk_tier": _risk_tier(prob_risk, thr, self.cfg.borderline_margin),
            "confidence_tier": "Not estimated",
            "calibration_status": "cohort_trained",
            "cv_metrics": dom.get("cv_metrics", {}),
            "model_probabilities": model_probs,
            "top_contributors": contributors[:5],
            "all_contributors": contributors,
        }

    def _predict_prior_domain(
        self,
        domain_key: str,
        raw_map: Dict[str, Optional[float]],
        z_map: Dict[str, float],
    ) -> Dict:
        meta = DOMAIN_METADATA[domain_key]
        prior_weights = DOMAIN_BIOMARKER_PRIORS[domain_key]
        # Scale logit smoothly so typical cohort profiles sit near ~0.18-0.35 and delayed profiles near ~0.68-0.88
        logit = -0.35
        weight_norm = sum(abs(v) for v in prior_weights.values()) or 1.0
        for feat, w in prior_weights.items():
            logit += (3.0 * w / weight_norm) * z_map.get(feat, 0.0)

        prob_risk = float(np.clip(_sigmoid(logit), 0.03, 0.97))
        thr = float(self.cfg.decision_threshold)
        scaled_weights = {feat: (3.0 * w / weight_norm) for feat, w in prior_weights.items()}
        contributors = self._build_contributors(scaled_weights, raw_map, z_map)

        return {
            "domain_key": domain_key,
            "domain_name": meta["name"],
            "clinical_scale": meta["clinical_scale"],
            "summary": meta["summary"],
            "predicted_class": None,
            "label": "Illustrative score — no trained outcome model",
            "score": round(prob_risk, 4),
            "risk_probability": None,
            "score_kind": "illustrative_not_probability",
            "attribution_method": "hand_selected_demo_weights",
            "typical_probability": None,
            "threshold": round(thr, 3),
            "risk_tier": "Demonstration only",
            "confidence_tier": "Not estimated",
            "calibration_status": "provisional_biomarker_prior",
            "cv_metrics": {},
            "model_probabilities": {},
            "top_contributors": contributors[:5],
            "all_contributors": contributors,
        }

    @staticmethod
    def _build_contributors(
        weights: Dict[str, float],
        raw_map: Dict[str, Optional[float]],
        z_map: Dict[str, float],
    ) -> List[Dict]:
        items: List[Dict] = []
        for feat, w in weights.items():
            z = float(z_map.get(feat, 0.0))
            contrib = float(w * z)
            items.append(
                {
                    "feature": feat,
                    "name": FEATURE_DISPLAY_NAMES.get(feat, feat),
                    "pathway": classify_auditory_pathway(feat),
                    "value": round(float(raw_map[feat]), 4) if raw_map.get(feat) is not None else None,
                    "z_score": round(z, 3),
                    "weight": round(float(w), 4),
                    "contribution": round(contrib, 4),
                    "direction": "Raises score" if contrib > 0.015 else ("Lowers score" if contrib < -0.015 else "Neutral"),
                }
            )
        items.sort(key=lambda x: abs(x["contribution"]), reverse=True)
        return items

    def predict(
        self,
        subject_features: Dict[str, float],
        clinical: Optional[Dict] = None,
    ) -> Dict:
        """Return research-model probabilities or illustrative scores with explicit provenance."""
        vec, raw_map, z_map = self._assemble_vector(subject_features, clinical)
        domains: Dict[str, Dict] = {}
        for domain_key in FUNCTIONAL_DOMAINS:
            if domain_key in self.trained_domains:
                domains[domain_key] = self._predict_cohort_domain(domain_key, vec, raw_map, z_map)
            else:
                domains[domain_key] = self._predict_prior_domain(domain_key, raw_map, z_map)

        scores = [d["score"] for d in domains.values()]
        highest_domain = max(domains.values(), key=lambda d: d["score"])
        trained_count = len(self.trained_domains)
        composite = {
            "mean_score": round(float(np.mean(scores)), 4),
            "score_kind": "descriptive_mean_not_risk_probability",
            "pattern_summary": f"{trained_count} cohort-trained / {len(domains) - trained_count} illustrative domains",
            "elevated_domains": [d["domain_name"] for d in domains.values() if d["predicted_class"] == 1],
            "highest_score_domain": highest_domain["domain_name"],
            "highest_score": highest_domain["score"],
            "cohort_trained_count": trained_count,
            "provisional_count": len(domains) - trained_count,
        }
        return {
            "composite": composite,
            "domains": domains,
            "subject_features": {
                k: (round(float(v), 5) if v is not None and np.isfinite(v) else None)
                for k, v in raw_map.items()
            },
        }


def load_predictor(cfg: Settings) -> Tuple[MultiDomainPredictor, Dict]:
    pred = MultiDomainPredictor(cfg)
    return pred, pred.info
