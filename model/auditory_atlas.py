"""Auditory-Neurodevelopmental Pathway & Biomarker Mapper (FFR counterpart to AAL-90 atlas.py).

Maps the 18 quantitative FFR biomarkers, 5 perinatal/clinical covariates, and multi-tone
(G2=98 Hz, G3=196 Hz, G4=392 Hz) denoising profiles onto 5 clinically interpretable
subcortical-to-cortical auditory & neurodevelopmental functional pathways, plus a
Pitch-Register Encoding Balance Index (low prosodic G2 vs high fine-structure G4).
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from model.features import FEATURE_DISPLAY_NAMES

PATHWAY_ORDER = (
    "Auditory Brainstem Timing & Onset Precision",
    "Subcortical Pitch & Prosodic Tracking (F0, 80–260 Hz)",
    "Harmonic & Formant Fine-Structure Encoding (260–1200 Hz)",
    "Neural Signal-to-Noise & Response Consistency",
    "Perinatal & Maturational Reserve",
)


def classify_auditory_pathway(feature_name: str) -> str:
    """Group each FFR biomarker or clinical variable into its functional neurodevelopmental pathway."""
    f = feature_name.replace("ffr_mean__", "").lower()
    if f in ("peak_latency_ms", "peak_amplitude", "trough_amplitude", "peak_to_peak", "zero_crossing_rate"):
        return "Auditory Brainstem Timing & Onset Precision"
    if f in ("power_80_120", "power_120_260", "autocorrelation_pitch_strength", "dominant_frequency"):
        return "Subcortical Pitch & Prosodic Tracking (F0, 80–260 Hz)"
    if f in ("power_260_750", "power_750_1200", "harmonic_to_broadband_ratio", "spectral_centroid", "spectral_flatness"):
        return "Harmonic & Formant Fine-Structure Encoding (260–1200 Hz)"
    if f in ("snr_db", "response_rms", "baseline_rms", "response_area"):
        return "Neural Signal-to-Noise & Response Consistency"
    return "Perinatal & Maturational Reserve"


class AuditoryPathwayMapper:
    """Summarizes cross-domain FFR biomarker attributions, functional pathways, and tone register balance."""

    def __init__(self) -> None:
        self.available = True

    def summarize(
        self,
        domain_predictions: Dict[str, Dict],
        tone_records: Sequence[Dict],
        top_k: int = 10,
    ) -> Dict:
        """Aggregate per-domain biomarker contributions into pathway-level and tone-level summaries."""
        feat_bucket: Dict[str, Dict] = {}
        pathway_abs: Dict[str, List[float]] = {p: [] for p in PATHWAY_ORDER}
        pathway_signed: Dict[str, List[float]] = {p: [] for p in PATHWAY_ORDER}

        for domain_key, pred in domain_predictions.items():
            for item in pred.get("all_contributors", []):
                fname = item["feature"]
                contrib = float(item["contribution"])
                pathway = item.get("pathway") or classify_auditory_pathway(fname)
                entry = feat_bucket.setdefault(
                    fname,
                    {
                        "feature": fname,
                        "name": FEATURE_DISPLAY_NAMES.get(fname, fname),
                        "pathway": pathway,
                        "value": item.get("value"),
                        "z_score": item.get("z_score", 0.0),
                        "abs_contribs": [],
                        "signed_contribs": [],
                        "per_domain": {},
                    },
                )
                entry["abs_contribs"].append(abs(contrib))
                entry["signed_contribs"].append(contrib)
                entry["per_domain"][domain_key] = round(contrib, 4)
                pathway_abs.setdefault(pathway, []).append(abs(contrib))
                pathway_signed.setdefault(pathway, []).append(contrib)

        biomarkers: List[Dict] = []
        for entry in feat_bucket.values():
            mean_abs = float(np.mean(entry["abs_contribs"])) if entry["abs_contribs"] else 0.0
            mean_signed = float(np.mean(entry["signed_contribs"])) if entry["signed_contribs"] else 0.0
            biomarkers.append(
                {
                    "feature": entry["feature"],
                    "name": entry["name"],
                    "pathway": entry["pathway"],
                    "value": round(float(entry["value"]), 4) if entry["value"] is not None else None,
                    "z_score": round(float(entry["z_score"]), 3),
                    "mean_importance": round(mean_abs, 4),
                    "signed_impact": round(mean_signed, 4),
                    "direction": "Raises score" if mean_signed > 0.015 else ("Lowers score" if mean_signed < -0.015 else "Neutral"),
                    "per_domain": entry["per_domain"],
                }
            )

        total_imp = sum(b["mean_importance"] for b in biomarkers)
        for b in biomarkers:
            b["relative_share_pct"] = round(
                (100.0 * b["mean_importance"] / total_imp) if total_imp > 1e-8 else 0.0, 2
            )
        biomarkers.sort(key=lambda b: b["mean_importance"], reverse=True)

        pathway_summary: Dict[str, Dict] = {}
        raw_pathway_scores = []
        for pname, abs_vals in pathway_abs.items():
            if not abs_vals:
                continue
            mean_imp = float(np.mean(abs_vals))
            mean_sig = float(np.mean(pathway_signed.get(pname, [0.0])))
            raw_pathway_scores.append((pname, mean_imp, mean_sig))
        raw_pathway_scores.sort(key=lambda kv: kv[1], reverse=True)
        for pname, mean_imp, mean_sig in raw_pathway_scores:
            pathway_summary[pname] = {
                "mean_importance": round(mean_imp, 4),
                "signed_risk_load": round(mean_sig, 4),
                "status": "Higher score contribution" if mean_sig > 0.03 else ("Lower score contribution" if mean_sig < -0.03 else "Balanced"),
            }

        # Multi-tone pitch-register balance (analogous to L/R laterality in CIcode-main)
        tone_by_name = {str(r["tone"]): r for r in tone_records}
        g2_snr = float(tone_by_name["G2"]["denoised_harmonic_snr_db"]) if "G2" in tone_by_name else None
        g3_snr = float(tone_by_name["G3"]["denoised_harmonic_snr_db"]) if "G3" in tone_by_name else None
        g4_snr = float(tone_by_name["G4"]["denoised_harmonic_snr_db"]) if "G4" in tone_by_name else None

        if g2_snr is not None and g4_snr is not None:
            idx_val = (g4_snr - g2_snr) / (abs(g4_snr) + abs(g2_snr) + 1e-6)
            if idx_val > 0.08:
                profile_label = "High-Pitch / Formant-Dominant (G4 > G2)"
            elif idx_val < -0.08:
                profile_label = "Low-Pitch / Prosodic-Dominant (G2 > G4)"
            else:
                profile_label = "Balanced Multi-Tone Encoding (G2–G4)"
        else:
            idx_val = 0.0
            profile_label = "Partial-Tone Recording (Sibling Balance Unavailable)"

        return {
            "pathway_mapper_available": True,
            "top_biomarkers": biomarkers[:top_k],
            "pathway_summary": pathway_summary,
            "tone_balance": {
                "register_index": round(float(idx_val), 4),
                "dominant_register": profile_label,
                "g2_98hz_hsnr_db": round(g2_snr, 2) if g2_snr is not None else None,
                "g3_196hz_hsnr_db": round(g3_snr, 2) if g3_snr is not None else None,
                "g4_392hz_hsnr_db": round(g4_snr, 2) if g4_snr is not None else None,
            },
        }
