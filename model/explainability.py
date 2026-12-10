"""Visual Explainability & Diagnostic Plot Renderer for MedFunction.

Parallels `CIcode-main/model/gradcam3d.py` (`render_triplanar_overlays`), rendering 4
publication-grade base64 PNG visualizations aligned with `codes/EEG/utils/ffr_evaluation.py`:
  1. `waveform_denoising`: Multi-tone Source A vs V176 Denoised Pooled-M + ±1.96 SD descriptive spread
  2. `spectral_harmonic`: Multi-tone 80–1500 Hz PSD comparison with k*F0 harmonic markers & SNR gain
  3. `spectrogram_pitch`: Shared-scale STFT spectrogram (Source A vs Denoised M) + F0 pitch contour
  4. `domain_profile`: Research domain score chart + Top Biomarker Signed Attribution waterfall
"""
from __future__ import annotations

import base64
import io
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy.signal import stft, welch

from config import FUNCTIONAL_DOMAINS, Settings
from model.denoiser import DenoisingResult
from model.features import extract_f0_contour


def _configure_matplotlib():
    cache = Path(tempfile.gettempdir()) / "medfunction-plot-cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _style_dark_ax(ax) -> None:
    ax.set_facecolor("#0f172a")
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color("#e2e8f0")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#334155")
    ax.grid(alpha=0.22, linestyle="--", color="#475569")


def _render_waveform_denoising(denoised: DenoisingResult, cfg: Settings) -> str:
    plt = _configure_matplotlib()
    n_tones = len(denoised.tones)
    t_ms = cfg.epoch_start_ms + 1000.0 * np.arange(denoised.source_a.shape[1]) / cfg.sample_rate

    fig, axes = plt.subplots(
        n_tones, 1, figsize=(9.6, 2.35 * n_tones + 0.7), sharex=True, constrained_layout=True
    )
    fig.patch.set_facecolor("#0b1120")
    if n_tones == 1:
        axes = [axes]
    try:
        for idx, ax in enumerate(axes):
            _style_dark_ax(ax)
            ys = denoised.source_a[idx]
            yc = denoised.codec_pooled_m[idx]
            yd = denoised.denoised_m[idx]
            sd = denoised.posterior_std[idx]
            tone = denoised.tones[idx]
            f0 = denoised.expected_f0s[idx]

            ax.axvspan(cfg.eval_response_start_ms, cfg.eval_response_end_ms, color="#1e293b", alpha=0.65, zorder=0)
            ax.axvline(0.0, color="#64748b", linestyle=":", linewidth=1.0, zorder=1)
            ax.plot(t_ms, ys, color="#94a3b8", linewidth=0.85, alpha=0.72, label=f"Source A ({int(denoised.na[idx])} ep)")
            ax.plot(t_ms, yc, color="#34d399", linestyle="--", linewidth=0.95, alpha=0.75, label="Signal-prior reference" if denoised.telemetry.get("demo_mode") else "Codec q_A")
            ax.fill_between(
                t_ms, yd - 1.96 * sd, yd + 1.96 * sd, color="#38bdf8", alpha=0.20, label="±1.96 SD (coverage not validated)"
            )
            ax.plot(t_ms, yd, color="#38bdf8", linewidth=1.35, label=f"Denoised M ({int(denoised.nm[idx])} eq. ep)")
            ax.set_title(
                f"Tone {tone} (Nominal F0 = {f0:.0f} Hz) — Observed Source A vs Projected Pooled-M",
                fontsize=9.8,
                fontweight="semibold",
                loc="left",
            )
            ax.set_ylabel("Amplitude")
            if idx == 0:
                ax.legend(
                    loc="upper right",
                    ncol=4,
                    fontsize=7.6,
                    facecolor="#111827",
                    edgecolor="#334155",
                    labelcolor="#e2e8f0",
                )
        axes[-1].set_xlabel("Time relative to stimulus onset (ms)")
        return _fig_to_base64(fig)
    finally:
        plt.close(fig)


def _render_spectral_harmonic(
    denoised: DenoisingResult, tone_records: Sequence[Dict], cfg: Settings
) -> str:
    plt = _configure_matplotlib()
    n_tones = len(denoised.tones)
    fig, axes = plt.subplots(
        1, n_tones, figsize=(3.6 * n_tones + 1.2, 3.6), sharey=True, constrained_layout=True
    )
    fig.patch.set_facecolor("#0b1120")
    if n_tones == 1:
        axes = [axes]
    try:
        for idx, ax in enumerate(axes):
            _style_dark_ax(ax)
            ys = denoised.source_a[idx].astype(np.float64)
            yd = denoised.denoised_m[idx].astype(np.float64)
            f0 = float(denoised.expected_f0s[idx])
            nperseg = min(2048, len(ys))
            f, p_src = welch(ys, fs=cfg.sample_rate, nperseg=nperseg)
            _, p_den = welch(yd, fs=cfg.sample_rate, nperseg=nperseg)
            mask = (f >= cfg.min_ffr_hz) & (f <= cfg.max_ffr_hz)

            ax.axvspan(cfg.min_ffr_hz, 650.0, color="#1e293b", alpha=0.55, zorder=0)
            for k in range(1, 6):
                hk = k * f0
                if cfg.min_ffr_hz <= hk <= cfg.max_ffr_hz:
                    ax.axvline(hk, color="#fbbf24", linestyle=":", linewidth=0.95, alpha=0.75, zorder=1)

            ax.plot(f[mask], 10.0 * np.log10(p_src[mask] + 1e-14), color="#94a3b8", linewidth=1.0, alpha=0.82, label="Source A")
            ax.plot(f[mask], 10.0 * np.log10(p_den[mask] + 1e-14), color="#38bdf8", linewidth=1.5, label="Denoised M")

            rec = tone_records[idx] if idx < len(tone_records) else {}
            gain = rec.get("harmonic_snr_gain_db", 0.0)
            hsnr = rec.get("denoised_harmonic_snr_db", 0.0)
            ax.set_title(
                f"{denoised.tones[idx]} ({f0:.0f} Hz)\nHarmonic SNR: {hsnr:.1f} dB ({gain:+.1f} dB)",
                fontsize=9.3,
                fontweight="semibold",
            )
            ax.set_xlabel("Frequency (Hz)")
            ax.set_xlim(cfg.min_ffr_hz, cfg.max_ffr_hz)
            if idx == 0:
                ax.set_ylabel("PSD (dB / Hz)")
                ax.legend(
                    loc="upper right",
                    fontsize=8.0,
                    facecolor="#111827",
                    edgecolor="#334155",
                    labelcolor="#e2e8f0",
                )
        return _fig_to_base64(fig)
    finally:
        plt.close(fig)


def _render_spectrogram_pitch(denoised: DenoisingResult, cfg: Settings) -> str:
    plt = _configure_matplotlib()
    # Select representative tone (prefer G3 196 Hz speech-range F0, else first tone)
    rep_idx = denoised.tones.index("G3") if "G3" in denoised.tones else 0
    ys = denoised.source_a[rep_idx].astype(np.float64)
    yd = denoised.denoised_m[rep_idx].astype(np.float64)
    tone = denoised.tones[rep_idx]
    f0 = float(denoised.expected_f0s[rep_idx])

    nperseg = min(512, len(ys))
    noverlap = min(384, max(0, nperseg - 1))
    f, t, z_src = stft(ys, fs=cfg.sample_rate, nperseg=nperseg, noverlap=noverlap)
    _, _, z_den = stft(yd, fs=cfg.sample_rate, nperseg=nperseg, noverlap=noverlap)
    mask = (f >= cfg.min_ffr_hz) & (f <= cfg.max_ffr_hz)
    f_sub = f[mask]
    t_ms = cfg.epoch_start_ms + t * 1000.0
    db_src = 20.0 * np.log10(np.abs(z_src[mask]) + 1e-12)
    db_den = 20.0 * np.log10(np.abs(z_den[mask]) + 1e-12)
    vmin = float(np.percentile(db_den, 5.0))
    vmax = float(np.percentile(db_den, 99.5))

    t_f0_s, f0_s = extract_f0_contour(ys, cfg)
    t_f0_d, f0_d = extract_f0_contour(yd, cfg)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), constrained_layout=True)
    fig.patch.set_facecolor("#0b1120")
    try:
        for ax, title, mat in (
            (axes[0], f"Source A Spectrogram ({tone})", db_src),
            (axes[1], f"V176 Denoised M Spectrogram ({tone})", db_den),
        ):
            _style_dark_ax(ax)
            im = ax.pcolormesh(t_ms, f_sub, mat, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax)
            ax.axvline(0.0, color="white", linestyle=":", linewidth=0.9, alpha=0.8)
            ax.axhline(f0, color="#38bdf8", linestyle="--", linewidth=0.85, alpha=0.8)
            ax.set_title(title, fontsize=9.5, fontweight="semibold")
            ax.set_xlabel("Time (ms)")
            ax.set_ylabel("Frequency (Hz)")
        cbar = fig.colorbar(im, ax=axes[:2], shrink=0.9, pad=0.02)
        cbar.set_label("STFT Magnitude (dB)", color="#cbd5e1", fontsize=8.5)
        cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8)

        ax_p = axes[2]
        _style_dark_ax(ax_p)
        ax_p.axvspan(cfg.eval_response_start_ms, cfg.eval_response_end_ms, color="#1e293b", alpha=0.65, zorder=0)
        ax_p.axhline(f0, color="#fbbf24", linestyle=":", linewidth=1.2, label=f"Nominal F0 ({f0:.0f} Hz)")
        ax_p.plot(t_f0_s, f0_s, color="#94a3b8", marker="^", markersize=3.0, linewidth=0.95, alpha=0.75, label="Source A F0")
        ax_p.plot(t_f0_d, f0_d, color="#38bdf8", marker="o", markersize=3.5, linewidth=1.5, label="Denoised M F0")
        ax_p.set_title(f"F0 Pitch Tracking ({tone})", fontsize=9.5, fontweight="semibold")
        ax_p.set_xlabel("Time (ms)")
        ax_p.set_ylabel("Tracked F0 (Hz)")
        ax_p.legend(loc="best", fontsize=7.8, facecolor="#111827", edgecolor="#334155", labelcolor="#e2e8f0")
        return _fig_to_base64(fig)
    finally:
        plt.close(fig)


def _render_domain_profile(predictions: Dict, pathway_summary: Dict) -> str:
    plt = _configure_matplotlib()
    domains = predictions.get("domains", {})
    top_bio = pathway_summary.get("top_biomarkers", [])[:8]

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(11.6, 4.1), constrained_layout=True, gridspec_kw={"width_ratios": (1.0, 1.35)}
    )
    fig.patch.set_facecolor("#0b1120")
    try:
        # Left: cohort-model or illustrative scores
        _style_dark_ax(ax_l)
        labels, probs, colors = [], [], []
        for dkey in FUNCTIONAL_DOMAINS:
            d = domains[dkey]
            tag = " [Cohort]" if d["calibration_status"] == "cohort_trained" else " [Prior]"
            labels.append(d["domain_name"] + tag)
            p = float(d["score"]) * 100.0
            probs.append(p)
            if d["risk_tier"] == "Elevated Risk":
                colors.append("#ef4444")
            elif d["risk_tier"] == "Borderline / Monitor":
                colors.append("#f59e0b")
            elif d["calibration_status"] != "cohort_trained":
                colors.append("#94a3b8")
            else:
                colors.append("#22c55e")

        y_pos = np.arange(len(labels))
        bars = ax_l.barh(y_pos, probs, height=0.56, color=colors, edgecolor="#0f172a", alpha=0.92, zorder=3)
        for i, key in enumerate(FUNCTIONAL_DOMAINS):
            if domains[key]["calibration_status"] == "cohort_trained":
                ax_l.plot(domains[key]["threshold"] * 100, i, "|", color="#fbbf24", markersize=15, zorder=4)
        ax_l.set_yticks(y_pos)
        ax_l.set_yticklabels(labels, fontsize=8.8)
        ax_l.invert_yaxis()
        ax_l.set_xlim(0.0, 108.0)
        ax_l.set_xlabel("Model / illustrative score × 100 (not clinical risk)")
        ax_l.set_title("Research domain scores", fontsize=10.2, fontweight="semibold")
        for bar, val in zip(bars, probs):
            ax_l.text(min(val + 2.0, 96.0), bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}%", va="center", color="#f8fafc", fontsize=8.6, fontweight="bold")

        # Right: Top biomarker signed attribution waterfall
        _style_dark_ax(ax_r)
        if top_bio:
            b_names = [b["name"][:34] for b in top_bio]
            b_vals = [float(b["signed_impact"]) for b in top_bio]
            b_cols = ["#f87171" if v > 0 else "#38bdf8" for v in b_vals]
            yb = np.arange(len(b_names))
            ax_r.barh(yb, b_vals, height=0.58, color=b_cols, edgecolor="#0f172a", alpha=0.92, zorder=3)
            ax_r.axvline(0.0, color="#94a3b8", linewidth=1.0, zorder=2)
            ax_r.set_yticks(yb)
            ax_r.set_yticklabels(b_names, fontsize=8.3)
            ax_r.invert_yaxis()
            ax_r.set_xlabel("Mean member / demo contribution (not ensemble attribution)")
            ax_r.set_title("Top FFR & Clinical Biomarker Attributions", fontsize=10.2, fontweight="semibold")
        else:
            ax_r.set_title("Biomarker Attributions Unavailable")

        return _fig_to_base64(fig)
    finally:
        plt.close(fig)


def render_diagnostic_figures(
    denoised: DenoisingResult,
    tone_records: Sequence[Dict],
    predictions: Dict,
    pathway_summary: Dict,
    cfg: Settings,
) -> Dict[str, str]:
    """Render all 4 base64 PNG explainability figures for the clinical dashboard."""
    return {
        "waveform_denoising": _render_waveform_denoising(denoised, cfg),
        "spectral_harmonic": _render_spectral_harmonic(denoised, tone_records, cfg),
        "spectrogram_pitch": _render_spectrogram_pitch(denoised, cfg),
        "domain_profile": _render_domain_profile(predictions, pathway_summary),
    }
