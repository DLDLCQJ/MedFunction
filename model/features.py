"""Quantitative 18-feature FFR biomarker extraction & signal-quality telemetry.

Matches the exact 18-feature schema in `codes/EEG/utils/language_prediction.py` and
signal evaluation metrics (Harmonic SNR, F0 contour, PLV) in `codes/EEG/utils/ffr_evaluation.py`.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal
from scipy.signal import hilbert, welch
from scipy.stats import pearsonr

from config import CLINICAL_FIELDS, Settings

# Exact 18 quantitative FFR biomarkers (aligned with `codes/EEG/utils/language_prediction.py`)
FFR_FEATURES: Tuple[str, ...] = (
    "baseline_rms",
    "response_rms",
    "snr_db",
    "peak_amplitude",
    "peak_latency_ms",
    "trough_amplitude",
    "peak_to_peak",
    "response_area",
    "zero_crossing_rate",
    "power_80_120",
    "power_120_260",
    "power_260_750",
    "power_750_1200",
    "spectral_centroid",
    "spectral_flatness",
    "dominant_frequency",
    "autocorrelation_pitch_strength",
    "harmonic_to_broadband_ratio",
)

SUBJECT_FEATURE_COLUMNS: Tuple[str, ...] = tuple(f"ffr_mean__{f}" for f in FFR_FEATURES) + CLINICAL_FIELDS

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "ffr_mean__baseline_rms": "Pre-Stimulus Baseline Noise RMS",
    "ffr_mean__response_rms": "FFR Response RMS Amplitude",
    "ffr_mean__snr_db": "Time-Domain Response SNR (dB)",
    "ffr_mean__peak_amplitude": "Onset Peak Amplitude",
    "ffr_mean__peak_latency_ms": "Onset Peak Latency (ms)",
    "ffr_mean__trough_amplitude": "Onset Trough Amplitude",
    "ffr_mean__peak_to_peak": "Onset Peak-to-Peak Excursion",
    "ffr_mean__response_area": "Integrated Response Area",
    "ffr_mean__zero_crossing_rate": "Zero-Crossing Rate (Timing Rhythm)",
    "ffr_mean__power_80_120": "Low F0 Band Power (80–120 Hz, dB)",
    "ffr_mean__power_120_260": "Prosodic F0 Band Power (120–260 Hz, dB)",
    "ffr_mean__power_260_750": "Formant/Harmonic Band Power (260–750 Hz, dB)",
    "ffr_mean__power_750_1200": "High-Harmonic Fine-Structure Power (750–1200 Hz, dB)",
    "ffr_mean__spectral_centroid": "Spectral Centroid (Hz)",
    "ffr_mean__spectral_flatness": "Spectral Flatness (Noise-to-Tone Ratio)",
    "ffr_mean__dominant_frequency": "Dominant Spectral Frequency (Hz)",
    "ffr_mean__autocorrelation_pitch_strength": "Autocorrelation Pitch-Tracking Strength",
    "ffr_mean__harmonic_to_broadband_ratio": "Harmonic-to-Broadband Power Ratio",
    "Gender": "Infant Sex (0=F, 1=M)",
    "GA_w": "Gestational Age at Birth (weeks)",
    "Birth_weight": "Birth Weight (kg)",
    "EEG_Age_day": "Postnatal Age at FFR Recording (days)",
    "DiffAge": "EEG-to-Assessment Interval (days)",
}

# Aggregate cohort summary norms (mean, std) from V176 denoised infant FFR cohort (no individual data)
COHORT_FEATURE_NORMS: Dict[str, Tuple[float, float]] = {
    "ffr_mean__baseline_rms": (0.025223, 0.012171),
    "ffr_mean__response_rms": (0.046237, 0.032223),
    "ffr_mean__snr_db": (4.892455, 2.588832),
    "ffr_mean__peak_amplitude": (0.163633, 0.160239),
    "ffr_mean__peak_latency_ms": (20.242963, 7.760944),
    "ffr_mean__trough_amplitude": (-0.120952, 0.112105),
    "ffr_mean__peak_to_peak": (0.284585, 0.271361),
    "ffr_mean__response_area": (0.005375, 0.003400),
    "ffr_mean__zero_crossing_rate": (0.040773, 0.010662),
    "ffr_mean__power_80_120": (-41.496292, 6.617614),
    "ffr_mean__power_120_260": (-31.597351, 4.489280),
    "ffr_mean__power_260_750": (-34.824044, 2.559543),
    "ffr_mean__power_750_1200": (-41.623303, 0.918342),
    "ffr_mean__spectral_centroid": (313.637088, 86.443479),
    "ffr_mean__spectral_flatness": (0.311415, 0.152805),
    "ffr_mean__dominant_frequency": (165.581597, 35.431131),
    "ffr_mean__autocorrelation_pitch_strength": (0.308940, 0.118271),
    "ffr_mean__harmonic_to_broadband_ratio": (0.610081, 0.140822),
    "Gender": (0.533333, 0.498888),
    "GA_w": (37.022222, 3.022059),
    "Birth_weight": (2.830000, 0.691609),
    "EEG_Age_day": (179.608333, 119.037434),
    "DiffAge": (464.613889, 271.714926),
}


def _log_power(value: float) -> float:
    return float(10.0 * np.log10(max(float(value), 1e-12)))


def _band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    mask = (freqs >= low) & (freqs < high)
    return _log_power(np.trapz(psd[mask], freqs[mask])) if np.any(mask) else float("nan")


def extract_ffr_features(
    waveform: np.ndarray,
    expected_f0: float,
    cfg: Settings,
) -> Dict[str, float]:
    """Extract the exact 18 quantitative biomarkers from one averaged FFR waveform."""
    x = np.nan_to_num(np.asarray(waveform, dtype=np.float64).ravel())
    time_ms = cfg.epoch_start_ms + 1000.0 * np.arange(x.size) / cfg.sample_rate
    baseline = x[(time_ms >= cfg.epoch_start_ms) & (time_ms < 0.0)]
    response = x[(time_ms >= cfg.response_start_ms) & (time_ms < cfg.response_end_ms)]
    peak_mask = (time_ms >= 3.0) & (time_ms < 50.0)
    if response.size == 0:
        raise ValueError("Waveform does not cover the configured response window (0..150 ms).")
    baseline = baseline if baseline.size else x[:1]
    peak_signal = x[peak_mask] if np.any(peak_mask) else response
    peak_times = time_ms[peak_mask] if np.any(peak_mask) else time_ms[: response.size]

    baseline_rms = float(np.sqrt(np.mean(baseline ** 2)))
    response_rms = float(np.sqrt(np.mean(response ** 2)))
    peak_index = int(np.argmax(peak_signal))
    peak = float(peak_signal[peak_index])
    trough = float(np.min(peak_signal))
    centered = response - response.mean()

    nperseg = min(1024, response.size)
    freqs, psd = signal.welch(
        response,
        fs=cfg.sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
    )
    analysis = (freqs >= 80.0) & (freqs <= 1500.0)
    af, ap = freqs[analysis], psd[analysis]
    total_power = float(np.trapz(ap, af)) if ap.size else 0.0
    centroid = float(np.sum(af * ap) / (np.sum(ap) + 1e-12)) if ap.size else float("nan")
    flatness = (
        float(np.exp(np.mean(np.log(ap + 1e-12))) / (np.mean(ap) + 1e-12))
        if ap.size
        else float("nan")
    )
    dominant = float(af[np.argmax(ap)]) if ap.size else float("nan")

    autocorr = signal.correlate(centered, centered, mode="full", method="fft")
    autocorr = autocorr[centered.size - 1 :] / (autocorr[centered.size - 1] + 1e-12)
    min_lag = max(1, int(cfg.sample_rate / 500.0))
    max_lag = min(autocorr.size - 1, int(cfg.sample_rate / 80.0))
    pitch_strength = float(np.max(autocorr[min_lag : max_lag + 1])) if max_lag >= min_lag else float("nan")

    harmonic_mask = np.zeros_like(freqs, dtype=bool)
    for harmonic in range(1, 7):
        center = harmonic * float(expected_f0)
        if center > 1500.0:
            break
        harmonic_mask |= np.abs(freqs - center) <= 15.0
    harmonic_power = float(np.trapz(psd[harmonic_mask], freqs[harmonic_mask]))

    features = {
        "baseline_rms": baseline_rms,
        "response_rms": response_rms,
        "snr_db": float(20.0 * np.log10((response_rms + 1e-12) / (baseline_rms + 1e-12))),
        "peak_amplitude": peak,
        "peak_latency_ms": float(peak_times[peak_index]),
        "trough_amplitude": trough,
        "peak_to_peak": peak - trough,
        "response_area": float(np.trapz(np.abs(response), dx=1.0 / cfg.sample_rate)),
        "zero_crossing_rate": float(np.mean(np.diff(np.signbit(centered)) != 0)),
        "power_80_120": _band_power(freqs, psd, 80.0, 120.0),
        "power_120_260": _band_power(freqs, psd, 120.0, 260.0),
        "power_260_750": _band_power(freqs, psd, 260.0, 750.0),
        "power_750_1200": _band_power(freqs, psd, 750.0, 1200.0),
        "spectral_centroid": centroid,
        "spectral_flatness": flatness,
        "dominant_frequency": dominant,
        "autocorrelation_pitch_strength": pitch_strength,
        "harmonic_to_broadband_ratio": harmonic_power / (total_power + 1e-12),
    }
    return features


def extract_f0_contour(
    y: np.ndarray,
    cfg: Settings,
    win_ms: float = 40.0,
    hop_ms: float = 10.0,
    f0_min: float = 70.0,
    f0_max: float = 450.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sliding-window autocorrelation F0 contour (matches `codes/EEG/utils/ffr_evaluation.py`)."""
    y = np.nan_to_num(np.asarray(y, dtype=np.float64).ravel())
    fs = float(cfg.sample_rate)
    win_len = max(16, int(fs * win_ms / 1000.0))
    hop_len = max(4, int(fs * hop_ms / 1000.0))
    min_lag = max(1, int(fs / f0_max))
    max_lag = min(win_len - 1, int(fs / f0_min))
    hann = np.hanning(win_len)
    times, f0s = [], []
    for start in range(0, max(1, len(y) - win_len + 1), hop_len):
        frame = y[start : start + win_len]
        if len(frame) < win_len:
            break
        frame = (frame - np.mean(frame)) * hann
        corr = np.correlate(frame, frame, mode="full")
        corr = corr[len(corr) // 2 :]
        corr = corr / (corr[0] + 1e-12)
        search = corr[min_lag:max_lag]
        f0_val = float(fs / (int(np.argmax(search)) + min_lag)) if len(search) else float("nan")
        f0s.append(f0_val)
        times.append(cfg.epoch_start_ms + 1000.0 * (start + win_len / 2.0) / fs)
    return np.asarray(times, dtype=np.float64), np.asarray(f0s, dtype=np.float64)


def compute_harmonic_snr(
    y: np.ndarray,
    expected_f0: float,
    cfg: Settings,
    n_harmonics: int = 5,
) -> float:
    """Harmonic SNR (dB) around k*expected_f0 vs broadband FFR noise floor (80..1500 Hz)."""
    y = np.nan_to_num(np.asarray(y, dtype=np.float64).ravel())
    nperseg = min(2048, len(y))
    f, psd = welch(y, fs=cfg.sample_rate, nperseg=nperseg)
    harm_power = 0.0
    harm_mask = np.zeros_like(f, dtype=bool)
    for k in range(1, n_harmonics + 1):
        fk = k * float(expected_f0)
        if fk > cfg.max_ffr_hz:
            break
        band = np.abs(f - fk) <= 10.0
        harm_power += float(np.sum(psd[band]))
        harm_mask |= band
    noise_mask = (f >= cfg.min_ffr_hz) & (f <= cfg.max_ffr_hz) & (~harm_mask)
    noise_power = float(np.mean(psd[noise_mask])) if np.any(noise_mask) else 1e-12
    return float(10.0 * np.log10((harm_power + 1e-12) / (noise_power + 1e-12)))


def compute_signal_quality_summary(
    tones: Sequence[str],
    expected_f0s: Sequence[float],
    source_a: np.ndarray,
    denoised_m: np.ndarray,
    posterior_std: np.ndarray,
    cfg: Settings,
) -> Tuple[Dict[str, float], List[Dict], Dict]:
    """Compute subject-level 18-feature averages, per-tone metrics, and denoising signal-gain metrics."""
    tone_records: List[Dict] = []
    feature_rows: List[Dict[str, float]] = []

    for idx, (tone, f0) in enumerate(zip(tones, expected_f0s)):
        ys = np.asarray(source_a[idx], dtype=np.float64)
        yd = np.asarray(denoised_m[idx], dtype=np.float64)
        pstd = np.asarray(posterior_std[idx], dtype=np.float64)

        feat_den = extract_ffr_features(yd, float(f0), cfg)
        feat_src = extract_ffr_features(ys, float(f0), cfg)
        feature_rows.append(feat_den)

        hsnr_src = compute_harmonic_snr(ys, float(f0), cfg)
        hsnr_den = compute_harmonic_snr(yd, float(f0), cfg)

        t_ms, f0_den = extract_f0_contour(yd, cfg)
        active = (t_ms >= cfg.eval_response_start_ms) & (t_ms <= cfg.eval_response_end_ms) & np.isfinite(f0_den)
        if np.any(active):
            pitch_err_hz = float(np.mean(np.abs(f0_den[active] - float(f0))))
            pitch_acc = float(np.mean(np.abs(f0_den[active] - float(f0)) <= max(15.0, 0.12 * float(f0))))
        else:
            pitch_err_hz = float("nan")
            pitch_acc = 0.0

        corr_src_den = (
            float(pearsonr(ys, yd)[0]) if (np.std(ys) > 1e-12 and np.std(yd) > 1e-12) else 0.0
        )
        phase_diff = np.angle(hilbert(ys)) - np.angle(hilbert(yd))
        plv_src_den = float(np.abs(np.mean(np.exp(1j * phase_diff))))

        tone_records.append(
            {
                "tone": str(tone),
                "expected_f0_hz": float(f0),
                "pre_snr_db": round(float(feat_src["snr_db"]), 2),
                "denoised_snr_db": round(float(feat_den["snr_db"]), 2),
                "snr_gain_db": round(float(feat_den["snr_db"] - feat_src["snr_db"]), 2),
                "pre_harmonic_snr_db": round(hsnr_src, 2),
                "denoised_harmonic_snr_db": round(hsnr_den, 2),
                "harmonic_snr_gain_db": round(hsnr_den - hsnr_src, 2),
                "pitch_strength": round(float(feat_den["autocorrelation_pitch_strength"]), 3),
                "harmonic_ratio": round(float(feat_den["harmonic_to_broadband_ratio"]), 3),
                "peak_latency_ms": round(float(feat_den["peak_latency_ms"]), 2),
                "pitch_tracking_acc": round(pitch_acc, 3),
                "pitch_error_hz": round(pitch_err_hz, 2) if np.isfinite(pitch_err_hz) else None,
                "source_denoised_r": round(corr_src_den, 3),
                "source_denoised_plv": round(plv_src_den, 3),
                "mean_posterior_std": round(float(np.mean(pstd)), 5),
                "features": feat_den,
            }
        )

    subject_features: Dict[str, float] = {}
    for feat_name in FFR_FEATURES:
        vals = [row[feat_name] for row in feature_rows if np.isfinite(row[feat_name])]
        subject_features[f"ffr_mean__{feat_name}"] = float(np.mean(vals)) if vals else float("nan")

    denoising_summary = {
        "mean_pre_snr_db": round(float(np.mean([r["pre_snr_db"] for r in tone_records])), 2),
        "mean_denoised_snr_db": round(float(np.mean([r["denoised_snr_db"] for r in tone_records])), 2),
        "mean_snr_gain_db": round(float(np.mean([r["snr_gain_db"] for r in tone_records])), 2),
        "mean_pre_harmonic_snr_db": round(float(np.mean([r["pre_harmonic_snr_db"] for r in tone_records])), 2),
        "mean_denoised_harmonic_snr_db": round(float(np.mean([r["denoised_harmonic_snr_db"] for r in tone_records])), 2),
        "mean_harmonic_snr_gain_db": round(float(np.mean([r["harmonic_snr_gain_db"] for r in tone_records])), 2),
        "mean_pitch_tracking_acc": round(float(np.mean([r["pitch_tracking_acc"] for r in tone_records])), 3),
        "mean_source_denoised_r": round(float(np.mean([r["source_denoised_r"] for r in tone_records])), 3),
        "mean_source_denoised_plv": round(float(np.mean([r["source_denoised_plv"] for r in tone_records])), 3),
        "per_tone": tone_records,
    }
    return subject_features, tone_records, denoising_summary
