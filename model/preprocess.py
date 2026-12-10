"""Infant FFR preprocessing, V176 artifact QC, split-half noise probe, and demo generator.

Aligned with `codes/EEG/data/data_loader.py` (V176):
  - Canonical stimulus tones: G2 (98 Hz), G3 (196 Hz), G4 (392 Hz), 20 kHz, 6400 samples (-50..+270 ms).
  - Supports `.mat` (MATLAB `EpochData` [1, N] cell array or keyed dict), `.npz`, `.npy`, and `.csv`.
  - Applies TRAIN-fitted global single-epoch artifact ceilings + view-local MAD rejection on the
    observed low-epoch budget (`source_epochs=200`), and computes the alternating 20-epoch contiguous
    block split-half noise probe `xs_half = 0.5 * (A_even - A_odd)` required by Stage-2 V176 diffusion.
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal

from config import CANDIDATE_F0S, Settings, TONE_TO_F0, TRIAL_TYPES


@dataclass
class PreprocessedFFR:
    """Canonical multi-tone infant FFR input ready for V176 denoising and biomarker extraction."""

    tones: List[str]
    expected_f0s: List[float]
    source_a: np.ndarray        # [n_tones, epoch_len] float32
    source_half: np.ndarray     # [n_tones, epoch_len] float32 (A split-half noise probe)
    na: np.ndarray              # [n_tones] float32 (retained observed epochs)
    nb: np.ndarray              # [n_tones] float32 (virtual complement epochs to reach target_epochs)
    nm: np.ndarray              # [n_tones] float32 (na + nb)
    sample_rate: float
    qc: Dict


def _load_global_artifact_limits(cfg: Settings) -> Optional[np.ndarray]:
    if not cfg.artifact_ceiling_path.exists():
        return None
    try:
        payload = json.loads(cfg.artifact_ceiling_path.read_text(encoding="utf-8"))
        limits = np.asarray(payload.get("limits", []), dtype=np.float64).reshape(-1)
        if limits.size == 3 and np.isfinite(limits).all() and (limits > 0).all():
            return limits
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError("Invalid artifact-ceiling file; expected three positive finite limits.") from exc
    raise ValueError("Artifact-ceiling file must contain three positive finite limits.")


def _validate_count(value, name: str) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive integer.") from None
    if not np.isfinite(number) or number < 1 or not number.is_integer() or number > 1000000:
        raise ValueError(f"{name} must be an integer between 1 and 1000000.")
    return int(number)



def _artifact_features(epochs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    epochs = np.asarray(epochs, dtype=np.float64)
    finite = np.isfinite(epochs).all(axis=1)
    feats = np.zeros((len(epochs), 3), dtype=np.float64)
    if not finite.any():
        return finite, feats
    x = epochs[finite]
    centered = x - np.median(x, axis=1, keepdims=True)
    feats[finite] = np.column_stack(
        (
            np.sqrt(np.mean(centered ** 2, axis=1)),
            np.max(np.abs(centered), axis=1),
            np.max(np.abs(np.diff(centered, axis=1)), axis=1),
        )
    )
    return finite, feats


def _artifact_mask(
    epochs: np.ndarray,
    cfg: Settings,
    global_limits: Optional[np.ndarray],
) -> Tuple[np.ndarray, bool]:
    """V176-aligned single-epoch artifact rejection (TRAIN global ceiling + view-local MAD)."""
    finite, feats = _artifact_features(epochs)
    if not cfg.reject_artifact_epochs:
        return finite, False

    eligible = finite.copy()
    ceiling_bypassed = False
    if global_limits is not None and eligible.any():
        within = np.all(feats[eligible] <= global_limits[None, :], axis=1)
        eligible[eligible] &= within

    if int(eligible.sum()) < 5:
        return eligible, ceiling_bypassed

    thresholds = (
        cfg.artifact_mad_threshold,
        cfg.artifact_peak_mad_threshold,
        cfg.artifact_diff_mad_threshold,
    )
    keep = np.ones(int(eligible.sum()), dtype=bool)
    for values, thr in zip(feats[eligible].T, thresholds):
        med = float(np.median(values))
        mad = float(np.median(np.abs(values - med)))
        scale = max(1.4826 * mad, abs(med) * 1e-3, np.finfo(np.float64).eps)
        keep &= values <= med + float(thr) * scale

    out = np.zeros(len(finite), dtype=bool)
    out[eligible] = keep
    return out, ceiling_bypassed


def _contiguous_blocks(indices: np.ndarray, block_size: int = 20) -> List[np.ndarray]:
    idx = np.sort(np.asarray(indices, dtype=np.int64))
    if idx.size == 0:
        return []
    runs = np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)
    return [
        run[start : start + block_size]
        for run in runs
        for start in range(0, run.size, block_size)
        if run[start : start + block_size].size > 0
    ]


def _split_half_probe_from_epochs(
    epochs: np.ndarray, retained_indices: np.ndarray, block_size: int = 20
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute observed mean A and alternating-block split-half noise probe (A_even - A_odd)/2."""
    retained = np.asarray(retained_indices, dtype=np.int64)
    mean_wave = np.mean(epochs[retained], axis=0, dtype=np.float64).astype(np.float32)
    blocks = _contiguous_blocks(retained, block_size=block_size)
    if len(blocks) >= 2:
        even_idx = np.concatenate(blocks[0::2])
        odd_idx = np.concatenate(blocks[1::2])
    elif retained.size >= 2:
        even_idx = retained[0::2]
        odd_idx = retained[1::2]
    else:
        return mean_wave, _estimate_baseline_noise_probe(mean_wave, sample_rate=20000.0, epoch_start_ms=-50.0)

    half_even = np.mean(epochs[even_idx], axis=0, dtype=np.float64)
    half_odd = np.mean(epochs[odd_idx], axis=0, dtype=np.float64)
    half_probe = (0.5 * (half_even - half_odd)).astype(np.float32)
    return mean_wave, half_probe


def _estimate_baseline_noise_probe(
    waveform: np.ndarray,
    sample_rate: float = 20000.0,
    epoch_start_ms: float = -50.0,
) -> np.ndarray:
    """Fallback noise probe derived from the pre-stimulus baseline (-50..0 ms) when raw epochs are absent."""
    x = np.nan_to_num(np.asarray(waveform, dtype=np.float64).ravel())
    time_ms = epoch_start_ms + 1000.0 * np.arange(x.size) / sample_rate
    base = x[(time_ms >= epoch_start_ms) & (time_ms < 0.0)]
    if base.size < 32:
        base = x[: min(512, x.size)]
    base = base - np.mean(base)
    reps = int(np.ceil(x.size / max(base.size, 1)))
    tiled = np.tile(base, reps)[: x.size]
    # Preserve baseline noise power level with smooth polarity alternation to prevent artificial periodic peaks
    signs = np.ones(x.size, dtype=np.float64)
    for k in range(1, reps):
        if k % 2 == 1:
            s0 = k * base.size
            signs[s0 : min(x.size, s0 + base.size)] = -1.0
    return (tiled * signs).astype(np.float32)


def _quick_snr_db(waveform: np.ndarray, cfg: Settings) -> Tuple[float, float, float]:
    x = np.nan_to_num(np.asarray(waveform, dtype=np.float64).ravel())
    time_ms = cfg.epoch_start_ms + 1000.0 * np.arange(x.size) / cfg.sample_rate
    base = x[(time_ms >= cfg.epoch_start_ms) & (time_ms < 0.0)]
    resp = x[(time_ms >= cfg.response_start_ms) & (time_ms < cfg.response_end_ms)]
    base_rms = float(np.sqrt(np.mean(base ** 2))) if base.size else 1e-6
    resp_rms = float(np.sqrt(np.mean(resp ** 2))) if resp.size else 1e-6
    snr = float(20.0 * np.log10((resp_rms + 1e-12) / (base_rms + 1e-12)))
    return base_rms, resp_rms, snr


def _extract_tone_arrays_from_mat(raw_bytes: bytes, filename: str) -> Tuple[Dict[str, np.ndarray], str]:
    mat = sio.loadmat(io.BytesIO(raw_bytes))
    tone_map: Dict[str, np.ndarray] = {}

    if "EpochData" in mat:
        cells = np.asarray(mat["EpochData"])
        if cells.ndim == 2 and cells.shape[0] == 1 and cells.shape[1] >= 1 and cells.dtype == np.dtype(object):
            n_cols = min(cells.shape[1], len(TRIAL_TYPES))
            for col_idx in range(n_cols):
                arr = np.asarray(cells[0, col_idx])
                if arr.ndim >= 1 and arr.size > 0 and np.issubdtype(arr.dtype, np.number) and not np.iscomplexobj(arr):
                    tone_map[TRIAL_TYPES[col_idx]] = arr
            if tone_map:
                return tone_map, "mat_epochdata"

    # Alternative MAT layouts with explicit G2/G3/G4 keys
    for tone in TRIAL_TYPES:
        if tone in mat:
            arr = np.asarray(mat[tone])
            if np.issubdtype(arr.dtype, np.number) and not np.iscomplexobj(arr):
                tone_map[tone] = np.squeeze(arr)
    if tone_map:
        return tone_map, "mat_named_tones"

    raise ValueError(
        f"'{filename}' does not contain a recognized `EpochData` [1,3] cell array or G2/G3/G4 numeric arrays."
    )


def _extract_tone_arrays_from_npz(raw_bytes: bytes, filename: str) -> Tuple[Dict[str, np.ndarray], Dict, str]:
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
        if sum(item.file_size for item in archive.infolist()) > 256 * 1024 * 1024:
            raise ValueError("Expanded NPZ data exceeds the 256 MiB limit.")
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as archive:
        loaded = {key: archive[key] for key in archive.files}
    meta: Dict = {}
    if "na" in loaded:
        meta["na"] = np.asarray(loaded["na"], dtype=np.float32).reshape(-1)
    if "nb" in loaded:
        meta["nb"] = np.asarray(loaded["nb"], dtype=np.float32).reshape(-1)
    if "sample_rate" in loaded:
        meta["sample_rate"] = float(np.asarray(loaded["sample_rate"]).reshape(-1)[0])
    if "tones" in loaded:
        meta["tones"] = [str(t) for t in np.asarray(loaded["tones"]).reshape(-1)]
        if (not meta["tones"] or len(set(meta["tones"])) != len(meta["tones"])
                or any(t not in TRIAL_TYPES for t in meta["tones"])):
            raise ValueError("tones must contain unique G2/G3/G4 names.")
        if meta["tones"] != [t for t in TRIAL_TYPES if t in meta["tones"]]:
            raise ValueError("tones and per-tone counts must follow canonical G2/G3/G4 order.")

    tone_map: Dict[str, np.ndarray] = {}
    for tone in TRIAL_TYPES:
        if tone in loaded:
            tone_map[tone] = np.asarray(loaded[tone])
    if tone_map:
        if "tones" in meta and meta["tones"] != [t for t in TRIAL_TYPES if t in tone_map]:
            raise ValueError("For keyed NPZ arrays, tones/counts must follow G2/G3/G4 order.")
        return tone_map, meta, "npz_tone_epochs"

    if "source_halves" in loaded:
        halves = np.asarray(loaded["source_halves"])
        if halves.ndim == 2 and halves.shape[0] == 2:
            halves = halves[None, ...]
        if halves.ndim != 3 or halves.shape[1] != 2 or not 1 <= halves.shape[0] <= 3:
            raise ValueError("source_halves must have shape [tones, 2, samples].")
        tones = meta.get("tones") or list(TRIAL_TYPES[: halves.shape[0]])
        if len(tones) != halves.shape[0]:
            raise ValueError("tones length must match the first array dimension.")
        for i, tone in enumerate(tones):
            tone_map[tone] = halves[i]
        return tone_map, meta, "npz_split_halves"

    for key in ("epochs", "waveforms", "source_a", "data"):
        if key in loaded:
            arr = np.asarray(loaded[key])
            if arr.ndim == 3 and arr.shape[0] <= 3:
                tones = meta.get("tones") or list(TRIAL_TYPES[: arr.shape[0]])
                if len(tones) != arr.shape[0]:
                    raise ValueError("tones length must match the first array dimension.")
                for i, tone in enumerate(tones):
                    tone_map[tone] = arr[i]
                return tone_map, meta, f"npz_{key}"
            if arr.ndim == 2 and arr.shape[0] <= 3:
                tones = meta.get("tones") or list(TRIAL_TYPES[: arr.shape[0]])
                if len(tones) != arr.shape[0]:
                    raise ValueError("tones length must match the first array dimension.")
                for i, tone in enumerate(tones):
                    tone_map[tone] = arr[i]
                return tone_map, meta, f"npz_{key}"
            if arr.ndim in (1, 2):
                tone = (meta.get("tones") or ["G3"])[0]
                tone_map[tone] = arr
                return tone_map, meta, f"npz_{key}"

    raise ValueError(f"Could not locate G2/G3/G4, `source_halves`, `epochs`, or `waveforms` in '{filename}'.")


def _extract_tone_arrays_from_npy(raw_bytes: bytes, filename: str, default_tone: str = "G3") -> Tuple[Dict[str, np.ndarray], str]:
    arr = np.asarray(np.load(io.BytesIO(raw_bytes), allow_pickle=False))
    if not np.issubdtype(arr.dtype, np.number) or np.iscomplexobj(arr):
        raise ValueError(f"NumPy file '{filename}' must contain real numeric samples.")

    tone_map: Dict[str, np.ndarray] = {}
    if arr.ndim == 1:
        tone_map[default_tone] = arr
        return tone_map, "npy_single_waveform"
    if arr.ndim == 2:
        if arr.shape[0] == 2:
            tone_map[default_tone] = arr  # [2, L] split-half averages
            return tone_map, "npy_split_halves"
        if arr.shape[0] == 3:
            for i, t in enumerate(TRIAL_TYPES):
                tone_map[t] = arr[i]
            return tone_map, "npy_three_tone_waveforms"
        # Assume [n_epochs, L] single-tone epoch matrix
        tone_map[default_tone] = arr
        return tone_map, "npy_single_tone_epochs"
    if arr.ndim == 3:
        if not 1 <= arr.shape[0] <= len(TRIAL_TYPES):
            raise ValueError("NPY supports one to three tones.")
        n_tones = arr.shape[0]
        for i in range(n_tones):
            tone_map[TRIAL_TYPES[i]] = arr[i]
        return tone_map, "npy_multitone_3d"

    raise ValueError(f"Unsupported .npy array shape {arr.shape} in '{filename}'.")


def _extract_tone_arrays_from_csv(raw_bytes: bytes, filename: str, default_tone: str = "G3") -> Tuple[Dict[str, np.ndarray], str]:
    df = pd.read_csv(io.BytesIO(raw_bytes))
    if df.empty:
        raise ValueError(f"CSV file '{filename}' is empty.")

    # Validate explicit timing instead of silently ignoring incompatible acquisition axes.
    drop_cols = [c for c in df.columns if c.strip().lower() in ("time", "time_ms", "t", "sample", "idx")]
    for col in drop_cols:
        name = col.strip().lower()
        times = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        expected = np.arange(len(df), dtype=float)
        if name == "time_ms":
            expected = -50.0 + expected * 0.05
        elif name in ("time", "t"):
            expected = -0.05 + expected / 20000.0
        if not np.allclose(times, expected, rtol=0, atol=1e-6):
            raise ValueError(f"CSV {col} does not match the 20 kHz / -50 ms acquisition axis.")
    val_df = df.drop(columns=drop_cols, errors="ignore")
    if val_df.empty:
        raise ValueError(f"CSV file '{filename}' contains no waveform value columns.")

    tone_map: Dict[str, np.ndarray] = {}
    for tone in TRIAL_TYPES:
        for col in val_df.columns:
            if col.strip().upper() == tone:
                tone_map[tone] = pd.to_numeric(val_df[col], errors="coerce").to_numpy(dtype=np.float32)
    if tone_map:
        return tone_map, "csv_named_tones"

    num_cols = list(val_df.columns[:3])
    if len(num_cols) == 3:
        for tone, col in zip(TRIAL_TYPES, num_cols):
            tone_map[tone] = pd.to_numeric(val_df[col], errors="coerce").to_numpy(dtype=np.float32)
        return tone_map, "csv_three_columns"

    if len(num_cols) != 1:
        raise ValueError("CSV requires named tone columns or exactly one or three waveform columns.")
    tone_map[default_tone] = pd.to_numeric(val_df[num_cols[0]], errors="coerce").to_numpy(dtype=np.float32)
    return tone_map, "csv_single_waveform"


def _input_errors(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (OSError, EOFError, zipfile.BadZipFile, NotImplementedError, IndexError, TypeError) as exc:
            raise ValueError("Unable to parse the recording. Check the documented file format and metadata layout.") from exc
    return wrapped


@_input_errors
def preprocess_ffr_bytes(
    raw_bytes: bytes,
    filename: str,
    cfg: Settings,
    *,
    count_a_override: Optional[int] = None,
    count_b_override: Optional[int] = None,
    default_tone: str = "G3",
) -> PreprocessedFFR:
    """Parse and QC-preprocess an uploaded infant FFR recording (`.mat`, `.npz`, `.npy`, `.csv`)."""
    if not raw_bytes:
        raise ValueError("Uploaded FFR file is empty.")
    if len(raw_bytes) > cfg.max_upload_bytes:
        raise ValueError("Uploaded FFR file exceeds the configured size limit.")
    if default_tone not in TRIAL_TYPES:
        raise ValueError("default_tone must be G2, G3, or G4.")
    if count_a_override is not None:
        count_a_override = _validate_count(count_a_override, "count_a")
    if count_b_override is not None:
        count_b_override = _validate_count(count_b_override, "count_b")
    name = filename.lower()
    meta: Dict = {}
    if name.endswith(".mat"):
        tone_arrays, input_type = _extract_tone_arrays_from_mat(raw_bytes, filename)
    elif name.endswith(".npz"):
        tone_arrays, meta, input_type = _extract_tone_arrays_from_npz(raw_bytes, filename)
    elif name.endswith(".npy"):
        tone_arrays, input_type = _extract_tone_arrays_from_npy(raw_bytes, filename, default_tone=default_tone)
    elif name.endswith(".csv"):
        tone_arrays, input_type = _extract_tone_arrays_from_csv(raw_bytes, filename, default_tone=default_tone)
    else:
        raise ValueError(
            f"Unsupported FFR format for '{filename}'. Upload .mat (EpochData), .npz, .npy, or .csv."
        )

    global_limits = _load_global_artifact_limits(cfg)
    sample_rate = float(meta.get("sample_rate", cfg.sample_rate))
    if not np.isfinite(sample_rate) or not np.isclose(sample_rate, cfg.sample_rate):
        raise ValueError(f"sample_rate must be {cfg.sample_rate:g} Hz; resample explicitly before upload.")
    if not tone_arrays or any(t not in TRIAL_TYPES for t in tone_arrays):
        raise ValueError("Input must contain one to three recognized G2/G3/G4 tones.")
    for key in ("na", "nb"):
        if key in meta:
            if len(meta[key]) != len(tone_arrays):
                raise ValueError(f"{key} must contain one count per tone in canonical G2/G3/G4 order.")
            meta[key] = [_validate_count(v, key) for v in meta[key]]

    tones: List[str] = []
    f0s: List[float] = []
    source_a_list: List[np.ndarray] = []
    source_half_list: List[np.ndarray] = []
    na_list: List[float] = []
    nb_list: List[float] = []
    per_tone_qc: List[Dict] = []
    warnings: List[str] = []
    if global_limits is None:
        warnings.append("Global artifact ceiling unavailable; QC uses local MAD only.")
    if not cfg.reject_artifact_epochs:
        warnings.append("Artifact rejection is disabled in configuration.")
    probe_sources: List[str] = []

    ordered_tones = [t for t in TRIAL_TYPES if t in tone_arrays] + [
        t for t in tone_arrays if t not in TRIAL_TYPES
    ]

    for idx, tone in enumerate(ordered_tones):
        arr = np.asarray(tone_arrays[tone])
        if not np.issubdtype(arr.dtype, np.number) or np.iscomplexobj(arr):
            raise ValueError(f"{tone}: samples must be real numeric values.")
        arr = np.squeeze(arr)
        if arr.ndim not in (1, 2) or arr.size == 0 or arr.shape[-1] != cfg.epoch_len:
            raise ValueError(f"{tone}: expected [samples] or [epochs, samples] with exactly {cfg.epoch_len} samples.")
        with np.errstate(over="ignore"):
            arr = arr.astype(np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"{tone}: NaN/Inf or out-of-range samples are not accepted.")

        expected_f0 = float(TONE_TO_F0.get(tone, 196.0))
        acquired_epochs = int(count_a_override or cfg.source_epochs)
        rejected_epochs = 0
        ceiling_bypassed = False

        if arr.ndim == 2 and arr.shape[0] > 2:
            # Raw single-trial epoch matrix [n_epochs, epoch_len]
            budget = min(int(count_a_override or cfg.source_epochs), arr.shape[0])
            obs_epochs = arr[:budget]
            acquired_epochs = int(budget)
            keep_mask, ceiling_bypassed = _artifact_mask(obs_epochs, cfg, global_limits)
            retained = np.flatnonzero(keep_mask)
            if retained.size < 2:
                raise ValueError(f"{tone}: artifact QC left fewer than two usable epochs; verify units and acquisition.")
            rejected_epochs = int(acquired_epochs - retained.size)
            wave_a, half_probe = _split_half_probe_from_epochs(obs_epochs, retained, block_size=cfg.block_size)
            na_val = float(retained.size)
            probe_src = "epoch_split_half"
            if ceiling_bypassed:
                warnings.append(f"{tone}: amplitude scale differed from V176 MAT ceiling; applied view-local MAD QC only.")
        elif arr.ndim == 2 and arr.shape[0] == 2:
            # Explicit [2, epoch_len] split-half averages (matches V176 predict_joint)
            wave_a = (0.5 * (arr[0] + arr[1])).astype(np.float32)
            half_probe = (0.5 * (arr[0] - arr[1])).astype(np.float32)
            na_val = float(
                count_a_override if count_a_override is not None else (meta["na"][idx] if "na" in meta else cfg.source_epochs)
            )
            acquired_epochs = int(round(na_val))
            probe_src = "provided_split_half"
        elif arr.ndim == 1:
            wave_a = arr.astype(np.float32)
            half_probe = _estimate_baseline_noise_probe(wave_a, sample_rate=sample_rate, epoch_start_ms=cfg.epoch_start_ms)
            na_val = float(
                count_a_override if count_a_override is not None else (meta["na"][idx] if "na" in meta else cfg.source_epochs)
            )
            acquired_epochs = int(round(na_val))
            probe_src = "baseline_proxy"
        else:
            raise ValueError(f"{tone}: unsupported array shape {arr.shape}")

        if count_b_override is not None:
            nb_val = float(count_b_override)
        elif "nb" in meta and idx < len(meta["nb"]):
            nb_val = float(meta["nb"][idx])
        else:
            nb_val = float(max(40.0, float(cfg.target_epochs) - na_val))

        if na_val < cfg.min_retained_epochs:
            warnings.append(
                f"{tone}: retained epoch count ({int(na_val)}) is below recommended V176 minimum ({cfg.min_retained_epochs})."
            )

        base_rms, resp_rms, pre_snr_db = _quick_snr_db(wave_a, cfg)
        rej_pct = 100.0 * rejected_epochs / max(acquired_epochs, 1)

        tones.append(tone)
        f0s.append(expected_f0)
        source_a_list.append(wave_a)
        source_half_list.append(half_probe)
        na_list.append(na_val)
        nb_list.append(nb_val)
        probe_sources.append(probe_src)
        per_tone_qc.append(
            {
                "tone": tone,
                "expected_f0_hz": expected_f0,
                "acquired_epochs": acquired_epochs,
                "retained_epochs_na": int(round(na_val)),
                "virtual_complement_nb": int(round(nb_val)),
                "target_total_nm": int(round(na_val + nb_val)),
                "rejected_epochs": rejected_epochs,
                "rejection_rate_pct": round(rej_pct, 1),
                "baseline_rms": round(base_rms, 5),
                "response_rms": round(resp_rms, 5),
                "pre_denoising_snr_db": round(pre_snr_db, 2),
                "noise_probe_source": probe_src,
            }
        )

    sibling_complete = all(t in tones for t in TRIAL_TYPES)
    if not sibling_complete:
        missing = [t for t in TRIAL_TYPES if t not in tones]
        warnings.append(
            f"Incomplete multi-tone acquisition (missing {', '.join(missing)}); V176 sibling-context conditioning partially masked."
        )
    if any(ps == "baseline_proxy" for ps in probe_sources):
        warnings.append(
            "Pre-averaged waveform supplied without raw epochs/split halves; Stage-2 noise probe estimated from pre-stimulus baseline (-50..0 ms)."
        )

    source_a = np.stack(source_a_list, axis=0).astype(np.float32)
    source_half = np.stack(source_half_list, axis=0).astype(np.float32)
    na_arr = np.asarray(na_list, dtype=np.float32)
    nb_arr = np.asarray(nb_list, dtype=np.float32)
    nm_arr = (na_arr + nb_arr).astype(np.float32)

    qc = {
        "input_type": input_type,
        "sample_rate_hz": sample_rate,
        "epoch_len": int(cfg.epoch_len),
        "tones_present": tones,
        "n_tones": len(tones),
        "sibling_complete": sibling_complete,
        "mean_retained_epochs": round(float(np.mean(na_arr)), 1),
        "mean_target_epochs": round(float(np.mean(nm_arr)), 1),
        "mean_rejection_rate_pct": round(float(np.mean([p["rejection_rate_pct"] for p in per_tone_qc])), 1),
        "mean_pre_snr_db": round(float(np.mean([p["pre_denoising_snr_db"] for p in per_tone_qc])), 2),
        "noise_probe_source": probe_sources[0] if len(set(probe_sources)) == 1 else "mixed",
        "per_tone": per_tone_qc,
        "qc_warnings": warnings,
    }

    return PreprocessedFFR(
        tones=tones,
        expected_f0s=f0s,
        source_a=source_a,
        source_half=source_half,
        na=na_arr,
        nb=nb_arr,
        nm=nm_arr,
        sample_rate=sample_rate,
        qc=qc,
    )


def preprocess_ffr_file(path: str | Path, cfg: Settings, **kwargs) -> PreprocessedFFR:
    p = Path(path)
    return preprocess_ffr_bytes(p.read_bytes(), p.name, cfg, **kwargs)


def make_demo_ffr(
    cfg: Settings,
    profile: str = "typical",
    n_epochs: int = 200,
) -> Tuple[bytes, str]:
    """Synthesize a physiologically realistic 3-tone (G2/G3/G4) infant 200-epoch FFR `.npz` phantom.

    Amplitude scale matches the real `codes/EEG` infant MAT cohort so both real V176 neural
    denoising and offline demo mode work seamlessly without shipping private patient data.
    """
    if profile not in ("typical", "at_risk"):
        raise ValueError("Sample profile must be 'typical' or 'at_risk'.")

    seed = 20261 if profile == "typical" else 20262
    rng = np.random.default_rng(seed)

    fs = float(cfg.sample_rate)
    length = int(cfg.epoch_len)
    t_sec = (cfg.epoch_start_ms / 1000.0) + np.arange(length, dtype=np.float64) / fs
    t_ms = t_sec * 1000.0

    # Smooth sustained envelope over auditory response window (25..195 ms)
    sustained_env = 0.5 * (1.0 + np.tanh((t_ms - 22.0) / 5.0)) * 0.5 * (1.0 - np.tanh((t_ms - 196.0) / 6.0))
    # Bandpass filter (80..1500 Hz) to color background neural noise realistically
    sos = signal.butter(4, [80.0, 1500.0], btype="bandpass", fs=fs, output="sos")

    arrays: Dict[str, np.ndarray] = {}
    for tone_idx, (tone, f0) in enumerate(zip(TRIAL_TYPES, CANDIDATE_F0S)):
        epochs = np.zeros((n_epochs, length), dtype=np.float32)

        if profile == "typical":
            # Strong phase-locked F0 + harmonics 2F0..5F0, crisp early onset (~13 ms), low jitter
            onset_lat_ms = 12.5 + 0.8 * tone_idx
            onset_amp = 0.145
            harm_amps = (0.055, 0.036, 0.025, 0.017, 0.011)
            jitter_ms = 0.25
            noise_scale = 0.22
        else:
            # Delayed/broader onset (~31 ms), attenuated upper harmonics (260..1200 Hz), higher jitter & noise
            onset_lat_ms = 30.5 + 1.5 * tone_idx
            onset_amp = 0.052
            harm_amps = (0.024, 0.012, 0.0055, 0.0025, 0.0012)
            jitter_ms = 1.65
            noise_scale = 0.42

        for ep in range(n_epochs):
            dt_sec = rng.normal(0.0, jitter_ms / 1000.0)
            # Onset transient (bi-phasic wave V / FFR onset complex)
            onset_t = t_ms - (onset_lat_ms + dt_sec * 1000.0)
            onset_sig = onset_amp * (
                np.exp(-0.5 * (onset_t / 3.2) ** 2) - 0.75 * np.exp(-0.5 * ((onset_t - 4.8) / 3.8) ** 2)
            )
            # Phase-locked harmonic FFR stack (clipped to 1450 Hz)
            harm_sig = np.zeros(length, dtype=np.float64)
            for k, amp in enumerate(harm_amps, start=1):
                fk = k * f0
                if fk > 1450.0:
                    break
                phase_err = rng.normal(0.0, 0.12 * k if profile == "typical" else 0.65 * k)
                harm_sig += amp * np.sin(2.0 * np.pi * fk * (t_sec - dt_sec) + phase_err)
            clean_ep = onset_sig + sustained_env * harm_sig

            # Colored physiological EEG background noise + occasional small myogenic spikes (~3% epochs)
            raw_noise = rng.normal(0.0, 1.0, size=length)
            colored = signal.sosfiltfilt(sos, raw_noise)
            colored = colored / (np.std(colored) + 1e-8) * noise_scale
            if ep in (17, 63, 141):
                # Inject 3 realistic artifact epochs so V176 MAD QC visibly filters them
                colored *= 6.5
            epochs[ep] = (clean_ep + colored).astype(np.float32)

        arrays[tone] = epochs

    buf = io.BytesIO()
    np.savez_compressed(buf, sample_rate=np.array([fs], dtype=np.float32), **arrays)
    fname = f"sample_infant_ffr_{profile}.npz"
    return buf.getvalue(), fname
