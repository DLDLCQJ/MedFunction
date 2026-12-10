"""V176 Two-Stage Finite-FFR Denoising Engine for MedFunction.

Loads the real trained V176 models from `codes/EEG`:
  - Stage 1: Dual-Domain Physiological Transformer Variational Codec (`codec_best.pt`)
  - Stage 2: Sibling-Conditioned CARD Residual Conditional Latent DDPM (`diffusion_best.pt`)

Given short-acquisition infant FFR averages `Source A` (~200 epochs) and split-half noise
probes `xs_half` across same-acquisition sibling tones (G2=98 Hz, G3=196 Hz, G4=392 Hz),
generates high-epoch equivalent `Pooled M = (n_A * A + n_B * B_hat) / (n_A + n_B)` along
with `Codec q_A` reference and DDIM posterior predictive uncertainty (`posterior_std`).

When checkpoints are unavailable (e.g., standalone container or `FFR_AUTO_DISCOVER_V176=false`),
runs a transparent signal-processing fallback (`demo_signal_prior`) so the entire MedFunction
pipeline, report generator, and web UI remain testable end-to-end.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
import torch

from config import Settings
from model.preprocess import PreprocessedFFR


@dataclass
class DenoisingResult:
    """Outputs from the V176 FFR denoising projection."""

    tones: List[str]
    expected_f0s: List[float]
    source_a: np.ndarray          # [n_tones, L] original units
    codec_pooled_m: np.ndarray    # [n_tones, L] Stage-1 codec q_A pooled M (original units)
    denoised_m: np.ndarray        # [n_tones, L] Stage-2 diffusion pooled M (original units)
    posterior_std: np.ndarray     # [n_tones, L] per-timepoint uncertainty across K DDIM draws (original units)
    na: np.ndarray                # [n_tones]
    nb: np.ndarray                # [n_tones]
    nm: np.ndarray                # [n_tones]
    telemetry: Dict               # runtime, sibling coverage, mean uncertainty, model mode


class V176FFRDenoiser:
    """Wraps real V176 codec+diffusion inference with graceful signal-prior fallback."""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.device_str = cfg.resolve_device()
        self.device = torch.device(self.device_str)
        self._codec = None
        self._diff = None
        self._v176_cfg: Optional[Dict] = None
        self._scaler = None
        self._v176_fns: Dict = {}
        self.info: Dict = {}
        self._load()

    def _load(self) -> None:
        codec_path, diff_path = self.cfg.resolve_v176_checkpoints()
        eeg_dir = self.cfg.eeg_project_dir

        if codec_path and Path(codec_path).exists() and eeg_dir.exists():
            try:
                if str(eeg_dir) not in sys.path:
                    sys.path.insert(0, str(eeg_dir))
                from exp.joint_pipeline import (  # type: ignore
                    _source_spectral_features,
                    load_joint_codec,
                    load_joint_diffusion,
                    pack_sibling_context,
                    waveform_from_latents,
                    resolve_psd_beta,
                    restore_ensemble_psd,
                )

                self._v176_fns = {
                    "source_spectral_features": _source_spectral_features,
                    "pack_sibling_context": pack_sibling_context,
                    "waveform_from_latents": waveform_from_latents,
                    "restore_ensemble_psd": restore_ensemble_psd,
                }

                if diff_path and Path(diff_path).exists():
                    codec, diff, v176_cfg, sc, diff_cp = load_joint_diffusion(
                        codec_path, diff_path, self.device
                    )
                    self._codec = codec
                    self._diff = diff
                    self._v176_cfg = v176_cfg
                    self._scaler = sc
                    self._psd_beta, self._psd_beta_source = resolve_psd_beta(diff_path, v176_cfg)
                    self._validate_acquisition(v176_cfg)
                    self.info = {
                        "mode": "v176_codec_diffusion",
                        "demo_mode": False,
                        "backbone": "V176 Dual-Domain Transformer Codec + Sibling-Conditioned Latent DDPM",
                        "device": self.device_str,
                        "codec_checkpoint": Path(codec_path).name,
                        "diffusion_checkpoint": Path(diff_path).name,
                        "codec_epoch": int(diff_cp.get("codec_epoch", -1)),
                        "diffusion_epoch": int(diff_cp.get("epoch", -1)),
                        "draws": int(self.cfg.denoiser_draws),
                        "ddim_steps": int(self.cfg.denoiser_steps),
                        "psd_restore_beta": self._psd_beta,
                        "psd_restore_beta_source": self._psd_beta_source,
                        "note": "Real trained V176 physiological codec and conditional latent DDPM loaded.",
                    }
                    return

                codec, v176_cfg, sc, codec_cp = load_joint_codec(codec_path, self.device)
                self._codec = codec
                self._diff = None
                self._v176_cfg = v176_cfg
                self._scaler = sc
                self._validate_acquisition(v176_cfg)
                self.info = {
                    "mode": "v176_codec_only",
                    "demo_mode": False,
                    "backbone": "V176 Dual-Domain Transformer Variational Codec (Stage 1)",
                    "device": self.device_str,
                    "codec_checkpoint": Path(codec_path).name,
                    "diffusion_checkpoint": None,
                    "codec_epoch": int(codec_cp.get("epoch", -1)),
                    "draws": int(self.cfg.denoiser_draws),
                    "note": "Stage-1 V176 codec loaded (no Stage-2 diffusion checkpoint configured).",
                }
                return
            except Exception as exc:
                raise RuntimeError("Configured V176 models could not be loaded; check checkpoint compatibility and paths.") from exc

        if codec_path or diff_path:
            raise ValueError("Configured V176 checkpoints and FFR_EEG_PROJECT_DIR must exist; diffusion requires a codec.")
        self.info = {
            "mode": "demo_signal_prior",
            "demo_mode": True,
            "backbone": "Multi-Harmonic Spectral Wiener Denoiser (Demo Fallback)",
            "device": self.device_str,
            "codec_checkpoint": None,
            "diffusion_checkpoint": None,
            "note": (
                "No V176 checkpoint configured (`FFR_CODEC_CHECKPOINT` / `FFR_DIFFUSION_CHECKPOINT`). "
                "Running transparent multi-harmonic signal-prior denoiser for pipeline verification."
            ),
        }

    def _validate_acquisition(self, config: Dict) -> None:
        for key in ("sample_rate", "epoch_len", "epoch_start_ms"):
            if key in config and float(config[key]) != float(getattr(self.cfg, key)):
                raise ValueError(f"Checkpoint {key} differs from application configuration.")

    def _denoise_v176(self, prep: PreprocessedFFR) -> DenoisingResult:
        t0 = time.perf_counter()
        codec = self._codec
        diff = self._diff
        sc = self._scaler
        v176_cfg = self._v176_cfg or {}

        n_tones = prep.source_a.shape[0]
        scale_std = float(np.asarray(sc.std).reshape(-1)[0])
        scaled_a = sc.transform(prep.source_a.reshape(-1, 1)).reshape(prep.source_a.shape)
        xa = torch.as_tensor(scaled_a, device=self.device, dtype=torch.float32)[:, :, None]
        xa_half = torch.as_tensor(
            prep.source_half / max(scale_std, 1e-12), device=self.device, dtype=torch.float32
        )[:, :, None]

        na_t = torch.as_tensor(prep.na, device=self.device, dtype=torch.float32)
        nb_t = torch.as_tensor(prep.nb, device=self.device, dtype=torch.float32)
        f0_t = torch.as_tensor(prep.expected_f0s, device=self.device, dtype=torch.float32)

        def _inv(t: torch.Tensor) -> np.ndarray:
            arr = t.detach().cpu().numpy()
            return sc.inverse_transform(arr.reshape(-1, 1)).reshape(arr.shape[:-1]).astype(np.float32)

        rng_devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type == "cuda" else []
        with torch.no_grad(), torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(int(self.cfg.denoiser_seed))
            sa, ja = codec.evidence(xa, na_t, f0_t)
            ma, la = codec._posterior_from_evidence([(sa, ja)], na_t, f0_t)
            shared_a = codec.decode_physiology(ma, f0_t)

            na_w = na_t.reshape(-1, 1, 1)
            nb_w = nb_t.reshape(-1, 1, 1)
            codec_pooled = (na_w * xa + nb_w * shared_a) / (na_w + nb_w)

            k_draws = int(self.cfg.denoiser_draws)
            if diff is not None:
                ha = self._v176_fns["source_spectral_features"](codec, xa, xa_half)
                cand_f0s = v176_cfg.get("candidate_f0s", [98.0, 196.0, 392.0])
                sib = self._v176_fns["pack_sibling_context"](
                    ma, la, f0_t, ["single_acquisition"] * n_tones, cand_f0s
                )
                z = diff.sample(
                    sa,
                    ja,
                    na_t,
                    f0_t,
                    ha,
                    draws=k_draws,
                    steps=int(self.cfg.denoiser_steps),
                    nb=nb_t,
                    sib=sib,
                )
                phys, _ = self._v176_fns["waveform_from_latents"](codec, z, nb_t, f0_t)
                b_hat = (
                    self._v176_fns["restore_ensemble_psd"](
                        phys, beta=self._psd_beta, sample_rate=float(prep.sample_rate)
                    ) if self._psd_beta > 0 else phys.mean(0)
                )
                denoised_pooled = (na_w * xa + nb_w * b_hat) / (na_w + nb_w)
                pooled_draws = (na_w[None] * xa[None] + nb_w[None] * phys) / (na_w[None] + nb_w[None])
                post_std = (
                    pooled_draws.std(dim=0, unbiased=False).squeeze(-1).detach().cpu().numpy() * scale_std
                ).astype(np.float32)
            else:
                z = ma[None] + la.exp().sqrt()[None] * torch.randn(
                    (k_draws,) + tuple(ma.shape), device=self.device
                )
                phys, _ = self._v176_fns["waveform_from_latents"](codec, z, nb_t, f0_t)
                denoised_pooled = codec_pooled
                pooled_draws = (na_w[None] * xa[None] + nb_w[None] * phys) / (na_w[None] + nb_w[None])
                post_std = (
                    pooled_draws.std(dim=0, unbiased=False).squeeze(-1).detach().cpu().numpy() * scale_std
                ).astype(np.float32)

            codec_np = _inv(codec_pooled)
            denoised_np = _inv(denoised_pooled)

        elapsed = time.perf_counter() - t0
        telemetry = {
            "denoiser_mode": self.info["mode"],
            "demo_mode": False,
            "uncertainty_kind": "latent_draw_sd_not_calibrated_coverage",
            "psd_restore_beta": getattr(self, "_psd_beta", 0.0),
            "sibling_conditioning_active": bool(diff is not None and n_tones >= 2),
            "draws": int(self.cfg.denoiser_draws),
            "ddim_steps": int(self.cfg.denoiser_steps) if diff is not None else 0,
            "mean_posterior_std": round(float(np.mean(post_std)), 5),
            "rms_reduction_pct": round(
                100.0 * (1.0 - float(np.sqrt(np.mean(denoised_np ** 2))) / max(float(np.sqrt(np.mean(prep.source_a ** 2))), 1e-8)),
                2,
            ),
            "inference_sec": round(elapsed, 3),
        }
        return DenoisingResult(
            tones=list(prep.tones),
            expected_f0s=list(prep.expected_f0s),
            source_a=prep.source_a.copy(),
            codec_pooled_m=codec_np,
            denoised_m=denoised_np,
            posterior_std=post_std,
            na=prep.na.copy(),
            nb=prep.nb.copy(),
            nm=prep.nm.copy(),
            telemetry=telemetry,
        )

    def _denoise_signal_prior(self, prep: PreprocessedFFR) -> DenoisingResult:
        """Deterministic multi-harmonic Wiener shrinkage fallback when V176 checkpoints are absent."""
        t0 = time.perf_counter()
        fs = float(prep.sample_rate)
        n_tones, length = prep.source_a.shape
        sos = signal.butter(4, [self.cfg.min_ffr_hz, self.cfg.max_ffr_hz], btype="bandpass", fs=fs, output="sos")
        freqs = np.fft.rfftfreq(length, d=1.0 / fs)

        codec_out = np.zeros_like(prep.source_a, dtype=np.float32)
        denoised_out = np.zeros_like(prep.source_a, dtype=np.float32)
        post_std = np.zeros_like(prep.source_a, dtype=np.float32)

        for i in range(n_tones):
            xa = prep.source_a[i].astype(np.float64)
            xh = prep.source_half[i].astype(np.float64)
            f0 = float(prep.expected_f0s[i])

            bp = signal.sosfiltfilt(sos, xa)
            spec_a = np.fft.rfft(bp)
            spec_n = np.fft.rfft(signal.sosfiltfilt(sos, xh))

            # Smooth empirical Wiener gain boosted gently around stimulus harmonics k*f0
            pow_a = np.abs(spec_a) ** 2
            pow_n = np.abs(spec_n) ** 2 + 1e-12
            harm_weight = np.full_like(freqs, 0.35)
            for k in range(1, 7):
                fk = k * f0
                if fk > self.cfg.max_ffr_hz:
                    break
                harm_weight = np.maximum(harm_weight, np.exp(-0.5 * ((freqs - fk) / 14.0) ** 2))
            wiener = np.clip((pow_a - 0.65 * pow_n) / (pow_a + 1e-12), 0.12, 1.0)
            gain = np.clip(0.35 * wiener + 0.65 * harm_weight * np.sqrt(wiener), 0.08, 1.0)

            b_est = np.fft.irfft(spec_a * gain, n=length)
            na_v = float(prep.na[i])
            nb_v = float(prep.nb[i])
            nm_v = max(na_v + nb_v, 1.0)

            codec_out[i] = ((na_v * xa + nb_v * (0.8 * b_est + 0.2 * bp)) / nm_v).astype(np.float32)
            denoised_out[i] = ((na_v * xa + nb_v * b_est) / nm_v).astype(np.float32)
            # Analytical split-half standard error scaled by complement fraction
            half_rms = float(np.sqrt(np.mean(xh ** 2)))
            post_std[i] = np.full(length, half_rms * np.sqrt(nb_v / nm_v) * 0.65, dtype=np.float32)

        elapsed = time.perf_counter() - t0
        telemetry = {
            "denoiser_mode": "demo_signal_prior",
            "demo_mode": True,
            "uncertainty_kind": "heuristic_noise_scale_not_posterior",
            "sibling_conditioning_active": False,
            "draws": 0,
            "ddim_steps": 0,
            "mean_posterior_std": round(float(np.mean(post_std)), 5),
            "rms_reduction_pct": round(
                100.0 * (1.0 - float(np.sqrt(np.mean(denoised_out ** 2))) / max(float(np.sqrt(np.mean(prep.source_a ** 2))), 1e-8)),
                2,
            ),
            "inference_sec": round(elapsed, 3),
        }
        return DenoisingResult(
            tones=list(prep.tones),
            expected_f0s=list(prep.expected_f0s),
            source_a=prep.source_a.copy(),
            codec_pooled_m=codec_out,
            denoised_m=denoised_out,
            posterior_std=post_std,
            na=prep.na.copy(),
            nb=prep.nb.copy(),
            nm=prep.nm.copy(),
            telemetry=telemetry,
        )

    def denoise(self, prep: PreprocessedFFR) -> DenoisingResult:
        if self._codec is not None:
            return self._denoise_v176(prep)
        return self._denoise_signal_prior(prep)


def load_ffr_denoiser(cfg: Settings) -> Tuple[V176FFRDenoiser, Dict]:
    denoiser = V176FFRDenoiser(cfg)
    return denoiser, denoiser.info
