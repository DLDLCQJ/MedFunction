# MedFunction

**Infant FFR denoising and early language prediction research application.**

MedFunction connects short-acquisition frequency-following response (FFR) recordings to V176 denoising, 18 waveform features, optional supervised outcome models, diagnostic figures, and a research report. A FastAPI dashboard and local retrieval-based assistant make the workflow inspectable.

**Research prototype, not a clinically validated predictor.** Without a trained bundle, all four domain cards show illustrative scores from hand-selected weights. Those scores are **not developmental risk probabilities**. Language, cognition, auditory memory, and communication require separate labeled outcomes and independent validation. Synthetic demo separation is a software check, not evidence of predictive performance.

## Quick start

Use Python 3.10 or 3.11. Run commands from the repository root (the `MedFunction` directory in the original workspace).

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
cp .env.example .env
python -m pytest -q
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [the local dashboard](http://127.0.0.1:8000). Choose either **Synthetic Demo** button. No participant data, checkpoint downloads, GPU, external LLM, or sibling project directory is required. API documentation is available at `/docs` and service status at `/health`.

The default denoiser is a deterministic spectral signal-processing demonstration. To use trained V176 models, follow [the integration instructions](docs/REPRODUCIBILITY.md). LLM reporting is disabled by default; local TF-IDF retrieval works without model downloads. Dense embeddings, PDF ingestion and an OpenAI-compatible client are optional via `requirements-optional.txt`.

## Workflow

```text
G2/G3/G4 recording → acquisition validation + artifact QC → source A + split-half probe
  → V176 codec + conditional latent diffusion (or explicit signal-prior demo)
  → projected pooled waveform + descriptive spread → 18 FFR features
  → supervised domain models where provided / illustrative scores elsewhere
  → diagnostic plots + model-member attributions + research report + local Q&A
```

V176 projects `M = (nA × A + nB × estimated B) / (nA + nB)`; virtual complement epochs are not newly observed measurements. The adapter checks the codec/diffusion checkpoint relationship through the upstream loader and applies its selected PSD restoration. Draw spread is not a validated confidence or credible interval. Spectral SNR improvement alone does not prove preservation of the underlying response.

## Input contract

Inputs must use **20,000 Hz**, **6,400 samples per epoch**, and an epoch start of **−50 ms**. Array amplitudes must use the same units and scaling as the training data; the app does not infer units. Confirm this with the acquisition protocol. It rejects incorrect lengths/rates and NaN/Inf values instead of stretching, padding, or replacing samples.

| Format | Supported layout |
|---|---|
| `.mat` | MATLAB pre-v7.3 `EpochData` row cell array, ordered G2/G3/G4, or explicit numeric G2/G3/G4 keys |
| `.npz` | Numeric G2/G3/G4 arrays; `source_halves[tones,2,6400]`; or `epochs` / `waveforms` / `source_a` / `data` arrays |
| `.npy` | `[6400]` single waveform; `[2,6400]` equal-count split-half means; `[3,6400]` three tone means; `[N>3,6400]` single-tone raw epochs; `[1..3,N,6400]` tone epoch arrays |
| `.csv` | Header plus G2/G3/G4 waveform columns; one value column is assigned to `default_tone` (G3 by default); three unnamed value columns map to G2/G3/G4 |

Optional CSV axes are checked: `time_ms` is milliseconds from −50, `time`/`t` is seconds from −0.05, and `sample`/`idx` is a zero-based sample index. Prefer keyed NPZ for unambiguous tone identity. Optional numeric NPZ metadata: `sample_rate`, `na`, `nb`; optional Unicode `tones`. Counts have one entry per tone in canonical G2/G3/G4 order. Object/pickled arrays are rejected. Upload limit: 64 MiB; expanded NPZ limit: 256 MiB. For averaged waveforms, `na` defaults to 200 unless supplied. For raw epochs, the first `count_a` (default 200) are used, then QC determines the retained count. `count_b` is a virtual complement count; otherwise it is `max(40, 560 − retained nA)`.

Five legacy covariate names are recognized: `Gender` (0/1 dataset coding), `GA_w` (weeks), `Birth_weight` (kg), `EEG_Age_day` (days), and `DiffAge` (days). **New training excludes `DiffAge`**, since the actual assessment interval is unavailable at early prediction time. Cohort and home-language text are report context, not predictor features. Missing numeric covariates are imputed by each fitted model.

## Train an outcome model

Supply an explicitly chosen development cohort with **one row per participant**, a unique `Subject` identifier (or `--subject_column`), at least 10 recognized feature columns, and prespecified labels. Never use a reserved test cohort for training.

```bash
python -m model.train \
  --features_csv /path/to/development_subject_features.csv \
  --subject_column Subject \
  --save_path assets/ffr_medfunction_bundle.joblib
```

Language labels: `at_risk` or `language_label`; other domains: `{domain}_at_risk` or `{domain}_label`. Binary labels use 1 for the target research outcome. Alternatively supply an externally defined `{domain}_percentile` column, with `--risk_percentile 16` as the default cutoff. Raw continuous `Bayley_*` scores require explicit label preparation: the trainer never derives percentile cutoffs from evaluation rows. Document the assessment instrument, scale, age, cohort and label definition; placeholder column names do not establish validated memory or communication scales.

Each trained domain needs at least six participants per class for nested calibration (a software minimum, not adequate evidence for deployment). Preprocessing, feature selection, hyperparameter selection, calibration and decision thresholds are fitted within outer training folds. The full ensemble is evaluated on held-out outer folds, with fixed equal weights, then refitted on development data. Folds and repeats are correlated. The saved `ensemble_oof_auc` is internal validation, **not external performance or a calibration guarantee**. See [reproducibility and evaluation limitations](docs/REPRODUCIBILITY.md).

## API and session behavior

- `POST /api/predict`: multipart `file`, required random `session_id`, optional covariates/counts/tone.
- `POST /api/predict/sample/{typical|at_risk}?session_id=...`: synthetic examples; names are demonstration profiles, not clinical classes.
- `POST /api/chat`: JSON `question`, `session_id`, optional `report_context`.
- `POST /api/chat/reset`: JSON `session_id`.

Use a random UUID for `session_id` (16–128 letters/digits/underscore/hyphen); no shared default session exists. Sessions expire after one hour of inactivity and are limited to 128 per process. Starting a new report clears prior chat turns. The app is intended for one local process: these identifiers are **not authentication**, and multiple server workers do not share state. Inference is serialized to protect shared plotting/RNG state while health checks remain responsive.

API v2 adds `score` and `score_kind`. Illustrative domains return `risk_probability: null`, `predicted_class: null` and `confidence_tier: "Not estimated"`. The composite is a descriptive `mean_score`, never an overall risk estimate. Attributions describe the logistic member or demo formula, not the nonlinear ensemble probability. Optional LLM text is appended as unverified commentary; it cannot replace the deterministic quantitative report.

## Docker

```bash
docker compose -f docker/docker-compose.yml up --build
```

The default container is CPU-only, runs as a non-root user, binds to localhost, and does not require a GPU model server or research directory. The legacy `Dockerfile.vllm` is optional and requires separate model access/configuration; it is not started by Compose.

## Project layout

| Directory | Purpose |
|---|---|
| `model/` | Ingestion/QC, V176 adapter, features, predictor, training and plots |
| `api/` | FastAPI endpoints and dashboard |
| `rag/` | Local project notes, optional PubMed fetching and retrieval |
| `llm/` | Deterministic report, optional LLM commentary and session chat |
| `tests/` | Synthetic integration and regression tests |
| `docs/` | Reproducibility and release notes |
| `tools/build_release.py` | Allowlisted source archive; excludes private data and artifacts |

## Publication and data

This folder is intended to become the **root of its own GitHub repository**. Do not publish the surrounding EEG workspace. `python tools/build_release.py` produces an allowlisted source ZIP under `dist/`. Read [the release checklist](docs/RELEASE.md) before publishing. Participant recordings, trained weights and cohort tables are not included.

The repository's authors must select a license and provide approved author/citation metadata before an open-source release. No license grant or manuscript citation has been invented here. Aggregate reference values in `model/features.py` and `assets/global_artifact_ceiling.json` were inherited from this project and require provenance and release authorization review.
