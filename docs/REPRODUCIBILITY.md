# Reproducibility and V176 integration

## Standalone verification

Run `python -m pytest -q` from the MedFunction root. Tests use generated arrays and temporary feature tables, never participant records or network requests. The smaller training test uses a reduced model grid to exercise the nested evaluation, export, reload and attribution boundaries. Full default-grid training is more expensive.

## Trained V176 inference

The upstream source lives in `../codes/EEG` in the research workspace. It is not bundled or vendored here. Preserve the tested source revision alongside the model release. Its loader checks the diffusion formulation and SHA-256 of the codec checkpoint used during diffusion training.

```dotenv
FFR_EEG_PROJECT_DIR=/absolute/path/to/EEG
FFR_CODEC_CHECKPOINT=/absolute/path/to/run_joint_codec/codec_best.pt
FFR_DIFFUSION_CHECKPOINT=/absolute/path/to/run_conditional_ddpm/diffusion_best.pt
FFR_AUTO_DISCOVER_V176=false
FFR_DEVICE=cpu
```

Restart the server after changing settings. Relative paths resolve from the application directory. Missing or incompatible explicitly configured models fail initialization. With no checkpoint configured the app labels itself as a signal-prior demonstration. Optional auto-discovery chooses same-run codec/diffusion paths; the upstream hash check remains authoritative. A mismatched explicit pair is never replaced automatically.

To run the optional local checkpoint smoke path:

```bash
MEDFUNCTION_RUN_V176=1 python tests/smoke_test.py
```

Use trusted `.pt` and `.joblib` artifacts only: their serialization formats may execute code during loading. Artifacts must be obtained through an approved model distribution channel, not uploaded by web clients.

The adapter uses source-only spectral evidence and same-acquisition sibling tone context, the upstream PSD-restored physiological mean, and count-weighted pooling. PSD restoration changes the point estimate; the reported latent-draw SD describes unadjusted draw variability and is not calibrated coverage around the restored mean. The demo's spread is a heuristic noise scale. Single-tone or pre-averaged inputs lack full sibling/noise evidence and produce QC notices.

## Evaluation boundaries

1. Keep participants disjoint across development, validation and final test sets. The training CSV must contain one row per actual participant. A unique filename is not enough when a participant has repeated visits. The trainer rejects duplicate supplied IDs rather than silently splitting repeats across folds.
2. Fit denoisers, QC ceilings and any learned preprocessing on the appropriate training subjects. Nested downstream CV cannot undo upstream exposure to held-out subjects. For an unbiased full-pipeline study, generate downstream features with independently trained/fold-specific denoisers or use a truly independent evaluation cohort.
3. Prespecify outcomes and assessment horizons. A within-cohort percentile is a cohort-relative research target, not a normative clinical cutoff. Continuous scores are not automatically converted. New models exclude the future `DiffAge` interval.
4. Hyperparameter selection is repeated inside calibration folds. Outer test rows do not fit imputation, scaling, selection, calibration, ensemble thresholds or weights. Equal weights are fixed rather than selected using outer AUCs. Threshold fitting on training calibration probabilities is part of the fitted procedure; only outer-held-out estimates are evaluation results.
5. Final models refit all development subjects after evaluation. `ensemble_oof_auc` averages the AUC across outer-held-out prediction vectors for each repeat. Per-model summaries average outer-fold scores. Do not interpret repeated folds as independent samples or compare these numbers directly with old v1 ensemble AUCs.
6. Record class prevalence, sample size, missingness, acquisition units, language exposure/site, label definitions, external discrimination and calibration, and uncertainty before making performance claims. No clinical performance claim is established by the shipped demo.

The 18-feature extraction preserves the existing V176 feature definitions for model compatibility. This includes its harmonic-to-broadband integration convention (integrating across disjoint selected bins can yield a value above one; it is not a bounded fraction); changing definitions requires regenerating features and retraining. Logistic-member contributions use the member's fitted imputer/scaler and do not explain RF/SVM decisions, calibrated ensemble probabilities, or causal anatomical mechanisms.

## Environment and provenance

The bundle records Python/scikit-learn versions, feature schema, seed, outcome label source and CV settings. Also retain a restricted experiment manifest containing the source revision, dependency lock/export, checkpoint hashes, cohort split IDs and preprocessing provenance. Do not put subject IDs or private dataset paths in a public release.

Dependency ranges are compatibility bounds, not an exact environment lock. Export the environment used for a paper and retrain/load bundles with compatible scikit-learn versions. CPU tests do not establish CUDA/MPS reproducibility. Six subjects per class is only a computational minimum.
