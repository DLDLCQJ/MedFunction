"""Participant-level nested evaluation and export of research outcome ensembles.

Run with an explicitly selected development-cohort feature table and prespecified
labels. See docs/REPRODUCIBILITY.md for upstream denoiser leakage boundaries.
"""
from __future__ import annotations

import argparse
import platform
import sklearn
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import DOMAIN_METADATA, FUNCTIONAL_DOMAINS, Settings
from model.features import SUBJECT_FEATURE_COLUMNS


def _safe_f_classif(x: np.ndarray, y: np.ndarray):
    with np.errstate(divide="ignore", invalid="ignore"):
        scores, pvals = f_classif(x, y)
    return np.where(np.isfinite(scores), scores, 0.0), np.where(np.isfinite(pvals), pvals, 1.0)


def _calibrate_oof_threshold(
    y_train: np.ndarray, oof_scores: np.ndarray, clip_prob: bool = False
) -> float:
    """Midpoint + G-mean operating threshold strictly fitted on OOF training predictions."""
    pos = oof_scores[y_train == 1]
    neg = oof_scores[y_train == 0]
    if pos.size == 0 or neg.size == 0 or not np.isfinite(oof_scores).all():
        return 0.5 if clip_prob else 0.0
    thr_mid = float(0.5 * (float(neg.mean()) + float(pos.mean())))
    cands = np.unique(np.quantile(oof_scores, np.linspace(0.20, 0.80, 25)))
    best_g, thr_g = -1.0, thr_mid
    for thr in cands:
        pred = (oof_scores >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_train, pred, labels=[0, 1]).ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        gm = float(np.sqrt(sens * spec))
        if gm > best_g + 1e-12:
            best_g, thr_g = gm, float(thr)
    out = float(0.5 * (thr_mid + thr_g))
    return float(np.clip(out, 0.15, 0.85)) if clip_prob else out


def _build_pipelines(seed: int, n_features: int) -> Dict[str, Tuple[Pipeline, object]]:
    base = [("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]

    def _k_grid(cands):
        out = [k if k == "all" else int(k) for k in cands if k == "all" or int(k) < n_features]
        return out or ["all"]

    return {
        "logistic": (
            Pipeline(
                base
                + [
                    (
                        "model",
                        LogisticRegression(
                            solver="liblinear", class_weight="balanced", max_iter=2000, random_state=seed
                        ),
                    )
                ]
            ),
            {"model__C": [0.05, 0.25, 1.0, 5.0]},
        ),
        "random_forest": (
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("select", SelectKBest(_safe_f_classif)),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=200,
                            class_weight="balanced_subsample",
                            max_features=0.6,
                            random_state=seed,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {
                "select__k": _k_grid((5, 10, "all")),
                "model__max_depth": [2, 4],
                "model__min_samples_leaf": [2, 4],
            },
        ),
        "svm": (
            Pipeline(
                base
                + [
                    ("select", SelectKBest(_safe_f_classif)),
                    ("model", SVC(class_weight="balanced", probability=False, random_state=seed)),
                ]
            ),
            [
                {"select__k": _k_grid((6, 12, "all")), "model__kernel": ["linear"], "model__C": [0.05, 0.25, 1.0]},
                {
                    "select__k": _k_grid((6, 12, "all")),
                    "model__kernel": ["rbf"],
                    "model__C": [0.25, 1.0, 4.0],
                    "model__gamma": ["scale", 0.05],
                },
            ],
        ),
    }


def _model_score_method(est: Pipeline) -> str:
    return "decision_function" if hasattr(est, "decision_function") else "predict_proba"


def _raw_scores(est: Pipeline, x: np.ndarray) -> np.ndarray:
    if hasattr(est, "decision_function"):
        return np.asarray(est.decision_function(x), dtype=np.float64).ravel()
    return np.asarray(est.predict_proba(x)[:, 1], dtype=np.float64).ravel()


def _scores_to_prob(scores: np.ndarray, calibrator: Optional[LogisticRegression]) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    if calibrator is not None:
        return np.asarray(calibrator.predict_proba(s)[:, 1], dtype=np.float64)
    return np.clip(s.ravel(), 0.01, 0.99)


def _derive_binary_target(
    df: pd.DataFrame, domain_key: str, raw_col: str, risk_percentile: float
) -> Tuple[Optional[str], Optional[np.ndarray], Optional[np.ndarray]]:
    """Prefer pre-computed full-cohort binary labels (`at_risk` / `{domain}_at_risk`) or
    cohort percentiles (`{domain}_percentile`) without deriving cutoffs from evaluation rows."""
    binary_candidates = (
        ("at_risk", "language_label")
        if domain_key == "language"
        else (f"{domain_key}_at_risk", f"{domain_key}_label")
    )
    for col in binary_candidates:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            keep = np.isfinite(vals)
            clean = vals[keep]
            if clean.size and not set(np.unique(clean).tolist()).issubset({0.0, 1.0}):
                raise ValueError(f"{col} must contain binary 0/1 labels.")
            if clean.size:
                return col, keep, clean.astype(int)

    pct_col = f"{domain_key}_percentile"
    if pct_col in df.columns:
        vals = pd.to_numeric(df[pct_col], errors="coerce").to_numpy(dtype=np.float64)
        keep = np.isfinite(vals)
        if ((vals[keep] < 0) | (vals[keep] > 100)).any():
            raise ValueError(f"{pct_col} must be between 0 and 100.")
        if keep.any():
            return pct_col, keep, (vals[keep] <= float(risk_percentile)).astype(int)

    if raw_col in df.columns:
        vals = pd.to_numeric(df[raw_col], errors="coerce").to_numpy(dtype=np.float64)
        keep = np.isfinite(vals)
        clean = vals[keep]
        if clean.size:
            uniq = set(np.unique(clean).tolist())
            if uniq.issubset({0.0, 1.0}):
                return raw_col, keep, clean.astype(int)
            raise ValueError(
                f"{raw_col} contains continuous scores. Supply prespecified {domain_key}_percentile "
                "or binary labels; this trainer does not derive outcome cutoffs from evaluation rows."
            )

    return None, None, None


def _fit_calibrated_model(template, grid, x, y, inner_folds, seed):
    """Select hyperparameters inside each calibration fold, then refit on all training rows."""
    minority = int(np.unique(y, return_counts=True)[1].min())
    calibration_folds = min(inner_folds, minority)
    smallest_train = minority - int(np.ceil(minority / calibration_folds))
    if smallest_train < 2:
        raise ValueError("Insufficient class counts for nested calibration.")
    tuning_cv = StratifiedKFold(min(inner_folds, smallest_train), shuffle=True, random_state=seed)
    search = GridSearchCV(clone(template), grid, scoring="roc_auc", cv=tuning_cv,
                          refit=True, n_jobs=1, error_score="raise")
    method = _model_score_method(template)
    calibration_cv = StratifiedKFold(calibration_folds, shuffle=True, random_state=seed + 1)
    raw = cross_val_predict(search, x, y, cv=calibration_cv, method=method)
    raw = raw[:, 1] if raw.ndim == 2 else raw
    # Do not rebalance this calibrator: its intercept must reflect training prevalence.
    calibrator = LogisticRegression(C=1.0, solver="lbfgs", random_state=seed)
    calibrator.fit(np.asarray(raw).reshape(-1, 1), y)
    search.fit(x, y)
    return search.best_estimator_, calibrator, _scores_to_prob(raw, calibrator)


def _fold_metrics(y, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"auc": float(roc_auc_score(y, probabilities)),
            "accuracy": float(accuracy_score(y, pred)),
            "sensitivity": float(tp / max(tp + fn, 1)),
            "specificity": float(tn / max(tn + fp, 1))}


def train_domain_ensemble(
    x: np.ndarray, y: np.ndarray, feature_columns: List[str],
    outer_folds: int = 5, outer_repeats: int = 4, inner_folds: int = 3, seed: int = 2026,
) -> Dict:
    """Evaluate the complete, equally weighted calibrated ensemble on untouched outer folds.

    Imputation, scaling, feature selection, tuning, calibration and the operating threshold
    use only outer-training rows. Final models are refitted after evaluation. No outer-test
    score is used to select ensemble weights. OOF denotes outer-held-out predictions.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y)
    if x.ndim != 2 or len(x) != len(y) or x.shape[1] != len(feature_columns):
        raise ValueError("Feature matrix, labels and column names have incompatible shapes.")
    if np.isinf(x).any():
        raise ValueError("Features may contain missing values, but not infinity.")
    classes, counts = np.unique(y, return_counts=True)
    if set(classes.tolist()) != {0, 1} or int(counts.min()) < 6:
        raise ValueError("Need binary labels and at least 6 subjects per class for nested calibration.")
    if outer_folds < 2 or inner_folds < 2 or outer_repeats < 1:
        raise ValueError("CV requires at least 2 outer/inner folds and 1 repeat.")
    eff_outer = min(outer_folds, int(counts.min()))
    if int(counts.min()) - int(np.ceil(counts.min() / eff_outer)) < 4:
        raise ValueError("Increase outer_folds or provide more minority-class subjects.")
    pipelines = _build_pipelines(seed, x.shape[1])
    splitter = RepeatedStratifiedKFold(n_splits=eff_outer, n_repeats=outer_repeats, random_state=seed)
    metrics = {name: [] for name in pipelines}
    ensemble_metrics = []
    held_out = np.full((outer_repeats, len(y)), np.nan)
    for fi, (tr, te) in enumerate(splitter.split(x, y)):
        train_probs, test_probs = [], []
        for name, (template, grid) in pipelines.items():
            est, cal, training_prob = _fit_calibrated_model(
                template, grid, x[tr], y[tr], inner_folds, seed + fi
            )
            testing_prob = _scores_to_prob(_raw_scores(est, x[te]), cal)
            threshold = _calibrate_oof_threshold(y[tr], training_prob, clip_prob=True)
            metrics[name].append(_fold_metrics(y[te], testing_prob, threshold))
            train_probs.append(training_prob)
            test_probs.append(testing_prob)
        threshold = _calibrate_oof_threshold(y[tr], np.mean(train_probs, axis=0), clip_prob=True)
        ensemble_prob = np.mean(test_probs, axis=0)
        ensemble_metrics.append(_fold_metrics(y[te], ensemble_prob, threshold))
        held_out[fi // eff_outer, te] = ensemble_prob

    fitted_models, calibrators, train_probs = {}, {}, []
    for name, (template, grid) in pipelines.items():
        est, cal, prob = _fit_calibrated_model(template, grid, x, y, inner_folds, seed)
        fitted_models[name], calibrators[name] = est, cal
        train_probs.append(prob)
    threshold = _calibrate_oof_threshold(y, np.mean(train_probs, axis=0), clip_prob=True)
    logistic = fitted_models["logistic"]
    coefficients = dict(zip(feature_columns, logistic.named_steps["model"].coef_.ravel().tolist()))
    def mean_metrics(rows):
        return {key: round(float(np.mean([r[key] for r in rows])), 4) for key in rows[0]}
    return {
        "models": fitted_models,
        "score_calibrators": calibrators,
        "ensemble_weights": {name: 1.0 for name in pipelines},
        "threshold": float(threshold),
        "linear_coefficients": coefficients,
        "cv_metrics": {
            "n_subjects": int(len(y)), "n_at_risk": int(y.sum()),
            "n_typical": int((y == 0).sum()),
            "ensemble_oof_auc": round(float(np.mean([roc_auc_score(y, row) for row in held_out])), 4),
            "ensemble_outer_folds": mean_metrics(ensemble_metrics),
            "models": {name: mean_metrics(rows) for name, rows in metrics.items()},
            "evaluation": "repeated_nested_cv_complete_ensemble",
            "outer_folds": eff_outer, "outer_repeats": outer_repeats, "inner_folds": inner_folds,
            "note": "Internal validation only; folds/repeats are correlated, not independent cohorts.",
        },
    }


def train_and_export(
    features_csv: str | Path,
    save_path: str | Path,
    *,
    risk_percentile: float = 16.0,
    outer_folds: int = 5,
    outer_repeats: int = 4,
    inner_folds: int = 3,
    seed: int = 2026,
    subject_column: str = "Subject",
) -> Path:
    df = pd.read_csv(features_csv)
    if not 0 < risk_percentile < 100:
        raise ValueError("risk_percentile must be between 0 and 100.")
    if subject_column not in df or df[subject_column].isna().any() or df[subject_column].duplicated().any():
        raise ValueError(f"Require one row per subject and unique nonmissing '{subject_column}' IDs; aggregate repeated acquisitions first.")
    # DiffAge is measured at follow-up and is unavailable for prospective early prediction.
    feature_cols = [c for c in SUBJECT_FEATURE_COLUMNS if c in df.columns and c != "DiffAge"]
    if len(feature_cols) < 10:
        raise ValueError(
            f"Expected V176 subject feature columns (`ffr_mean__*` + demographics), found only {len(feature_cols)}."
        )

    norms: Dict[str, Tuple[float, float]] = {}
    for col in feature_cols:
        vals = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=np.float64)
        if vals.size:
            norms[col] = (round(float(np.mean(vals)), 6), round(float(np.std(vals, ddof=0)), 6))

    trained_domains: Dict[str, Dict] = {}
    for dkey in FUNCTIONAL_DOMAINS:
        raw_col = DOMAIN_METADATA[dkey]["column"]
        target_col, keep, y = _derive_binary_target(df, dkey, raw_col, risk_percentile=risk_percentile)
        if target_col is None or keep is None or y is None:
            continue
        if int(keep.sum()) < 8 or len(np.unique(y)) < 2 or int(np.unique(y, return_counts=True)[1].min()) < 6:
            print(f"[train] Skipping domain '{dkey}' (insufficient class counts in '{target_col}').")
            continue

        x = df.loc[keep, feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        print(f"[train] Fitting nested-CV ensemble for domain '{dkey}' ({target_col}, n={len(y)}, at_risk={int(y.sum())})...")
        dom_bundle = train_domain_ensemble(
            x,
            y,
            feature_cols,
            outer_folds=outer_folds,
            outer_repeats=outer_repeats,
            inner_folds=inner_folds,
            seed=seed,
        )
        dom_bundle["target"] = {"column": target_col, "risk_percentile": risk_percentile,
                                "positive_class": "1 = supplied research outcome label"}
        trained_domains[dkey] = dom_bundle
        m = dom_bundle["cv_metrics"]
        print(
            f"  -> {dkey}: OOF Ensemble AUC={m['ensemble_oof_auc']:.3f}, "
            f"LogReg AUC={m['models']['logistic']['auc']:.3f}, "
            f"RF AUC={m['models']['random_forest']['auc']:.3f}, "
            f"SVM AUC={m['models']['svm']['auc']:.3f}, thr={dom_bundle['threshold']:.3f}"
        )

    if not trained_domains:
        raise ValueError("No domain has enough labeled subjects; no bundle was written.")
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "medfunction_v2",
        "training": {"seed": seed, "python": platform.python_version(), "sklearn": sklearn.__version__,
                     "subject_column": subject_column, "excluded_features": ["DiffAge"],
                     "feature_schema": "v176_18_features", "validation": "internal_nested_cv"},
        "feature_columns": feature_cols,
        "feature_norms": norms,
        "risk_percentile": float(risk_percentile),
        "domains": trained_domains,
    }
    joblib.dump(payload, str(out_path))
    print(f"[train] Exported MedFunction bundle ({len(trained_domains)} trained domain(s)) -> {out_path}")
    return out_path


def main() -> None:
    cfg = Settings()
    default_csv = None  # Training data must be chosen explicitly; never default to a test cohort.
    parser = argparse.ArgumentParser(description="Train multi-domain infant FFR MedFunction predictor bundle.")
    parser.add_argument(
        "--features_csv",
        default=str(default_csv) if default_csv else None,
        required=(default_csv is None),
        help="CSV with `ffr_mean__*`, 5 demographics, and Bayley_Language (+ optional Cognition/Memory/Communication).",
    )
    parser.add_argument(
        "--save_path",
        default=str(cfg.predictor_bundle_path),
        help="Destination `.joblib` bundle path.",
    )
    parser.add_argument("--risk_percentile", type=float, default=cfg.bayley_risk_percentile)
    parser.add_argument("--outer_folds", type=int, default=5)
    parser.add_argument("--outer_repeats", type=int, default=4)
    parser.add_argument("--inner_folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--subject_column", default="Subject")
    args = parser.parse_args()
    train_and_export(
        args.features_csv,
        args.save_path,
        risk_percentile=args.risk_percentile,
        outer_folds=args.outer_folds,
        outer_repeats=args.outer_repeats,
        inner_folds=args.inner_folds,
        seed=args.seed,
        subject_column=args.subject_column,
    )


if __name__ == "__main__":
    main()
