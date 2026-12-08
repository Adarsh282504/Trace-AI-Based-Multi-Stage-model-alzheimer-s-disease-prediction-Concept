"""Shared training engine for all assessment stages.

Design rules (see docs/MODEL_REPORTS.md for the results):
  * Every data-dependent step (M-value transform, imputation, correlation-aware
    feature selection, scaling, classifier) lives inside ONE sklearn Pipeline, so
    cross-validation never sees information from the held-out fold.
  * The model that is evaluated on the external/hold-out data is the exact model that
    is saved and served by the web app.
  * Feature selection is capped (default 18 features) so the input forms stay short.
"""
from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "ml" / "models"
REPORT_DIR = ROOT / "ml" / "reports"
RAW_DIR = ROOT / "data" / "raw"
SEED = 42

# Palette shared with the web UI so report figures look like the application.
INK = "#26294f"
ROSE = "#b8476b"
SLATE = "#6b7280"
GLASS = "#f4f6f8"
LINE = "#c9ced6"


# --------------------------------------------------------------------------------------
# Pipeline building blocks
# --------------------------------------------------------------------------------------
class MValue(BaseEstimator, TransformerMixin):
    """beta -> M-value (log2(b/(1-b))) for methylation columns; first `n_skip` columns untouched.

    M-values are the recommended scale for statistical modelling of methylation data and
    are the scale the dataset glossary says the simulation was generated on.
    NaN stays NaN so the imputer downstream can handle blanks.
    """

    def __init__(self, n_skip: int = 0, eps: float = 1e-3):
        self.n_skip = n_skip
        self.eps = eps

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        b = np.clip(X[:, self.n_skip:], self.eps, 1 - self.eps)
        X[:, self.n_skip:] = np.log2(b / (1 - b))
        return X


class CorrAwareSelector(BaseEstimator, TransformerMixin):
    """Greedy, correlation-aware top-k selector (an mRMR-style filter).

    1. Rank candidate columns by |Pearson r| with the label (training data only).
    2. Walk down the ranking; keep a column only if its absolute correlation with every
       column already kept is below `corr_threshold` (drops redundant features).
    3. The first `n_forced` columns (e.g. age, sex) are always kept and count towards k.
    """

    def __init__(self, k: int = 15, corr_threshold: float = 0.85, n_forced: int = 0,
                 prefilter: int = 300):
        self.k = k
        self.corr_threshold = corr_threshold
        self.n_forced = n_forced
        self.prefilter = prefilter

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xc = X - X.mean(0)
        yc = y - y.mean()
        r = (Xc * yc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12)
        Z = Xc / (X.std(0) + 1e-12)
        chosen = list(range(self.n_forced))
        order = [i for i in np.argsort(-np.abs(r)) if i >= self.n_forced][: self.prefilter]
        for i in order:
            if len(chosen) >= self.k:
                break
            if all(abs(np.mean(Z[:, i] * Z[:, j])) < self.corr_threshold for j in chosen):
                chosen.append(int(i))
        self.support_ = np.array(sorted(chosen), dtype=int)
        self.r_ = r
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.support_]


def build_pipeline(clf, n_forced: int, methylation: bool) -> Pipeline:
    steps = []
    if methylation:
        steps.append(("mval", MValue(n_skip=n_forced)))
    steps += [
        ("impute", SimpleImputer(strategy="median")),
        ("sel", CorrAwareSelector(n_forced=n_forced)),
        ("scale", StandardScaler()),
        ("clf", clf),
    ]
    return Pipeline(steps)


def model_zoo(seed: int = SEED) -> dict[str, tuple[object, dict]]:
    return {
        "logreg": (
            LogisticRegression(max_iter=3000, class_weight="balanced"),
            {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0]},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample",
                                   random_state=seed, n_jobs=1),
            {"clf__max_depth": [3, 6], "clf__min_samples_leaf": [3, 8]},
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120,
                                           l2_regularization=1.0, random_state=seed),
            {"clf__min_samples_leaf": [10, 25]},
        ),
    }


# --------------------------------------------------------------------------------------
# Stage configuration
# --------------------------------------------------------------------------------------
@dataclass
class StageConfig:
    key: str                       # "stage1" ...
    title: str                     # "Cognitive & clinical screening"
    candidates: list[str]          # every candidate feature column (forced covariates first)
    n_forced: int                  # leading columns always kept (age/sex)
    train: pd.DataFrame
    test: pd.DataFrame
    feature_meta: Callable[[str, pd.Series], dict]   # builds UI metadata per selected feature
    data_note: str
    split_note: str
    k_grid: tuple[int, ...] = (12, 15, 18)
    methylation: bool = False
    group_col: str | None = None   # CV groups (chip batch) for train data
    reverse_df: pd.DataFrame | None = None  # optional: train on test cohort, evaluate on train cohort
    min_completeness: float = 0.7  # fraction of selected fields the user must fill
    label: str = "Diagnosis"
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------------------
def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(np.clip(thr[int(np.argmax(j))], 0.05, 0.95))


def bootstrap_auc_ci(y, p, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def metrics_at(y, p, thr) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "prevalence": round(float(y.mean()), 3),
        "auc": round(float(roc_auc_score(y, p)), 3),
        "auc_ci95": [round(v, 3) for v in bootstrap_auc_ci(y, p)],
        "pr_auc": round(float(average_precision_score(y, p)), 3),
        "accuracy": round(float(accuracy_score(y, pred)), 3),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 3),
        "sensitivity": round(float(tp / max(tp + fn, 1)), 3),
        "specificity": round(float(tn / max(tn + fp, 1)), 3),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y, pred)), 3),
        "brier": round(float(brier_score_loss(y, p)), 3),
        "threshold": round(float(thr), 3),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def selected_names(pipe: Pipeline, candidates: list[str]) -> list[str]:
    return [candidates[i] for i in pipe.named_steps["sel"].support_]


def missingness_curve(pipe, Xte, yte, selected, fractions=(0, 0.1, 0.2, 0.3, 0.4, 0.5), reps=25):
    """AUC when a random fraction of the SELECTED fields is left blank (then imputed)."""
    rng = np.random.default_rng(SEED)
    out = []
    for f in fractions:
        aucs = []
        for _ in range(1 if f == 0 else reps):
            X = Xte.copy()
            for col in selected:
                mask = rng.random(len(X)) < f
                X.loc[mask, col] = np.nan
            aucs.append(roc_auc_score(yte, pipe.predict_proba(X)[:, 1]))
        out.append({"blank_fraction": f, "auc": round(float(np.mean(aucs)), 3),
                    "auc_sd": round(float(np.std(aucs)), 3)})
    return out


def permutation_check(pipe, X, y, cv, groups=None, n=15):
    """Re-run the WHOLE pipeline (incl. feature selection) on shuffled labels.
    Honest, leakage-safe validation should give AUC ~ 0.5."""
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(n):
        ys = rng.permutation(y)
        s = cross_val_score(pipe, X, ys, cv=cv, groups=groups, scoring="roc_auc", n_jobs=1)
        scores.append(float(np.mean(s)))
    return {"mean_auc": round(float(np.mean(scores)), 3), "max_auc": round(float(np.max(scores)), 3),
            "n_shuffles": n}


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _style():
    plt.rcParams.update({
        "font.family": ["DejaVu Sans"], "axes.edgecolor": LINE,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130,
        "axes.facecolor": "white", "figure.facecolor": "white", "text.color": INK,
    })


def fig_target_correlation(corr: pd.Series, selected: list[str], path: Path, top=30):
    _style()
    s = corr.reindex(corr.abs().sort_values(ascending=False).index).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.24 * len(s) + 1.1))
    colors = [INK if n in selected else LINE for n in s.index]
    ax.barh(s.index, s.values, color=colors)
    ax.axvline(0, color=SLATE, lw=0.8)
    ax.set_xlabel("Correlation with diagnosis label (training data)")
    ax.set_title(f"Top {len(s)} candidates; dark bars were kept", loc="left", fontsize=10)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_feature_heatmap(df: pd.DataFrame, selected: list[str], path: Path):
    _style()
    c = df[selected].corr()
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(selected)))
    ax.set_yticks(range(len(selected)))
    ax.set_xticklabels(selected, rotation=70, ha="right", fontsize=7)
    ax.set_yticklabels(selected, fontsize=7)
    for s in ax.spines.values():
        s.set_visible(False)
    off = c.values[~np.eye(len(c), dtype=bool)]
    ax.set_title(f"Correlation between the kept features (largest off-diagonal |r| = {np.abs(off).max():.2f})",
                 loc="left", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_roc(curves: list[tuple[str, np.ndarray, np.ndarray, float]], path: Path):
    _style()
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    cols = [INK, ROSE, SLATE]
    for (name, fpr, tpr, auc), col in zip(curves, cols):
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{name} (AUC {auc:.2f})")
    ax.plot([0, 1], [0, 1], color=LINE, ls="--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_missingness(curve: list[dict], path: Path):
    _style()
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    x = [c["blank_fraction"] * 100 for c in curve]
    y = [c["auc"] for c in curve]
    sd = [c["auc_sd"] for c in curve]
    ax.errorbar(x, y, yerr=sd, color=INK, marker="o", lw=2, capsize=3)
    ax.axhline(0.5, color=LINE, ls="--", lw=1)
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("Fields left blank (%)")
    ax.set_ylabel("AUC on held-out data")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# The training routine
# --------------------------------------------------------------------------------------
def train_stage(cfg: StageConfig) -> dict:
    t0 = time.time()
    warnings.filterwarnings("ignore")
    out_dir = REPORT_DIR / cfg.key
    out_dir.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    Xtr, ytr = cfg.train[cfg.candidates], cfg.train[cfg.label].astype(int)
    Xte, yte = cfg.test[cfg.candidates], cfg.test[cfg.label].astype(int)
    groups = cfg.train[cfg.group_col] if cfg.group_col else None
    if groups is not None:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print(f"[{cfg.key}] train {Xtr.shape}  test {Xte.shape}  candidates={len(cfg.candidates)}")

    # ---- correlation check on TRAINING data only --------------------------------------
    corr_target = Xtr.corrwith(ytr)
    cm = Xtr.corr().abs().to_numpy().copy()
    np.fill_diagonal(cm, 0)
    iu = np.triu_indices_from(cm, k=1)
    redundancy = {
        "max_abs_pairwise_r": round(float(cm.max()), 3),
        "pairs_above_0.85": int((cm[iu] > 0.85).sum()),
        "pairs_above_0.60": int((cm[iu] > 0.60).sum()),
        "pairs_total": int(len(iu[0])),
    }

    # ---- model comparison: grid search inside CV, selection of k inside the pipeline --
    results = {}
    best_name, best_search = None, None
    for name, (clf, grid) in model_zoo().items():
        pipe = build_pipeline(clf, cfg.n_forced, cfg.methylation)
        grid = {**grid, "sel__k": list(cfg.k_grid)}
        search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=1, refit=True)
        search.fit(Xtr, ytr, groups=groups)
        results[name] = {"cv_auc": round(float(search.best_score_), 3),
                         "best_params": {k: (int(v) if isinstance(v, (np.integer,)) else v)
                                         for k, v in search.best_params_.items()}}
        print(f"[{cfg.key}]   {name:24s} CV AUC {search.best_score_:.3f}  {search.best_params_}")
        if best_search is None or search.best_score_ > best_search.best_score_:
            best_name, best_search = name, search
    # Choice is made on cross-validation of the training data ONLY, never on the test set.
    pipe = best_search.best_estimator_
    selected = selected_names(pipe, cfg.candidates)

    # ---- out-of-fold predictions on training data -> operating threshold --------------
    oof = cross_val_predict(pipe, Xtr, ytr, cv=cv, groups=groups, method="predict_proba")[:, 1]
    thr = youden_threshold(ytr, oof)
    cv_metrics = metrics_at(ytr, oof, thr)

    # ---- external / hold-out evaluation (touched once) --------------------------------
    p_te = pipe.predict_proba(Xte)[:, 1]
    test_metrics = metrics_at(yte, p_te, thr)

    # ---- baselines and sanity checks ---------------------------------------------------
    baseline = None
    if cfg.n_forced > 0:
        cov = cfg.candidates[: cfg.n_forced]
        bl = build_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"),
                            cfg.n_forced, cfg.methylation)
        bl.set_params(sel__k=cfg.n_forced)
        bl.fit(Xtr, ytr)
        baseline = {"features": cov,
                    "test_auc": round(float(roc_auc_score(yte, bl.predict_proba(Xte)[:, 1])), 3)}

    perm = permutation_check(pipe, Xtr, ytr, cv, groups)
    miss = missingness_curve(pipe, Xte, yte, selected)

    reverse = None
    if cfg.reverse_df is not None:
        rp = build_pipeline(model_zoo()[best_name][0], cfg.n_forced, cfg.methylation)
        rp.set_params(**{k: v for k, v in best_search.best_params_.items()})
        rp.fit(Xte, yte)
        rev_auc = roc_auc_score(ytr, rp.predict_proba(Xtr)[:, 1])
        reverse = {"description": "Pipeline re-fitted on the second cohort and tested on the first",
                   "auc": round(float(rev_auc), 3)}

    # ---- figures -----------------------------------------------------------------------
    fig_target_correlation(corr_target, selected, out_dir / "correlation_with_label.png")
    fig_feature_heatmap(Xtr, selected, out_dir / "correlation_selected_features.png")
    fpr, tpr, _ = roc_curve(yte, p_te)
    fpr_o, tpr_o, _ = roc_curve(ytr, oof)
    fig_roc([("Held-out data", fpr, tpr, test_metrics["auc"]),
             ("Cross-validation", fpr_o, tpr_o, cv_metrics["auc"])], out_dir / "roc.png")
    fig_missingness(miss, out_dir / "missing_fields.png")

    # ---- UI metadata for every selected feature ---------------------------------------
    imp = pipe.named_steps["impute"]
    medians = dict(zip(cfg.candidates, imp.statistics_.tolist()))
    feats = []
    for name in selected:
        col = Xtr[name]
        meta = {
            "name": name,
            "corr_with_label": round(float(corr_target[name]), 3),
            "train_median": round(float(medians[name]), 4),
            "train_min": round(float(col.min()), 4),
            "train_max": round(float(col.max()), 4),
            "train_q05": round(float(col.quantile(0.05)), 4),
            "train_q95": round(float(col.quantile(0.95)), 4),
            "forced_covariate": name in cfg.candidates[: cfg.n_forced],
        }
        meta.update(cfg.feature_meta(name, col))
        feats.append(meta)

    meta = {
        "stage": cfg.key,
        "title": cfg.title,
        "model_family": best_name,
        "best_params": results[best_name]["best_params"],
        "n_features": len(selected),
        "features": feats,
        "min_completeness": cfg.min_completeness,
        "threshold": round(thr, 3),
        "borderline_halfwidth": 0.08,
        "label_meaning": {"0": "control", "1": "Alzheimer's disease label in the source data"},
        "data_note": cfg.data_note,
        "split_note": cfg.split_note,
        "candidates_considered": len(cfg.candidates),
        "model_comparison": results,
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "redundancy_check": redundancy,
        "baseline": baseline,
        "label_shuffle_check": perm,
        "missing_fields_curve": miss,
        "reverse_cohort_check": reverse,
        "sklearn_version": sklearn.__version__,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_seconds": round(time.time() - t0, 1),
        "extra": cfg.extra,
    }
    joblib.dump({"pipeline": pipe, "candidates": cfg.candidates, "selected": selected},
                MODEL_DIR / f"{cfg.key}.joblib", compress=3)
    (MODEL_DIR / f"{cfg.key}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_stage_report(meta, out_dir / "report.md")
    print(f"[{cfg.key}] selected {len(selected)} features: {selected}")
    print(f"[{cfg.key}] CV AUC {cv_metrics['auc']}  held-out AUC {test_metrics['auc']} "
          f"{test_metrics['auc_ci95']}  ({meta['train_seconds']}s)")
    return meta


def write_stage_report(m: dict, path: Path):
    t, c = m["test_metrics"], m["cv_metrics"]
    lines = [
        f"# {m['title']} ({m['stage']})", "",
        f"*Trained {m['trained_at']} with scikit-learn {m['sklearn_version']}.*", "",
        "## Data", m["data_note"], "", m["split_note"], "",
        "## Correlation check",
        f"- {m['candidates_considered']} candidate features examined on the training data.",
        f"- Largest pairwise |r| among candidates: {m['redundancy_check']['max_abs_pairwise_r']}; "
        f"pairs above 0.85: {m['redundancy_check']['pairs_above_0.85']} of {m['redundancy_check']['pairs_total']}.",
        "- Selection keeps the features most correlated with the label, skipping any that are "
        "above 0.85 correlated with one already kept. It runs inside every cross-validation fold.",
        f"- Kept {m['n_features']}: " + ", ".join(f["name"] for f in m["features"]), "",
        "## Model comparison (5-fold CV AUC on training data)",
        "| Model | CV AUC | Best settings |", "|---|---|---|",
    ]
    for k, v in m["model_comparison"].items():
        star = " (chosen)" if k == m["model_family"] else ""
        lines.append(f"| {k}{star} | {v['cv_auc']} | {v['best_params']} |")
    lines += [
        "", "## Performance",
        "| Data | n | AUC (95% CI) | Sensitivity | Specificity | Balanced acc. | PR-AUC | Brier |",
        "|---|---|---|---|---|---|---|---|",
        f"| Cross-validation (out-of-fold) | {c['n']} | {c['auc']} {c['auc_ci95']} | {c['sensitivity']} | "
        f"{c['specificity']} | {c['balanced_accuracy']} | {c['pr_auc']} | {c['brier']} |",
        f"| Held-out / external | {t['n']} | {t['auc']} {t['auc_ci95']} | {t['sensitivity']} | "
        f"{t['specificity']} | {t['balanced_accuracy']} | {t['pr_auc']} | {t['brier']} |",
        "", f"Operating threshold {m['threshold']} (Youden index on out-of-fold predictions).", "",
        "## Sanity checks",
        f"- Label-shuffle test (whole pipeline, {m['label_shuffle_check']['n_shuffles']} shuffles): mean AUC "
        f"{m['label_shuffle_check']['mean_auc']}, max {m['label_shuffle_check']['max_auc']} (should sit near 0.5).",
    ]
    if m["baseline"]:
        lines.append(f"- Baseline using only {', '.join(m['baseline']['features'])}: held-out AUC {m['baseline']['test_auc']}.")
    if m["reverse_cohort_check"]:
        lines.append(f"- Reverse-cohort check: AUC {m['reverse_cohort_check']['auc']}.")
    lines += ["", "## Effect of blank fields (held-out AUC)", "| Blank % | AUC |", "|---|---|"]
    for r in m["missing_fields_curve"]:
        lines.append(f"| {int(r['blank_fraction'] * 100)} | {r['auc']} ± {r['auc_sd']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
