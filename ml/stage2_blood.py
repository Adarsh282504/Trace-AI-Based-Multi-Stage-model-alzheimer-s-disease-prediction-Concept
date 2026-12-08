"""Stage 2 - Blood gene-expression assessment (data/raw/stage2_synthetic_cohort{A,B}.csv)."""
from __future__ import annotations

import json

import pandas as pd

from ml.common import RAW_DIR, ROOT, StageConfig, train_stage

META_COLS = ["sample_id", "cohort", "chip", "Age", "Sex", "Diagnosis"]
GLOSSARY = json.loads((ROOT / "data" / "reference" / "gene_glossary.json").read_text(encoding="utf-8"))


def feature_meta(name: str, col: pd.Series) -> dict:
    if name == "Age":
        return {"label": "Age", "unit": "years", "kind": "number", "step": 1, "group": "Patient"}
    if name == "Sex":
        return {"label": "Sex", "kind": "select", "group": "Patient",
                "options": [[0, "Male"], [1, "Female"]]}
    g = GLOSSARY.get(name, {})
    return {
        "label": name,
        "full_name": g.get("full_name", name),
        "hint": g.get("description", ""),
        "unit": "log2 expression",
        "kind": "number",
        "step": 0.01,
        "group": "Blood gene expression",
    }


def build_config() -> StageConfig:
    a = pd.read_csv(RAW_DIR / "stage2_synthetic_cohortA.csv")
    b = pd.read_csv(RAW_DIR / "stage2_synthetic_cohortB.csv")
    genes = [c for c in a.columns if c not in META_COLS]
    return StageConfig(
        key="stage2",
        title="Blood gene-expression assessment",
        candidates=["Age", "Sex"] + genes,
        n_forced=2,
        train=a,
        test=b,
        feature_meta=feature_meta,
        data_note=("Simulated data supplied for this project: 100 genes plus age and sex. Cohort A has "
                   "247 samples (29 chips), cohort B has 268 samples (34 other chips). The dataset "
                   "glossary states the values are simulated and are not real biology."),
        split_note=("Train on cohort A only, with chip-grouped 5-fold cross-validation so samples from the "
                    "same chip never sit in both a training and a validation fold. Cohort B is an "
                    "external test set that is scored once, after the model and threshold are fixed."),
        k_grid=(14, 16, 18),
        group_col="chip",
        reverse_df=b,
        min_completeness=0.7,
        extra={"synthetic": True},
    )


if __name__ == "__main__":
    train_stage(build_config())
