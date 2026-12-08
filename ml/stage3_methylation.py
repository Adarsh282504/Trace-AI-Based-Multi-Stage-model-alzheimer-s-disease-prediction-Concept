"""Stage 3 - DNA-methylation assessment (data/raw/stage3_synthetic_cohort{A,B}.csv)."""
from __future__ import annotations

import pandas as pd

from ml.common import RAW_DIR, StageConfig, train_stage

META_COLS = ["sample_id", "cohort", "chip", "Age", "Sex", "Diagnosis"]


def feature_meta(name: str, col: pd.Series) -> dict:
    if name == "Age":
        return {"label": "Age", "unit": "years", "kind": "number", "step": 1, "group": "Patient"}
    if name == "Sex":
        return {"label": "Sex", "kind": "select", "group": "Patient",
                "options": [[0, "Male"], [1, "Female"]]}
    return {
        "label": name,
        "full_name": f"CpG probe {name}",
        "hint": "Methylation beta value: 0 is unmethylated, 1 is fully methylated.",
        "unit": "beta 0 to 1",
        "kind": "number",
        "step": 0.001,
        "group": "DNA methylation",
    }


def build_config() -> StageConfig:
    a = pd.read_csv(RAW_DIR / "stage3_synthetic_cohortA.csv")
    b = pd.read_csv(RAW_DIR / "stage3_synthetic_cohortB.csv")
    cpgs = [c for c in a.columns if c not in META_COLS]
    return StageConfig(
        key="stage3",
        title="DNA-methylation assessment",
        candidates=["Age", "Sex"] + cpgs,
        n_forced=2,
        train=a,
        test=b,
        feature_meta=feature_meta,
        data_note=("Simulated data supplied for this project: 1,000 CpG sites plus age and sex, but only "
                   "110 samples in cohort A and 90 in cohort B (many more features than samples). "
                   "CpG IDs are generated placeholders, not real genomic positions."),
        split_note=("Train on cohort A only. With 1,000 features and 110 samples, feature selection is "
                    "done inside every chip-grouped cross-validation fold, beta values are converted to "
                    "M-values, and selection is capped at 18 features. Cohort B is an external test set "
                    "scored once."),
        methylation=True,
        k_grid=(14, 16, 18),
        group_col="chip",
        reverse_df=b,
        min_completeness=0.7,
        extra={"synthetic": True},
    )


if __name__ == "__main__":
    train_stage(build_config())
