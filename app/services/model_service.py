"""Loads the trained pipelines and turns form input into a score.

The pipelines are exactly the ones written by `ml/`; nothing is re-implemented here.
Blank fields are passed through as NaN and filled by the pipeline's own median imputer.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from ml.common import MODEL_DIR  # noqa: F401  (importing ml.common also registers MValue/CorrAwareSelector for joblib)

STAGES = [
    {"n": 1, "key": "stage1", "name": "Cognitive and clinical screening", "short": "Cognitive",
     "blurb": "Test scores, symptoms and health history."},
    {"n": 2, "key": "stage2", "name": "Blood gene expression", "short": "Blood",
     "blurb": "Expression levels of selected genes in a blood sample."},
    {"n": 3, "key": "stage3", "name": "DNA methylation", "short": "Methylation",
     "blurb": "Methylation levels at selected CpG sites."},
    {"n": 4, "key": None, "name": "MRI", "short": "MRI",
     "blurb": "Brain imaging."},
]
MRI_REASON = ("No MRI dataset was supplied with this project, so no MRI model has been trained. "
              "Adding one needs an imaging dataset with a participant-level train/test split.")

# Logical limits (a value outside these cannot be real). Anything else is only warned about.
HARD = {
    "Age": (18, 120), "BMI": (10, 70), "AlcoholConsumption": (0, 200), "PhysicalActivity": (0, 100),
    "DietQuality": (0, 10), "SleepQuality": (0, 10), "SystolicBP": (40, 300), "DiastolicBP": (20, 200),
    "CholesterolTotal": (0, 1000), "CholesterolLDL": (0, 1000), "CholesterolHDL": (0, 500),
    "CholesterolTriglycerides": (0, 5000), "MMSE": (0, 30), "FunctionalAssessment": (0, 10), "ADL": (0, 10),
}

STAGE1_GROUPS = {
    "MMSE": "Cognitive tests", "FunctionalAssessment": "Cognitive tests", "ADL": "Cognitive tests",
    "MemoryComplaints": "Symptoms", "BehavioralProblems": "Symptoms", "PersonalityChanges": "Symptoms",
    "Confusion": "Symptoms", "Disorientation": "Symptoms", "Forgetfulness": "Symptoms",
    "DifficultyCompletingTasks": "Symptoms",
    "FamilyHistoryAlzheimers": "History", "CardiovascularDisease": "History", "Diabetes": "History",
    "Depression": "History", "HeadInjury": "History", "Hypertension": "History", "Smoking": "History",
    "BMI": "Body and bloods", "SystolicBP": "Body and bloods", "DiastolicBP": "Body and bloods",
    "CholesterolTotal": "Body and bloods", "CholesterolLDL": "Body and bloods",
    "CholesterolHDL": "Body and bloods", "CholesterolTriglycerides": "Body and bloods",
    "SleepQuality": "Everyday life", "DietQuality": "Everyday life", "PhysicalActivity": "Everyday life",
    "AlcoholConsumption": "Everyday life", "EducationLevel": "Everyday life", "Age": "Patient", "Gender": "Patient",
}
GROUP_ORDER = ["Patient", "Cognitive tests", "Symptoms", "History", "Body and bloods", "Everyday life",
               "Blood gene expression", "DNA methylation"]


class StageUnavailable(Exception):
    pass


class StageModel:
    def __init__(self, key: str):
        self.key = key
        bundle = joblib.load(MODEL_DIR / f"{key}.joblib")
        self.pipe = bundle["pipeline"]
        self.candidates: list[str] = bundle["candidates"]
        self.selected: list[str] = bundle["selected"]
        self.meta = json.loads((MODEL_DIR / f"{key}_meta.json").read_text(encoding="utf-8"))
        self.features = {f["name"]: f for f in self.meta["features"]}
        for f in self.features.values():
            if self.key == "stage1":
                f["group"] = STAGE1_GROUPS.get(f["name"], f.get("group", "Other"))

    # ---- form description ------------------------------------------------------------
    @property
    def n_total(self) -> int:
        return len(self.selected)

    @property
    def min_filled(self) -> int:
        return math.ceil(self.meta["min_completeness"] * self.n_total)

    def grouped_features(self) -> list[tuple[str, list[dict]]]:
        groups: dict[str, list[dict]] = {}
        for name in self.selected:
            f = self.features[name]
            groups.setdefault(f["group"], []).append(f)
        ordered = sorted(groups.items(), key=lambda kv: GROUP_ORDER.index(kv[0]) if kv[0] in GROUP_ORDER else 99)
        return ordered

    # ---- validation ------------------------------------------------------------------
    def clean(self, raw: dict) -> tuple[dict, dict, list[str]]:
        """Return (values, errors, warnings). Blank means None (unknown)."""
        values, errors, warnings = {}, {}, []
        for name in self.selected:
            f = self.features[name]
            txt = raw.get(name)
            if txt is None or str(txt).strip() == "":
                values[name] = None
                continue
            try:
                v = float(str(txt).strip().replace(",", "."))
            except ValueError:
                errors[name] = f"{f['label']}: enter a number."
                continue
            if not math.isfinite(v):
                errors[name] = f"{f['label']}: enter a finite number."
                continue
            kind = f["kind"]
            if kind in ("yesno", "select"):
                allowed = {float(o[0]) for o in f["options"]}
                if v not in allowed:
                    errors[name] = f"{f['label']}: choose one of the listed options."
                    continue
            else:
                lo, hi = HARD.get(name, (None, None))
                if name.startswith("cg"):
                    lo, hi = 0.0, 1.0
                elif lo is None and f.get("unit") == "log2 expression":
                    lo, hi = 0.0, 20.0
                if lo is not None and not (lo <= v <= hi):
                    errors[name] = f"{f['label']}: must be between {lo:g} and {hi:g}."
                    continue
                if v < f["train_min"] or v > f["train_max"]:
                    warnings.append(f"{f['label']} = {v:g} is outside the range seen in training "
                                    f"({f['train_min']:g} to {f['train_max']:g}); treat the score with extra caution.")
            values[name] = v
        filled = sum(v is not None for v in values.values())
        if not errors and filled < self.min_filled:
            errors["_form"] = (f"Fill at least {self.min_filled} of {self.n_total} fields to get a score "
                               f"(you have {filled}). Below that the model is mostly guessing.")
        return values, errors, warnings

    # ---- inference -------------------------------------------------------------------
    def _frame(self, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(np.nan, index=range(len(rows)), columns=self.candidates, dtype=float)
        for i, r in enumerate(rows):
            for k, v in r.items():
                if v is not None:
                    df.loc[i, k] = v
        return df

    def predict(self, values: dict) -> dict:
        filled = [k for k, v in values.items() if v is not None]
        # explanation by occlusion: replace one field by the training median, see how the score moves
        rows = [values] + [{**values, k: self.features[k]["train_median"]} for k in filled]
        probs = self.pipe.predict_proba(self._frame(rows))[:, 1]
        score = float(probs[0])
        factors = []
        for k, p_alt in zip(filled, probs[1:]):
            f = self.features[k]
            factors.append({"name": k, "label": f["label"], "value": values[k], "typical": f["train_median"],
                            "unit": f.get("unit", ""), "kind": f["kind"], "options": f.get("options"),
                            "delta": round(score - float(p_alt), 4)})
        factors.sort(key=lambda d: abs(d["delta"]), reverse=True)
        thr, hw = self.meta["threshold"], self.meta["borderline_halfwidth"]
        band = "below" if score < thr - hw else "above" if score > thr + hw else "borderline"
        blanks = [self.features[k]["label"] for k, v in values.items() if v is None]
        return {"score": round(score, 4), "band": band, "n_filled": len(filled), "n_total": self.n_total,
                "factors": factors, "blank_labels": blanks}

    def auc_at_blank_fraction(self, blank_fraction: float) -> float | None:
        """Held-out AUC (from training) interpolated at the share of blank fields in this assessment."""
        pts = [(c["blank_fraction"], c["auc"]) for c in self.meta["missing_fields_curve"]]
        if not pts:
            return None
        xs, ys = zip(*pts)
        return round(float(np.interp(blank_fraction, xs, ys)), 3)


@lru_cache(maxsize=None)
def get_model(key: str) -> StageModel:
    try:
        return StageModel(key)
    except FileNotFoundError as exc:
        raise StageUnavailable(f"Model files for {key} are missing. Run train_all_windows.bat.") from exc


def stage_info(n: int) -> dict | None:
    return next((s for s in STAGES if s["n"] == n), None)


def stage_available(n: int) -> tuple[bool, str]:
    info = stage_info(n)
    if info is None:
        return False, "Unknown stage."
    if info["key"] is None:
        return False, MRI_REASON
    try:
        get_model(info["key"])
        return True, ""
    except StageUnavailable as exc:
        return False, str(exc)
