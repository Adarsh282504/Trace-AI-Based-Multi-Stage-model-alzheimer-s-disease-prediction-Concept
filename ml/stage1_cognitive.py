"""Stage 1 - Cognitive & clinical screening (data/raw/dataset1.csv)."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.common import RAW_DIR, SEED, StageConfig, train_stage

YN = {"kind": "yesno", "options": [[0, "No"], [1, "Yes"]]}

# Plain-language field descriptions used to build the assessment form.
INFO = {
    "Age": {"label": "Age", "unit": "years", "kind": "number", "step": 1,
            "hint": "Training data covers ages 60 to 90."},
    "Gender": {"label": "Sex recorded at registration", "kind": "select",
               "options": [[0, "Male"], [1, "Female"]]},
    "EducationLevel": {"label": "Education", "kind": "select",
                       "options": [[0, "None"], [1, "High school"], [2, "Bachelor's"], [3, "Higher degree"]]},
    "BMI": {"label": "Body mass index", "unit": "kg/m²", "kind": "number", "step": 0.1},
    "Smoking": {"label": "Current smoker", **YN},
    "AlcoholConsumption": {"label": "Alcohol", "unit": "units per week", "kind": "number", "step": 0.5},
    "PhysicalActivity": {"label": "Physical activity", "unit": "hours per week", "kind": "number", "step": 0.5},
    "DietQuality": {"label": "Diet quality", "unit": "0 to 10", "kind": "number", "step": 0.5,
                    "hint": "Self-rated, 10 is best."},
    "SleepQuality": {"label": "Sleep quality", "unit": "4 to 10", "kind": "number", "step": 0.5,
                     "hint": "Self-rated, 10 is best."},
    "FamilyHistoryAlzheimers": {"label": "Parent or sibling with Alzheimer's", **YN},
    "CardiovascularDisease": {"label": "Cardiovascular disease", **YN},
    "Diabetes": {"label": "Diabetes", **YN},
    "Depression": {"label": "Depression", **YN},
    "HeadInjury": {"label": "Past head injury", **YN},
    "Hypertension": {"label": "Hypertension", **YN},
    "SystolicBP": {"label": "Systolic blood pressure", "unit": "mmHg", "kind": "number", "step": 1},
    "DiastolicBP": {"label": "Diastolic blood pressure", "unit": "mmHg", "kind": "number", "step": 1},
    "CholesterolTotal": {"label": "Total cholesterol", "unit": "mg/dL", "kind": "number", "step": 1},
    "CholesterolLDL": {"label": "LDL cholesterol", "unit": "mg/dL", "kind": "number", "step": 1},
    "CholesterolHDL": {"label": "HDL cholesterol", "unit": "mg/dL", "kind": "number", "step": 1},
    "CholesterolTriglycerides": {"label": "Triglycerides", "unit": "mg/dL", "kind": "number", "step": 1},
    "MMSE": {"label": "Mini-Mental State Exam score", "unit": "0 to 30", "kind": "number", "step": 0.5,
             "hint": "Lower scores mean more impairment."},
    "FunctionalAssessment": {"label": "Functional assessment score", "unit": "0 to 10", "kind": "number",
                             "step": 0.1, "hint": "Lower scores mean more difficulty with daily function."},
    "MemoryComplaints": {"label": "Memory complaints", **YN},
    "BehavioralProblems": {"label": "Behavioural problems", **YN},
    "ADL": {"label": "Activities of daily living score", "unit": "0 to 10", "kind": "number", "step": 0.1,
            "hint": "Lower scores mean less independence."},
    "Confusion": {"label": "Episodes of confusion", **YN},
    "Disorientation": {"label": "Disorientation", **YN},
    "PersonalityChanges": {"label": "Personality changes", **YN},
    "DifficultyCompletingTasks": {"label": "Difficulty completing tasks", **YN},
    "Forgetfulness": {"label": "Forgetfulness", **YN},
}

# Not used as predictors: identifiers, the constant 'doctor' column, and ethnicity
# (a demographic label is not an appropriate input for a screening score).
EXCLUDED = ["PatientID", "DoctorInCharge", "Ethnicity", "Diagnosis"]


def feature_meta(name: str, col: pd.Series) -> dict:
    return {"group": "Stage 1", **INFO[name]}


def build_config() -> StageConfig:
    df = pd.read_csv(RAW_DIR / "dataset1.csv")
    assert df["PatientID"].is_unique, "PatientID must be unique for a patient-level split"
    candidates = [c for c in df.columns if c not in EXCLUDED]
    train, test = train_test_split(df, test_size=0.2, stratify=df["Diagnosis"], random_state=SEED)
    return StageConfig(
        key="stage1",
        title="Cognitive and clinical screening",
        candidates=candidates,
        n_forced=0,
        train=train.reset_index(drop=True),
        test=test.reset_index(drop=True),
        feature_meta=feature_meta,
        data_note=("dataset1.csv: 2,149 patients, 32 usable clinical, lifestyle and cognitive columns, "
                   "no missing values, one row per unique PatientID. The columns look simulated (several "
                   "are uniformly distributed), so treat results as a software demonstration."),
        split_note=("80/20 stratified hold-out split (each patient appears once, so the split is "
                    "patient-level). All tuning and feature selection used the 80% training part only."),
        k_grid=(10, 15, 18),
        min_completeness=0.7,
    )


if __name__ == "__main__":
    train_stage(build_config())
