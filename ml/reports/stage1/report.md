# Cognitive and clinical screening (stage1)

*Trained 2026-11-22 04:56:03 with scikit-learn 1.9.1.*

## Data
dataset1.csv: 2,149 patients, 32 usable clinical, lifestyle and cognitive columns, no missing values, one row per unique PatientID. The columns look simulated (several are uniformly distributed), so treat results as a software demonstration.

80/20 stratified hold-out split (each patient appears once, so the split is patient-level). All tuning and feature selection used the 80% training part only.

## Correlation check
- 31 candidate features examined on the training data.
- Largest pairwise |r| among candidates: 0.08; pairs above 0.85: 0 of 465.
- Selection keeps the features most correlated with the label, skipping any that are above 0.85 correlated with one already kept. It runs inside every cross-validation fold.
- Kept 15: EducationLevel, BMI, SleepQuality, FamilyHistoryAlzheimers, CardiovascularDisease, Diabetes, SystolicBP, CholesterolHDL, CholesterolTriglycerides, MMSE, FunctionalAssessment, MemoryComplaints, BehavioralProblems, ADL, PersonalityChanges

## Model comparison (5-fold CV AUC on training data)
| Model | CV AUC | Best settings |
|---|---|---|
| logreg | 0.907 | {'clf__C': 1.0, 'sel__k': 10} |
| random_forest (chosen) | 0.956 | {'clf__max_depth': 6, 'clf__min_samples_leaf': 3, 'sel__k': 15} |
| hist_gradient_boosting | 0.956 | {'clf__min_samples_leaf': 25, 'sel__k': 18} |

## Performance
| Data | n | AUC (95% CI) | Sensitivity | Specificity | Balanced acc. | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Cross-validation (out-of-fold) | 1719 | 0.955 [0.942, 0.968] | 0.919 | 0.968 | 0.944 | 0.937 | 0.093 |
| Held-out / external | 430 | 0.941 [0.909, 0.969] | 0.928 | 0.971 | 0.949 | 0.924 | 0.094 |

Operating threshold 0.471 (Youden index on out-of-fold predictions).

## Sanity checks
- Label-shuffle test (whole pipeline, 15 shuffles): mean AUC 0.509, max 0.53 (should sit near 0.5).

## Effect of blank fields (held-out AUC)
| Blank % | AUC |
|---|---|
| 0 | 0.941 ± 0.0 |
| 10 | 0.912 ± 0.008 |
| 20 | 0.884 ± 0.012 |
| 30 | 0.847 ± 0.012 |
| 40 | 0.815 ± 0.018 |
| 50 | 0.783 ± 0.017 |
