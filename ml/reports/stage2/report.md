# Blood gene-expression assessment (stage2)

*Trained 2026-11-22 04:56:44 with scikit-learn 1.9.1.*

## Data
Simulated data supplied for this project: 100 genes plus age and sex. Cohort A has 247 samples (29 chips), cohort B has 268 samples (34 other chips). The dataset glossary states the values are simulated and are not real biology.

Train on cohort A only, with chip-grouped 5-fold cross-validation so samples from the same chip never sit in both a training and a validation fold. Cohort B is an external test set that is scored once, after the model and threshold are fixed.

## Correlation check
- 102 candidate features examined on the training data.
- Largest pairwise |r| among candidates: 0.44; pairs above 0.85: 0 of 5151.
- Selection keeps the features most correlated with the label, skipping any that are above 0.85 correlated with one already kept. It runs inside every cross-validation fold.
- Kept 18: Age, Sex, CCL5, CD4, NFKB1, BCL2, MAPK14, SOD2, PPARG, PPARA, TERT, LEPR, LPL, PCSK9, FGA, HBB, GYPA, RPL13A

## Model comparison (5-fold CV AUC on training data)
| Model | CV AUC | Best settings |
|---|---|---|
| logreg (chosen) | 0.72 | {'clf__C': 0.03, 'sel__k': 18} |
| random_forest | 0.718 | {'clf__max_depth': 6, 'clf__min_samples_leaf': 3, 'sel__k': 14} |
| hist_gradient_boosting | 0.687 | {'clf__min_samples_leaf': 25, 'sel__k': 14} |

## Performance
| Data | n | AUC (95% CI) | Sensitivity | Specificity | Balanced acc. | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Cross-validation (out-of-fold) | 247 | 0.722 [0.664, 0.787] | 0.811 | 0.548 | 0.68 | 0.758 | 0.212 |
| Held-out / external | 268 | 0.768 [0.71, 0.823] | 0.891 | 0.481 | 0.686 | 0.743 | 0.201 |

Operating threshold 0.446 (Youden index on out-of-fold predictions).

## Sanity checks
- Label-shuffle test (whole pipeline, 15 shuffles): mean AUC 0.504, max 0.588 (should sit near 0.5).
- Baseline using only Age, Sex: held-out AUC 0.622.
- Reverse-cohort check: AUC 0.745.

## Effect of blank fields (held-out AUC)
| Blank % | AUC |
|---|---|
| 0 | 0.768 ± 0.0 |
| 10 | 0.755 ± 0.013 |
| 20 | 0.741 ± 0.014 |
| 30 | 0.721 ± 0.018 |
| 40 | 0.709 ± 0.024 |
| 50 | 0.686 ± 0.027 |
