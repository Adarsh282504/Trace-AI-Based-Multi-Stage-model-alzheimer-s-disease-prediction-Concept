# DNA-methylation assessment (stage3)

*Trained 2026-11-22 04:57:25 with scikit-learn 1.9.1.*

## Data
Simulated data supplied for this project: 1,000 CpG sites plus age and sex, but only 110 samples in cohort A and 90 in cohort B (many more features than samples). CpG IDs are generated placeholders, not real genomic positions.

Train on cohort A only. With 1,000 features and 110 samples, feature selection is done inside every chip-grouped cross-validation fold, beta values are converted to M-values, and selection is capped at 18 features. Cohort B is an external test set scored once.

## Correlation check
- 1002 candidate features examined on the training data.
- Largest pairwise |r| among candidates: 0.589; pairs above 0.85: 0 of 501501.
- Selection keeps the features most correlated with the label, skipping any that are above 0.85 correlated with one already kept. It runs inside every cross-validation fold.
- Kept 18: Age, Sex, cg00358093, cg01611968, cg04669908, cg05425645, cg05973786, cg06715212, cg07004893, cg07322071, cg11690170, cg12102115, cg18177136, cg18667178, cg18704536, cg23899968, cg25357606, cg25378303

## Model comparison (5-fold CV AUC on training data)
| Model | CV AUC | Best settings |
|---|---|---|
| logreg (chosen) | 0.899 | {'clf__C': 0.03, 'sel__k': 18} |
| random_forest | 0.898 | {'clf__max_depth': 6, 'clf__min_samples_leaf': 8, 'sel__k': 14} |
| hist_gradient_boosting | 0.833 | {'clf__min_samples_leaf': 25, 'sel__k': 18} |

## Performance
| Data | n | AUC (95% CI) | Sensitivity | Specificity | Balanced acc. | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Cross-validation (out-of-fold) | 110 | 0.906 [0.842, 0.957] | 0.9 | 0.8 | 0.85 | 0.921 | 0.144 |
| Held-out / external | 90 | 0.88 [0.798, 0.951] | 0.6 | 0.867 | 0.733 | 0.82 | 0.17 |

Operating threshold 0.466 (Youden index on out-of-fold predictions).

## Sanity checks
- Label-shuffle test (whole pipeline, 15 shuffles): mean AUC 0.501, max 0.647 (should sit near 0.5).
- Baseline using only Age, Sex: held-out AUC 0.651.
- Reverse-cohort check: AUC 0.872.

## Effect of blank fields (held-out AUC)
| Blank % | AUC |
|---|---|
| 0 | 0.88 ± 0.0 |
| 10 | 0.868 ± 0.012 |
| 20 | 0.856 ± 0.021 |
| 30 | 0.831 ± 0.017 |
| 40 | 0.82 ± 0.023 |
| 50 | 0.79 ± 0.034 |
