# Phase 5 — Tuning, calibration, decision policy and explainability

## Reproduce
Run the original OpenML and BankSim pipelines first, then:
```powershell
python -m pip install -r requirements.txt
python -m src.optimize --dataset both
python -m unittest discover -s tests -v
```
Local optimized model bundles are produced in data/processed. Do not load third-party joblib or pickle files.
The JSON reports include only aggregate evaluation results.

## Chronological protocol
1. Split the original training period into an earlier fit slice and later tuning slice (80/20 by rows with timestamp ties kept together).
2. Compare four configurations of the validation-selected family from Phase 4 (logistic regression on OpenML, LightGBM on BankSim).
3. Refit the chosen configuration on the full original training period.
4. Fit a Platt logistic calibrator to the clipped logit of the raw class-weighted score on the earlier half of validation, without class weighting.
5. Select decision thresholds on the later half of validation; compare default 0.5, validation F1 and validation cost-minimization.
6. Report on the original test period. This is retrospective because prior phases already evaluated it. A genuinely new time period would be required for a final independent evaluation.

## Illustrative decision costs
False positive = 5 units; false negative = 100 units; true classifications = 0.
The costs are hypothetical and do not estimate actual financial losses or operational values.
The selected cost threshold minimizes empirical validation cost, including the review-none option, and uses fewer alerts to break ties.
A policy incurs 5 × FP + 100 × FN. Default and F1 thresholds are comparisons, not production recommendations.

## Probability and interpretation
Brier score is mean squared error of probabilities; log loss penalizes confident wrong predictions.
Class weighting alters prevalence, so uncalibrated scores can drastically overestimate event frequency.
Calibration is not guaranteed to transfer beyond the historical data. AP is primarily a ranking metric; minor changes under a monotone calibration may arise from floating-point precision/clipping and score ties rather than improved discrimination.
OpenML calibration has few fraud examples, so results are uncertain.
SHAP contributions are calculated on pre-calibration log-odds, using SHAP LinearExplainer for logistic regression and native TreeSHAP for LightGBM.
Global importance is mean absolute SHAP on a uniform 1,000-row test sample. Additivity checked against original raw model predictions.
OpenML PCA features are anonymized: they cannot be interpreted as specific real customer behaviors. BankSim is synthetic. Explanations are associations, not causes.
Error analysis summarizes four spend bands defined by training quartiles. No transaction records, actual customer IDs, trained models or row-level predictions included in portable checkpoint.

## Verified outcomes
- OpenML: tuned logistic C=1. Brier 0.024160802 to 0.000454823; cost policy 50 of 74 frauds caught, 8 false alerts, hypothetical cost 2440 vs 2515 at default 0.5.
- BankSim: tuned LightGBM 160 estimators, 63 leaves, learning rate 0.06. Brier 0.004068765 to 0.002242003; hypothetical cost 11465 vs 24955 at default 0.5. Cost policy caught 1368 of 1440 simulated frauds but generated 853 false alerts.
- SHAP additivity residual below 1e-5 for both models.
- 16 unit tests passed. Test sets reused from prior phases, so all results are retrospective.
