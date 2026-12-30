# Phase 4 — advanced fraud modeling

Run after the Phase 1 and Phase 3 pipelines:
```powershell
python -m pip install -r requirements.txt
python -m src.advanced --dataset both
python -m unittest discover -s tests -v
```
The source and split boundaries remain unchanged. OpenML and BankSim are not merged.
Hyperparameters are fixed for this benchmark; tuning is the next phase.

## Model families
* XGBoost and LightGBM: boosted trees with inverse-frequency sample weights from training labels.
* Random Forest: 60 bounded-depth trees, bootstrap sample capped at 65,000 rows per tree for local CPU/memory efficiency.
* Isolation Forest: 100 trees, random subset of at most 60,000 training rows, no training labels. Anomaly percentiles reference only its training scores. Its validation threshold uses labels; it is not a fully unsupervised evaluation.
* Hybrid: weighted combination of the best supervised validation score and the anomaly percentile; three nonzero weights are compared using validation average precision. The blend is optional and does not replace the supervised model if validation worsens.
* Prior models are carried forward as frozen baselines.

All thresholds are selected on validation by F1. Validation average precision selects the model.
All test metrics are retrospective because the same test periods were previously examined.
Scores from class-weighted models and hybrid scores are not calibrated probabilities. 
The synthetic simulator benchmark is not a real-world performance guarantee.
No raw data, row-level predictions, or trained binaries are included in the checkpoint.

## Results
- OpenML: logistic regression selected by validation AP 0.77267. Random forest had the highest retrospective test AP (0.8058), but did not win validation.
- BankSim: LightGBM selected by validation AP 0.9339; test AP 0.9308, F1 0.8539, precision 0.9006, recall 0.8118. XGBoost had higher retrospective test AP but did not win validation.
- Neither hybrid won validation; do not claim fusion improved the selected models.
- All 11 unit tests passed. Fixed-hyperparameter training was executed successfully on both benchmarks.
