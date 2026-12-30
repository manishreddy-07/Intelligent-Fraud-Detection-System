# Architecture and design decisions

## Data layer
OpenML ARFF and BankSim CSV are ingested independently. OpenML retains 283,726
anonymized rows after validation and exact duplicate removal. BankSim retains
594,643 simulated rows; ambiguous duplicates are retained because same-day
payments may be distinct. Both have SQL analytics and aggregate reports.

In the BankSim pipeline, counts and mean amounts for each customer and merchant
use strictly earlier simulated days. Relationship features include prior pair count
and new-pair indicator. Current-day transactions are excluded from every history
window. No raw customer/merchant IDs or fraud labels become model features.

## ML layer
Chronological evaluation prevents future transactions from entering training.
Training is split into fit/tune, validation into calibration/policy, and the final
test partition is used to review historical performance. Equal timestamps stay together.
The two datasets have independent models and metrics.

Baseline classifiers, weighted boosted models, isolation forest and hybrid scores
are compared by validation average precision. The selected model families
(logistic regression and LightGBM) are tuned, calibrated via Platt scaling and
evaluated at default, F1 and cost-sensitive thresholds. SHAP summarizes raw
log-odds contributions on sampled rows; it does not explain causal effects.
The test interval was reused during the project.

## Storage, service and presentation
PostgreSQL holds partitioned validated data and indexed replay data; migration
uses COPY and reconciles row counts and confusion matrices. A separate read-only
role and read-only transaction options guard the local query service.
FastAPI exposes typed feature validation and historical inference. The API needs
generated artifacts and a configured database. A static export reconciles the
historical policy aggregates to model reports and provides data.json to the
dependency-free dashboard. Its public deployment includes no backend service.

## Tradeoffs and future work
- Real benchmark spans two days, with anonymized attributes. Validate on new
  independent time ranges; don't infer real generalization from synthetic data.
- Class weighting requires score calibration. Estimate calibration uncertainty
  and evaluate drift with more recent labeled data.
- Review capacity, customer friction and economic losses should be estimated
  with real stakeholders; the cost function used here is illustrative.
- Production readiness would require secure infrastructure, authentication,
  monitoring, label feedback, model/data versioning and fairness assessment.
