# Interview and resume guide

Use this to understand the implementation, practice explaining decisions, and
describe only the experiments you can reproduce. This is an AI-assisted portfolio
project; be transparent about assistance if asked.

## Resume-ready project

**Intelligent Fraud Detection System | Python, SQL, scikit-learn, LightGBM, PostgreSQL, FastAPI, SHAP**

- Developed reproducible ETL, temporal feature engineering and fraud analytics
  pipelines across 878,369 validated transactions from separate real-anonymized
  and synthetic benchmarks.
- Benchmarked supervised and anomaly-detection models with chronological evaluation;
  calibrated logistic regression achieved 98.19% retrospective ROC-AUC and 76.46%
  average precision on 56,746 real-anonymized test transactions.
- Evaluated cost-sensitive policies on 133,231 synthetic BankSim test transactions,
  achieving 95% recall and 54.06% lower hypothetical error cost than the default
  threshold, with increased false alerts.
- Integrated PostgreSQL, a read-only FastAPI research backend, and a deployed
  interactive dashboard for aggregate model performance, policy replay and SHAP.

For a compact resume, select any three bullets relevant to the role. Do not
label the 95% recall as real-world fraud detection or the simulated cost
reduction as actual monetary savings.

## 60-second explanation

The project tackles fraud as an imbalanced classification problem. I worked with
two independent benchmarks: real anonymized OpenML credit-card data and synthetic
BankSim data. The pipeline validates records, builds chronological splits and,
for BankSim, calculates strictly historical customer and merchant features.
I compare classifiers using average precision, calibrate scores, and tune decision
thresholds on validation data. The backend supports local historical inference
and SQL analytics, while the public dashboard shows aggregate results. The major
tradeoff is between missing fraud and sending legitimate payments for review.
The results are retrospective and the synthetic dataset is not proof of real
banking performance.

## Interview questions

| Question | Answer |
|---|---|
| Why is accuracy misleading? | A model that predicts every real transaction as legitimate has very high accuracy because only 0.17% are labeled fraud, but catches none. |
| Why average precision? | It summarizes precision-recall tradeoffs in a rare-event problem. ROC-AUC is useful but may hide review workload when negatives dominate. |
| How did you prevent leakage? | Chronological splits, equal timestamps together, training-only fitting, strictly earlier-day history in BankSim, no fraud labels as features. |
| Why separate data sources? | OpenML lacks identity/context features. BankSim supplies simulated context but cannot establish real-world performance. |
| Why calibration? | Class-weighting affects score interpretation. A separate chronological calibration partition fits Platt scaling; assess with Brier score and reliability. |
| Why choose a threshold other than 0.5? | The costs of false positives and false negatives differ; choose a policy on validation data, then measure precision, recall and workload. |
| What is the tradeoff in BankSim? | Cost threshold catches 1,368/1,440 frauds vs 1,198 at default, but false alerts rise from 151 to 853. |
| Why PostgreSQL? | Partitioned relational storage, bulk loading, indexed replay queries and aggregate SQL views make the data pipeline auditable. |
| Why is the public app static? | It makes the results easy to access without exposing individual records, model artifacts or an unauthenticated local inference service. |
| What would you improve? | A genuinely unseen period, drift and calibration monitoring, realistic review costs, fairness evaluation, authentication and production load tests. |

## Key numbers

- OpenML: 283,726 validated; 473 frauds; 56,746 retrospective test rows; cost policy 50/74 frauds, 8 false positives.
- BankSim: 594,643 simulated rows; 7,200 frauds; 133,231 retrospective test rows; cost policy 1,368/1,440 frauds and 853 false positives.
- Illustrative cost = 5 × false positives + 100 × false negatives.
- BankSim cost: (24,955 − 11,465) / 24,955 = 54.06% lower than calibrated default threshold.
- Calibration Brier: OpenML 0.024161 → 0.000455; BankSim 0.004069 → 0.002242.

## Live demo

Open the public dashboard, show the two datasets, then model comparison and cost
replay. Explain SHAP and its limits. If asked about code, walk through the pipeline
in src/, the PostgreSQL schema in sql/, and FastAPI endpoints in backend/.
