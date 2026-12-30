# Intelligent Fraud Detection System

An end-to-end data science and machine learning portfolio project by Manish Reddy.
The system investigates rare fraudulent transactions with reproducible data pipelines,
chronological modeling, probability calibration, decision-policy evaluation,
a local PostgreSQL/FastAPI backend, and an interactive public dashboard.

**[Open the live dashboard](https://manish-intelligent-fraud-detection.independentluck4.chatgpt.site)** ·
[Local setup](docs/QUICKSTART.md) · [Architecture](docs/ARCHITECTURE.md) ·
[GitHub deployment](docs/GITHUB.md) · [Interview guide](docs/INTERVIEW.md)

Research prototype, not a production payment authorization service.

## Results

The datasets are separate experiments, **not a merged training set**.

| Metric | OpenML (real anonymized) | BankSim (synthetic) |
|---|---:|---:|
| Validated transactions | 283,726 | 594,643 |
| Fraud labels | 473 | 7,200 |
| Retrospective test records | 56,746 | 133,231 |
| Selected model family | Logistic regression | LightGBM |
| Tuned, calibrated test average precision | 76.46% | 93.43% |
| Test ROC-AUC | 98.19% | 99.86% |
| Cost-sensitive policy recall | 67.57% | 95.00% |
| Cost-sensitive policy precision | 86.21% | 61.59% |
| Default vs calibrated cost-policy cost (units) | 2,515 → 2,440 | 24,955 → 11,465 |

The final row compares the default 0.5 threshold and cost-sensitive threshold on
calibrated scores; costs are hypothetical (FP = 5, FN = 100), not actual savings.
The simulated BankSim policy caught 1,368 of 1,440 frauds but generated 853 false alerts.
The test period was revisited across project phases; all results are retrospective,
not independent production validation.

## Architecture

```mermaid
flowchart LR
    A[OpenML anonymized data] --> C[Validation and chronological split]
    B[BankSim synthetic data] --> D[Point-in-time history and split]
    C --> E[Model comparison]
    D --> E
    E --> F[Tuning, calibration, policy and SHAP]
    F --> G[Aggregate evaluation reports]
    G --> H[Static dashboard]
    C --> I[Local PostgreSQL]
    D --> I
    F --> I
    F --> J[Local FastAPI inference]
    I --> J
```

Training and evaluation are performed independently for each dataset.
The public dashboard receives aggregates only; it cannot reach the local backend.

## Run the dashboard in 30 seconds

Open a terminal in the extracted project folder. Python 3.12 is recommended.

```powershell
python -m http.server 8080 --bind 127.0.0.1 --directory web/dist
```

Visit http://127.0.0.1:8080/. No model files, database or third-party Python packages
are needed for this mode. Stop with Ctrl+C.

## Reproduce the full pipeline

See [local setup](docs/QUICKSTART.md) for a Windows-first guide and the manual
data-download fallback. All commands run from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.download
.\.venv\Scripts\python.exe -m src.ingest --input data/raw/creditcard.arff
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.banksim --download
.\.venv\Scripts\python.exe -m src.advanced --dataset both
.\.venv\Scripts\python.exe -m src.optimize --dataset both
.\.venv\Scripts\python.exe -m src.export_dashboard
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On Bash/macOS/Linux use `.venv/bin/python` in place of the Windows path.
Data and trained artifacts are regenerated locally and are not included in the release.

## What the project demonstrates

- **Data engineering:** schema/data quality validation, SQLite analytics, PostgreSQL bulk loading, SQL views and indexed replay tables.
- **Data science:** class imbalance, temporal splits, exploratory analysis and a controlled contextual-feature ablation.
- **ML engineering:** weighted classifiers, boosted trees, isolation forest and hybrid comparisons; tuning, Platt calibration, cost thresholds and SHAP.
- **Software engineering:** FastAPI, input validation, read-only database permissions, Docker Compose definition, offline tests and a static web dashboard.
- **Deployment:** published aggregate-only site plus a GitHub Pages workflow and CI definition. GitHub execution starts after the repository is uploaded and configured.

## Repository layout

```text
.github/workflows/   CI checks and Pages deployment
backend/             Local API, inference service and migration
docs/                Methodology, architecture, setup and interview notes
reports/             Measured aggregate results and OpenAPI schema
sql/                 SQLite queries and PostgreSQL schema
src/                 Download, ingest, train, benchmark, optimize, export
tests/               Offline tests and opt-in local integration tests
web/dist/            Static portfolio site (HTML, CSS, JS, aggregate JSON)
compose.yaml         Local PostgreSQL and API orchestration
requirements.txt     Python dependencies
```

## Sources and limitations

- [OpenML creditcard dataset, ID 1597](https://www.openml.org/search?id=1597&type=data).
  Dal Pozzolo et al., *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM, 2015.
  Anonymized European credit-card transactions from two days in September 2013.
  V1–V28 are PCA coordinates, not known customer or merchant attributes.
- [BankSim dataset](https://www.kaggle.com/datasets/ealaxi/banksim1).
  Lopez-Rojas and Axelsson, *BankSim: A bank payments simulator for fraud detection research*, 2014.
  Synthetic transactions with day-level steps. No actual bank customers are represented.

Check source reuse terms before redistributing any source records. Raw data, individual
predictions, credentials, database files and model binaries are intentionally excluded.
OpenML duplicate removal is conservative and may remove indistinguishable separate
transactions. Neither benchmark establishes future or cross-population performance.
Model explanations are associations, not causal effects. The API is local-only and lacks
production authentication or rate limiting. Docker runtime is not verified; native
PostgreSQL 16.2 and HTTP integration were tested.

## Documentation

[BankSim methodology](docs/BANKSIM.md) · [Advanced ML](docs/ADVANCED.md) ·
[Calibration and explainability](docs/OPTIMIZATION.md) · [Backend](docs/BACKEND.md) ·
[Dashboard](docs/DASHBOARD.md) · [Release verification](docs/VERIFICATION.md)
