# Portfolio dashboard

The static dashboard presents two separate historical fraud benchmarks, not a combined model or live payment authorization system. Only aggregate analytics are shipped. There are no individual transaction records, model binaries or inference endpoints in the public website.

## Run locally

From the project folder (Windows PowerShell or Bash):

```sh
python -m http.server 8080 --bind 127.0.0.1 --directory web/dist
```

Open http://127.0.0.1:8080/ in a browser. Stop the server with Ctrl+C. Python alone is enough for this dashboard; no model training, database or dependency installation is necessary. Do not open index.html directly, because the browser must fetch data.json over HTTP.

## Demonstration

- Overview: switch between anonymized OpenML and synthetic BankSim. Inspect volume, fraud prevalence and chronological partitions.
- Model benchmark: compare algorithm metrics on validation or retrospective test partitions and inspect calibration.
- Policy replay: compare default, validation-F1 and illustrative cost-sensitive policies; play, reset or move the time slider. All decisions are historical cumulative aggregates.
- Explainability: inspect global feature contributions, not causal interpretations.

The score-based policies are research examples and all displayed costs are hypothetical units. The held-out period has been revisited; independent deployment-period validation remains necessary.

## Architecture and rebuilding

`src/export_dashboard.py` reads pipeline reports and regenerates aggregate replay counts from the optimized local model artifacts and processed test data. Each confusion-matrix total is reconciled against the measured optimization report. Run dataset and optimization stages described in the README first, then:

```sh
python -m src.export_dashboard
```

The output is `web/dist/data.json`; static HTML, CSS and JavaScript render it without a network dependency. Use `web/dist` as the root directory for any static site hosting. FastAPI and PostgreSQL are separate local services documented in BACKEND.md and are not exposed by the dashboard.

## Verification

Browser checks: dataset switching, model benchmark, evaluation-split selection, replay policy selection/reset and explainability view all rendered. Synthetic full cost-policy replay reconciles to 133,231 rows, 1,368 true positives, 853 false positives, 72 false negatives and 130,938 true negatives.
