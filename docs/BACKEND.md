# Phase 6 — PostgreSQL + FastAPI

## Data warehouse
- Transaction table partitioned by dataset. 878,369 validated records, local research use only.
- Separate indexed held-out replay table containing features, calibrated score and three policy decisions.
- Views for dataset totals, time-period summaries, and cost-policy confusion matrices.
- The two datasets remain distinct; OpenML time periods are elapsed hours; BankSim periods are simulated days.
- The migration uses PostgreSQL COPY, validates all totals and confusion matrices, and runs in a transaction.
- The migration replaces only the two project tables under the fraud schema; use a dedicated database, never a shared production database.
- API connects as a separate read-only role (SELECT only), with a read-only transaction setting.
- The local API is a research prototype; no authentication, rate limiting, live processing or financial-system integrations. Never expose it directly to the internet or enter live card data.
- Input requires the exact engineered model feature vector, not credit-card numbers, real account identifiers or merchant identities.

## Reproduce data and models first
From repository root (Python 3.12):
```powershell
python -m pip install -r requirements.txt
python -m src.download
python -m src.ingest --input data/raw/creditcard.arff
python -m src.train
python -m src.banksim --download
python -m src.advanced --dataset both
python -m src.optimize --dataset both
```

## Docker Desktop (Windows)
```powershell
Copy-Item .env.example .env
notepad .env
docker compose up --build
```
Set two different random hex passwords in .env (generate with `python -c "import secrets; print(secrets.token_hex(24))"` twice).
PostgreSQL starts first; migration then loads the data; API starts after migration succeeds.
Visit http://127.0.0.1:8000/docs or http://127.0.0.1:8000/health.
Stop with `docker compose down` (database volume retained).
Docker runtime execution has not been tested in our current environment.
A native PostgreSQL 16 installation works too: set FRAUD_OWNER_DSN, FRAUD_READER_USER,
FRAUD_READER_PASSWORD, run `python -m backend.migrate`, then set FRAUD_READER_DSN and run
`python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000`.
For integration, set FRAUD_INTEGRATION=1 and run `python -m unittest discover -s tests -v`.
Use only local development credentials and never publish .env.

## Endpoints
- GET /health — readiness
- GET /api/summary — dataset totals
- GET /api/trends/{dataset} — period aggregates
- GET /api/metrics/{dataset} — evaluation and SHAP summary
- GET /api/benchmark/{dataset} — model comparisons
- GET /api/schema/{dataset} — expected feature names
- GET /api/replay/{dataset} — paginated holdout rows (local only)
- GET /api/replay/{dataset}/{transaction_id} — score historical example and compare to stored score
- POST /api/score/{dataset} — local inference from a complete engineered vector

No raw records, local database files or trained binaries are included in the portable checkpoint.

## Verified results
PostgreSQL 16.2, 878,369 migrated transactions, 189,977 held-out replay records.
The cost-policy confusion matrices matched Phase 5 exactly.
27 tests passed, including 30 replay score comparisons, input validation and denied write permission.
Six real HTTP smoke endpoints returned HTTP 200, and an additional live replay prediction matched its stored value.
See reports/backend_verification.json and reports/openapi.json.
