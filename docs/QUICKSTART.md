# Local execution guide (Windows / VS Code)

## Option A: recruiter demonstration (no training or database)

1. Download and extract the release ZIP, or download ZIP from GitHub's Code menu.
2. Open the extracted project folder (the one containing README.md) in VS Code.
3. Open Terminal > New Terminal. Run `python --version`; if unavailable, try
   `py --version` and substitute `py` in the dashboard command.
4. Run:

```powershell
python -m http.server 8080 --bind 127.0.0.1 --directory web/dist
```

5. Open http://127.0.0.1:8080/ in your browser. Ctrl+C stops the server.
   If the port is busy, replace 8080 with 8081 in both places.
   If you see a file list or 404, verify the current directory has web/dist/index.html.
   Do not double-click index.html: the browser needs HTTP to fetch the JSON.

The bundled aggregate results are sufficient. No need to download raw data.

## Option B: reproduce the machine learning project

Install Python 3.12. From the same folder:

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

If download fails, manually download OpenML ID 1597 in ARFF format into
`data/raw/creditcard.arff`, and from Kaggle BankSim download and extract
`bs140513_032310.csv`. Run `python -m src.banksim --input data/raw/bs140513_032310.csv`
using the virtual environment Python. Data preparation and model training may take
substantial time and disk space depending on hardware. Python package versions are
pinned; dependency resolution and network access are required.
Never load third-party pickle/joblib binaries.

On Bash, create the same virtual environment and use `.venv/bin/python`.
Run the dashboard command after export to view refreshed metrics.

## Option C: local full stack (database + API)

Finish option B, install Docker Desktop, then follow [backend setup](BACKEND.md).
The Docker Compose recipe is included but the container runtime was not verified.
The native PostgreSQL integration was tested. The API is intentionally local:
open http://127.0.0.1:8000/docs to inspect endpoints, after setup.

## A five-minute demo

1. Show the public dashboard link or run option A.
2. Open Overview and explain why fraud prevalence requires precision and recall.
3. Show Model benchmark and how models were chosen on validation data.
4. Use BankSim Policy replay to compare thresholds and false alerts.
5. Explain both the synthetic-data limitation and what you would do next.
6. If asked about engineering, open the README architecture and SQL/API source.
