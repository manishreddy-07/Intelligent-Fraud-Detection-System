"""Run full integration against an already-running isolated local PostgreSQL."""
import json,os,subprocess,sys
from pathlib import Path
from backend.migrate import migrate
import psycopg
from psycopg.conninfo import make_conninfo

def main():
    owner=os.environ["FRAUD_OWNER_DSN"]
    reader="fraud_demo_reader"; password=os.environ["FRAUD_READER_PASSWORD"]
    data=migrate(owner,reader,password)
    os.environ["FRAUD_READER_DSN"]=make_conninfo(owner,user=reader,password=password)
    os.environ["FRAUD_INTEGRATION"]="1"
    with psycopg.connect(owner) as con:
        version=con.execute("SELECT version()").fetchone()[0]
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],check=True)
    from backend.api import app
    report={"database_version":version,"migration":data,"routes":len(app.openapi()["paths"]),"integration":"all tests passed"}
    Path("reports/backend_verification.json").write_text(json.dumps(report,indent=2))
    Path("reports/openapi.json").write_text(json.dumps(app.openapi(),indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
