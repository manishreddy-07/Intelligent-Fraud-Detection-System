"""Read-only local research API. Do not expose to the public internet without authentication."""
import json,os,time
from typing import Literal
import psycopg
from psycopg.rows import dict_row
from fastapi import FastAPI,HTTPException,Query
from pydantic import BaseModel,ConfigDict,StrictFloat,StrictInt,StrictStr
from backend.service import DATASETS,POLICIES,REPORTS,bundle,score
Dataset=Literal["openml","banksim"]
Policy=Literal["cost","f1","default_0_5"]
app=FastAPI(title="Intelligent Fraud Detection — Research API",version="0.6.0",description="Local research benchmark; historical and synthetic data, not live financial services.")
def query(sql,args=()):
    dsn=os.environ.get("FRAUD_READER_DSN")
    if not dsn:raise HTTPException(503,"Database not configured")
    try:
        with psycopg.connect(dsn,row_factory=dict_row,options="-c default_transaction_read_only=on -c statement_timeout=10000") as conn:
            return conn.execute(sql,args).fetchall()
    except psycopg.Error as exc:raise HTTPException(503,"Database unavailable") from exc
class ScoreRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    features:dict[str,StrictFloat|StrictInt|StrictStr]
    policy:Policy="cost"

@app.get("/health")
def health():
    rows=query("SELECT count(*) AS datasets FROM fraud.dataset_summary")
    try:
        for dataset in DATASETS:bundle(dataset)
    except (OSError,ValueError):raise HTTPException(503,"Model artifacts unavailable")
    if rows[0]["datasets"]!=2:raise HTTPException(503,"Dataset migration incomplete")
    return {"status":"ok","datasets":rows[0]["datasets"],"models":2,"mode":"local research"}

@app.get("/api/summary")
def summary():
    return query("SELECT * FROM fraud.dataset_summary ORDER BY dataset")

@app.get("/api/trends/{dataset}")
def trends(dataset:Dataset):
    return query("SELECT period,transactions,frauds,total_amount FROM fraud.period_summary WHERE dataset=%s ORDER BY period",(dataset,))

@app.get("/api/metrics/{dataset}")
def metrics(dataset:Dataset):
    return json.loads((REPORTS/f"{dataset}_optimized.json").read_text())

@app.get("/api/benchmark/{dataset}")
def benchmark(dataset:Dataset):
    return json.loads((REPORTS/f"{dataset}_advanced.json").read_text())

@app.get("/api/schema/{dataset}")
def schema(dataset:Dataset):
    b=bundle(dataset)
    return {"dataset":dataset,"features":b["features"],"policies":POLICIES,"note":"Engineered feature vectors only, not raw bank account/card inputs"}

@app.get("/api/replay/{dataset}")
def replay(dataset:Dataset,limit:int=Query(20,ge=1,le=100),after:int=Query(-1,ge=-1)):
    return query("""SELECT t.transaction_id,t.period,t.amount,t.category,t.actual_fraud,r.calibrated_score,r.review_cost
      FROM fraud.replay r JOIN fraud.transactions t USING(dataset,transaction_id)
      WHERE t.dataset=%s AND t.transaction_id>%s ORDER BY t.transaction_id LIMIT %s""",(dataset,after,limit))

@app.get("/api/replay/{dataset}/{transaction_id}")
def replay_detail(dataset:Dataset,transaction_id:int,policy:Policy="cost"):
    rows=query("""SELECT t.transaction_id,t.actual_fraud,r.calibrated_score,r.features FROM fraud.replay r
      JOIN fraud.transactions t USING(dataset,transaction_id) WHERE t.dataset=%s AND t.transaction_id=%s""",(dataset,transaction_id))
    if not rows:raise HTTPException(404,"Replay record not found")
    r=rows[0];out=score(dataset,r["features"],policy)
    return {**out,"transaction_id":transaction_id,"actual_fraud":r["actual_fraud"],"stored_score":r["calibrated_score"]}

@app.post("/api/score/{dataset}")
def inference(dataset:Dataset,request:ScoreRequest):
    try:
        start=time.perf_counter()
        out=score(dataset,request.features,request.policy)
        return {**out,"inference_ms":round((time.perf_counter()-start)*1000,3)}
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc
