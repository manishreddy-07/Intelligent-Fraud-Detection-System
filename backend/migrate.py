"""Create and bulk-load isolated research warehouse; reconcile against benchmark JSON."""
import argparse,json,os
from pathlib import Path
import pandas as pd
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from backend.service import ROOT,DATA,REPORTS,bundle,probabilities
from src.banksim import split

def source(dataset):
    if dataset=="openml":
        parts={s:pd.read_csv(DATA/f"{s}.csv.gz") for s in ("train","validation","test")}
        return parts,"Time","Amount","Class"
    f=pd.read_pickle(DATA/"banksim_features.pkl") # trusted local cache only
    return split(f),"step","amount","fraud"

def migrate(dsn,reader=None,password=None):
    totals={}
    with psycopg.connect(dsn) as conn:
      with conn.cursor() as c:
        c.execute((ROOT/"sql/schema_postgres.sql").read_text())
        # Replace only data in the project's explicitly named schema, transactionally.
        c.execute("TRUNCATE fraud.replay, fraud.transactions")
        for dataset in ("openml","banksim"):
            parts,tcol,acol,ycol=source(dataset); offset=0;b=bundle(dataset)
            for s,frame in parts.items():
                label=frame[ycol].to_numpy();event=frame[tcol].to_numpy(dtype=int);amount=frame[acol].to_numpy(dtype=float)
                categories=frame.category.to_numpy() if "category" in frame else [None]*len(frame)
                period=event//3600 if dataset=="openml" else event
                with c.copy("COPY fraud.transactions(dataset,transaction_id,event_time,period,split,amount,category,actual_fraud) FROM STDIN") as cp:
                    for i,(t,per,a,cat,y) in enumerate(zip(event,period,amount,categories,label)):
                        cp.write_row((dataset,offset+i,int(t),int(per),s,float(a),cat,bool(y)))
                if s=="test":
                    p=probabilities(b,frame)
                    feats=frame[b["features"]].to_dict(orient="records")
                    with c.copy("COPY fraud.replay(dataset,transaction_id,calibrated_score,review_cost,review_f1,review_default,features) FROM STDIN") as cp:
                        for i,(pval,feature) in enumerate(zip(p,feats)):
                            cp.write_row((dataset,offset+i,float(pval),bool(pval>=b["thresholds"]["cost"]),bool(pval>=b["thresholds"]["f1"]),bool(pval>=b["thresholds"]["default_0_5"]),Jsonb(feature)))
                offset+=len(frame)
                print(dataset,s,len(frame),flush=True)
            expected=json.loads((REPORTS/f"{dataset}_optimized.json").read_text())
            c.execute("SELECT transactions,frauds,tp,fp,fn,tn FROM fraud.replay_summary WHERE dataset=%s",(dataset,))
            observed=c.fetchone(); m=expected["policies"]["cost"]["test"]
            assert observed==(len(parts["test"]),int(parts["test"][ycol].sum()),m["tp"],m["fp"],m["fn"],m["tn"]),(dataset, observed)
            c.execute("SELECT transactions,frauds FROM fraud.dataset_summary WHERE dataset=%s",(dataset,))
            row=c.fetchone();assert row==(offset,sum(int(p[ycol].sum()) for p in parts.values()))
            totals[dataset]={"transactions":row[0],"frauds":row[1],"replay_rows":observed[0],"replay_cost_confusion":{"tp":observed[2],"fp":observed[3],"fn":observed[4],"tn":observed[5]}}
        if reader:
            if not password:raise ValueError("reader password is required")
            c.execute("SELECT 1 FROM pg_roles WHERE rolname=%s",(reader,))
            if c.fetchone() is None:
                c.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(sql.Identifier(reader),sql.Literal(password)))
            else:
                c.execute(sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}").format(sql.Identifier(reader),sql.Literal(password)))
            role=sql.Identifier(reader)
            c.execute(sql.SQL("GRANT USAGE ON SCHEMA fraud TO {}").format(role))
            c.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA fraud TO {}").format(role))
        c.execute("ANALYZE fraud.transactions")
        c.execute("ANALYZE fraud.replay")
    return totals

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--dsn",default=os.environ.get("FRAUD_OWNER_DSN"));a.add_argument("--reader",default=os.environ.get("FRAUD_READER_USER"));p=a.parse_args()
    if not p.dsn:raise SystemExit("Set FRAUD_OWNER_DSN")
    print(json.dumps(migrate(p.dsn,p.reader,os.environ.get("FRAUD_READER_PASSWORD")),indent=2))
