"""Validate OpenML creditcard ARFF/CSV, produce chronological splits and SQL aggregates."""
import argparse, hashlib, json, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["Time"] + [f"V{i}" for i in range(1,29)] + ["Amount","Class"]
FEATURES = COLS[1:-1]

def load(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        with path.open(encoding="utf-8") as f:
            for n,line in enumerate(f,1):
                if line.strip().lower()=="@data": break
            else: raise ValueError("Missing ARFF data marker")
        df = pd.read_csv(path,skiprows=n,names=COLS,quotechar=chr(39))
    if list(df.columns)!=COLS: raise ValueError("Unexpected schema")
    return df.apply(pd.to_numeric,errors="coerce")

def clean(df):
    valid = np.isfinite(df).all(axis=1) & df.Class.isin([0,1]) & (df.Time>=0) & (df.Amount>=0)
    out=df.loc[valid].drop_duplicates().sort_values("Time",kind="stable").reset_index(drop=True)
    out["Class"]=out.Class.astype("int8")
    return out, {"raw_rows":len(df),"invalid_rows":int((~valid).sum()),"exact_duplicate_rows":int(valid.sum()-len(out)),"retained_rows":len(out),"fraud_rows":int(out.Class.sum()),"fraud_rate":float(out.Class.mean())}

def split(df):
    # Put rows sharing a timestamp on the same side of each boundary.
    if len(df)<5: raise ValueError("Insufficient valid transactions")
    a,b = df.Time.iloc[int(len(df)*.6)],df.Time.iloc[int(len(df)*.8)]
    parts={"train":df[df.Time<a],"validation":df[(df.Time>=a)&(df.Time<b)],"test":df[df.Time>=b]}
    if any(p.empty or p.Class.nunique()!=2 for p in parts.values()): raise ValueError("Each split needs both classes")
    return parts

def run(input_path,outdir):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    df, report=clean(load(input_path)); parts=split(df)
    with open(input_path,"rb") as f: report["source_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    report["splits"]={k:{"rows":len(p),"fraud_rows":int(p.Class.sum()),"min_time":float(p.Time.min()),"max_time":float(p.Time.max())} for k,p in parts.items()}
    for key,p in parts.items(): p.to_csv(out/f"{key}.csv.gz",index=False)
    hourly=df.assign(hour=(df.Time//3600).astype(int)).groupby("hour").agg(transactions=("Class","size"),frauds=("Class","sum"),total_amount=("Amount","sum"),average_amount=("Amount","mean")).reset_index()
    with sqlite3.connect(out/"analytics.sqlite") as con:
        hourly.to_sql("hourly_summary",con,index=False,if_exists="replace")
    hourly.to_csv(out/"hourly_summary.csv",index=False)
    (out/"data_quality.json").write_text(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--output",default="data/processed");a=p.parse_args(); print(json.dumps(run(a.input,a.output),indent=2))
