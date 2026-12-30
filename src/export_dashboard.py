"""Export public-safe aggregate analytics only; no records, identifiers, model or feature vectors."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from backend.service import bundle,probabilities
from src.banksim import split

def read(path):return json.loads(path.read_text())
def export(root):
    reports=root/"reports";data=root/"data/processed";result={"version":"0.7.0","scope":"Retrospective research benchmarks; no live transactions or public inference","datasets":{}}
    for n in ("openml","banksim"):
        o=read(reports/f"{n}_optimized.json");a=read(reports/f"{n}_advanced.json")
        q=read(reports/("data_quality.json" if n=="openml" else "banksim_quality.json"))
        if n=="openml":
            trends=pd.read_csv(reports/"hourly_summary.csv").rename(columns={"hour":"period"})
            t=pd.read_csv(data/"test.csv.gz");period=t.Time.astype(int)//3600;y=t.Class
        else:
            trends=pd.read_csv(reports/"banksim_daily_category.csv").groupby("step",as_index=False)[["transactions","frauds","total_amount"]].sum().rename(columns={"step":"period"})
            t=split(pd.read_pickle(data/"banksim_features.pkl"))["test"];period=t.step;y=t.fraud
        b=bundle(n);p=probabilities(b,t)
        replay={}
        for k,policy in o["policies"].items():
            pred=p>=b["thresholds"][k];yy=y.to_numpy().astype(bool)
            f=pd.DataFrame({"period":period.to_numpy(),"tp":pred&yy,"fp":pred&~yy,"fn":~pred&yy,"tn":~pred&~yy})
            agg=f.groupby("period",as_index=False)[["tp","fp","fn","tn"]].sum()
            assert all(int(agg[c].sum())==policy["test"][c] for c in ["tp","fp","fn","tn"])
            replay[k]=agg.to_dict(orient="records")
        result["datasets"][n]={"label":"OpenML Credit Card" if n=="openml" else "BankSim","kind":"Real anonymized" if n=="openml" else "Synthetic",
            "period_unit":"Elapsed hour" if n=="openml" else "Simulated day","selected_model":"Logistic Regression" if n=="openml" else "LightGBM",
            "quality":{k:q[k] for k in ("raw_rows","retained_rows","fraud_rows","fraud_rate")},
            "trends":trends[["period","transactions","frauds","total_amount"]].to_dict(orient="records"),
            "benchmark":{k:{s:{m:v[s][m] for m in ["average_precision","roc_auc","f1","precision","recall"]} for s in ["validation","test"]} for k,v in a["models"].items()},
            "validation_winner":a["selected_model"],"policies":{k:v["test"] for k,v in o["policies"].items()},"replay":replay,
            "calibration":o["calibration"],"shap":o["shap"],"split_counts":o["split_counts"],"cost_assumptions":o["cost_assumptions"]}
        assert int(trends.transactions.sum())==q["retained_rows"] and int(trends.frauds.sum())==q["fraud_rows"]
    out=root/"web/dist/data.json";out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,separators=(",",":"),allow_nan=False));print(out,out.stat().st_size)
if __name__=="__main__":export(Path(__file__).resolve().parents[1])
