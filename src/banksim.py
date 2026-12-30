"""BankSim: daily point-in-time features and a controlled ablation experiment."""
import argparse, hashlib, json, sqlite3, zipfile
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from joblib import dump
from src.train import evaluate, threshold_for_f1

SOURCE="https://www.kaggle.com/api/v1/datasets/download/ealaxi/banksim1"
EXPECTED_SHA="e37006f76d993bfaec3a02d717b4f0bdc1ebfa5d36449e91fb7c07e225278377"
BASE=["amount","category"]
WINDOWS=(7,30)

def download(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    archive=path.with_suffix(".zip")
    urlretrieve(SOURCE,archive)
    with zipfile.ZipFile(archive) as z:
        path.write_bytes(z.read("bs140513_032310.csv"))
    return path

def clean(path):
    df=pd.read_csv(path, usecols=["step","customer","merchant","category","amount","fraud"])
    for c in ["customer","merchant","category"]:
        df[c]=df[c].astype("string").str.strip("'").str.strip()
    nums=df[["step","amount","fraud"]].apply(pd.to_numeric,errors="coerce")
    df[nums.columns]=nums
    valid=(np.isfinite(nums).all(axis=1)&df.fraud.isin([0,1])&(df.amount>=0)&(df.step>=0)&(df.step%1==0)&df[["customer","merchant","category"]].notna().all(axis=1)&df[["customer","merchant","category"]].ne("").all(axis=1))
    out=df.loc[valid].copy()
    # No transaction ID or intraday timestamp; identical rows may be real repeat payments.
    out["step"]=out.step.astype(int);out["fraud"]=out.fraud.astype(int)
    out=out.sort_values("step",kind="stable").reset_index(drop=True)
    report={"raw_rows":len(df),"invalid_rows":int((~valid).sum()),"retained_rows":len(out),"fraud_rows":int(out.fraud.sum()),"fraud_rate":float(out.fraud.mean()),"customers":int(out.customer.nunique()),"merchants":int(out.merchant.nunique()),"categories":int(out.category.nunique()),"days":int(out.step.nunique()),"ambiguous_duplicate_rows_retained":int(out.duplicated().sum())}
    with open(path,"rb") as f: report["sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    return out,report

def history(df,keys,prefix,windows=WINDOWS):
    daily=df.groupby(keys+["step"],sort=True,observed=True).amount.agg(n="size",total="sum").reset_index()
    for w in windows:
        daily[f"{prefix}_count_{w}d"]=0
        daily[f"{prefix}_mean_{w}d"]=0.
    daily[f"{prefix}_prior_count"]=0
    for _,g in daily.groupby(keys,sort=False,observed=True):
        days=g.step.to_numpy(); n=np.r_[0,np.cumsum(g.n.to_numpy())]; s=np.r_[0.,np.cumsum(g.total.to_numpy())]
        right=np.arange(len(g)); daily.loc[g.index,f"{prefix}_prior_count"]=n[right]
        for w in windows:
            left=np.searchsorted(days,days-w,side="left")
            count=n[right]-n[left]; sums=s[right]-s[left]
            daily.loc[g.index,f"{prefix}_count_{w}d"]=count
            daily.loc[g.index,f"{prefix}_mean_{w}d"]=np.divide(sums,count,out=np.zeros_like(sums),where=count>0)
    return daily.drop(columns=["n","total"])

def features(df):
    out=df.copy()
    for keys,prefix in [(["customer"],"customer"),(["merchant"],"merchant"),(["customer","merchant"],"pair")]:
        h=history(df,keys,prefix,windows=() if prefix=="pair" else WINDOWS)
        out=out.merge(h,on=keys+["step"],how="left",validate="many_to_one",sort=False)
    out["customer_amount_relative"]=out.amount/(out.customer_mean_30d+1.)
    out["new_pair"]=(out.pair_prior_count==0).astype(int)
    return out

def split(df):
    # Freeze calendar-day cutoffs ahead of training.
    parts={"train":df[df.step<108],"validation":df[(df.step>=108)&(df.step<144)],"test":df[df.step>=144]}
    if any(p.empty or p.fraud.nunique()!=2 for p in parts.values()): raise ValueError("Missing split or class")
    return parts

def run(path, output, processed):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    proc=Path(processed);proc.mkdir(parents=True,exist_ok=True)
    df,quality=clean(path)
    print("Data quality:",quality,flush=True)
    f=features(df); parts=split(f)
    quality["splits"]={k:{"rows":len(p),"frauds":int(p.fraud.sum()),"first_day":int(p.step.min()),"last_day":int(p.step.max())} for k,p in parts.items()}
    quality["source"]="BankSim published synthetic dataset, Kaggle ealaxi/banksim1"
    quality["expected_source_match"]=quality["sha256"]==EXPECTED_SHA
    (out/"banksim_quality.json").write_text(json.dumps(quality,indent=2))
    agg=df.groupby(["step","category"]).agg(transactions=("fraud","size"),frauds=("fraud","sum"),total_amount=("amount","sum")).reset_index()
    with sqlite3.connect(proc/"banksim.sqlite") as con:
        agg.to_sql("daily_category_summary",con,index=False,if_exists="replace")
        assert con.execute("select sum(transactions),sum(frauds) from daily_category_summary").fetchone()==(len(df),int(df.fraud.sum()))
    agg.to_csv(out/"banksim_daily_category.csv",index=False)
    # store features locally for later phases, not part of public package
    f.to_pickle(proc/"banksim_features.pkl") # locally generated, never load third-party pickle
    numeric=[c for c in f.columns if c not in ["step","customer","merchant","category","fraud"]]
    configs={"amount_category":["amount"],"behavioral_history":numeric}
    models={};results={}
    tr,va,te=(parts[k] for k in ["train","validation","test"])
    weights=compute_sample_weight("balanced",tr.fraud)
    for name,cols in configs.items():
        columns=cols+["category"]
        transform=ColumnTransformer([("num","passthrough",cols),("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["category"])])
        model=make_pipeline(transform,HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.08,random_state=42))
        model.fit(tr[columns],tr.fraud,histgradientboostingclassifier__sample_weight=weights)
        vs=model.predict_proba(va[columns])[:,1];t=threshold_for_f1(va.fraud,vs)
        results[name]={"features":columns,"validation":evaluate(va.fraud,vs,t),"threshold":t}
        models[name]=model
        dump(model,proc/f"banksim_{name}.joblib")
        print("Validation",name,results[name]["validation"],flush=True)
    winner=max(results,key=lambda k:results[k]["validation"]["average_precision"])
    for name,model in models.items():
        r=results[name];s=model.predict_proba(te[r["features"]])[:,1]
        r["test"]=evaluate(te.fraud,s,r["threshold"])
    report={"selected_model":winner,"selection_metric":"validation average precision","test_prevalence":float(te.fraud.mean()),"models":results,"note":"Synthetic benchmark only; class-weighted scores are not calibrated probabilities."}
    (out/"banksim_benchmark.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    return report

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--input",default="data/raw/banksim_source.csv");a.add_argument("--download",action="store_true");a.add_argument("--output",default="reports");a.add_argument("--processed",default="data/processed");args=a.parse_args()
    if args.download: download(args.input)
    run(args.input,args.output,args.processed)
