"""Compare supervised classifiers, unsupervised Isolation Forest and score fusion.
Reuse the frozen chronological splits. Test scores are retrospective.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import dump,load
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier,IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from src.ingest import FEATURES
from src.banksim import split
from src.train import evaluate,threshold_for_f1

def percentile(reference,values):
    reference=np.asarray(reference)
    if reference.size==0: raise ValueError("empty reference")
    return np.searchsorted(np.sort(reference),values,side="right")/len(reference)

def combine(supervised,anomaly,weight):
    if not 0<=weight<=1: raise ValueError("invalid blend weight")
    return (1-weight)*np.asarray(supervised)+weight*np.asarray(anomaly)

def data_for(name,data,reports):
    if name=="openml":
        frames=[pd.read_csv(data/f"{s}.csv.gz") for s in ("train","validation","test")]
        return frames,FEATURES,"Class",{
            "logistic_baseline":reports/"logistic_balanced.joblib",
            "hist_gradient_baseline":reports/"hist_gradient_boosting.joblib"}
    # Only locally produced feature cache; do not open external pickle files.
    f=pd.read_pickle(data/"banksim_features.pkl")
    p=split(f)
    cols=json.loads((reports/"banksim_benchmark.json").read_text())["models"]["behavioral_history"]["features"]
    return [p[k] for k in ("train","validation","test")],cols,"fraud",{"hist_gradient_baseline":data/"banksim_behavioral_history.joblib"}

def run(name,data,reports):
    frames,cols,label,baseline_paths=data_for(name,data,reports)
    tr,va,te=frames
    xt,xv,xe=[p[cols] for p in frames];yt,yv,ye=[p[label] for p in frames]
    weights=compute_sample_weight("balanced",yt)
    numeric=[c for c in cols if c!="category"]
    prep=ColumnTransformer([("numeric","passthrough",numeric)]+([("category",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["category"])] if "category" in cols else []))
    a,b,c=prep.fit_transform(xt),prep.transform(xv),prep.transform(xe)
    models={
      "xgboost":XGBClassifier(n_estimators=180,max_depth=4,learning_rate=.08,subsample=.85,colsample_bytree=.85,tree_method="hist",n_jobs=2,random_state=42,eval_metric="logloss"),
      "lightgbm":LGBMClassifier(n_estimators=180,num_leaves=31,learning_rate=.08,subsample=.85,subsample_freq=1,colsample_bytree=.85,n_jobs=2,random_state=42,verbosity=-1),
      "random_forest":RandomForestClassifier(n_estimators=60,max_depth=14,max_samples=min(65000,len(yt)),min_samples_leaf=3,n_jobs=2,random_state=42)}
    results={}; val_scores={}; fitted={}
    def add(name,s):
        t=threshold_for_f1(yv,s);val_scores[name]=s
        results[name]={"validation":evaluate(yv,s,t),"threshold":t}
        print(name,"validation AP",round(results[name]["validation"]["average_precision"],5),flush=True)
    for key,path in baseline_paths.items():
        m=load(path);fitted[key]=m; add(key,m.predict_proba(xv)[:,1])
    for key,m in models.items():
        start=time.perf_counter()
        m.fit(a,yt,sample_weight=weights)
        fitted[key]=make_pipeline(prep,m)
        add(key,m.predict_proba(b)[:,1])
        results[key]["fit_seconds"]=time.perf_counter()-start
        dump(fitted[key],data/f"{name}_{key}.joblib")
    supervised_winner=max(val_scores,key=lambda k:results[k]["validation"]["average_precision"])
    iso=IsolationForest(n_estimators=100,max_samples=512,n_jobs=2,random_state=42)
    # No labels used for fitting or subsampling.
    rng=np.random.default_rng(42); idx=rng.choice(len(a),min(60000,len(a)),replace=False)
    iso.fit(a[idx])
    raw_train=-iso.score_samples(a[idx])
    arv=percentile(raw_train,-iso.score_samples(b))
    add("isolation_forest",arv)
    weights_to_try=[.10,.25,.50]
    trials=[]
    for w in weights_to_try:
        s=combine(val_scores[supervised_winner],arv,w)
        t=threshold_for_f1(yv,s);trials.append({"weight":w,"validation":evaluate(yv,s,t)})
    blend=max(trials,key=lambda r:r["validation"]["average_precision"])
    add("hybrid",combine(val_scores[supervised_winner],arv,blend["weight"]))
    winner=max(val_scores,key=lambda k:results[k]["validation"]["average_precision"])
    # Persist all models/config for later backend. Only local model files.
    dump({"preprocessor":prep,"model":iso,"reference":raw_train},data/f"{name}_isolation.joblib")
    (data/f"{name}_advanced_config.json").write_text(json.dumps({"winner":winner,"supervised_winner":supervised_winner,"blend_weight":blend["weight"],"threshold":results[winner]["threshold"],"features":cols},indent=2))
    test_scores={key:m.predict_proba(xe)[:,1] for key,m in fitted.items()}
    art=percentile(raw_train,-iso.score_samples(c))
    test_scores["isolation_forest"]=art
    test_scores["hybrid"]=combine(test_scores[supervised_winner],art,blend["weight"])
    for key,s in test_scores.items():results[key]["test"]=evaluate(ye,s,results[key]["threshold"])
    report={"dataset":name,"selected_model":winner,"selected_supervised":supervised_winner,"selection_metric":"validation AP","hybrid_anomaly_weight":blend["weight"],"hybrid_validation_trials":trials,"models":results,"splits":{k:{"rows":len(v),"frauds":int(v[label].sum())} for k,v in zip(("train","validation","test"),frames)},"test_prevalence":float(ye.mean()),"note":"Test is retrospective, previously inspected. Scores are not calibrated probabilities; anomaly model fit is label-free but thresholds chosen on labeled validation."}
    (reports/f"{name}_advanced.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=["openml","banksim","both"],default="both");p.add_argument("--data",default="data/processed");p.add_argument("--reports",default="reports");a=p.parse_args()
    for name in (["openml","banksim"] if a.dataset=="both" else [a.dataset]):run(name,Path(a.data),Path(a.reports))
