"""Locally hosted research inference, using only trusted generated model bundles."""
from functools import lru_cache
from pathlib import Path
import math
import os
import numpy as np
import pandas as pd
from joblib import load

ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get("FRAUD_DATA_DIR",ROOT/"data/processed"))
REPORTS=Path(os.environ.get("FRAUD_REPORT_DIR",ROOT/"reports"))
DATASETS=("openml","banksim")
POLICIES=("cost","f1","default_0_5")

@lru_cache(maxsize=2)
def bundle(dataset):
    if dataset not in DATASETS: raise ValueError("Unknown dataset")
    b=load(DATA/f"{dataset}_optimized.joblib")
    if b["dataset"]!=dataset:raise ValueError("Model dataset mismatch")
    return b

def probabilities(b,frame):
    raw=b["model"].predict_proba(frame[b["features"]])[:,1]
    raw=np.clip(raw,1e-12,1-1e-12)
    p=b["calibrator"].predict_proba(np.log(raw/(1-raw)).reshape(-1,1))[:,1]
    return p

def validate_features(b,features):
    if set(features)!=set(b["features"]): raise ValueError("Feature names must exactly match the model schema")
    for k,v in features.items():
        if k=="category":
            if not isinstance(v,str) or not v or len(v)>100:raise ValueError("category must be a nonempty string")
            valid=b["model"][0].named_transformers_["cat"].categories_[0]
            if v not in valid:raise ValueError("category is outside the training vocabulary")
        else:
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v)>1e12:raise ValueError("Numeric features must be finite numbers")
            if (b["dataset"]=="banksim" or k=="Amount") and v<0:raise ValueError("Amount and history features must be nonnegative")
            if ("count" in k or k=="new_pair") and int(v)!=v:raise ValueError("Count features must be integers")
            if k=="new_pair" and v not in (0,1):raise ValueError("new_pair must be binary")
    return pd.DataFrame([features],columns=b["features"])

def score(dataset,features,policy):
    if policy not in POLICIES:raise ValueError("Unknown policy")
    b=bundle(dataset);frame=validate_features(b,features)
    p=float(probabilities(b,frame)[0])
    return {"dataset":dataset,"policy":policy,"estimated_fraud_probability":p,"review":bool(p>=b["thresholds"][policy]),"scope":"historical research model; not a production authorization decision"}
