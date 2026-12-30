"""Phase 5: chronological tuning, probability calibration, cost policies and SHAP."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import average_precision_score,brier_score_loss,log_loss
from lightgbm import LGBMClassifier
from src.ingest import FEATURES
from src.banksim import split
from src.train import evaluate,threshold_for_f1

def chronological_partition(frame,col,fraction):
    cut=frame[col].iloc[int(len(frame)*fraction)]
    a,b=frame[frame[col]<cut],frame[frame[col]>=cut]
    if min(len(a),len(b))==0: raise ValueError("empty chronological split")
    return a,b

def logits(p):
    p=np.clip(p,1e-12,1-1e-12)
    return np.log(p/(1-p)).reshape(-1,1)

def calibrated(model,p):
    return model.predict_proba(logits(p))[:,1]

def cost_threshold(y,p,fp_cost=5.,fn_cost=100.):
    """Minimize fixed validation classification costs including review-none.
    Stable tie-breaking favors fewer flagged transactions."""
    y=np.asarray(y,dtype=int);p=np.asarray(p,float)
    if fp_cost<=0 or fn_cost<=0 or len(p)==0 or not np.isfinite(p).all():raise ValueError("invalid policy inputs")
    order=np.argsort(-p,kind="stable"); s=p[order]; y=y[order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp=np.cumsum(y)[ends];fp=ends+1-tp;fn=y.sum()-tp
    costs=np.r_[y.sum()*fn_cost,fp*fp_cost+fn*fn_cost]
    i=int(np.argmin(costs))
    return float(np.nextafter(s[0],np.inf) if i==0 else s[ends[i-1]])

def probability_stats(y,p):
    return {"brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p,labels=[0,1])),"mean_score":float(np.mean(p)),"prevalence":float(np.mean(y)), "average_precision":float(average_precision_score(y,p))}

def reliability(y,p):
    y=np.asarray(y);p=np.asarray(p)
    edges=[0,.001,.005,.01,.05,.1,.25,.5,.75,1.000001]
    rows=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(p>=lo)&(p<hi)
        if mask.any():rows.append({"lower":lo,"upper":min(1,hi),"count":int(mask.sum()),"mean_score":float(p[mask].mean()),"observed_rate":float(y[mask].mean())})
    return rows

def evaluate_policy(y,p,t):
    r=evaluate(y,p,t);r["illustrative_cost_units"]=5*r["fp"]+100*r["fn"];return r

def frames_for(name,data,reports):
    if name=="openml":
        return [pd.read_csv(data/f"{s}.csv.gz") for s in ("train","validation","test")],FEATURES,"Class","Time","Amount"
    f=pd.read_pickle(data/"banksim_features.pkl") # locally generated only
    p=split(f); cols=json.loads((reports/"banksim_benchmark.json").read_text())["models"]["behavioral_history"]["features"]
    return [p[k] for k in ("train","validation","test")],cols,"fraud","step","amount"

def make_model(name,cols,config):
    if name=="openml":
        return make_pipeline(StandardScaler(),LogisticRegression(C=config["C"],class_weight="balanced",max_iter=1500,random_state=42))
    numeric=[c for c in cols if c!="category"]
    pre=ColumnTransformer([("num","passthrough",numeric),("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["category"])])
    model=LGBMClassifier(**config,subsample=.85,subsample_freq=1,colsample_bytree=.85,n_jobs=2,random_state=42,verbosity=-1)
    return make_pipeline(pre,model)

def fit(name,model,frame,cols,label):
    args={} if name=="openml" else {"lgbmclassifier__sample_weight":compute_sample_weight("balanced",frame[label])}
    return model.fit(frame[cols],frame[label],**args)

def explain(name,model,train,test,cols):
    import shap
    sample=test.sample(n=min(1000,len(test)),random_state=42)[cols]
    transformed=model[0].transform(sample)
    if name=="openml":
        bg=model[0].transform(train.sample(n=100,random_state=42)[cols])
        ex=shap.LinearExplainer(model[-1],bg)
        explanation=ex(transformed)
        contributions=np.asarray(explanation.values)
        base=np.asarray(explanation.base_values).reshape(-1)
        raw=model[-1].decision_function(transformed)
        names=cols
        method="SHAP LinearExplainer on standardized features; log-odds before calibration"
    else:
        # LightGBM's native pred_contrib implements TreeSHAP on the raw margin.
        pred=np.asarray(model[-1].booster_.predict(transformed,pred_contrib=True))
        contributions,base=pred[:,:-1],pred[:,-1]
        raw=model[-1].booster_.predict(transformed,raw_score=True)
        names=list(model[0].get_feature_names_out())
        method="LightGBM native TreeSHAP; log-odds before calibration"
    residual=float(np.max(np.abs(np.asarray(raw)-(contributions.sum(axis=1)+base))))
    if residual>1e-5:raise ValueError(f"SHAP additivity failure {residual}")
    imp=np.mean(np.abs(contributions),axis=0)
    return {"method":method,"sample_size":len(sample),"max_additivity_error":residual,"features":[{"feature":str(names[i]),"mean_abs_shap":float(imp[i])} for i in np.argsort(-imp)]}

def run(name,data,reports):
    frames,cols,label,timecol,amount=frames_for(name,data,reports);tr,va,te=frames
    dev,tune=chronological_partition(tr,timecol,.8)
    cal,policy=chronological_partition(va,timecol,.5)
    parts={"fit":dev,"tune":tune,"calibration":cal,"policy":policy,"test":te}
    if any(p[label].nunique()!=2 for p in parts.values()):raise ValueError("Each partition must include both classes")
    configs=[{"C":c} for c in [.01,.1,1.,10.]] if name=="openml" else [
       {"n_estimators":180,"num_leaves":31,"learning_rate":.08},
       {"n_estimators":240,"num_leaves":15,"learning_rate":.05},
       {"n_estimators":240,"num_leaves":31,"learning_rate":.05},
       {"n_estimators":160,"num_leaves":63,"learning_rate":.06}]
    trials=[]
    for config in configs:
        m=fit(name,make_model(name,cols,config),dev,cols,label)
        ap=float(average_precision_score(tune[label],m.predict_proba(tune[cols])[:,1]))
        trials.append({"config":config,"tune_average_precision":ap})
        print(name,config,ap,flush=True)
    best=max(trials,key=lambda x:x["tune_average_precision"])
    model=fit(name,make_model(name,cols,best["config"]),tr,cols,label)
    raw_cal=model.predict_proba(cal[cols])[:,1]
    calibrator=LogisticRegression(C=1e6,max_iter=1000,random_state=42).fit(logits(raw_cal),cal[label])
    raw_policy=model.predict_proba(policy[cols])[:,1];p_policy=calibrated(calibrator,raw_policy)
    thresholds={"default_0_5":.5,"f1":threshold_for_f1(policy[label],p_policy),"cost":cost_threshold(policy[label],p_policy)}
    # No test labels used before all selections are fixed.
    raw_test=model.predict_proba(te[cols])[:,1];p_test=calibrated(calibrator,raw_test)
    report={"dataset":name,"trial_results":trials,"selected_config":best["config"],"split_counts":{k:{"rows":len(p),"frauds":int(p[label].sum()),"first":float(p[timecol].min()),"last":float(p[timecol].max())} for k,p in parts.items()},
            "calibrator":{"method":"Platt logistic on clipped raw logit","coefficient":float(calibrator.coef_[0,0]),"intercept":float(calibrator.intercept_[0])},
            "calibration":{"test_raw":probability_stats(te[label],raw_test),"test_calibrated":probability_stats(te[label],p_test),"raw_reliability":reliability(te[label],raw_test),"calibrated_reliability":reliability(te[label],p_test)},
            "cost_assumptions":{"false_positive":5,"false_negative":100,"unit":"illustrative units, not actual losses"},
            "policies":{k:{"threshold":t,"validation":evaluate_policy(policy[label],p_policy,t),"test":evaluate_policy(te[label],p_test,t)} for k,t in thresholds.items()},
            "shap":explain(name,model,tr,te,cols),
            "note":"Retrospective test set; thresholds and calibration based only on earlier partitions; simulated costs not real financial losses."}
    # Cohort error analysis: four training-based amount ranges; no row-level records exported.
    edges=np.unique(np.r_[-np.inf,tr[amount].quantile([.25,.5,.75]).to_numpy(),np.inf])
    cohorts=pd.cut(te[amount],edges,include_lowest=True)
    pred=p_test>=thresholds["cost"]; errors=pd.DataFrame({"cohort":cohorts,"fraud":te[label],"fp":(pred&(te[label]==0)).astype(int),"fn":((~pred)&(te[label]==1)).astype(int)})
    report["amount_error_analysis"]=[{"cohort":str(k),"rows":len(g),"frauds":int(g.fraud.sum()),"false_positives":int(g.fp.sum()),"false_negatives":int(g.fn.sum())} for k,g in errors.groupby("cohort",observed=True)]
    dump({"model":model,"calibrator":calibrator,"features":cols,"thresholds":thresholds,"dataset":name},data/f"{name}_optimized.joblib")
    (reports/f"{name}_optimized.json").write_text(json.dumps(report,indent=2))
    print(name,"test calibration",report["calibration"]["test_raw"],report["calibration"]["test_calibrated"],"policy cost",report["policies"]["cost"]["test"],flush=True)
    return report
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--dataset",choices=["openml","banksim","both"],default="both");a.add_argument("--data",default="data/processed");a.add_argument("--reports",default="reports");p=a.parse_args()
    for n in (["openml","banksim"] if p.dataset=="both" else [p.dataset]):run(n,Path(p.data),Path(p.reports))
