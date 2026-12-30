"""Baseline benchmark; operating threshold selected on validation only."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve,confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from joblib import dump
from src.ingest import FEATURES

def threshold_for_f1(y,s):
    p,r,t=precision_recall_curve(y,s)
    f=np.divide(2*p[:-1]*r[:-1],p[:-1]+r[:-1],out=np.zeros_like(t),where=(p[:-1]+r[:-1])>0)
    return float(t[np.argmax(f)])

def evaluate(y,s,threshold):
    tn,fp,fn,tp=map(int,confusion_matrix(y,s>=threshold,labels=[0,1]).ravel())
    return {"average_precision":float(average_precision_score(y,s)),"roc_auc":float(roc_auc_score(y,s)),"precision":tp/max(tp+fp,1),"recall":tp/max(tp+fn,1),"f1":2*tp/max(2*tp+fp+fn,1),"tp":tp,"fp":fp,"tn":tn,"fn":fn,"review_rate":(tp+fp)/len(y)}

def run(data,output):
    data,out=Path(data),Path(output);out.mkdir(parents=True,exist_ok=True)
    train,val,test=(pd.read_csv(data/f"{s}.csv.gz") for s in ("train","validation","test"))
    x,y=train[FEATURES],train.Class
    models={"logistic_balanced":make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=1000,random_state=42)), "hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.08,random_state=42)}
    results={}
    for name,model in models.items():
        kwargs={"sample_weight":compute_sample_weight("balanced",y)} if name=="hist_gradient_boosting" else {}
        model.fit(x,y,**kwargs)
        s=model.predict_proba(val[FEATURES])[:,1]; t=threshold_for_f1(val.Class,s)
        results[name]={"validation":evaluate(val.Class,s,t),"threshold":t}
        dump(model,out/f"{name}.joblib")
    winner=max(results,key=lambda name:results[name]["validation"]["average_precision"])
    # Only after the selection step, report held-out performance.
    for name,model in models.items():
        s=model.predict_proba(test[FEATURES])[:,1]
        results[name]["test"]=evaluate(test.Class,s,results[name]["threshold"])
    report={"selected_model":winner,"selection_metric":"validation average precision","test_prevalence":float(test.Class.mean()),"models":results,"note":"Scores from class-weighted models are not calibrated probabilities."}
    (out/"benchmark.json").write_text(json.dumps(report,indent=2))
    return report
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/processed");p.add_argument("--output",default="reports");a=p.parse_args();print(json.dumps(run(a.data,a.output),indent=2))
