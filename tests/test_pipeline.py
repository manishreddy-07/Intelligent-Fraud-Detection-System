import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from src.ingest import COLS,clean,split,load
from src.train import threshold_for_f1,evaluate

class PipelineTests(unittest.TestCase):
    def fixture(self):
        a=np.zeros((100,len(COLS))); a[:,0]=np.arange(100)//2;a[:,1]=np.arange(100);a[:,-2]=1;a[:,-1]=np.arange(100)%2
        return pd.DataFrame(a,columns=COLS)
    def test_arff_class_quotes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"tiny.arff"
            p.write_text("@relation tiny\n@data\n"+",".join(["0"]*30+["'1'"])+"\n")
            self.assertEqual(load(p).Class.iloc[0],1)
    def test_clean(self):
        a=self.fixture(); bad=a.iloc[[0]].copy();bad.Amount=-1
        clean_df,r=clean(pd.concat([a,a.iloc[[0]],bad]))
        self.assertEqual((len(clean_df),r["invalid_rows"],r["exact_duplicate_rows"]),(100,1,1))
    def test_chronological(self):
        p=split(self.fixture())
        self.assertLess(p["train"].Time.max(),p["validation"].Time.min())
        self.assertLess(p["validation"].Time.max(),p["test"].Time.min())
    def test_threshold(self):
        y=[0,0,1,1];s=np.array([.1,.2,.8,.9]);t=threshold_for_f1(y,s)
        self.assertEqual(evaluate(y,s,t)["f1"],1)
    def test_confusion(self):
        r=evaluate([0,0,1,1],np.array([.1,.7,.2,.9]),.5)
        self.assertEqual((r["tp"],r["fp"],r["tn"],r["fn"]),(1,1,1,1))
