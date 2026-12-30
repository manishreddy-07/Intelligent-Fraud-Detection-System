import unittest
import numpy as np
import pandas as pd
from src.optimize import cost_threshold,chronological_partition,logits,reliability
class OptimizeTests(unittest.TestCase):
    def test_cost_matches_brute_force(self):
        y=np.array([1,0,1,0,0]);s=np.array([.8,.7,.7,.1,.05])
        t=cost_threshold(y,s,5,100)
        cost=lambda x:5*np.sum((s>=x)&(y==0))+100*np.sum((s<x)&(y==1))
        self.assertEqual(cost(t),min(cost(v) for v in [*s,1.]))
    def test_review_none(self):
        self.assertGreater(cost_threshold([0,0],[.5,.7]),.7)
    def test_time_ties(self):
        d=pd.DataFrame({"time":[0,1,1,2]});a,b=chronological_partition(d,"time",.5)
        self.assertLess(a.time.max(),b.time.min())
    def test_calibration_bins(self):
        self.assertEqual(sum(x["count"] for x in reliability([0,1,1],[0,.5,1.])),3)
    def test_logit_finite(self):
        self.assertTrue(np.isfinite(logits([0,1])).all())
