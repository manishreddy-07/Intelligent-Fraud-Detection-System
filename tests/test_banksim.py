import unittest
import pandas as pd
from pandas.testing import assert_frame_equal
from src.banksim import features

class HistoryTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({"step":[0,0,1,8,31],"customer":["a"]*5,"merchant":["b"]*5,"category":["food"]*5,"amount":[10.,20.,30.,40.,50.],"fraud":[0,1,0,1,0]})
    def test_strict_prior_day(self):
        f=features(self.fixture())
        self.assertEqual(f.customer_prior_count.tolist(),[0,0,2,3,4])
        self.assertEqual(f.customer_count_7d.tolist(),[0,0,2,1,0])
        self.assertEqual(f.customer_mean_7d.tolist(),[0,0,15,30,0])
        self.assertEqual(f.new_pair.tolist(),[1,1,0,0,0])
    def test_prefix_invariance(self):
        d=self.fixture()
        assert_frame_equal(features(d).iloc[:3].reset_index(drop=True),features(d.iloc[:3]).reset_index(drop=True))
    def test_no_label_dependency(self):
        d=self.fixture();p=features(d).drop(columns="fraud")
        d.fraud=1-d.fraud
        assert_frame_equal(p,features(d).drop(columns="fraud"))
