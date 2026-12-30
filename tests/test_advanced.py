import unittest
import numpy as np
from src.advanced import percentile,combine
class AdvancedTests(unittest.TestCase):
    def test_percentile(self):
        np.testing.assert_allclose(percentile([1,2,3],[0,1,2.5,4]),[0,1/3,2/3,1])
    def test_blend(self):
        np.testing.assert_allclose(combine([.2,.8],[.6,.4],.25),[.3,.7])
    def test_weight_rejected(self):
        with self.assertRaises(ValueError): combine([0],[1],1.1)
