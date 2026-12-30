import os,unittest
import numpy as np
import pandas as pd
from backend.service import validate_features,probabilities

class FeatureValidationTests(unittest.TestCase):
    def test_missing_features(self):
        with self.assertRaises(ValueError):validate_features({"features":["Amount"],"dataset":"openml"},{})
    def test_bad_numeric(self):
        for x in (True,float("inf"),-1,"1"):
            with self.assertRaises(ValueError):validate_features({"features":["Amount"],"dataset":"openml"},{"Amount":x})
    def test_valid_numeric(self):
        self.assertEqual(validate_features({"features":["Amount"],"dataset":"openml"},{"Amount":12}).iloc[0,0],12)

@unittest.skipUnless(os.environ.get("FRAUD_INTEGRATION"),"requires migrated PostgreSQL and local models")
class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from backend.api import app
        cls.client=TestClient(app)
    def test_health(self):
        self.assertEqual(self.client.get("/health").json()["status"],"ok")
    def test_summary(self):
        response=self.client.get("/api/summary");self.assertEqual(response.status_code,200)
        self.assertEqual(sum(x["transactions"] for x in response.json()),878369)
    def test_trends(self):
        for name,total in [("openml",283726),("banksim",594643)]:
            r=self.client.get(f"/api/trends/{name}");self.assertEqual(r.status_code,200);self.assertEqual(sum(x["transactions"] for x in r.json()),total)
    def test_metrics_and_benchmark(self):
        for name in ("openml","banksim"):
            self.assertEqual(self.client.get(f"/api/metrics/{name}").status_code,200)
            self.assertEqual(self.client.get(f"/api/benchmark/{name}").status_code,200)
    def test_replay_inference(self):
        for name in ("openml","banksim"):
            rows=self.client.get(f"/api/replay/{name}?limit=5").json()
            self.assertEqual(len(rows),5)
            for row in rows:
                for policy in ("cost","f1","default_0_5"):
                    out=self.client.get(f"/api/replay/{name}/{row['transaction_id']}?policy={policy}")
                    self.assertEqual(out.status_code,200);p=out.json()
                    self.assertAlmostEqual(p["stored_score"],p["estimated_fraud_probability"],places=10)
    def test_score_validation(self):
        self.assertEqual(self.client.post("/api/score/openml",json={"features":{}}).status_code,422)
        self.assertEqual(self.client.post("/api/score/openml",json={"features":{"Amount":True}}).status_code,422)
        self.assertEqual(self.client.get("/api/replay/openml?limit=999").status_code,422)
        self.assertEqual(self.client.get("/api/replay/unknown").status_code,422)
        self.assertEqual(self.client.get("/api/replay/openml/0").status_code,404)
    def test_score_api(self):
        from backend.service import bundle
        from backend.api import query
        for name in ("openml","banksim"):
            row=query("SELECT features,calibrated_score FROM fraud.replay WHERE dataset=%s ORDER BY transaction_id LIMIT 1",(name,))[0]
            r=self.client.post(f"/api/score/{name}",json={"features":row["features"]})
            self.assertEqual(r.status_code,200)
            self.assertAlmostEqual(r.json()["estimated_fraud_probability"],row["calibrated_score"],places=10)
    def test_reader_cannot_write(self):
        import psycopg
        with psycopg.connect(os.environ["FRAUD_READER_DSN"]) as con:
            with self.assertRaises(psycopg.errors.InsufficientPrivilege):
                con.execute("DELETE FROM fraud.replay WHERE false")
