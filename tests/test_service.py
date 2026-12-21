import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.main import app
from pipeline.quality_gate import quality_gate

class TestAPI(unittest.TestCase):

    def setUp(self):
        self.model = Mock()
        self.model.predict.return_value = ["interface"]
        release = {"version": "2", "run_id": "test"}

        self.enterContext(patch("app.main.load_model", return_value=(self.model, release)))
        self.client = self.enterContext(TestClient(app))

    def test_health_and_version(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        self.assertEqual(self.client.get("/version").json()["version"], "2")

    def test_predict(self):
        text = "На кнопке обрезан текст"
        response = self.client.post("/predict", json={"text": text})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["label"], "interface")
        self.model.predict.assert_called_once_with([text])

    def test_invalid_input(self):
        response = self.client.post("/predict", json={"text": "   "})
        self.assertEqual(response.status_code, 422)
        self.model.predict.assert_not_called()

class TestQualityGate(unittest.TestCase):

    def test_threshold(self):
        metrics = {
            "macro_f1": 0.60,
            "valid_acceptance_rate": 1,
            "invalid_rejection_rate": 1
        }
        self.assertTrue(quality_gate(metrics))

        metrics["macro_f1"] = 0.59
        self.assertFalse(quality_gate(metrics))