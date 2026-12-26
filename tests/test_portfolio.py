import unittest
import math
import pandas as pd

from app import app, EXAMPLES, metrics, model
from train_model import FEATURES, load_data, build_pipeline
from sklearn.linear_model import LogisticRegression


class DataTests(unittest.TestCase):
    def test_dataset_and_labels(self):
        X, y = load_data()
        self.assertEqual(X.shape, (690, 15))
        self.assertEqual(int(y.sum()), 307)
        self.assertGreater(int(X.isna().sum().sum()), 0)
        self.assertEqual(X.duplicated().sum(), 0)

    def test_metrics(self):
        self.assertEqual(metrics["train_rows"] + metrics["test_rows"], 690)
        self.assertEqual(sum(map(sum, metrics["holdout_selected"]["confusion_matrix"])), 138)
        self.assertIn(metrics["selected_model"], metrics["models"])
        selected = metrics["models"][metrics["selected_model"]]["cv_balanced_accuracy_mean"]
        self.assertEqual(selected, max(x["cv_balanced_accuracy_mean"] for x in metrics["models"].values()))
        for value in metrics["holdout_selected"].values():
            if isinstance(value, float):
                self.assertTrue(0 <= value <= 1 and math.isfinite(value))

    def test_pipeline_handles_missing_and_unseen_category(self):
        X, y = load_data()
        pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(X.iloc[:500], y.iloc[:500])
        demo = pd.DataFrame([EXAMPLES["alpha"]], columns=FEATURES)
        demo.loc[0, "A1"] = "unknown-category"
        demo.loc[0, "A2"] = float("nan")
        self.assertIn(int(pipe.predict(demo)[0]), [0, 1])

    def test_examples_are_not_source_rows(self):
        X, _ = load_data()
        for example in EXAMPLES.values():
            row = pd.DataFrame([example], columns=FEATURES)
            self.assertFalse(X.eq(row.iloc[0]).all(axis=1).any())
            self.assertIn(int(model.predict(row)[0]), [0, 1])


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_dashboard(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"690", response.data)
        self.assertIn(b"138", response.data)
        self.assertIn(b"Never", response.data.replace(b"never", b"Never"))
        self.assertIn(b"Inference sandbox", response.data)

    def test_css(self):
        with self.client.get("/static/style.css") as response:
            self.assertEqual(response.status_code, 200)

    def test_each_demo(self):
        for key in EXAMPLES:
            with self.subTest(example=key):
                response = self.client.post("/predict", data={"example": key})
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"Predicted benchmark label", response.data)
                self.assertIn(b"Inspect encoded inputs", response.data)

    def test_reject_arbitrary_data(self):
        for payload in [{}, {"example":"other"}, {"A1":"a","A2":"50"}]:
            with self.subTest(payload=payload):
                response = self.client.post("/predict", data=payload)
                self.assertEqual(response.status_code, 400)
                self.assertIn(b"Select one of the fictional examples", response.data)


if __name__ == "__main__":
    unittest.main()
