"""Synthetic unit-test fixtures only; these rows are not used in training."""
import unittest
import numpy as np
import pandas as pd
from src.build_rfm_features import CUSTOMER, FEATURES, make_rfm, fit_preprocessing, transform_rfm


class RFMTests(unittest.TestCase):
    def test_window_and_distinct_invoice_aggregation(self):
        tx = pd.DataFrame([
            ["a", "I1", "2010-06-01T00:00:00", "2", "3.50"],
            ["a", "I1", "2010-06-01T00:00:00", "1", "2.00"],
            ["a", "I2", "2010-11-30T23:59:59", "1", "4.00"],
            ["b", "I3", "2010-06-03T12:00:00", "3", "2.00"],
            ["a", "I4", "2010-12-01T00:00:00", "100", "100"],
            ["c", "I5", "2010-05-31T23:59:59", "1", "1"],
        ], columns=[CUSTOMER, "Invoice", "InvoiceDate", "Quantity", "Price"])
        result, count = make_rfm(tx, "2010-06-01", "2010-12-01")
        self.assertEqual(count, 4)
        self.assertEqual(result[CUSTOMER].tolist(), ["a", "b"])
        self.assertEqual(result.loc[0, "Recency"], 1)
        self.assertEqual(result.loc[0, "Frequency"], 2)
        self.assertAlmostEqual(result.loc[0, "Monetary"], 13.0)

    def test_train_fit_and_future_transform(self):
        train = pd.DataFrame([["a", 1, 2, 20], ["b", 8, 4, 50], ["c", 16, 9, 200]],
                             columns=[CUSTOMER] + FEATURES)
        params = fit_preprocessing(train)
        self.assertEqual(params["retained_features"], FEATURES)
        scaled = transform_rfm(train, params)
        np.testing.assert_allclose(scaled.iloc[:, 1:].mean(), 0, atol=1e-10)
        np.testing.assert_allclose(scaled.iloc[:, 1:].std(ddof=0), 1, atol=1e-10)
        future = pd.DataFrame([["z", 150, 1000, 1e6]], columns=[CUSTOMER] + FEATURES)
        results = transform_rfm(future, params)
        expected = (np.log1p(future[FEATURES].to_numpy(float)) -
                    np.array(params["training_scaler_mean"])) / np.array(params["training_scaler_scale"])
        np.testing.assert_allclose(results.iloc[:, 1:], expected)
        self.assertNotIn(CUSTOMER, params["retained_features"])

    def test_constant_feature_filtered(self):
        train = pd.DataFrame([["a", 1, 1, 20], ["b", 1, 4, 50], ["c", 1, 9, 200]],
                             columns=[CUSTOMER] + FEATURES)
        self.assertEqual(fit_preprocessing(train)["retained_features"], ["Frequency", "Monetary"])

    def test_invalid_purchase_rejected(self):
        tx = pd.DataFrame([["a", "I1", "2010-06-03T12:00:00", "-1", "2"]],
                          columns=[CUSTOMER, "Invoice", "InvoiceDate", "Quantity", "Price"])
        with self.assertRaises(ValueError):
            make_rfm(tx, "2010-06-01", "2010-12-01")


if __name__ == "__main__":
    unittest.main()
