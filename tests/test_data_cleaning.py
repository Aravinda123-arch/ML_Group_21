"""Small synthetic fixtures test code logic only; never train on these rows."""
import unittest

import pandas as pd

from src.clean_data import COLUMNS, classify, period_labels


class CleaningRuleTests(unittest.TestCase):
    def setUp(self):
        self.base = ["123456", "A1", "Item", "2", "2010-01-01T10:00:00", "3.25", "90", "UK"]

    def row(self, **kwargs):
        return [kwargs.get(col, value) for col, value in zip(COLUMNS, self.base)]

    def test_priority_and_missing_description(self):
        rows = [self.base, self.base.copy(),
                self.row(Invoice="C123", Quantity="-1", **{"Customer ID": ""}),
                self.row(Invoice="c456", Quantity="-1"),
                self.row(Invoice="789", Quantity="-1"),
                self.row(Invoice="790", Price="0"),
                self.row(Invoice="791", Description=""),
                self.row(Invoice="792", Quantity="100000")]
        reason, counts, _ = classify(pd.DataFrame(rows, columns=COLUMNS))
        self.assertEqual(reason.tolist(),
                         ["eligible_purchase", "exact_duplicate", "missing_customer_id",
                          "cancellation_invoice", "nonpositive_quantity",
                          "nonpositive_price", "eligible_purchase", "eligible_purchase"])
        self.assertEqual(counts["cancellation_invoice"], 2)
        self.assertEqual(counts["nonpositive_quantity"], 3)

    def test_invalid_values(self):
        rows = [self.row(Invoice=""), self.row(InvoiceDate="bad"),
                self.row(Quantity="1.5"), self.row(Quantity="inf"),
                self.row(Price="nan"), self.row(Price="-5"),
                self.row(Quantity="0"), self.row(**{"Customer ID": " "})]
        reasons, _, _ = classify(pd.DataFrame(rows, columns=COLUMNS))
        self.assertEqual(reasons.tolist(),
                         ["missing_invoice", "invalid_invoice_date", "invalid_quantity",
                          "invalid_quantity", "invalid_price", "nonpositive_price",
                          "nonpositive_quantity", "missing_customer_id"])

    def test_exact_date_boundaries(self):
        dates = pd.Series(pd.to_datetime(["2010-11-30 23:59:59", "2010-12-01 00:00:00",
                                          "2011-05-31 23:59:59", "2011-06-01 00:00:00"]))
        self.assertEqual(period_labels(dates).tolist(),
                         ["train", "validation", "validation", "test"])

    def test_invalid_split_date_rejected(self):
        with self.assertRaises(ValueError):
            period_labels(pd.Series([pd.NaT]))


if __name__ == "__main__":
    unittest.main()
