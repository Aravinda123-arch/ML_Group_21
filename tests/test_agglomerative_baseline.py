"""Small synthetic fixtures only: test clustering functions, not project results."""
import unittest
import numpy as np
import pandas as pd
from src.train_agglomerative_baseline import fit_hierarchy, assign_nearest, linkage_matrix, metrics, profiles


class AgglomerativeTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0,0,0], [.1,0,.1], [0,.1,0], [8,8,8], [8.1,8,8], [8,8.1,8]])

    def test_hierarchy_and_centroids(self):
        model, labels, centers = fit_hierarchy(self.x, 2)
        self.assertEqual(len(np.unique(labels)), 2)
        self.assertEqual(len(model.children_), len(self.x)-1)
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[0], labels[3])
        self.assertGreater(centers[0,2], centers[1,2])
        np.testing.assert_allclose(centers[0], self.x[labels==0].mean(axis=0))
        tree = linkage_matrix(model, len(self.x))
        self.assertEqual(tree.shape, (5,4))
        self.assertEqual(tree[-1,3], 6)

    def test_proxy_and_ties(self):
        labels, distances = assign_nearest([[1,0,0],[10,0,0]], [[0,0,0],[2,0,0]])
        np.testing.assert_array_equal(labels, [0,1])
        np.testing.assert_allclose(distances, [[1,1],[10,8]])

    def test_metrics_and_undefined_case(self):
        _, labels, _ = fit_hierarchy(self.x, 2)
        result = metrics(self.x, labels)
        self.assertGreater(result["silhouette"], .9)
        self.assertLess(result["davies_bouldin"], .1)
        self.assertIsNone(metrics(self.x, np.zeros(len(self.x)))["silhouette"])

    def test_profiles_and_invalid_input(self):
        frame = pd.DataFrame({"Recency":[1,3,10],"Frequency":[1,3,1],"Monetary":[10,30,5]})
        result = profiles(frame, np.array([0,0,1]), k=3)
        self.assertEqual(result[0]["median_monetary_gbp"],20)
        self.assertIsNone(result[2]["median_monetary_gbp"])
        with self.assertRaises(ValueError):
            fit_hierarchy(self.x, 6)
        with self.assertRaises(ValueError):
            assign_nearest([[1,2]], [[1,2,3]])


if __name__ == "__main__":
    unittest.main()
