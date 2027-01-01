"""Verify artifacts, fitted hierarchy partition, proxy assignments and metrics."""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score, davies_bouldin_score

from train_agglomerative_baseline import (load_inputs, read_json, sha256, write_json, CUSTOMER,
                                          FEATURES, SCALED, N_CLUSTERS, MODEL, BASELINE_REPORT,
                                          ASSIGNMENTS, FIGURES, PLOTS, REPORTS, RFM_REPORT, PARAMETERS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    tables, _, hashes = load_inputs()
    report = read_json(BASELINE_REPORT)
    artifact = read_json(MODEL)
    require(report["model_sha256"] == sha256(MODEL)
            and report["input_sha256"] == hashes
            and report["rfm_report_sha256"] == sha256(RFM_REPORT)
            and report["parameters_sha256"] == sha256(PARAMETERS), "Report hash mismatch.")
    require(artifact["training_partition"] == report["fit_partition"] == "train"
            and report["test_loaded"] is False
            and report["baseline_configuration"] == {"n_clusters": N_CLUSTERS, "linkage": "ward", "metric": "euclidean"}
            and artifact["n_clusters"] == N_CLUSTERS and artifact["linkage"] == "ward"
            and artifact["metric"] == "euclidean" and artifact["training_features"] == SCALED
            and artifact["parameters_sha256"] == sha256(PARAMETERS)
            and artifact["rfm_train_scaled_sha256"] == hashes["rfm_train_scaled.csv"],
            "Model settings or input provenance mismatch.")
    train_raw, train_x = tables["train"]
    independently_fitted = AgglomerativeClustering(n_clusters=N_CLUSTERS, linkage="ward", metric="euclidean").fit_predict(train_x)
    centers = np.asarray(artifact["training_centroids"])
    labels_seen = {}
    for name, (raw, x) in tables.items():
        path = ASSIGNMENTS / f"agglomerative_{name}_assignments.csv"
        require(path.is_file() and sha256(path) == report["assignment_sha256"][path.name],
                f"Assignment file missing or changed: {name}")
        frame = pd.read_csv(path, dtype={CUSTOMER: str}, keep_default_na=False)
        require(list(frame.columns) == [CUSTOMER, "Cluster", "DistanceToAssignedCentroid"]
                and frame[CUSTOMER].tolist() == raw[CUSTOMER].tolist()
                and frame[CUSTOMER].is_unique, "Customer alignment mismatch.")
        labels = frame["Cluster"].to_numpy()
        require(np.issubdtype(labels.dtype, np.integer) and np.isin(labels, np.arange(N_CLUSTERS)).all(),
                "Invalid labels.")
        distances = np.sqrt(((x[:, None, :] - centers[None, :, :])**2).sum(axis=2))
        if name == "train":
            require(adjusted_rand_score(independently_fitted, labels) == 1.0,
                    "Saved training assignments do not reproduce Ward partition.")
            expected_centers = np.stack([x[labels == c].mean(axis=0) for c in range(N_CLUSTERS)])
            np.testing.assert_allclose(centers, expected_centers, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(report["train_nearest_centroid_agreement"], np.mean(np.argmin(distances, axis=1) == labels))
        else:
            np.testing.assert_array_equal(labels, np.argmin(distances, axis=1))
        np.testing.assert_allclose(frame["DistanceToAssignedCentroid"],
                                   distances[np.arange(len(labels)), labels], rtol=1e-9, atol=1e-9)
        metrics = report["train_metrics" if name == "train" else "validation_proxy_metrics"]
        require(metrics["occupied_clusters"] == len(np.unique(labels)), "Cluster count mismatch.")
        if 2 <= len(np.unique(labels)) < len(x):
            np.testing.assert_allclose(metrics["silhouette"], silhouette_score(x, labels), rtol=1e-9)
            np.testing.assert_allclose(metrics["davies_bouldin"], davies_bouldin_score(x, labels), rtol=1e-9)
        else:
            require(metrics["silhouette"] is None and metrics["davies_bouldin"] is None, "Undefined metric expected.")
        prof = report["train_profiles" if name == "train" else "validation_profiles"]
        require(len(prof) == N_CLUSTERS, "Profile count mismatch.")
        for c, entry in enumerate(prof):
            rows = raw.loc[labels == c, FEATURES]
            require(entry["cluster"] == c and entry["customers"] == len(rows), "Cluster profile count mismatch.")
            np.testing.assert_allclose(entry["share_pct"], 100*len(rows)/len(raw))
            if len(rows):
                np.testing.assert_allclose([entry["median_recency_days"], entry["median_frequency"],
                                            entry["median_monetary_gbp"]], rows.median().to_numpy())
        require(report[f"{name}_customers"] == len(raw), "Customer count mismatch.")
        labels_seen[name] = len(raw)
        print(f"{name.capitalize()} assignments, metrics and profiles: {len(raw):,} customers | PASSED")
    for name in PLOTS:
        path = FIGURES/name
        require(path.is_file() and sha256(path) == report["figure_sha256"][name], f"Missing or changed figure: {name}")
        with path.open("rb") as file:
            require(file.read(8) == b"\x89PNG\r\n\x1a\n", "Invalid PNG.")
    write_json({"status": "PASSED", "baseline_report_sha256": sha256(BASELINE_REPORT),
                "training_partition_reproduced": True, "validation_proxy_verified": True,
                "metrics_and_profiles_verified": True, "plots_verified": len(PLOTS),
                "test_loaded": False, "customer_counts": labels_seen},
               REPORTS / "Phase4_Agglomerative_Verification.json")
    print("Ward hierarchy reproduced | Validation proxy verified")
    print("All five figures verified | Test partition not loaded")
    print("AGGLOMERATIVE BASELINE VERIFICATION PASSED")


if __name__ == "__main__":
    main()
