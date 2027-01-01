"""ShopSense Phase 4 Task 1: fixed Ward baseline and holdout assignment.

Fit the hierarchy on training customers only. AgglomerativeClustering does
not implement predict; held-out profiles use a nearest-training-centroid
proxy, not a second hierarchical fit. The test partition is not loaded.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score

if __package__:
    from .build_rfm_features import (ROOT, PROCESSED, REPORTS, CUSTOMER, FEATURES,
                                     RFM_DIR, RFM_REPORT, PARAMETERS, sha256, write_csv, write_json)
else:
    from build_rfm_features import (ROOT, PROCESSED, REPORTS, CUSTOMER, FEATURES,
                                    RFM_DIR, RFM_REPORT, PARAMETERS, sha256, write_csv, write_json)

N_CLUSTERS = 4
SCALED = [f + "_log_scaled" for f in FEATURES]
PHASE3_VERIFY = REPORTS / "Phase3_Verification.json"
MODEL = ROOT / "models" / "agglomerative_baseline.json"
BASELINE_REPORT = REPORTS / "Phase4_Agglomerative_Baseline.json"
FIGURES = REPORTS / "figures" / "agglomerative_baseline"
ASSIGNMENTS = PROCESSED / "clustering"
PLOTS = ["01_ward_dendrogram.png", "02_cluster_sizes.png",
         "03_training_pca_clusters.png", "04_training_silhouette.png",
         "05_training_cluster_profiles.png"]
PARTITIONS = ("train", "validation")
COLORS = ["#087F8C", "#D97706", "#5366B8", "#B24C63"]


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required input missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_inputs():
    """Read only train and validation, check Phase 3 report and file hashes."""
    report = read_json(RFM_REPORT)
    verified = read_json(PHASE3_VERIFY)
    params = read_json(PARAMETERS)
    if (verified.get("status") != "PASSED"
            or verified.get("rfm_report_sha256") != sha256(RFM_REPORT)
            or verified.get("training_only_statistics_verified") is not True
            or report.get("parameters_sha256") != sha256(PARAMETERS)
            or params.get("fit_partition") != "train"
            or params.get("retained_features") != FEATURES):
        raise ValueError("Phase 3 verification or retained features do not match.")
    tables = {}
    hashes = {}
    for name in PARTITIONS:
        raw_path = RFM_DIR / f"rfm_{name}.csv"
        scaled_path = RFM_DIR / f"rfm_{name}_scaled.csv"
        for path in (raw_path, scaled_path):
            if not path.is_file() or sha256(path) != report["output_sha256"][path.name]:
                raise ValueError(f"Missing or changed RFM input: {path}")
            hashes[path.name] = sha256(path)
        raw = pd.read_csv(raw_path, dtype={CUSTOMER: str}, keep_default_na=False)
        scaled = pd.read_csv(scaled_path, dtype={CUSTOMER: str}, keep_default_na=False)
        expected = report["windows"][name]["customers"]
        if (list(raw.columns) != [CUSTOMER] + FEATURES
                or list(scaled.columns) != [CUSTOMER] + SCALED
                or len(raw) != expected or len(scaled) != expected
                or not raw[CUSTOMER].is_unique or raw[CUSTOMER].str.strip().eq("").any()
                or raw[CUSTOMER].tolist() != scaled[CUSTOMER].tolist()):
            raise ValueError(f"Unexpected RFM schema or customer alignment: {name}")
        raw_values = raw[FEATURES].to_numpy(float)
        x = scaled[SCALED].to_numpy(float)
        if not np.isfinite(raw_values).all() or (raw_values <= 0).any() or not np.isfinite(x).all():
            raise ValueError("Invalid RFM data.")
        expected_x = (np.log1p(raw_values) - np.asarray(params["training_scaler_mean"])) / np.asarray(params["training_scaler_scale"])
        np.testing.assert_allclose(x, expected_x, rtol=1e-9, atol=1e-9)
        tables[name] = (raw, x)
    return tables, params, hashes


def fit_hierarchy(x, k=N_CLUSTERS):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or not 2 <= k < len(x):
        raise ValueError("Provide a finite 2D training array with 2 <= k < n.")
    model = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward",
                                    compute_full_tree=True, compute_distances=True)
    original = model.fit_predict(x)
    if len(np.unique(original)) != k:
        raise ValueError("Unexpected number of clusters.")
    means = np.stack([x[original == label].mean(axis=0) for label in range(k)])
    # Canonical identifiers: descending standardized monetary centroid,
    # then descending frequency and ascending recency to break ties.
    order = sorted(range(k), key=lambda i: (-means[i, -1], -means[i, 1], means[i, 0], i))
    mapping = np.empty(k, dtype=int)
    mapping[order] = np.arange(k)
    return model, mapping[original], means[order]


def assign_nearest(x, centroids):
    x, centroids = np.asarray(x, float), np.asarray(centroids, float)
    if (x.ndim != 2 or centroids.ndim != 2 or len(centroids) == 0
            or x.shape[1] != centroids.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(centroids).all()):
        raise ValueError("Invalid feature or centroid dimensions.")
    distances = np.linalg.norm(x[:, None, :] - centroids[None, :, :], axis=2)
    labels = np.argmin(distances, axis=1)
    return labels, distances


def linkage_matrix(model, n):
    """Recover SciPy-style dendrogram tree from the fitted sklearn hierarchy."""
    children = model.children_
    counts = np.zeros(len(children), dtype=float)
    if len(children) != n - 1:
        raise ValueError("A complete hierarchy is required.")
    for i, pair in enumerate(children):
        counts[i] = sum(1 if child < n else counts[child - n] for child in pair)
    return np.column_stack([children, model.distances_, counts]).astype(float)


def metrics(x, labels):
    unique = len(np.unique(labels))
    if not 2 <= unique < len(x):
        return {"silhouette": None, "davies_bouldin": None, "occupied_clusters": unique}
    return {"silhouette": float(silhouette_score(x, labels, metric="euclidean")),
            "davies_bouldin": float(davies_bouldin_score(x, labels)),
            "occupied_clusters": unique}


def profiles(raw, labels, k=N_CLUSTERS):
    result = []
    for c in range(k):
        group = raw.loc[labels == c, FEATURES]
        medians = group.median() if len(group) else None
        result.append({"cluster": c, "customers": len(group),
                       "share_pct": 100 * len(group) / len(raw),
                       "median_recency_days": None if medians is None else float(medians["Recency"]),
                       "median_frequency": None if medians is None else float(medians["Frequency"]),
                       "median_monetary_gbp": None if medians is None else float(medians["Monetary"])})
    return result


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=160, facecolor="white")
    plt.close(fig)


def plots(tree, train_x, train_labels, val_labels, params, centers):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    n = len(train_x)
    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(tree, truncate_mode="lastp", p=20, show_leaf_counts=True,
               color_threshold=0, above_threshold_color="#526275", ax=ax)
    lower, upper = tree[n-N_CLUSTERS-1, 2], tree[n-N_CLUSTERS, 2]
    if upper > lower:
        ax.axhline((lower+upper)/2, color="#D97706", ls="--", label="Four-cluster cut")
        ax.legend(loc="upper left")
    ax.set(title="Ward hierarchy — final 20 branches (training only)",
           xlabel="Leaf or merged group (parentheses show customer count)", ylabel="Ward merge distance")
    save_plot(fig, PLOTS[0])

    fig, ax = plt.subplots(figsize=(8, 4.8))
    pos = np.arange(N_CLUSTERS)
    tr, va = np.bincount(train_labels, minlength=N_CLUSTERS), np.bincount(val_labels, minlength=N_CLUSTERS)
    bars1 = ax.bar(pos-.19, tr, width=.38, color="#087F8C", label="Training hierarchy")
    bars2 = ax.bar(pos+.19, va, width=.38, color="#4169A8", label="Validation proxy")
    ax.bar_label(bars1, padding=3); ax.bar_label(bars2, padding=3)
    ax.set_xticks(pos, [f"C{i}" for i in pos])
    ax.set(ylim=(0, max(tr.max(), va.max())*1.18), ylabel="Customers", title="Customer counts by cluster")
    ax.legend(loc="upper right")
    save_plot(fig, PLOTS[1])

    projected = (train_x - np.asarray(params["pca_mean"])) @ np.asarray(params["pca_components"]).T
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in range(N_CLUSTERS):
        subset = projected[train_labels == c]
        ax.scatter(subset[:, 0], subset[:, 1], s=10, alpha=.55, edgecolors="none", color=COLORS[c], label=f"C{c}")
    ax.set(title="Training Ward clusters — PCA view only", xlabel="PC1", ylabel="PC2")
    ax.legend()
    save_plot(fig, PLOTS[2])

    sample = silhouette_samples(train_x, train_labels, metric="euclidean")
    fig, ax = plt.subplots(figsize=(8, 6))
    y = 10
    ticks = []
    for c in range(N_CLUSTERS):
        values = np.sort(sample[train_labels == c])
        ys = np.arange(y, y + len(values))
        ax.fill_betweenx(ys, 0, values, color=COLORS[c], alpha=.85)
        ticks.append(y + len(values)/2)
        y += len(values) + 10
    ax.axvline(sample.mean(), color="#111827", ls="--", label=f"Mean: {sample.mean():.3f}")
    ax.set_yticks(ticks, [f"C{i}" for i in range(N_CLUSTERS)])
    ax.set(xlim=(-1, 1), xlabel="Silhouette coefficient", title="Training silhouette by cluster")
    ax.legend(loc="lower left")
    save_plot(fig, PLOTS[3])

    fig, ax = plt.subplots(figsize=(7, 4.7))
    bound = max(abs(centers).max(), .01)
    im = ax.imshow(centers, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(range(3), FEATURES)
    ax.set_yticks(range(N_CLUSTERS), [f"C{i}" for i in range(N_CLUSTERS)])
    for i in range(N_CLUSTERS):
        for j in range(3):
            value = centers[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > .6*bound else "#172033")
    fig.colorbar(im, ax=ax, label="Mean standardized log-RFM")
    ax.set_title("Training cluster profiles (standardized means)")
    save_plot(fig, PLOTS[4])


def main():
    tables, params, input_hashes = load_inputs()
    train_raw, train_x = tables["train"]
    val_raw, val_x = tables["validation"]
    model, train_labels, centers = fit_hierarchy(train_x, N_CLUSTERS)
    val_labels, val_distances = assign_nearest(val_x, centers)
    train_proxy, train_distances = assign_nearest(train_x, centers)
    tree = linkage_matrix(model, len(train_x))
    train_metrics, val_metrics = metrics(train_x, train_labels), metrics(val_x, val_labels)

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    ASSIGNMENTS.mkdir(parents=True, exist_ok=True)
    artifact = {"algorithm": "AgglomerativeClustering", "linkage": "ward", "metric": "euclidean",
                "n_clusters": N_CLUSTERS, "training_features": SCALED,
                "training_centroids": centers.tolist(), "labels": list(range(N_CLUSTERS)),
                "assignment_rule": "nearest Euclidean training centroid (proxy, not Ward predict)",
                "training_partition": "train", "parameters_sha256": sha256(PARAMETERS),
                "rfm_train_scaled_sha256": input_hashes["rfm_train_scaled.csv"]}
    write_json(artifact, MODEL)

    outputs = {}
    for name, raw, labels, distances in (
        ("train", train_raw, train_labels, train_distances),
        ("validation", val_raw, val_labels, val_distances)):
        frame = pd.DataFrame({CUSTOMER: raw[CUSTOMER], "Cluster": labels,
                              "DistanceToAssignedCentroid": distances[np.arange(len(labels)), labels]})
        path = ASSIGNMENTS / f"agglomerative_{name}_assignments.csv"
        write_csv(frame, path)
        outputs[path.name] = sha256(path)
    plots(tree, train_x, train_labels, val_labels, params, centers)
    report = {"baseline_configuration": {"n_clusters": N_CLUSTERS, "linkage": "ward", "metric": "euclidean"},
              "configuration_selected_by": "predeclared baseline; no tuning",
              "train_customers": len(train_raw), "validation_customers": len(val_raw),
              "test_loaded": False, "fit_partition": "train",
              "validation_assignment": artifact["assignment_rule"],
              "train_nearest_centroid_agreement": float(np.mean(train_proxy == train_labels)),
              "train_metrics": train_metrics, "validation_proxy_metrics": val_metrics,
              "train_profiles": profiles(train_raw, train_labels),
              "validation_profiles": profiles(val_raw, val_labels),
              "rfm_report_sha256": sha256(RFM_REPORT), "parameters_sha256": sha256(PARAMETERS),
              "input_sha256": input_hashes, "model_sha256": sha256(MODEL), "assignment_sha256": outputs,
              "figure_sha256": {name: sha256(FIGURES/name) for name in PLOTS},
              "ari": None, "ari_note": "Stability and temporal agreement evaluated in later phase."}
    for name, digest in input_hashes.items():
        if sha256(RFM_DIR/name) != digest:
            raise ValueError(f"Input changed: {name}")
    write_json(report, BASELINE_REPORT)
    print(f"Ward baseline | k={N_CLUSTERS} | train-only fit")
    for name, n, ms in [("Training", len(train_raw), train_metrics), ("Validation proxy", len(val_raw), val_metrics)]:
        print(f"{name}: {n:,} customers | Silhouette: {ms['silhouette']:.4f} | Davies-Bouldin: {ms['davies_bouldin']:.4f}")
    print("Train cluster counts:", np.bincount(train_labels, minlength=N_CLUSTERS).tolist())
    print("Validation cluster counts:", np.bincount(val_labels, minlength=N_CLUSTERS).tolist())
    print(f"Training Ward/centroid agreement: {report['train_nearest_centroid_agreement']:.2%}")
    print("Test partition not loaded | Five plots generated")
    print("Next: run src/verify_agglomerative_baseline.py")


if __name__ == "__main__":
    main()
