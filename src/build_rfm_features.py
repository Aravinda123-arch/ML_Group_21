"""ShopSense Phase 3: comparable customer RFM windows and train-only preprocessing."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

# Reuse verified Phase 2 paths and hashing in both script and unit-test imports.
if __package__:
    from .clean_data import ROOT, PROCESSED, REPORTS, RAW, REPORT, FILE_NAMES, sha256, write_csv, write_json
else:
    from clean_data import ROOT, PROCESSED, REPORTS, RAW, REPORT, FILE_NAMES, sha256, write_csv, write_json

FEATURES = ["Recency", "Frequency", "Monetary"]
CUSTOMER = "Customer ID"
WINDOWS = {
    "train": ("2010-06-01", "2010-12-01"),
    "validation": ("2010-12-01", "2011-06-01"),
    "test": ("2011-06-01", "2011-12-01"),
}
RFM_DIR = PROCESSED / "rfm"
FIGURES = REPORTS / "figures" / "rfm"
RFM_REPORT = REPORTS / "Phase3_RFM_Report.json"
PARAMETERS = REPORTS / "Phase3_RFM_Parameters.json"
PHASE2_VERIFY = REPORTS / "Phase2_Verification.json"
PLOT_NAMES = ["01_training_distributions.png", "02_training_correlation.png",
              "03_pca_variance.png", "04_training_pca_projection.png"]
REQUIRED = ["SourceRow", "Invoice", "Quantity", "InvoiceDate", "Price", CUSTOMER]


def phase2_inputs():
    for path in (REPORT, PHASE2_VERIFY, RAW):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Phase 2 input: {path}")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    verify = json.loads(PHASE2_VERIFY.read_text(encoding="utf-8"))
    if (verify.get("status") != "PASSED"
            or verify.get("chronological_split_verified") is not True
            or verify.get("invoice_overlap_across_splits") is not False
            or verify.get("cleaning_report_sha256") != sha256(REPORT)
            or report.get("raw_sha256") != sha256(RAW)
            or verify.get("raw_sha256") != report.get("raw_sha256")):
        raise ValueError("Phase 2 verification does not match the current inputs.")
    paths = {}
    for name in WINDOWS:
        path = PROCESSED / FILE_NAMES[name]
        if not path.is_file() or sha256(path) != report["files"][name]["sha256"]:
            raise ValueError(f"Missing or changed Phase 2 partition: {path}")
        paths[name] = path
    return report, paths


def load_transactions(path, expected_count):
    data = pd.read_csv(path, usecols=REQUIRED, dtype=str, keep_default_na=False)
    if len(data) != expected_count or not data["SourceRow"].is_unique:
        raise ValueError(f"Unexpected row count or repeated source ordinal: {path}")
    return data


def make_rfm(transactions, start, end):
    """Aggregate only the half-open window [start, end); end is as-of date."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start >= end:
        raise ValueError("Invalid observation window.")
    dates = pd.to_datetime(transactions["InvoiceDate"], format="ISO8601", errors="raise")
    if dates.isna().any():
        raise ValueError("Invalid invoice date.")
    mask = dates.ge(start) & dates.lt(end)
    window = transactions.loc[mask, [CUSTOMER, "Invoice", "Quantity", "Price"]].copy()
    if window.empty:
        raise ValueError("Observation window has no transactions.")
    window["Date"] = dates.loc[mask].dt.normalize()
    qty = pd.to_numeric(window["Quantity"], errors="raise")
    price = pd.to_numeric(window["Price"], errors="raise")
    if (window[CUSTOMER].str.strip().eq("").any()
            or window["Invoice"].str.strip().eq("").any()
            or window["Invoice"].str.strip().str.upper().str.startswith("C").any()
            or not (np.isfinite(qty) & qty.gt(0) & qty.mod(1).eq(0)).all()
            or not (np.isfinite(price) & price.gt(0)).all()):
        raise ValueError("Ineligible transaction in RFM input.")
    window["Amount"] = qty * price
    if not np.isfinite(window["Amount"]).all():
        raise ValueError("Non-finite transaction amount.")
    grouped = window.groupby(CUSTOMER, sort=True).agg(
        last_purchase=("Date", "max"), Frequency=("Invoice", "nunique"),
        Monetary=("Amount", "sum"))
    grouped["Recency"] = (end.normalize() - grouped["last_purchase"]).dt.days
    rfm = grouped[FEATURES].reset_index()
    validate_rfm(rfm)
    return rfm, int(mask.sum())


def validate_rfm(rfm):
    if list(rfm.columns) != [CUSTOMER] + FEATURES or not rfm[CUSTOMER].is_unique:
        raise ValueError("Invalid RFM schema or repeated customer.")
    x = rfm[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("RFM values must be finite and positive.")
    if not np.equal(x[:, :2], np.floor(x[:, :2])).all():
        raise ValueError("Recency and Frequency must be integers.")


def fit_preprocessing(train):
    """Unsupervised filter, scaler and PCA are fit on TRAIN only."""
    validate_rfm(train)
    logged = np.log1p(train[FEATURES].to_numpy(dtype=float))
    selector = VarianceThreshold(threshold=0.0).fit(logged)
    names = [name for name, keep in zip(FEATURES, selector.get_support()) if keep]
    if len(names) < 2:
        raise ValueError("Too few nonconstant RFM features for PCA.")
    selected = selector.transform(logged)
    scaler = StandardScaler().fit(selected)
    scaled = scaler.transform(selected)
    pca = PCA(n_components=len(names), svd_solver="full").fit(scaled)
    return {
        "transform": "log1p",
        "feature_filter": "VarianceThreshold(0.0) on log-transformed training RFM",
        "features": FEATURES,
        "retained_features": names,
        "training_log_variance": dict(zip(FEATURES, selector.variances_.tolist())),
        "training_scaler_mean": scaler.mean_.tolist(),
        "training_scaler_scale": scaler.scale_.tolist(),
        "training_scaler_variance": scaler.var_.tolist(),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pca_components": pca.components_.tolist(),
        "pca_mean": pca.mean_.tolist(),
        "pca_role": "training diagnostic only; retain selected scaled RFM for baseline",
        "fit_partition": "train",
        "fit_customers": len(train),
    }


def transform_rfm(rfm, params):
    """Apply the already fitted training transformation; never refit."""
    validate_rfm(rfm)
    names = params["retained_features"]
    logged = np.log1p(rfm[names].to_numpy(dtype=float))
    x = (logged - np.asarray(params["training_scaler_mean"])) / np.asarray(params["training_scaler_scale"])
    if not np.isfinite(x).all():
        raise ValueError("Invalid scaled features.")
    scaled = pd.DataFrame(x, columns=[name + "_log_scaled" for name in names])
    scaled.insert(0, CUSTOMER, rfm[CUSTOMER].to_numpy())
    return scaled


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=160, facecolor="white")
    plt.close(fig)


def training_plots(train, scaled, params):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for i, name in enumerate(FEATURES):
        axes[0, i].hist(train[name], bins=40, color="#247B8D")
        axes[0, i].set(title=f"{name} (raw)", ylabel="Customers")
        axes[1, i].hist(np.log1p(train[name]), bins=40, color="#4169A8")
        axes[1, i].set(title=f"log1p({name})", ylabel="Customers")
    fig.suptitle("Training customers: before and after log transformation", fontweight="bold")
    save_plot(fig, PLOT_NAMES[0])

    corr = train[FEATURES].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(3), FEATURES)
    ax.set_yticks(range(3), FEATURES)
    for i in range(3):
        for j in range(3):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if abs(v) > .65 else "#172033")
    fig.colorbar(im, ax=ax)
    ax.set_title("Training RFM: Spearman correlation", fontweight="bold")
    save_plot(fig, PLOT_NAMES[1])

    ratio = np.asarray(params["pca_explained_variance_ratio"]) * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(1, len(ratio) + 1)
    bars = ax.bar(x, ratio, color="#247B8D", label="Individual")
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.plot(x, ratio.cumsum(), marker="o", color="#C77720", label="Cumulative")
    ax.set(xticks=x, xlabel="Principal component", ylabel="Explained variance (%)", ylim=(0, 110),
           title="PCA explained variance (training only)")
    ax.legend(loc="upper left")
    save_plot(fig, PLOT_NAMES[2])

    values = scaled.iloc[:, 1:].to_numpy()
    projected = (values - np.asarray(params["pca_mean"])) @ np.asarray(params["pca_components"]).T
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(projected[:, 0], projected[:, 1], s=10, alpha=.35, color="#247B8D", edgecolors="none")
    ax.set(xlabel=f"PC1 ({ratio[0]:.1f}%)", ylabel=f"PC2 ({ratio[1]:.1f}%)",
           title="Training RFM: PCA projection (no clusters assigned)")
    save_plot(fig, PLOT_NAMES[3])


def main():
    phase2, paths = phase2_inputs()
    RFM_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    stats, outputs, rfm_tables = {}, {}, {}
    for name, (start, end) in WINDOWS.items():
        tx = load_transactions(paths[name], phase2["splits"][name]["rows"])
        rfm, used = make_rfm(tx, start, end)
        rfm_tables[name] = rfm
        path = RFM_DIR / f"rfm_{name}.csv"
        write_csv(rfm, path)
        outputs[path.name] = sha256(path)
        stats[name] = {"window_start_inclusive": start, "as_of_end_exclusive": end,
                       "phase2_transaction_rows": len(tx), "window_transaction_rows": used,
                       "outside_window_rows_retained_in_phase2": len(tx) - used,
                       "customers": len(rfm)}
        print(f"{name.capitalize()}: {used:,} transaction lines -> {len(rfm):,} customers")
    params = fit_preprocessing(rfm_tables["train"])
    write_json(params, PARAMETERS)
    for name, rfm in rfm_tables.items():
        scaled = transform_rfm(rfm, params)
        path = RFM_DIR / f"rfm_{name}_scaled.csv"
        write_csv(scaled, path)
        outputs[path.name] = sha256(path)
        if name == "train":
            training_plots(rfm, scaled, params)

    report = {"phase2_cleaning_report_sha256": sha256(REPORT),
              "phase2_verification_sha256": sha256(PHASE2_VERIFY),
              "input_sha256": {name: sha256(path) for name, path in paths.items()},
              "windows": stats, "feature_definitions": {
                  "Recency": "calendar days since last eligible purchase, as of exclusive window end",
                  "Frequency": "distinct eligible purchase invoices within window",
                  "Monetary": "sum of Quantity times Price in GBP, gross positive purchases"},
              "active_customer_only": True, "no_customer_id_as_feature": True,
              "fit_partition": "train", "retained_features": params["retained_features"],
              "training_pca_explained_variance_ratio": params["pca_explained_variance_ratio"],
              "pca_used_for_baseline": False,
              "training_spearman_correlation": rfm_tables["train"][FEATURES].corr(method="spearman").to_dict(),
              "parameters_sha256": sha256(PARAMETERS), "output_sha256": outputs,
              "figure_sha256": {name: sha256(FIGURES / name) for name in PLOT_NAMES},
              "phase2_inputs_unchanged": True}
    if any(sha256(path) != phase2["files"][name]["sha256"] for name, path in paths.items()):
        raise ValueError("A Phase 2 partition changed during feature generation.")
    if sha256(RAW) != phase2["raw_sha256"]:
        raise ValueError("Raw CSV changed.")
    write_json(report, RFM_REPORT)
    print("Selected features:", ", ".join(params["retained_features"]))
    print("PCA explained variance:", [round(x * 100, 2) for x in params["pca_explained_variance_ratio"]])
    print("Training-only preprocessing: COMPLETE | Phase 2 inputs unchanged")
    print("Next: run src/verify_rfm_features.py")


if __name__ == "__main__":
    main()
