"""ShopSense Phase 1 EDA. Read verified data and save aggregate charts only."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save PNGs without opening blocking chart windows.
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/raw/ShopSense_Online_Retail_II_Raw.csv"
VERIFICATION = ROOT / "reports/conversion_verification.json"
AUDIT = ROOT / "reports/ShopSense_Phase1_Audit.json"
FIGURES = ROOT / "reports/figures"
SUMMARY = ROOT / "reports/EDA_summary.json"

TEAL = "#087F8C"
BLUE = "#2563A8"
AMBER = "#C97724"
SLATE = "#334155"
EXPECTED_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity",
                    "InvoiceDate", "Price", "Customer ID", "Country"]


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save(fig, filename, note=None):
    """Use consistent spacing and save each figure as a report-ready PNG."""
    if note:
        fig.text(0.03, 0.025, note, fontsize=9, color=SLATE)
    fig.tight_layout(rect=(0.02, 0.07 if note else 0.02, 0.98, 0.98))
    fig.savefig(FIGURES / filename, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved: {filename}")


def bar_labels(ax, values, percentages=False):
    """Label each bar directly, including zeros."""
    bars = ax.barh(range(len(values)), values, color=TEAL)
    labels = [f"{v:.2f}%" if percentages else f"{int(v):,}" for v in values]
    ax.bar_label(bars, labels=labels, padding=5, fontsize=9)
    ax.set_xlim(0, max(max(values, default=0) * 1.30, 1))
    return bars


def main():
    for path in (CSV, VERIFICATION, AUDIT):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")
    verification = json.loads(VERIFICATION.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    digest = sha256(CSV)
    if not verification.get("all_rows_verified") or digest != verification["csv_sha256"]:
        raise ValueError("CSV verification failed; re-run conversion first.")
    if audit["verification"] != verification or audit["records_removed_from_raw"] != 0:
        raise ValueError("Audit does not match conversion; re-run data_quality_audit.py.")
    if verification["headers"] != EXPECTED_COLUMNS:
        raise ValueError("Unexpected dataset columns.")
    n = verification["rows"]

    # The audit contains aggregate counts. Re-read the two numerical fields
    # for charting and correlation, without dropping/filtering raw records.
    numeric = pd.read_csv(CSV, usecols=["Quantity", "Price"],
                          dtype=str, keep_default_na=False)
    if len(numeric) != n:
        raise ValueError("CSV row count does not match verification.")
    for col in numeric:
        numeric[col] = pd.to_numeric(numeric[col], errors="coerce")
        numeric[col] = numeric[col].where(np.isfinite(numeric[col]))
    if sum(audit["country_counts"].values()) + audit["missing_by_column"]["Country"] != n:
        raise ValueError("Country audit counts do not reconcile.")
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})

    # 01: Missing fields (the total is the raw transaction line count).
    missing = pd.Series(audit["missing_by_column"]).sort_values()
    percent = (missing / n * 100).tolist()
    fig, ax = plt.subplots(figsize=(9, 5))
    bar_labels(ax, percent, percentages=True)
    ax.set_yticks(range(len(missing)), missing.index)
    ax.set(title="Missing values by field", xlabel="Share of transaction lines (%)")
    ax.grid(axis="x", alpha=.18)
    save(fig, "01_missing_values.png", f"Denominator: {n:,} raw transaction lines. No imputation performed.")

    # 02: Quality flags – counts can overlap for the same row.
    labels = {"missing_customer_id": "Missing customer ID",
              "missing_description": "Missing description",
              "duplicate_after_first": "Exact duplicates after first",
              "cancellation_invoice": "Cancellation invoice prefix C",
              "negative_quantity": "Negative quantity",
              "zero_quantity": "Zero quantity",
              "negative_price": "Negative price",
              "zero_price": "Zero price"}
    flag_counts = pd.Series({label: audit["flags"][key] for key, label in labels.items()}).sort_values()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    bar_labels(ax, flag_counts.tolist())
    ax.set_yticks(range(len(flag_counts)), flag_counts.index)
    ax.set(title="Transaction data quality flags", xlabel="Flagged transaction lines")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", alpha=.18)
    save(fig, "02_quality_flags.png", "Flags overlap: do not sum bar counts. Flags are not automatic deletion rules.")

    # 03: Time series – label the final month as incomplete.
    monthly = pd.Series(audit["monthly_line_counts"]).sort_index()
    if int(monthly.sum()) + audit["missing_by_column"]["InvoiceDate"] + audit["flags"]["date_parse_failure"] != n:
        raise ValueError("Monthly counts do not reconcile with raw rows.")
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(monthly))
    ax.plot(x, monthly.values, marker="o", linewidth=2, color=BLUE)
    ax.set_xticks(x, monthly.index, rotation=45, ha="right")
    ax.set(title="Monthly transaction-line activity", xlabel="Invoice month", ylabel="Transaction lines")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", alpha=.18)
    ax.scatter(x[-1], monthly.iloc[-1], color=AMBER, zorder=3)
    ax.annotate("Partial month", (x[-1], monthly.iloc[-1]), xytext=(-10, 16),
                textcoords="offset points", ha="right", color=AMBER)
    save(fig, "03_monthly_activity.png", f"Coverage: {audit['date_min'][:10]} to {audit['date_max'][:10]}. Last month is incomplete.")

    # 04: Show UK dominance separately from other locations for legibility.
    countries = pd.Series(audit["country_counts"], dtype="int64")
    uk = int(countries.get("United Kingdom", 0))
    other = int(countries.sum()) - uk
    missing_country = n - int(countries.sum())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.4]})
    group_names = ["Other known locations", "United Kingdom"]
    group_values = [other, uk]
    if missing_country:
        group_names.insert(0, "Missing country")
        group_values.insert(0, missing_country)
    bar_labels(axes[0], [v / n * 100 for v in group_values], percentages=True)
    axes[0].set_yticks(range(len(group_names)), group_names)
    axes[0].set(title="Geographic concentration", xlabel="Share of raw lines (%)")
    top = countries.drop(index="United Kingdom", errors="ignore").nlargest(9).sort_values()
    bar_labels(axes[1], top.tolist())
    axes[1].set_yticks(range(len(top)), top.index)
    axes[1].set(title="Top 9 non-UK locations", xlabel="Transaction lines")
    axes[1].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    save(fig, "04_country_distribution.png", "Country/location labels are from the source. Line counts are not customer or revenue shares.")

    # 05: Distribution of ALL positive numeric values; log bins show long tails.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    positive_counts = {}
    for ax, col, label in zip(axes, ["Quantity", "Price"], ["Quantity (units)", "Unit price (GBP)"]):
        positive = numeric.loc[numeric[col].gt(0), col].dropna()
        positive_counts[col] = int(len(positive))
        if positive.empty:
            raise ValueError(f"No positive values for {col}")
        lo, hi = float(positive.min()), float(positive.max())
        bins = np.geomspace(lo, hi if hi > lo else lo * 1.01, 41)
        # Include exact endpoint values despite floating-point rounding.
        bins[0], bins[-1] = lo, max(hi, bins[-1])
        ax.hist(positive, bins=bins, color=BLUE, edgecolor="white", linewidth=.4)
        ax.set_xscale("log")
        ax.set(title=f"{label}: positive values", xlabel=f"{label} (log scale)", ylabel="Transaction lines")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", alpha=.18)
    save(fig, "05_positive_distributions.png", "All positive finite values are shown; zero and negative values are excluded from these plots only.")

    # 06: Signed boxplots include negative, zero and extreme values.
    fig, axes = plt.subplots(2, 1, figsize=(11, 6))
    for ax, col, label in zip(axes, ["Quantity", "Price"], ["Quantity (units)", "Unit price (GBP)"]):
        values = numeric[col].dropna()
        ax.boxplot(values, orientation="horizontal", showfliers=True,
                   patch_artist=True, boxprops={"facecolor": "#9DD5D7"},
                   medianprops={"color": SLATE, "linewidth": 2},
                   flierprops={"markersize": 1.5, "alpha": .18, "markeredgecolor": BLUE})
        ax.set_xscale("symlog", linthresh=1)
        ax.set_yticks([])
        count = audit["numeric_summary"][col]["outside_iqr"]
        ax.set(title=f"{label} — {count:,} IQR flags", xlabel=f"{label} (symmetric log scale)")
        ax.grid(axis="x", alpha=.18)
    save(fig, "06_outlier_boxplots.png", "All finite signed values included. IQR flags may be valid wholesale transactions or adjustments.")

    # 07: Correlation only for meaningful raw numeric variables (not IDs).
    paired = numeric.dropna()
    pearson = paired.corr(method="pearson")
    spearman = paired.corr(method="spearman")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    for ax, matrix, method in zip(axes, [pearson, spearman], ["Pearson (linear)", "Spearman (rank)"]):
        im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks([0,1], ["Quantity","Price"])
        ax.set_yticks([0,1], ["Quantity","Price"])
        ax.set_title(method)
        for i in range(2):
            for j in range(2):
                value = float(matrix.iloc[i,j])
                ax.text(j, i, f"{value:.3f}", ha="center", va="center",
                        fontweight="bold", color="white" if abs(value) > .65 else SLATE)
        fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    save(fig, "07_numeric_correlation.png", f"{len(paired):,} paired finite transaction lines. Raw associations are not causal or customer-level RFM correlations.")

    # 08: Aggregate results and integrity check; no raw data is written.
    if sha256(CSV) != digest:
        raise ValueError("Raw CSV unexpectedly changed during EDA.")
    result = {
        "rows": int(n), "columns": len(EXPECTED_COLUMNS), "raw_csv_sha256": digest,
        "raw_csv_unchanged": True, "records_removed_from_raw": 0,
        "missing_customer_id_pct": float(audit["missing_by_column"]["Customer ID"] / n * 100),
        "uk_transaction_line_pct": float(uk / n * 100),
        "peak_month": str(monthly.idxmax()), "peak_month_lines": int(monthly.max()),
        "positive_counts_for_histograms": positive_counts,
        "correlation_paired_rows": int(len(paired)),
        "quantity_price_pearson": float(pearson.loc["Quantity","Price"]),
        "quantity_price_spearman": float(spearman.loc["Quantity","Price"]),
        "figures": ["01_missing_values.png", "02_quality_flags.png", "03_monthly_activity.png",
                    "04_country_distribution.png", "05_positive_distributions.png",
                    "06_outlier_boxplots.png", "07_numeric_correlation.png"],
    }
    SUMMARY.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"EDA complete: {len(result['figures'])} charts")
    print(f"Missing customer IDs: {result['missing_customer_id_pct']:.2f}%")
    print(f"UK transaction lines: {result['uk_transaction_line_pct']:.2f}%")
    print(f"Peak month: {result['peak_month']} ({result['peak_month_lines']:,} lines)")
    print(f"Quantity/Price Pearson: {result['quantity_price_pearson']:.4f}")
    print(f"Quantity/Price Spearman: {result['quantity_price_spearman']:.4f}")
    print("Raw records removed: 0 | Raw CSV unchanged: TRUE")
    print(f"EDA summary: {SUMMARY}")


if __name__ == "__main__":
    main()
