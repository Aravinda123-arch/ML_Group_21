"""ShopSense Phase 2: deterministic purchase eligibility and chronological split.

Run from the repository root: python src/clean_data.py
The raw file is read-only. SourceRow is a 1-based data-record ordinal,
not an ML feature. Excluded records are retained locally for audit.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ShopSense_Online_Retail_II_Raw.csv"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
           "Price", "Customer ID", "Country"]
TRAIN_END = pd.Timestamp("2010-12-01")
VALIDATION_END = pd.Timestamp("2011-06-01")
SPLITS = ("train", "validation", "test")
FILE_NAMES = {
    "clean": "ShopSense_cleaned_purchases.csv",
    "excluded": "ShopSense_excluded_transactions.csv",
    **{name: f"ShopSense_{name}.csv" for name in SPLITS},
}
REPORT = REPORTS / "Phase2_Cleaning_Report.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    # Preserve original text and identifiers, including blank fields.
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def read_verified_raw():
    required = [RAW, REPORTS / "conversion_verification.json",
                REPORTS / "ShopSense_Phase1_Audit.json",
                REPORTS / "EDA_summary.json"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing Phase 1 input: {path}")
    conversion, audit, eda = [
        json.loads(file.read_text(encoding="utf-8")) for file in required[1:]
    ]
    digest = sha256(RAW)
    if (conversion.get("all_rows_verified") is not True
            or conversion.get("records_lost") != 0
            or conversion.get("csv_sha256") != digest
            or audit.get("verification") != conversion
            or eda.get("raw_csv_sha256") != digest
            or eda.get("raw_csv_unchanged") is not True):
        raise ValueError("Phase 1 evidence does not match the raw CSV.")
    raw = read_csv(RAW)
    if list(raw.columns) != COLUMNS or raw.shape != (conversion["rows"], 8):
        raise ValueError("Raw dataset shape or headers differ from verification.")
    return raw, digest


def classify(raw):
    """Return one first-match exclusion reason and overlapping flag counts.

    Duplicates are exact matches across all eight original fields. Keep the
    first occurrence for the purchase-eligibility checks. Missing descriptions
    and IQR outliers are not exclusion rules.
    """
    qty = pd.to_numeric(raw["Quantity"], errors="coerce")
    price = pd.to_numeric(raw["Price"], errors="coerce")
    dates = pd.to_datetime(raw["InvoiceDate"], format="ISO8601", errors="coerce")
    valid_qty = np.isfinite(qty) & (qty.mod(1).eq(0))
    valid_price = np.isfinite(price)
    rules = {
        "exact_duplicate": raw.duplicated(keep="first"),
        "missing_customer_id": raw["Customer ID"].str.strip().eq(""),
        "missing_invoice": raw["Invoice"].str.strip().eq(""),
        "invalid_invoice_date": dates.isna(),
        "cancellation_invoice": raw["Invoice"].str.strip().str.upper().str.startswith("C"),
        "invalid_quantity": ~valid_qty,
        "nonpositive_quantity": valid_qty & qty.le(0),
        "invalid_price": ~valid_price,
        "nonpositive_price": valid_price & price.le(0),
    }
    reason = pd.Series("eligible_purchase", index=raw.index, dtype="object")
    for name, flag in rules.items():
        reason.loc[reason.eq("eligible_purchase") & flag] = name
    counts = {name: int(flag.sum()) for name, flag in rules.items()}
    return reason, counts, dates


def period_labels(dates):
    if dates.isna().any():
        raise ValueError("Cannot split invalid invoice dates.")
    return pd.Series(np.select([dates.lt(TRAIN_END), dates.lt(VALIDATION_END)],
                               ["train", "validation"], default="test"),
                     index=dates.index)


def write_csv(frame, path):
    temp = path.with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False, encoding="utf-8", lineterminator="\n")
    temp.replace(path)


def write_json(report, path):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def main():
    raw, digest = read_verified_raw()
    n = len(raw)
    reasons, overlapping, dates = classify(raw)
    eligible = reasons.eq("eligible_purchase")

    # Preserve all original data values; no imputation, truncation, or scaling.
    raw.insert(0, "SourceRow", np.arange(1, n + 1, dtype=np.int64))
    clean = raw.loc[eligible].copy()
    excluded = raw.loc[~eligible].copy()
    excluded["ExclusionReason"] = reasons.loc[~eligible]
    if len(clean) + len(excluded) != n or clean.empty:
        raise ValueError("Record reconciliation failed or no eligible purchases.")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    paths = {key: PROCESSED / name for key, name in FILE_NAMES.items()}
    write_csv(clean, paths["clean"])
    write_csv(excluded, paths["excluded"])

    clean_dates = dates.loc[eligible]
    labels = period_labels(clean_dates)
    split_stats = {}
    for name in SPLITS:
        mask = labels.eq(name)
        subset = clean.loc[mask]
        if subset.empty:
            raise ValueError(f"Empty chronological split: {name}")
        write_csv(subset, paths[name])
        split_stats[name] = {
            "rows": int(len(subset)),
            "distinct_customers": int(subset["Customer ID"].nunique()),
            "first_invoice": str(clean_dates.loc[mask].min()),
            "last_invoice": str(clean_dates.loc[mask].max()),
        }
    if sum(s["rows"] for s in split_stats.values()) != len(clean):
        raise ValueError("Split counts do not reconcile.")
    if sha256(RAW) != digest:
        raise ValueError("Raw CSV changed during cleaning.")

    # Primary reasons are mutually exclusive and reconcile exactly.
    primary = {name: int(reasons.eq(name).sum()) for name in overlapping}
    if sum(primary.values()) != len(excluded):
        raise ValueError("Primary exclusion counts do not reconcile.")
    report = {
        "policy": "positive purchase lines for gross-purchase RFM; first exact duplicate retained",
        "raw_sha256": digest,
        "raw_records": n,
        "eligible_purchases": int(len(clean)),
        "excluded_from_purchase_view": int(len(excluded)),
        "unaccounted_records": n - len(clean) - len(excluded),
        "raw_records_removed": 0,
        "raw_unchanged": True,
        "primary_exclusions": primary,
        "overlapping_raw_flags": overlapping,
        "eligible_distinct_customers": int(clean["Customer ID"].nunique()),
        "eligible_missing_description": int(clean["Description"].str.strip().eq("").sum()),
        "outlier_deletion_rule_applied": False,
        "scaling_fitted": False,
        "split_cutoffs": {"train_end_exclusive": str(TRAIN_END.date()),
                          "validation_end_exclusive": str(VALIDATION_END.date())},
        "splits": split_stats,
        "files": {key: {"path": path.relative_to(ROOT).as_posix(),
                        "sha256": sha256(path)} for key, path in paths.items()},
    }
    write_json(report, REPORT)
    print(f"Verified raw rows: {n:,}")
    for name, count in primary.items():
        print(f"Excluded ({name}): {count:,}")
    print(f"Eligible purchase rows: {len(clean):,}")
    print(f"Excluded rows retained locally: {len(excluded):,}")
    print("Unaccounted rows: 0 | Raw CSV unchanged: TRUE")
    print(f"Eligible distinct customers: {report['eligible_distinct_customers']:,}")
    for name, stats in split_stats.items():
        print(f"{name.capitalize()} rows: {stats['rows']:,}")
    print(f"Cleaning report saved: {REPORT}")
    print("Next: run src/verify_cleaning.py")


if __name__ == "__main__":
    main()
