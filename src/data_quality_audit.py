"""ShopSense Phase 1: audit the verified raw CSV without removing any data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "raw" / "ShopSense_Online_Retail_II_Raw.csv"
VERIFICATION = ROOT / "reports" / "conversion_verification.json"
REPORT = ROOT / "reports" / "ShopSense_Phase1_Audit.json"

COLUMNS = [
    "Invoice", "StockCode", "Description", "Quantity",
    "InvoiceDate", "Price", "Customer ID", "Country",
]


def count_flags(flags):
    return {str(name): int(count) for name, count in flags.sum().items()}


def numeric_summary(values):
    """IQR flags are warnings for investigation, not deletion rules."""
    q1, q3 = values.quantile([0.25, 0.75])
    lower = q1 - 1.5 * (q3 - q1)
    upper = q3 + 1.5 * (q3 - q1)
    stats = values.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "descriptive": {str(k): float(v) if pd.notna(v) else None
                        for k, v in stats.items()},
        "iqr_lower": float(lower) if pd.notna(lower) else None,
        "iqr_upper": float(upper) if pd.notna(upper) else None,
        "outside_iqr": int((values.lt(lower) | values.gt(upper)).sum()),
    }


def main():
    # 1. Verify that this is still the same raw CSV produced in conversion.
    if not CSV_PATH.is_file() or not VERIFICATION.is_file():
        raise FileNotFoundError("Run the verified Excel-to-CSV conversion first.")
    verification = json.loads(VERIFICATION.read_text(encoding="utf-8"))
    with CSV_PATH.open("rb") as file:
        csv_hash = hashlib.file_digest(file, "sha256").hexdigest()
    if verification.get("all_rows_verified") is not True:
        raise ValueError("The conversion verification did not pass.")
    if csv_hash != verification["csv_sha256"]:
        raise ValueError("CSV has changed since conversion. Re-run conversion.")

    # 2. Read identifiers and original cell text exactly as serialized.
    # Do not turn strings like 'NA' into missing values automatically.
    df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
    if list(df.columns) != COLUMNS or df.shape != (verification["rows"], 8):
        raise ValueError("Unexpected CSV dimensions or headers.")

    # 3. Detect missing values and validate numeric/date fields.
    blank = pd.DataFrame({col: df[col].str.strip().eq("") for col in COLUMNS})
    qty = pd.to_numeric(df["Quantity"], errors="coerce")
    price = pd.to_numeric(df["Price"], errors="coerce")
    dates = pd.to_datetime(df["InvoiceDate"], format="ISO8601", errors="coerce")
    qty_invalid = ~np.isfinite(qty)
    price_invalid = ~np.isfinite(price)

    # 4. Identify quality issues without dropping any rows.
    flags = pd.DataFrame({
        "missing_customer_id": blank["Customer ID"],
        "missing_description": blank["Description"],
        "duplicate_after_first": df.duplicated(keep="first"),
        "cancellation_invoice": df["Invoice"].str.strip().str.upper().str.startswith("C"),
        "negative_quantity": qty.lt(0),
        "zero_quantity": qty.eq(0),
        "negative_price": price.lt(0),
        "zero_price": price.eq(0),
        "quantity_parse_failure": qty_invalid & ~blank["Quantity"],
        "price_parse_failure": price_invalid & ~blank["Price"],
        "date_parse_failure": dates.isna() & ~blank["InvoiceDate"],
        "missing_invoice": blank["Invoice"],
    })
    country_counts = df.loc[~blank["Country"], "Country"].str.strip().value_counts()
    customers = df.loc[~blank["Customer ID"], "Customer ID"].str.strip()
    invoices = df.loc[~blank["Invoice"], "Invoice"].str.strip()
    products = df.loc[~blank["StockCode"], "StockCode"].str.strip()
    monthly = dates.dt.to_period("M").value_counts().sort_index()

    # 5. Compute descriptive measures; non-finite values excluded from stats only.
    # This never changes the raw dataframe or CSV.
    all_issues = flags.any(axis=1) | blank.any(axis=1)
    report = {
        "verification": verification,
        "missing_by_column": count_flags(blank),
        "missing_any": int(blank.any(axis=1).sum()),
        "flags": count_flags(flags),
        "any_flag_rows": int(flags.any(axis=1).sum()),
        "any_flag_or_missing_rows": int(all_issues.sum()),
        "unique_customers_nonblank": int(customers.nunique()),
        "unique_invoices_nonblank": int(invoices.nunique()),
        "unique_stock_codes_nonblank": int(products.nunique()),
        "distinct_countries": int(country_counts.size),
        "country_counts": {str(k): int(v) for k, v in country_counts.items()},
        "date_min": str(dates.min()),
        "date_max": str(dates.max()),
        "monthly_line_counts": {str(k): int(v) for k, v in monthly.items()},
        "numeric_summary": {
            "Quantity": numeric_summary(qty[~qty_invalid]),
            "Price": numeric_summary(price[~price_invalid]),
        },
        "records_removed_from_raw": 0,
    }

    # 6. Verify that the raw CSV remains unchanged and save aggregate evidence.
    with CSV_PATH.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != csv_hash:
            raise ValueError("Raw CSV changed during audit.")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    print(f"CSV verification: PASSED | {len(df):,} rows | {len(df.columns)} columns")
    print("\nMissing values by column")
    for name, count in report["missing_by_column"].items():
        print(f"{name}: {count:,}")
    print("\nData quality flags (may overlap)")
    for name, count in report["flags"].items():
        print(f"{name}: {count:,}")
    print(f"\nRows with at least one flag or missing value: {report['any_flag_or_missing_rows']:,}")
    print(f"Known customers: {report['unique_customers_nonblank']:,}")
    print(f"Unique invoice codes: {report['unique_invoices_nonblank']:,}")
    print(f"Distinct country/location labels: {report['distinct_countries']}")
    print(f"UK transaction lines: {report['country_counts'].get('United Kingdom', 0):,}")
    print(f"Date range: {report['date_min']} to {report['date_max']}")
    print(f"Quantity IQR flags: {report['numeric_summary']['Quantity']['outside_iqr']:,}")
    print(f"Price IQR flags: {report['numeric_summary']['Price']['outside_iqr']:,}")
    print("Raw records removed: 0")
    print(f"Audit report saved: {REPORT}")


if __name__ == "__main__":
    main()
