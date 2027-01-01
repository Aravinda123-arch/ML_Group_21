
"""
Project: ShopSense
Member: Nipuni Senarathna
Index: CIT-24-01-0363
Model: K-Means Clustering

File: inspect_dataset.py

Purpose:
Inspect both worksheets of the Online Retail II
dataset before data preprocessing.
"""

from pathlib import Path

import pandas as pd


# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "online_retail_II.xlsx"
)

EXPECTED_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]


# =====================================================
# 2. CHECK DATASET AVAILABILITY
# =====================================================

def check_dataset():

    print("\nChecking dataset availability...")

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    print("Dataset found successfully.")

    print(f"File: {DATA_PATH.name}")

    print(
        f"Size: {DATA_PATH.stat().st_size:,} bytes"
    )


# =====================================================
# 3. INSPECT INDIVIDUAL WORKSHEETS
# =====================================================

def inspect_worksheet(excel_file, sheet_name):

    print("\n" + "=" * 70)

    print(f"WORKSHEET: {sheet_name}")

    print("=" * 70)

    # Load the selected worksheet
    df = pd.read_excel(
        excel_file,
        sheet_name=sheet_name
    )

    # Dataset dimensions
    print("\n1. DATASET DIMENSIONS")

    print(f"Rows: {df.shape[0]:,}")

    print(f"Columns: {df.shape[1]}")

    # Column names
    print("\n2. COLUMN NAMES")

    for column in df.columns:

        print(f"- {column}")

    # Check required columns
    print("\n3. REQUIRED COLUMN VALIDATION")

    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:

        print("Missing required columns:", missing_columns)

    else:

        print("All expected columns are available.")

    # First records
    print("\n4. FIRST FIVE RECORDS")

    print(df.head().to_string())

    # Data types
    print("\n5. DATA TYPES")

    print(df.dtypes.to_string())

    # Missing values
    print("\n6. MISSING VALUE ANALYSIS")

    missing = df.isnull().sum()

    missing_percentage = (
        df.isnull().mean() * 100
    ).round(2)

    missing_summary = pd.DataFrame({
        "Missing Count": missing,
        "Missing Percentage": missing_percentage
    })

    print(missing_summary.to_string())

    # Duplicate records
    print("\n7. DUPLICATE RECORD ANALYSIS")

    print(
        "Duplicate rows:",
        f"{df.duplicated().sum():,}"
    )

    # Statistical information
    print("\n8. NUMERICAL STATISTICAL SUMMARY")

    print(
        df.describe().to_string()
    )

    # Customer analysis
    print("\n9. CUSTOMER INFORMATION")

    if "Customer ID" in df.columns:

        print(
            "Unique customers:",
            f"{df['Customer ID'].nunique():,}"
        )

        print(
            "Missing customer IDs:",
            f"{df['Customer ID'].isnull().sum():,}"
        )

    # Date range
    print("\n10. TRANSACTION DATE INFORMATION")

    if "InvoiceDate" in df.columns:

        dates = pd.to_datetime(
            df["InvoiceDate"],
            errors="coerce"
        )

        print("Earliest date:", dates.min())

        print("Latest date:", dates.max())

        print(
            "Invalid dates:",
            f"{dates.isnull().sum():,}"
        )

    # Return a compact summary
    summary = {
        "Worksheet": sheet_name,
        "Rows": df.shape[0],
        "Columns": df.shape[1],
        "Missing Values": int(df.isnull().sum().sum()),
        "Duplicate Rows": int(df.duplicated().sum()),
        "Unique Customers": (
            int(df["Customer ID"].nunique())
            if "Customer ID" in df.columns
            else None
        ),
    }

    return summary


# =====================================================
# 4. MAIN EXECUTION
# =====================================================

def main():

    print("=" * 70)

    print("SHOPSENSE - ONLINE RETAIL II DATASET INSPECTION")

    print("=" * 70)

    # Check whether dataset exists
    check_dataset()

    # Open Excel workbook
    excel_file = pd.ExcelFile(DATA_PATH)

    print("\nAvailable worksheets:")

    for sheet in excel_file.sheet_names:

        print("-", sheet)

    # Inspect all worksheets
    summaries = []

    for sheet_name in excel_file.sheet_names:

        summary = inspect_worksheet(
            excel_file,
            sheet_name
        )

        summaries.append(summary)

    # Final comparison
    print("\n" + "=" * 70)

    print("FINAL WORKSHEET COMPARISON")

    print("=" * 70)

    comparison = pd.DataFrame(summaries)

    print(comparison.to_string(index=False))

    print("\nDATASET INSPECTION COMPLETED SUCCESSFULLY.")


# =====================================================
# 5. PROGRAM ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()
