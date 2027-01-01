"""Verify Phase 2 files against every original record and the split rules."""
import json

import numpy as np
import pandas as pd

from clean_data import (COLUMNS, FILE_NAMES, PROCESSED, RAW, REPORT, REPORTS,
                        SPLITS, TRAIN_END, VALIDATION_END, classify,
                        read_csv, read_verified_raw, sha256, write_json)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def get_ids(frame, expected_columns, n):
    require(list(frame.columns) == expected_columns, "Unexpected output columns.")
    require(frame["SourceRow"].str.fullmatch(r"[1-9][0-9]*").all(),
            "Invalid source record ordinal.")
    ids = frame["SourceRow"].astype("int64").to_numpy()
    require(((ids >= 1) & (ids <= n)).all(), "Out-of-range source ordinal.")
    require(pd.Index(ids).is_unique, "Repeated source ordinal in output.")
    require((np.diff(ids) > 0).all(), "Original row order was changed.")
    return ids


def check_original_values(frame, ids, raw):
    pd.testing.assert_frame_equal(
        frame[COLUMNS].reset_index(drop=True),
        raw.iloc[ids - 1][COLUMNS].reset_index(drop=True),
        check_dtype=True,
    )


def main():
    raw, digest = read_verified_raw()
    n = len(raw)
    if not REPORT.is_file():
        raise FileNotFoundError("Run src/clean_data.py before verification.")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    require(report["raw_sha256"] == digest and report["raw_records"] == n,
            "Cleaning report references another raw dataset.")
    paths = {key: PROCESSED / name for key, name in FILE_NAMES.items()}
    for key, path in paths.items():
        require(path.is_file(), f"Missing output: {path}")
        require(sha256(path) == report["files"][key]["sha256"],
                f"Output changed since cleaning: {path}")
    reasons, flags, dates = classify(raw)
    clean = read_csv(paths["clean"])
    excluded = read_csv(paths["excluded"])
    clean_ids = get_ids(clean, ["SourceRow"] + COLUMNS, n)
    excluded_ids = get_ids(excluded, ["SourceRow"] + COLUMNS + ["ExclusionReason"], n)

    all_ids = np.sort(np.concatenate([clean_ids, excluded_ids]))
    require(np.array_equal(all_ids, np.arange(1, n + 1)),
            "Clean and excluded files do not cover every raw row exactly once.")
    check_original_values(clean, clean_ids, raw)
    check_original_values(excluded, excluded_ids, raw)
    require(reasons.iloc[clean_ids - 1].eq("eligible_purchase").all(),
            "An ineligible row is in the clean file.")
    require(np.array_equal(excluded["ExclusionReason"].to_numpy(),
                           reasons.iloc[excluded_ids - 1].to_numpy()),
            "Exclusion reasons do not match the rules.")
    require(not excluded["ExclusionReason"].eq("eligible_purchase").any(),
            "An eligible purchase was excluded.")

    # Independent checks of purchase eligibility.
    require(clean["Customer ID"].str.strip().ne("").all(), "Missing customer ID.")
    require(clean["Invoice"].str.strip().ne("").all(), "Missing invoice.")
    require(not clean["Invoice"].str.strip().str.upper().str.startswith("C").any(),
            "Cancellation present.")
    qty = pd.to_numeric(clean["Quantity"], errors="coerce")
    price = pd.to_numeric(clean["Price"], errors="coerce")
    require((np.isfinite(qty) & qty.gt(0) & qty.mod(1).eq(0)).all(),
            "Invalid or nonpositive quantity.")
    require((np.isfinite(price) & price.gt(0)).all(), "Invalid or nonpositive price.")
    require(not clean.duplicated(subset=COLUMNS).any(), "Exact duplicate present.")

    split_ids = []
    split_counts = {}
    seen_invoices = set()
    for name in SPLITS:
        subset = read_csv(paths[name])
        ids = get_ids(subset, ["SourceRow"] + COLUMNS, n)
        require(len(ids) > 0, f"Empty {name} split.")
        check_original_values(subset, ids, raw)
        d = dates.iloc[ids - 1]
        if name == "train":
            valid = d.lt(TRAIN_END)
        elif name == "validation":
            valid = d.ge(TRAIN_END) & d.lt(VALIDATION_END)
        else:
            valid = d.ge(VALIDATION_END)
        require(valid.all(), f"Date boundary violation: {name}")
        require(len(ids) == report["splits"][name]["rows"], f"Count mismatch: {name}")
        invoices = set(subset["Invoice"].str.strip())
        require(seen_invoices.isdisjoint(invoices),
                f"Invoice codes overlap across periods: {name}")
        seen_invoices.update(invoices)
        split_ids.append(ids)
        split_counts[name] = len(ids)
        print(f"{name.capitalize()} split: {len(ids):,} rows | PASSED")
    require(np.array_equal(np.sort(np.concatenate(split_ids)), clean_ids),
            "Splits overlap or fail to cover the clean purchase view.")
    expected_primary = {name: int(reasons.eq(name).sum()) for name in flags}
    require(report["primary_exclusions"] == expected_primary, "Primary counts mismatch.")
    require(report["overlapping_raw_flags"] == flags, "Overlapping counts mismatch.")
    require(report["eligible_purchases"] == len(clean) and
            report["excluded_from_purchase_view"] == len(excluded) and
            report["unaccounted_records"] == 0 and
            report["raw_records_removed"] == 0 and report["raw_unchanged"] is True,
            "Cleaning report does not reconcile.")
    require(sha256(RAW) == digest, "Raw CSV changed during verification.")

    output = REPORTS / "Phase2_Verification.json"
    write_json({"status": "PASSED", "raw_records": n,
                "eligible_purchase_rows": len(clean), "excluded_rows": len(excluded),
                "unaccounted_records": 0, "raw_sha256": digest, "raw_unchanged": True,
                "all_original_values_and_order_verified": True,
                "chronological_split_verified": True, "invoice_overlap_across_splits": False,
                "split_rows": split_counts,
                "cleaning_report_sha256": sha256(REPORT)}, output)
    print(f"Raw records reconciled: {n:,}")
    print(f"Eligible purchases: {len(clean):,} | Excluded: {len(excluded):,}")
    print("All original values and order: MATCH")
    print("Unaccounted records: 0 | Raw CSV unchanged: TRUE")
    print("VERIFICATION PASSED")
    print(f"Verification saved: {output}")


if __name__ == "__main__":
    main()
