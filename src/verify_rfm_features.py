"""Independently verify RFM values, train-only statistics, files and PCA variance."""
import json
import numpy as np
import pandas as pd

from build_rfm_features import (FEATURES, CUSTOMER, WINDOWS, RFM_DIR, FIGURES, RFM_REPORT,
                                PARAMETERS, PHASE2_VERIFY, PLOT_NAMES, phase2_inputs,
                                load_transactions, sha256, write_json, REPORTS, REPORT)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    phase2, paths = phase2_inputs()
    report = json.loads(RFM_REPORT.read_text(encoding="utf-8"))
    params = json.loads(PARAMETERS.read_text(encoding="utf-8"))
    require(report["phase2_cleaning_report_sha256"] == sha256(REPORT)
            and report["phase2_verification_sha256"] == sha256(PHASE2_VERIFY)
            and report["parameters_sha256"] == sha256(PARAMETERS), "Mismatched reports or parameters.")
    require(report["fit_partition"] == params["fit_partition"] == "train", "Wrong fit partition.")
    results = {}
    for name, (start, end) in WINDOWS.items():
        tx = load_transactions(paths[name], phase2["splits"][name]["rows"])
        dt = pd.to_datetime(tx["InvoiceDate"], format="ISO8601", errors="raise")
        mask = (dt >= pd.Timestamp(start)) & (dt < pd.Timestamp(end))
        selected = tx.loc[mask].copy()
        selected["date"] = dt.loc[mask].dt.normalize()
        selected["spend"] = pd.to_numeric(selected["Quantity"]) * pd.to_numeric(selected["Price"])
        customer_groups = selected.groupby(CUSTOMER, sort=True)
        expected = pd.DataFrame({
            "Recency": (pd.Timestamp(end) - customer_groups["date"].max()).dt.days,
            "Frequency": customer_groups["Invoice"].nunique(),
            "Monetary": customer_groups["spend"].sum(),
        }).reset_index()
        raw_file = RFM_DIR / f"rfm_{name}.csv"
        scaled_file = RFM_DIR / f"rfm_{name}_scaled.csv"
        for p in (raw_file, scaled_file):
            require(p.is_file() and report["output_sha256"][p.name] == sha256(p), f"Output changed: {p}")
        actual = pd.read_csv(raw_file, dtype={CUSTOMER: str}, keep_default_na=False)
        scaled = pd.read_csv(scaled_file, dtype={CUSTOMER: str}, keep_default_na=False)
        require(list(actual.columns) == [CUSTOMER] + FEATURES, "Wrong raw RFM schema.")
        require(actual[CUSTOMER].is_unique and actual[CUSTOMER].tolist() == expected[CUSTOMER].tolist(),
                "Missing, repeated or reordered customer.")
        np.testing.assert_array_equal(actual[["Recency", "Frequency"]], expected[["Recency", "Frequency"]])
        np.testing.assert_allclose(actual["Monetary"], expected["Monetary"], rtol=1e-12, atol=1e-8)
        require(np.isclose(actual["Monetary"].sum(), selected["spend"].sum(), rtol=1e-12),
                "Monetary totals fail to reconcile.")
        require(np.isfinite(actual[FEATURES].to_numpy()).all() and (actual[FEATURES] > 0).all().all(),
                "Invalid RFM values.")
        if name == "train":
            # Recompute the filter and scaler from TRAIN ONLY with NumPy, not the saved fit.
            log_train = np.log1p(expected[FEATURES].to_numpy(float))
            variances = log_train.var(axis=0)
            retained = [f for f, v in zip(FEATURES, variances) if v > 0]
            require(retained == params["retained_features"], "Feature selection mismatch.")
            np.testing.assert_allclose([params["training_log_variance"][f] for f in FEATURES], variances, rtol=1e-10)
            retained_train = np.log1p(expected[retained].to_numpy(float))
            mean = retained_train.mean(axis=0)
            scale = retained_train.std(axis=0, ddof=0)
            np.testing.assert_allclose(params["training_scaler_mean"], mean, rtol=1e-10)
            np.testing.assert_allclose(params["training_scaler_scale"], scale, rtol=1e-10)
            np.testing.assert_allclose(params["training_scaler_variance"], scale**2, rtol=1e-10)
            standardized = (retained_train - mean) / scale
            # PCA variance ratios independently derived from covariance eigenvalues.
            eigenvalues = np.linalg.eigvalsh(np.cov(standardized, rowvar=False))[::-1]
            np.testing.assert_allclose(params["pca_explained_variance_ratio"],
                                       eigenvalues / eigenvalues.sum(), rtol=1e-9)
            components = np.asarray(params["pca_components"])
            np.testing.assert_allclose(components @ components.T, np.eye(len(retained)), atol=1e-10)
            np.testing.assert_allclose(params["pca_mean"], standardized.mean(axis=0), atol=1e-10)
            np.testing.assert_allclose(components @ np.cov(standardized, rowvar=False) @ components.T,
                                       np.diag(eigenvalues), atol=1e-10)
            np.testing.assert_allclose(pd.DataFrame(report["training_spearman_correlation"]).loc[FEATURES, FEATURES],
                                       expected[FEATURES].corr(method="spearman"), atol=1e-10)
            require(params["fit_customers"] == len(expected), "Fit customer count mismatch.")
        expected_scaled = (np.log1p(expected[retained].to_numpy(float)) - mean) / scale
        require(list(scaled.columns) == [CUSTOMER] + [f + "_log_scaled" for f in retained],
                "Wrong scaled schema.")
        require(scaled[CUSTOMER].tolist() == expected[CUSTOMER].tolist(), "Scaled customer mismatch.")
        np.testing.assert_allclose(scaled.iloc[:, 1:], expected_scaled, rtol=1e-9, atol=1e-9)
        stats = report["windows"][name]
        require(stats["window_transaction_rows"] == len(selected)
                and stats["phase2_transaction_rows"] == len(tx)
                and stats["window_start_inclusive"] == start
                and stats["as_of_end_exclusive"] == end
                and stats["customers"] == len(expected)
                and stats["outside_window_rows_retained_in_phase2"] == len(tx)-len(selected), "Window counts mismatch.")
        require(report["input_sha256"][name] == sha256(paths[name]), "Input hash mismatch.")
        results[name] = {"customers": len(expected), "transaction_rows": len(selected), "status": "PASSED"}
        print(f"{name.capitalize()}: {len(expected):,} customer RFM records | PASSED")

    for name in PLOT_NAMES:
        p = FIGURES / name
        require(p.is_file() and sha256(p) == report["figure_sha256"][name], "Missing or changed plot.")
        with p.open("rb") as file:
            require(file.read(8) == b"\x89PNG\r\n\x1a\n", "Invalid PNG.")
    require(report["phase2_inputs_unchanged"] is True, "Phase 2 inputs changed.")
    write_json({"status": "PASSED", "rfm_report_sha256": sha256(RFM_REPORT),
                "all_customer_rfm_values_verified": True, "training_only_statistics_verified": True,
                "pca_variance_verified": True, "phase2_inputs_unchanged": True,
                "plots_verified": len(PLOT_NAMES), "windows": results}, REPORTS / "Phase3_Verification.json")
    print("Training-only scaler, feature filter and PCA variance: PASSED")
    print("Phase 2 inputs unchanged | All four PNG charts verified")
    print("RFM VERIFICATION PASSED")


if __name__ == "__main__":
    main()
