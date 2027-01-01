
# ShopSense – Intelligent Customer Behaviour Segmentation and Marketing Recommendation System

CCS4340 Machine Learning | Group 21 | Team ByteForce

## 1. Project Overview

ShopSense is an unsupervised machine learning project designed to identify customer segments using historical retail transaction data.

The system aims to help retail managers understand customer purchasing behaviour and recommend suitable marketing strategies for different customer groups.

## 2. Group Members and Approved Models

| Member | Student ID | Model |
|---|---|---|
| B. Nipuni Ayodhya Senarathna | CIT-24-01-0363 | K-Means |
| W. D. Kusal Aravinda | CIT-24-01-0427 | Agglomerative Clustering |
| D. J. Wasuka Senal | CIT-24-01-0002 | Autoencoder Embeddings + K-Means |

## 3. Machine Learning Category

- Unsupervised learning
- Customer segmentation
- RFM analysis
- No predefined target variable

## 4. Dataset

- Name: Online Retail II
- Records: 1,067,371
- Attributes: 8
- Period: December 2009 to December 2011
- Author: Daqing Chen
- Original dataset licence: CC BY 4.0 (UCI)
- Official source: https://doi.org/10.24432/C5CG6D

See [Dataset Documentation](data/README.md) for source and download instructions.

## 5. Creativity and Step Beyond

The project will go beyond standard customer clustering by:

- Identifying RFM-based customer segments.
- Tracking customer segment migration over time.
- Validating customer segments using later purchases.
- Recommending segment-specific marketing offers using business rules.

## 6. Development Environment

- Google Antigravity
- Python 3.12
- pandas
- NumPy
- openpyxl
- Matplotlib
- Git and GitHub

## 7. Installation

Create a Python virtual environment:

```powershell
py -3.12 -m venv .venv
```

Install the required dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place the approved workbook in:

`data/raw/ML Data Set.xlsx`

## 8. Running Phase 1

```powershell
.\.venv\Scripts\python.exe src/convert_excel_to_csv.py
.\.venv\Scripts\python.exe src/data_quality_audit.py
.\.venv\Scripts\python.exe src/exploratory_data_analysis.py
```

## 9. Phase 1 Results

- Excel transaction lines: 1,067,371
- CSV transaction lines: 1,067,371
- Records lost during conversion: 0
- Missing customer IDs: 243,007
- Missing product descriptions: 4,382
- Exact duplicate rows beyond the first: 34,335
- UK transaction-line share: 91.94%
- EDA charts generated: 7
- Raw dataset modified: No

See [Phase 1 Documentation](reports/Phase1_Dataset_Understanding.md).

## 10. Planned Model Evaluation

- Silhouette Score
- Davies-Bouldin Index
- Adjusted Rand Index for clustering consistency
- Validation using later customer purchases

Model training and evaluation have not started.

The final application and live demonstration are under development.

## 11. Git Branches

- feature/CIT-24-01-0363-model
- feature/CIT-24-01-0427-model
- feature/CIT-24-01-0002-model

Each member maintains an independent implementation and contribution history.

## 12. Ethics and Responsible AI

- Protect customer identifiers.
- Avoid sensitive attributes and unfair targeting.
- Recognize geographical and historical limitations.
- Do not claim that marketing recommendations guarantee increased sales.

## 13. Project Status

Phase 1: Dataset Understanding and EDA – Completed after verification.

Next: Phase 2 – Data Cleaning and Preprocessing.


## Phase 1 – Dataset Understanding and Exploratory Data Analysis

The Online Retail II dataset was inspected, converted from
Excel to CSV, audited and analyzed without modifying or
removing any original transaction records.

### Dataset Conversion Results

| Measurement | Result |
|---|---:|
| Year 2009–2010 worksheet | 525,461 |
| Year 2010–2011 worksheet | 541,910 |
| Original Excel records | 1,067,371 |
| Converted CSV records | 1,067,371 |
| Dataset attributes | 8 |
| Records lost | 0 |
| Conversion verification | Passed |

### Dataset Quality Audit

| Quality Issue | Records |
|---|---:|
| Missing customer IDs | 243,007 |
| Missing product descriptions | 4,382 |
| Exact duplicate records beyond first occurrence | 34,335 |
| Cancellation invoice lines | 19,494 |
| Negative quantities | 22,950 |
| Zero quantities | 0 |
| Negative prices | 5 |
| Zero prices | 6,202 |

Quality flags may overlap. No records were removed
during Phase 1.

### Exploratory Data Analysis Results

| Measurement | Result |
|---|---:|
| Unique identified customers | 5,942 |
| Unique invoice codes | 53,628 |
| Unique product codes | 5,304 |
| Distinct country/location labels | 43 |
| Missing customer IDs | 22.77% |
| UK transaction-line share | 91.94% |
| Peak transaction month | November 2011 |
| Peak monthly transaction lines | 84,711 |
| EDA charts generated | 7 |
| Raw dataset modified | No |

### Generated Visualizations

1. [Missing Value Analysis](reports/figures/01_missing_values.png)
2. [Data Quality Flags](reports/figures/02_quality_flags.png)
3. [Monthly Transaction Activity](reports/figures/03_monthly_activity.png)
4. [Country Distribution](reports/figures/04_country_distribution.png)
5. [Numerical Distributions](reports/figures/05_positive_distributions.png)
6. [Outlier Analysis](reports/figures/06_outlier_boxplots.png)
7. [Correlation Analysis](reports/figures/07_numeric_correlation.png)

### Key Findings

- Missing customer IDs affect customer-level segmentation.
- Duplicate transactions require investigation.
- Cancellations and negative quantities require appropriate handling.
- Quantity and price distributions contain extreme values.
- Geographical concentration may limit model generalization.
- The original dataset was preserved for reproducibility.

### Execution

Run the following scripts using Python 3.12:

1. src/convert_excel_to_csv.py
2. src/data_quality_audit.py
3. src/exploratory_data_analysis.py

### Verification Evidence

- [Conversion Verification](reports/conversion_verification.json)
- [Data Quality Audit](reports/ShopSense_Phase1_Audit.json)
- [EDA Summary](reports/EDA_summary.json)
- [Phase 1 Documentation](reports/Phase1_Dataset_Understanding.md)

All 1,067,371 original transaction records were preserved.

### Next Phase

Phase 2 – Data Cleaning and Preprocessing.


## Phase 2 – Data Cleaning and Preprocessing

The raw dataset was preserved without modification.

### Cleaning Results

| Measurement | Result |
|---|---:|
| Original records | 1,067,371 |
| Eligible purchase records | 779,425 |
| Excluded records retained separately | 287,946 |
| Eligible distinct customers | 5,878 |
| Unaccounted records | 0 |

### Preprocessing Decisions

- Retain the first occurrence of exact duplicate records.
- Exclude transactions with missing customer IDs.
- Exclude cancellation invoices from gross-purchase analysis.
- Exclude invalid dates and non-positive numerical values.
- Retain potential wholesale outliers for further analysis.
- Preserve excluded records locally for auditing.

### Chronological Data Split

| Partition | Records |
|---|---:|
| Training | 386,732 |
| Validation | 143,740 |
| Testing | 248,953 |

### Execution

Run the following scripts using Python 3.12:

1. src/clean_data.py
2. src/verify_cleaning.py

Automated tests are available in tests/test_data_cleaning.py.

### Verification Evidence

- [Cleaning Report](reports/Phase2_Cleaning_Report.json)
- [Verification Report](reports/Phase2_Verification.json)

All original records were reconciled successfully.

### Next Phase

RFM feature engineering, feature selection and scaling
using training data without data leakage.



## Phase 3 – RFM Feature Engineering and Selection

Customer-level RFM features were generated using comparable
six-calendar-month observation windows.

### Feature Engineering

| Feature | Description |
|---|---|
| Recency | Days since the last eligible purchase |
| Frequency | Number of distinct purchase invoices |
| Monetary | Total gross eligible purchase expenditure in GBP |

Customer ID is retained for identification only and is not
included as a machine learning feature.

### RFM Dataset Results

| Partition | Transaction Lines | Customer Records |
|---|---:|---:|
| Training | 225,116 | 3,497 |
| Validation | 143,740 | 2,718 |
| Testing | 231,926 | 3,471 |

All Phase 2 source records remain preserved.

### Feature Transformation and Selection

- Applied log1p transformation to RFM features.
- Applied Variance Threshold as an unsupervised filter method.
- Retained Recency, Frequency and Monetary.
- Applied StandardScaler fitted exclusively on training data.
- Reused training-derived parameters for validation and testing.

### Principal Component Analysis

| Component | Explained Variance |
|---|---:|
| PC1 | 69.86% |
| PC2 | 22.28% |
| PC3 | 7.86% |
| Combined PC1 and PC2 | 92.14% |

PCA was used for dimensionality analysis and visualization.
All three standardized RFM features are retained for
baseline model development.

### Generated Visualizations

1. [RFM Distributions](reports/figures/rfm/01_training_distributions.png)
2. [RFM Correlation](reports/figures/rfm/02_training_correlation.png)
3. [PCA Explained Variance](reports/figures/rfm/03_pca_variance.png)
4. [PCA Projection](reports/figures/rfm/04_training_pca_projection.png)

### Execution

Run the following scripts using Python 3.12:

1. src/build_rfm_features.py
2. src/verify_rfm_features.py

Automated tests are available in tests/test_rfm_features.py.

### Verification Evidence

- [RFM Report](reports/Phase3_RFM_Report.json)
- [Preprocessing Parameters](reports/Phase3_RFM_Parameters.json)
- [Verification Report](reports/Phase3_Verification.json)

RFM calculations, feature selection, scaling and PCA were
verified successfully. No preprocessing parameters were
fitted using validation or test data.

### Next Phase

Individual baseline model development and evaluation.



## Phase 4 – Agglomerative Clustering Baseline

### Individual Model Development

- Member: W. D. Kusal Aravinda
- Student ID: CIT-24-01-0427
- Algorithm: Agglomerative Hierarchical Clustering
- Machine learning category: Unsupervised learning

### Baseline Configuration

| Parameter | Value |
|---|---|
| Number of clusters | 4 |
| Linkage method | Ward |
| Distance metric | Euclidean |
| Input features | Standardized log-transformed RFM |
| Training customers | 3,497 |
| Validation customers | 2,718 |

### Baseline Evaluation

| Metric | Training | Validation Proxy |
|---|---:|---:|
| Silhouette Score | 0.2900 | 0.3503 |
| Davies-Bouldin Index | 1.0427 | 1.0172 |

Validation customers were assigned to the nearest
training-cluster centroid without refitting the hierarchy.
The test partition was not used.

### Training Cluster Distribution

| Cluster | Customers |
|---|---:|
| C0 | 648 |
| C1 | 1,371 |
| C2 | 533 |
| C3 | 945 |
| Total | 3,497 |

### Preliminary Customer Segments

- C0: High-value active customers.
- C1: Established occasional customers.
- C2: Recent low-frequency customers.
- C3: Less-active customers.

These interpretations will be reviewed after optimization.

### Generated Visualizations

1. [Ward Dendrogram](reports/figures/agglomerative_baseline/01_ward_dendrogram.png)
2. [Cluster Sizes](reports/figures/agglomerative_baseline/02_cluster_sizes.png)
3. [PCA Cluster Visualization](reports/figures/agglomerative_baseline/03_training_pca_clusters.png)
4. [Silhouette Analysis](reports/figures/agglomerative_baseline/04_training_silhouette.png)
5. [Cluster Profiles](reports/figures/agglomerative_baseline/05_training_cluster_profiles.png)

### Execution

Run the following scripts using Python 3.12:

1. src/train_agglomerative_baseline.py
2. src/verify_agglomerative_baseline.py

Automated tests are available in
tests/test_agglomerative_baseline.py.

### Verification Evidence

- [Baseline Report](reports/Phase4_Agglomerative_Baseline.json)
- [Verification Report](reports/Phase4_Agglomerative_Verification.json)
- [Baseline Model Parameters](models/agglomerative_baseline.json)

All baseline model verification checks passed.

### Limitations

Agglomerative clustering does not provide a native
prediction method for unseen customers. Nearest-training-
centroid assignment is used as an approximation.

The number of clusters is a baseline configuration
and has not yet been optimized.

### Next Phase

Agglomerative model optimization, linkage comparison,
cluster-count selection and stability evaluation.
