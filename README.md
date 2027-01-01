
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
