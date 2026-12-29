# ShopSense — Group 21 (ByteForce)
**CCS4340 Machine Learning | Year 3 Semester 2**

## Group members and model plan
| Name | Registration number | Approved model |
|---|---|---|
| B. Nipuni Ayodhya Senarathna | CIT-24-01-0363 | K-Means clustering |
| W. D. Kusal Aravinda | CIT-24-01-0427 | Agglomerative clustering |
| D. J. Wasuka Senal | CIT-24-01-0002 | Autoencoder embeddings + K-Means |

## Problem and objectives
Retailers may use uniform promotions despite customers having different purchasing patterns. ShopSense aims to discover customer groups from historical transactions and suggest segment-specific marketing strategies. The category is **unsupervised learning**; there is no known target label.

## Dataset
Online Retail II, D. Chen, UCI Machine Learning Repository, CC BY 4.0. The approved workbook contains 1,067,371 transaction lines and eight columns. See [data instructions](data/README.md) for its source and attribution.

## Step beyond
Planned: track customer segment changes over time, validate segments with later purchases, and generate explainable marketing recommendations from customer profiles. Recommendations are hypotheses, not proof of increased sales.

## Development setup
- Python and Google Antigravity
- Git and GitHub
- Install dependencies in a local virtual environment when Phase 1 starts.

Windows example:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Do not add the original workbook or raw CSV to Git. Place local copies in `data/raw/` when Phase 1 begins.

## Status and results
Repository starter only. Phase 1 code and audit outputs will be added after the shared repository is configured. No model training or application results are claimed in this repository yet. The demo run command will be documented when the application is implemented.

## Collaboration
Each member works in their own branch and submits a reviewed pull request:
- feature/CIT-24-01-0363-model
- feature/CIT-24-01-0427-model
- feature/CIT-24-01-0002-model

Optional: feature/shared-pipeline for genuine shared work. Main remains the reviewed integration branch. Follow the lecturer's Document 03; make meaningful commits regularly. Confirm the model-family arrangement explicitly with the lecturer without independently changing approved models.
