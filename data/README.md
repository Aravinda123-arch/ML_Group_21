
# ShopSense Dataset Documentation

## Dataset Information

- Dataset: Online Retail II
- Author: Daqing Chen
- Publisher: UCI Machine Learning Repository
- Citation year: 2012
- Transactions: 1,067,371
- Attributes: 8
- Original dataset licence: CC BY 4.0

## Sources

Original source:
https://archive.ics.uci.edu/dataset/502/online+retail+ii

DOI:
https://doi.org/10.24432/C5CG6D

Kaggle source listed in the approved pitch:
https://www.kaggle.com/datasets/lakshmi25npathi/online-retail-dataset

The Kaggle mirror licence has not been independently verified.

## Dataset Preparation

1. Obtain the team's approved Online Retail II workbook.
2. Place it in the local data/raw directory.
3. Name the workbook ML Data Set.xlsx.
4. Run src/convert_excel_to_csv.py.
5. Verify that all 1,067,371 transaction lines are preserved.

## Raw Files

- data/raw/ML Data Set.xlsx
- data/raw/ShopSense_Online_Retail_II_Raw.csv

These files are maintained locally and excluded from GitHub.

The approved dataset is not changed or replaced.

## Dataset Changes

Phase 1 combines the two Excel worksheets into a single CSV.
No transaction records are removed or modified during EDA.

## Reference

D. Chen, "Online Retail II," UCI Machine Learning Repository,
2012, doi: 10.24432/C5CG6D.
