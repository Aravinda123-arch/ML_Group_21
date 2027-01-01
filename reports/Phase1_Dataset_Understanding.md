
# Phase 1 – Dataset Understanding and Exploratory Data Analysis

Project: ShopSense
Module: CCS4340 Machine Learning
Group: 21
Team: ByteForce

## 1. Objective

The objective of Phase 1 is to understand the dataset,
identify quality issues, evaluate data suitability,
and prepare for customer-level RFM analysis.

## 2. Dataset Description

Online Retail II contains historical retail transaction
data collected between 1 December 2009 and 9 December 2011.

The project uses unsupervised learning and has no
predefined target variable.

## 3. Dataset Attributes

| Attribute | Type | Description |
|---|---|---|
| Invoice | Identifier | Invoice number |
| StockCode | Identifier | Product code |
| Description | Text | Product description |
| Quantity | Integer | Number of units |
| InvoiceDate | Datetime | Transaction date and time |
| Price | Numeric | Unit price in GBP |
| Customer ID | Identifier | Customer reference |
| Country | Categorical | Customer country/location |

## 4. Dataset Conversion and Verification

| Measurement | Result |
|---|---:|
| Year 2009-2010 worksheet | 525,461 |
| Year 2010-2011 worksheet | 541,910 |
| Total Excel records | 1,067,371 |
| Total CSV records | 1,067,371 |
| Records lost | 0 |
| Dataset attributes | 8 |

The conversion verified the headers, row values and order.

## 5. Data Quality Audit

| Quality issue | Records |
|---|---:|
| Missing customer IDs | 243,007 |
| Missing descriptions | 4,382 |
| Exact duplicates beyond first occurrence | 34,335 |
| Cancellation invoice lines | 19,494 |
| Negative quantities | 22,950 |
| Negative prices | 5 |
| Zero prices | 6,202 |
| Zero quantities | 0 |

Quality flags can overlap, so their counts should not
be added to calculate the total number of affected rows.

No records were removed during Phase 1.

## 6. Exploratory Data Analysis

### 6.1 Missing Values

![Missing Values](figures/01_missing_values.png)

Approximately 22.77% of transaction lines have missing
customer IDs. This affects customer-level segmentation.

### 6.2 Data Quality Flags

![Quality Flags](figures/02_quality_flags.png)

Duplicates, cancellations and unusual numerical values
require investigation during preprocessing.

### 6.3 Monthly Transaction Activity

![Monthly Activity](figures/03_monthly_activity.png)

November 2011 recorded the highest transaction-line
count of 84,711. December 2011 is an incomplete month.

### 6.4 Country Distribution

![Country Distribution](figures/04_country_distribution.png)

Approximately 91.94% of transaction lines originate
from the United Kingdom. This limits wider geographical
generalization.

### 6.5 Numerical Distributions

![Distributions](figures/05_positive_distributions.png)

The positive quantity and unit-price distributions show
long tails. Transformation and scaling will be investigated
before clustering.

### 6.6 Outlier Analysis

![Outlier Analysis](figures/06_outlier_boxplots.png)

IQR analysis flagged 116,489 quantity values and 68,105
price values. These are potential outliers, not confirmed
errors.

### 6.7 Correlation Analysis

![Correlation](figures/07_numeric_correlation.png)

Pearson correlation: -0.0013.
Spearman correlation: -0.3990.

These results represent relationships between raw
transaction quantity and unit price.

## 7. Ethical Considerations and Limitations

- Missing customer identifiers may introduce selection bias.
- UK-dominated historical data may not represent Sri Lanka.
- Customer identifiers must not be publicly exposed.
- Extreme transactions may represent valid wholesale activity.
- Marketing recommendations are not proven to increase sales.

## 8. Proposed Preprocessing Decisions

- Investigate missing customer IDs.
- Investigate duplicate transactions.
- Handle cancellations and returns appropriately.
- Investigate negative and zero numerical values.
- Evaluate outliers before deciding whether to retain them.
- Design a leakage-free chronological split.

These are proposed decisions. Data cleaning has not started.

## 9. Conclusion

The dataset contains sufficient historical transaction
information to investigate customer behaviour through RFM
analysis and unsupervised learning.

Phase 1 preserved all 1,067,371 raw transaction lines
and produced seven exploratory visualizations.

## 10. Next Phase

Phase 2 – Data Cleaning and Preprocessing.

## Reference

[1] D. Chen, "Online Retail II," UCI Machine Learning
Repository, 2012, doi: 10.24432/C5CG6D.
