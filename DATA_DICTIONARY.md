# Data Dictionary — Mall Customers Dataset

## Raw Source

- **File:** `data/raw/Mall_Customers.csv`
- **Records:** 200
- **Columns:** 5
- **Missing Values:** 0 across all columns
- **Duplicate Rows / IDs:** 0

## Column Definitions

| Column | Type | Allowed Range / Values | Role in Pipeline | Observed Summary (200 rows) |
| --- | --- | --- | --- | --- |
| `CustomerID` | `int64` | Integer `[1, 1000000]`, unique, non-null | Identifier only (excluded from scaling & clustering) | Min: `1`, Max: `200`, Unique: `200` |
| `Gender` | `string` | `{"Male", "Female"}`, non-null | Retained for demographic analysis & profiling; excluded from numerical K-Means | Female: `112` (56.0%), Male: `88` (44.0%) |
| `Age` | `int64` | Integer `[18, 100]`, non-null | Primary clustering feature | Min: `18`, Max: `70`, Mean: `38.85`, Median: `36.0`, Std: `13.97` |
| `Annual Income (k$)` | `int64` | Integer `[0, 500]`, non-null | Primary & comparison clustering feature | Min: `15`, Max: `137`, Mean: `60.56`, Median: `61.5`, Std: `26.26` |
| `Spending Score (1-100)` | `int64` | Integer `[1, 100]`, non-null | Primary & comparison clustering feature | Min: `1`, Max: `99`, Mean: `50.20`, Median: `50.0`, Std: `25.82` |

## Derived & Output Datasets

| Artifact Path | Format | Description |
| --- | --- | --- |
| `data/processed/customers.parquet` | Parquet | Exact ingested dataset converted with PyArrow |
| `data/processed/customers_validated.parquet` | Parquet | Dataset verified against all 19 quality expectations |
| `data/reference/reference_customers.parquet` | Parquet | Reference baseline used by drift monitoring |
| `data/features/customer_features.parquet` | Parquet | Selected features + retained ID, `Gender`, and `AgeGroup` |
| `data/features/customer_segments.csv` | CSV | 200 customer records enriched with `Cluster` and `SegmentName` |
