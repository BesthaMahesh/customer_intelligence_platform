# Model Card — Customer Segmentation K-Means

## Model Details

- **Registered Model Name:** `customer_segmentation_kmeans`
- **Model Version:** `1.0.0` (MLflow Registry Version `1`, alias `@production`, approval status `approved`)
- **Algorithm:** Scikit-learn `KMeans` (`n_clusters=6`, `n_init=20`, `max_iter=300`, `random_state=42`)
- **Preprocessing:** `RobustScaler` wrapped in a Scikit-learn `ColumnTransformer` + `Pipeline` (`segmentation_bundle.joblib`)
- **Input Features:** `Age`, `Annual Income (k$)`, `Spending Score (1-100)`
- **Excluded Features:** `CustomerID` (unique identifier), `Gender` (excluded from numerical clustering; retained for demographic profiling)

## Intended Use & Limitations

- **Intended Use:** Unsupervised customer segmentation for retail analytics, exploratory profiling, and targeted marketing strategy planning.
- **Out-of-Scope / Limitations:**
  - Unsupervised clustering does **not** predict ground-truth purchasing intent, conversion probability, or causal behavior.
  - K-Means assumes roughly spherical clusters in scaled feature space and does not output calibrated class probabilities.
  - Trained on a static 200-customer sample (`Mall_Customers.csv`); periodic drift monitoring (`src/monitoring/drift_monitor.py`) is recommended before applying to new store populations.

## Evaluation Metrics (Observed on 200 Validated Records)

| Metric | Value | Threshold / Criterion |
| --- | --- | --- |
| Silhouette Score | `0.427646` | `>= 0.30` |
| Inertia (Within-Cluster SSE) | `64.5408` | Lower is tighter (evaluated alongside Silhouette & balance) |
| Calinski-Harabasz Score | `134.6023` | Higher indicates denser, better-separated clusters |
| Davies-Bouldin Score | `0.828288` | Lower indicates better separation |
| Mean Stability ARI (5 seeds) | `0.996933` | `>= 0.85` |
| Min Cluster Share | `10.5%` (21 customers) | `>= 5.0%` |
| Max Cluster Share | `22.5%` (45 customers) | `<= 60.0%` |

## Feature Set & Scaler Comparisons

| Experiment | Best K | Silhouette Score | Inertia | Mean Stability ARI |
| --- | --- | --- | --- | --- |
| Primary 3-Feature + `RobustScaler` (**Selected**) | `6` | `0.427646` | `64.5408` | `0.996933` |
| Primary 3-Feature + `StandardScaler` | `6` | `0.427428` | `133.8683` | `0.994306` |
| Comparison 2-Feature (`Income`, `Spending`) + `StandardScaler` | `5` | `0.554657` | `65.5684` | `1.000000` |

**Why 3-Feature `K=6` (`RobustScaler`) Was Selected:** Although omitting `Age` yields higher geometric 2D silhouette separation (`0.5547` at `K=5`), the 3-feature model aligns with the FastAPI prediction schema (`age`, `annual_income`, `spending_score`), achieves `0.9969` multi-seed stability, and separates middle-income customers into two distinct age cohorts (`Mature Balanced Regulars` avg age `56.33` vs `Young Mainstream Shoppers` avg age `26.51`).

## Discovered Customer Segment Profiles

| Cluster | Segment Name | Count (%) | Avg Age | Avg Income (k$) | Avg Spending | Gender (F / M) |
| --- | --- | --- | --- | --- | --- | --- |
| `0` | Mature Balanced Regulars | `45` (22.5%) | `56.33` | `54.27` | `49.07` | `57.8%` / `42.2%` |
| `1` | Young Mainstream Shoppers | `39` (19.5%) | `26.51` | `57.97` | `46.69` | `61.5%` / `38.5%` |
| `2` | Budget-Conscious Occasional Shoppers | `21` (10.5%) | `45.52` | `26.29` | `19.38` | `61.9%` / `38.1%` |
| `3` | High-Value Prime Shoppers | `39` (19.5%) | `32.69` | `86.54` | `82.13` | `53.8%` / `46.2%` |
| `4` | Affluent Conservative Savers | `32` (16.0%) | `42.62` | `89.44` | `17.34` | `43.8%` / `56.2%` |
| `5` | Value-Seeking High Spenders | `24` (12.0%) | `25.25` | `25.83` | `76.92` | `58.3%` / `41.7%` |
