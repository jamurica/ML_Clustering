# Bank Customer Segmentation & Churn Analysis

## Overview
This project applies unsupervised machine learning to segment bank customers into homogeneous profiles. The primary goal is to understand customer behavior and identify specific segments with the highest risk of churn (leaving the bank) to optimize retention campaigns.

## The Data
Source: Kaggle - https://www.kaggle.com/datasets/santoshd3/bank-customers
The dataset consists of **10,000 bank customers** with an overall churn rate of 20.4%. 
* **Features used:** Age, Tenure, Balance, Number of Products, Estimated Salary, etc.
* **Target Variable:** The `Exited` variable (churn indicator) was explicitly excluded from the clustering process. It is used purely for post-hoc business analysis to calculate churn risk per segment.

## Methodology & Pipeline
The script (`bank_clustering_v3.py`) performs a comprehensive analytical pipeline:

* **Data Preprocessing & Feature Engineering:** * Handled categorical variables using One-Hot Encoding.
  * Created custom business metrics: `Balance_to_Salary_Ratio` (with 99th percentile winsorization) and `Tenure_to_Age_Ratio`.
  * Applied `StandardScaler` to ensure all features have equal mathematical weight during distance calculations.
* **Tuning the Number of Clusters (k):** * Evaluated $k$ from 2 to 8 using the Elbow Method, Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index.
  * **Strategic Decision:** Based on the metrics and business interpretability, **$k=6$ was manually selected as the optimal business solution.**
* **Feature Set Selection (Occam's Razor):** * Compared a Base Set (4 continuous features) against an Extended Set (+2 activity/scoring features). The Base Set was chosen because it provided significantly better cluster separation (higher Silhouette score).
* **Model Showdown:** * **K-Means** was tested against **Agglomerative Clustering (Ward)**. K-Means won the "vote" by outperforming the hierarchical approach across all 3 evaluation metrics.
* **Bootstrap Stability Validation:** * The K-Means model was subjected to 10 independent runs with different random seeds. An Adjusted Rand Index (ARI) of **0.995** confirmed that the 6 clusters are exceptionally stable and robust.
* **Dynamic Cluster Profiling:** * The script calculates Z-scores for each group and assigns descriptive business names based on their deviations from the portfolio average.

## Identified Segments & Churn Insights (k=6)
By overlaying the `Exited` variable onto our 6 unlabelled clusters, we discovered drastic differences in churn risk:

1. **K0: Mature (Short Tenure)** **Highest Risk (43.0% Churn)** - A priority segment for immediate retention campaigns.
2. **K1: New Multi-product** (15.2% Churn)
3. **K2: Wealthy Savers** (26.1% Churn) - An elite, wealthy niche requiring dedicated account managers.
4. **K3: Beginners / Single-product** (25.7% Churn)
5. **K4: Loyal Multi-product** **Safest Segment (7.3% Churn)** - Highly engaged and loyal customers.
6. **K5: Young Loyal / Passive** (19.0% Churn)

## Generated Visualizations
The script automatically produces professional, presentation-ready plots:
* `01_elbow_silhouette.png` - Elbow curve & Silhouette score per k.
* `02_dendrogram.png` - Hierarchical clustering tree.
* `03_bootstrap_stabilnosc.png` - Validation spread & ARI index.
* `04_churn_rate_klastery.png` - Bar chart highlighting the high-risk churn segment.
* `05_scatterplot_age_balance.png` - 2D Cluster distribution.
* `06_heatmapa_profile.png` - Z-Score Heatmap detailing cluster characteristics.
* `07_pca_biplot.png` - PCA dimensionality reduction mapping with feature vectors.
* `08_radar_chart.png` - MinMax normalized radar/spider chart of customer profiles.
