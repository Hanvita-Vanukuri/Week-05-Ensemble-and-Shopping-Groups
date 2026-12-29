# Clustering Observations Report

## 1. Independent 30-observation shopping experiment
Synthetic data only: visits and spending are fictional numeric features (not real customers or proven customer categories). Seed 42. Generate 15 points near (3,120), 14 near (9,320) and one isolated point at (17,65).
StandardScaler fits to the entire unlabeled dataset for this descriptive exercise. K-means: k=2, n_init=10, seed 42. Hierarchical: 2 clusters, Ward linkage. DBSCAN: eps=0.35, min_samples=3. No target labels are supplied.

| Method | Non-noise clusters | Noise points | Label: count |
|---|---:|---:|---|
| K-means | 2 | 0 | 0: 15, 1: 15 |
| Hierarchical | 2 | 0 | 0: 15, 1: 15 |
| DBSCAN | 2 | 1 | -1: 1, 0: 15, 1: 14 |

K-means inertia (scaled squared distances): 10.796128. DBSCAN noise IDs: [30]. K-means and hierarchical assign all points; DBSCAN can mark noise. Cluster IDs have no intrinsic ordering; counts are not supervised accuracy.
![Raw input](../plots/shopping_30_raw.png)
![Independent PCA coordinates](../plots/shopping_30_pca_clusters.png)

## 2. PCA representation experiment
- Independent 30: PC1=0.824594, PC2=0.175406; sum=1.000000. One component retains 82.46%, discarding 17.54% of scaled variance.
  Component vectors [visits, spending]: `[[0.707107, 0.707107], [0.707107, -0.707107]]`.
- Original workshop 41: PC1=0.861771, PC2=0.138229; sum=1.000000. One component retains 86.18%, discarding 13.82% of scaled variance.
  Component vectors [visits, spending]: `[[0.707107, 0.707107], [-0.707107, 0.707107]]`.
- Moved outlier workshop 41: PC1=0.998510, PC2=0.001490; sum=1.000000. One component retains 99.85%, discarding 0.15% of scaled variance.
  Component vectors [visits, spending]: `[[0.707107, 0.707107], [0.707107, -0.707107]]`.

Components maximize retained variance, not predictive accuracy. Their signs may flip with no substantive change. Positive/negative component weights describe directions in standardized feature space. Two PCs retain all two-dimensional variance; reducing to one loses the second direction. Different original units would otherwise influence raw Euclidean distances. For a supervised holdout, fit scaling and PCA within training only.

## 3. Reproduce the 41-point workshop and move the isolated point
Exact original Sheet 3 generation: 20 points near (2,100), 20 near (8,300), plus (15,20). Change only the last point to (2.1,102), near the first group, then refit the scaler, clustering and PCA with the same settings.

### Original workshop
| Method | Non-noise clusters | Noise points | Label: count |
|---|---:|---:|---|
| K-means | 2 | 0 | 0: 20, 1: 21 |
| Hierarchical | 2 | 0 | 0: 21, 1: 20 |
| DBSCAN | 2 | 1 | -1: 1, 0: 20, 1: 20 |

![Original workshop](../plots/workshop_original_pca_clusters.png)

### Moved outlier workshop
| Method | Non-noise clusters | Noise points | Label: count |
|---|---:|---:|---|
| K-means | 2 | 0 | 0: 21, 1: 20 |
| Hierarchical | 2 | 0 | 0: 20, 1: 21 |
| DBSCAN | 2 | 0 | 0: 21, 1: 20 |

![Moved outlier workshop](../plots/workshop_moved_outlier_pca_clusters.png)

### Assignment changes
| Method | Partition ARI (all 41) | ARI (unchanged 40) | Points whose co-membership changed | Noise IDs before → after |
|---|---:|---:|---:|---|
| K-means | 0.9024 | 1.0000 | 41 | [] → [] |
| Hierarchical | 0.9024 | 1.0000 | 41 | [] → [] |
| DBSCAN | 0.9511 | 1.0000 | 21 | [41] → [] |

ARI here compares two partitions of the same IDs, not predictions with ground truth. It is invariant to cluster-label permutations; noise is treated as a group for this diagnostic, so noise membership is reported separately. A point is counted as changed when its same-label relationship with any observation changes. Scaling statistics also change after moving the last point. The all-41 ARI detects changes including the moved point; the unchanged-40 ARI checks whether the other points were regrouped. A changed partition or noise status is consistent with distance/density sensitivity; unchanged partitions can also be reasonable.

## 4. Evidence and limitations
See data/shopping_30.csv, workshop_original.csv and workshop_moved_outlier.csv for original numeric inputs; outputs/*_assignments.csv for scaled features, PCA coordinates and cluster labels; outputs/clustering_summary.json for counts, PCA loadings, exact changed IDs and scaling statistics; outputs/shopping_groups.txt for actual execution output. All data are synthetic. Findings are sensitive to representation, parameters and generated samples and cannot establish real customer segments.
