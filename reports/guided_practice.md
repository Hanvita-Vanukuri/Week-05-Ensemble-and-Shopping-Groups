# Sheet 3 Guided Practice (5.1–5.8)

## 5.1 Aggregate ensemble predictions
Mean = 11; absolute error = 0.
After adding 3: mean = 14; error = 3.
Averaging may cancel errors, but not always.

## 5.2 Bootstrap diversity
Draw 1: unique = A, B, D, E; OOB = C.
Draw 2: unique = A, C, E; OOB = B, D.
Repeated records contribute multiple sample positions, not new independent observations.

## 5.3 Forest settings
Illustrative F1: 20 trees 0.810, 100 trees 0.820, 500 trees 0.821; fit times: 1, 4, 21 seconds.
20→100: gain 0.010, extra 3s. 100→500: gain 0.001, extra 17s.
100 is a plausible candidate, subject to validation uncertainty, model size and inference latency.

## 5.4 Boosting step
Initial SSE = 32.
Rate 0.5: predictions [11.0, 12.0, 13.0], residuals [-3.0, 0.0, 3.0], SSE 18.
Rate 1: predictions [10, 12, 14], SSE 8. Smaller rate may still generalize better.

## 5.5 Clustering representation
Raw distances AB, AC, BC = [20.025, 20.591, 19.723].
Standardized distances = [2.452, 2.5, 2.395].
After converting spending to thousands: [1.0, 18.0, 17.0].
Feature scale changes apparent similarity. Standardization is a justified choice here, not universally best.

## 5.6 K-means centroid update
Groups: [2, 4, 6], [20, 24]; updated centers [4.0, 22.0].
Initial inertia 36; updated inertia 16.

## 5.7 DBSCAN neighborhoods
eps=.15, min_samples=2: [0, 0, 0, 1, 1, -1]. Groups near 0 and 2; 5 is noise.
eps=.05: [-1, -1, -1, -1, -1, -1]. All noise; self is counted.

## 5.8 PCA components
Cumulative ratios: [0.48, 0.8, 0.92, 1.0].
At least 90%: 3 components. At least 80%: 2 components. Retained variance is not predictive accuracy.
