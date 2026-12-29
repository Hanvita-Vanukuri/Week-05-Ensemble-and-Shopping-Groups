# Classification Metrics Report

## 1. Independent Iris comparison
Built-in scikit-learn Iris: 150 observations, four features, three labelled classes (0=setosa, 1=versicolor, 2=virginica).
Stratified 75/25 split, seed 42: 112 training and 38 test examples. Both models use identical held-out examples.
Tree: max_depth=4. Forest: n_estimators=40, default remaining settings. Both use random_state=42. No scaling needed for these tree models.

| Model | Test accuracy | Test macro F1 |
|---|---:|---:|
| Decision tree | 0.9211 | 0.9230 |
| Random forest | 0.8947 | 0.8968 |

Observed forest-minus-tree test accuracy: -0.0263. A small held-out sample does not establish general superiority.
![Iris confusion matrices](../plots/iris_confusion_matrices.png)

## 2. Wine development-fold ensemble workshop
Built-in scikit-learn Wine: 178 labelled observations, 13 features, three classes. Shared stratified five-fold CV with shuffle=True and random_state=42. No independent final test is reserved for this exercise.
Tree: max_depth=4; RF: 40 or 10 trees; AdaBoost and gradient boosting: 30 learners; all random_state=42. Remaining parameters are defaults.
Macro F1 gives each class equal weight; fold standard deviation is descriptive, not a confidence interval.

| Model | Mean macro F1 | Fold SD | Mean accuracy | Mean fit (s) |
|---|---:|---:|---:|---:|
| Decision tree | 0.8845 | 0.0373 | 0.8821 | 0.0006 |
| Random forest (40) | 0.9731 | 0.0285 | 0.9717 | 0.0192 |
| AdaBoost (30) | 0.9335 | 0.0362 | 0.9325 | 0.0177 |
| Gradient boosting (30) | 0.9231 | 0.0258 | 0.9216 | 0.0439 |
| Random forest (10) | 0.9673 | 0.0252 | 0.9662 | 0.0052 |

Best mean macro F1 among the four requested workshop models: Random forest (40) (0.9731). This is a development comparison, not final generalization evidence.
40 versus 10 forest trees: mean F1 change +0.0058; mean fit times 0.0192s and 0.0052s, respectively. Timing depends on hardware and run conditions.
Random forests combine randomized trees; boosting methods add learners sequentially. An estimator count is a quality/resource trade-off.
![Wine score comparison](../plots/wine_ensemble_comparison.png)

## 3. Evidence and limitations
See outputs/iris_metrics.csv, iris_test_predictions.csv, iris_split.csv, wine_cv_summary.csv, wine_cv_folds.csv, wine_fold_assignment.csv and classification.txt. The included datasets are exported from scikit-learn; no external data or credentials are required. A larger test and deployment measurements would be needed for a real model choice.
