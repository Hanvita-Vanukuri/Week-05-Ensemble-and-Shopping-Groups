# Week 05 — Ensemble and Shopping Groups

Practical assignment implementing the Week 05 screenshot and the supplied Sheet 3 Hands-On Code Walkthrough. It demonstrates supervised ensemble classification, unlabeled clustering, scaling, and principal component analysis (PCA). Classification and clustering are distinct experiments, with distinct reports.

## Quick start (macOS / Linux)

1. Extract the ZIP and open the `week-05-ensemble-and-shopping-groups` folder in VS Code. Open its integrated terminal. Use Python 3.11 or a compatible Python 3 version (the included outputs were produced with the versions recorded in `outputs/environment.txt`; use `requirements-tested.txt` instead of `requirements.txt` for the exact tested direct package versions if compatible).
2. Create and activate an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

3. Verify the interpreter and run:

```bash
python --version
python -c "import sys; print(sys.executable)"
python -m pip --version
python run_all.py
python -m unittest discover -s tests -v
```

Windows PowerShell setup: `py -3 -m venv .venv`, then `.venv\Scripts\Activate.ps1`, then `python -m pip install -r requirements.txt`. Use the same run and test commands. On Windows Command Prompt activate with `.venv\Scripts\activate.bat`.

If VS Code asks for a Python interpreter, select the one under `.venv`. Do not copy the terminal commands into Python files. Figures are saved as PNG files in `plots/`; no graphical windows are required. `run_all.py` captures actual per-script output, including errors if they occur. To refresh the combined baseline log as well, use `python run_all.py > outputs/full_execution.txt 2>&1` and inspect the file. To refresh the test evidence, use `python -m unittest discover -s tests -v > outputs/testing_evidence.txt 2>&1`.

## Project structure

- `walkthrough/lesson.py`: exact supplied Iris supervised, clustering, and PCA example.
- `walkthrough/ensemble_comparison.py`: exact supplied Wine 5-fold comparison.
- `walkthrough/cluster_comparison.py`: exact supplied 41-point synthetic dataset example.
- `classification.py`: independent Iris tree vs forest, expanded Wine cross-validation with 10 vs 40 trees and fit time, classification report and plots.
- `shopping_groups.py`: independent exactly 30-point synthetic dataset; compares K-means, hierarchical, DBSCAN after scaling and plots PCA coordinates. Also repeats the 41-point workshop and moves its isolated point.
- `guided_practice.py`: computes all eight exercises 5.1–5.8, including changed conditions.
- `common.py`: output and data helpers; `run_all.py`: runs all scripts using the same Python interpreter.
- `data/`: original numeric data, separate from derived assignments and metrics.
- `outputs/`: measured console logs, classification predictions and fold scores, all cluster assignments, PCA statistics, environment versions, and acceptance test evidence.
- `plots/`: labelled clustering/PCA plots, Iris confusion matrices and Wine fold-score comparison.
- `reports/classification_report.md`: separate supervised classification metrics report.
- `reports/clustering_report.md`: separate exploratory clustering observations report.
- `reports/guided_practice.md`: guided exercises.
- `tests/test_project.py`: five automated artifact/consistency acceptance checks.
- `requirements.txt`: only required direct Python packages; `requirements-tested.txt`: exact tested direct dependency versions; `.gitignore`: excludes virtual environments, caches and OS metadata.

Run any script separately from the project root, e.g. `python walkthrough/lesson.py`, `python classification.py`, or `python shopping_groups.py`.

## Data provenance

Iris and Wine are bundled datasets loaded directly from scikit-learn; exported original feature/target data are stored in `data/iris.csv` and `data/wine.csv`. The independent 30-point shopping input is self-created synthetic numeric data generated with NumPy seed 42 (15 + 14 + 1 observations). The workshop dataset is the provided Sheet 3 synthetic generating rule (20 + 20 + 1 observations), plus a modified copy with just its last point moved. No downloads, real customers, external credentials, or paid services are required.

## Key parameters and observations

- Seed 42 wherever applicable. Iris: identical stratified 75/25 split for a depth-4 tree and 40-tree forest. Wine: identical shuffled stratified five-fold development splits for four model families, plus forest-size sensitivity. Macro F1, accuracy, variation, and fit timing are recorded.
- Shopping: two numeric features standardized before K-means (k=2, n_init=10), Ward hierarchical (k=2), and DBSCAN (eps=.35, min_samples=3). PCA uses two components and repeats with one component for retained-variance comparison.
- Ensemble scores and variation must be read from actual results, not assumed. Wine folds are development evidence, not an independent test; fit timing varies by machine.
- DBSCAN can identify an isolated point as noise, while fixed-k methods must assign all observations. Moving that point and refitting scaling can alter the partitions; see actual comparison in the clustering report.
- Two PCs retain essentially all variance of these two standardized features. A single PC discards some variation. PCA is not an accuracy measure and cluster labels are not verified customer types.

## Actual key results from the included run

- Iris holdout: decision tree accuracy **92.11%**; forest accuracy **89.47%**. The tree classified one more of 38 test examples correctly.
- Wine five-fold macro F1: tree 0.8845; forest (40) 0.9731; AdaBoost 0.9335; gradient boosting 0.9231; forest (10) 0.9673. This is development evidence only.
- Independent shopping experiment: K-means and hierarchical each assigned 30 points to two clusters; DBSCAN found two clusters (15 and 14 points) plus one noise point (ID 30). Two PCA components explained 82.46% and 17.54% of scaled variance. In the workshop, moving ID 41 near the first group removed its DBSCAN noise status.

## Requirement mapping

| Task requirement | Evidence |
|---|---|
| 30 visits/spending points, K-means and DBSCAN, PCA plot | `data/shopping_30.csv`, `shopping_groups.py`, `outputs/shopping_30_assignments.csv`, `plots/shopping_30_pca_clusters.png` |
| Separate tree and forest on Iris | `classification.py`, `outputs/iris_metrics.csv`, `plots/iris_confusion_matrices.png` |
| Separate folder reproducing Sheet 3 supplied inputs | `walkthrough/` and `outputs/lesson.txt`, `ensemble_comparison.txt`, `cluster_comparison.txt` |
| Independent task and configuration changes | 30-point generation, Iris comparison, Wine 10-tree vs 40-tree comparison, moved outlier, guided practice |
| Actual executed results and observations | `outputs/full_execution.txt`, `outputs/testing_evidence.txt`, both reports |
| Tree, forest, AdaBoost, gradient boosting on development folds | `outputs/wine_cv_folds.csv`, `outputs/wine_cv_summary.csv` |
| Separate scaled shopping dataset, three clustering methods | `data/shopping_30.csv`, `outputs/shopping_30_assignments.csv`; distinct 41-point workshop also provided |
| Cluster plots and PCA representation experiment | `plots/`, `outputs/clustering_summary.json`, `reports/clustering_report.md` |
| Source, README, dependencies, provenance, parameters and seed | this README, Python scripts, `requirements.txt`, `outputs/environment.txt` |
| Two distinct reports | `reports/classification_report.md`, `reports/clustering_report.md` |
| No claim of verified customer categories | clustering report and limitations above |

## Submission

Review the code, run the experiments yourself, inspect the reports and plots, and confirm any additional acceptance criteria in your original Sheet 5 (its full text was not provided). The portal screenshot asks for an accessible GitHub or supported project-sharing link, not a ZIP upload. Create a repository on GitHub, upload the extracted project folder contents (not the virtual environment), and submit its accessible repository URL. No repository is created automatically by these files.
