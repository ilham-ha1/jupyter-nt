# Machine learning practice

Independent exercises for revisiting [IBM's Machine Learning with Python course](https://www.coursera.org/learn/machine-learning-with-python). This folder is for practice after completing the course: build models, change assumptions, compare outcomes, and explain failures. It contains original examples rather than copies of course labs, graded assignments, or exam answers.

Start with [00_start_here.ipynb](00_start_here.ipynb). Each subsequent notebook runs independently from a fresh kernel. Worked examples are complete; exercise answers and experiment notes are left for you to fill in.

| Course module | Notebook | Practice coverage |
|---|---|---|
| 1 | [Workflow and baselines](01_workflow_and_baselines.ipynb) | Problem framing, learning types, roles, lifecycle, features, splits, dummy baseline, scikit-learn workflow |
| 2 | [Regression and classification](02_regression_and_classification.ipynb) | Simple/multiple regression, polynomial features, nonlinear patterns, logistic regression, probability thresholds |
| 3 | [Supervised models](03_supervised_models.ipynb) | Multiclass prediction, decision/regression trees, KNN, SVM, Random Forest, XGBoost, imbalance, bias/variance |
| 4 | [Clustering and embeddings](04_clustering_and_embeddings.ipynb) | Segmentation, K-Means, DBSCAN, HDBSCAN, PCA, t-SNE, UMAP, clustering diagnostics |
| 5 | [Evaluation and tuning](05_evaluation_and_tuning.ipynb) | Classification/regression metrics, confusion matrices, cross-validation, L1/L2 regularization, pipelines, GridSearchCV, feature importance, leakage |
| 6 | [Projects and self-assessment](06_projects_and_self_assessment.ipynb) | Passenger-survival practice, rainfall-classification project, missing/categorical data, time-aware validation, threshold selection, persistence, original review questions |

The topic mapping follows the public syllabus checked on December 6, 2026. The course's professional-path topics are revisited through role and handoff exercises. Its final exam is represented by an original self-assessment, not a reconstruction of the official exam.

## Environment

Python 3.11 or 3.12 is recommended, particularly for the UMAP/Numba extension. Create an environment from this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ml-practice --display-name "Python (ML practice)"
```

Open the notebooks in Jupyter and select **Python (ML practice)**. To run every algorithm, including XGBoost and UMAP:

```bash
python -m pip install -r requirements-full.txt
```

XGBoost and UMAP have separate installation checks. If unavailable, their cells explicitly report that the experiment was not run; no substitute model is presented as XGBoost or UMAP. On macOS, an XGBoost import error mentioning `libomp` means that its OpenMP runtime also needs to be installed. The rest of the notebooks can be practiced first.

## Datasets and outputs

- Iris, diabetes, breast-cancer, wine, and digits data are bundled with scikit-learn. They require no dataset download. The classification examples are software exercises, not decision tools for real people.
- `data/passenger_survival_practice.csv` is a synthetic passenger scenario, not historical Titanic data. Its fields and labels are generated for this project.
- `data/weather_practice.csv` is synthetic weather, not observed rainfall. Predictors represent observations available at the end of the current day; the target represents rain on the next day. Scores describe this simulation only.
- Regenerate both local CSV files with `python data/generate_practice_data.py`. The generation seeds are fixed and the script uses Python's standard library.
- The notebooks write tables, figures, model files, and version records under `artifacts/`, which is ignored by Git. Add selected results deliberately if you want to publish them.

For passenger data, use an explicitly stratified split. For weather, keep dates in chronological order, keep all stations from a date together, and leave a one-day gap between partitions. Preprocessing belongs inside the model pipeline. Keep the weather test partition untouched until the final frozen decision.

## Practice routine

1. Predict what a cell will show before running it.
2. Run the worked example and inspect the output.
3. Complete the independent lab without copying the worked example unchanged.
4. Change one setting at a time and keep a small experiment table.
5. Explain a result that did not match your expectation.
6. Restart the kernel and run the notebook again before sharing your results.

Suggested session length is 60–90 minutes. A notebook may take several sessions, especially the projects. No completion, accuracy, or experiment result is pre-filled on your behalf.

## Validation

```bash
python validate_materials.py
python -m unittest discover -s tests
python validate_materials.py --execute
```

The first command checks notebook structure, syntax, and local data without requiring ML packages. The tests and execution command require the core environment. To require execution of XGBoost and UMAP as well, install the full requirements and use `--execute --require-extensions`. The runner executes each notebook in its own namespace and saves generated files in a temporary folder unless you pass `--keep-artifacts`. It does not fill in exercises or write execution outputs into your source notebooks.

## References

- [IBM/Coursera course syllabus](https://www.coursera.org/learn/machine-learning-with-python)
- [Scikit-learn: avoiding leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [Scikit-learn model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Scikit-learn cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Scikit-learn HDBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html)
- [Scikit-learn t-SNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
- [XGBoost estimator interface](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html)
- [UMAP usage](https://umap-learn.readthedocs.io/en/latest/basic_usage.html)
