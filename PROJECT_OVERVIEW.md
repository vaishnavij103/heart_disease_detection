# Project Overview: Heart Disease Detection

## 1. Project in one minute

This project is an educational machine-learning system that compares three
models—Logistic Regression, K-Nearest Neighbors (KNN), and Random Forest—using
clinical measurements in `dataset.csv`. It evaluates the models with repeated
nested cross-validation, saves trained pipelines, and provides a browser app for
entering measurements and exploring results.

The app demonstrates how a model processes tabular data and returns a
model-estimated probability. It is **not a medical diagnosis or a substitute
for professional care**.

## 2. Purpose and objectives

### Purpose

Demonstrate an end-to-end, reproducible machine-learning workflow for a small
heart-disease classification dataset, from data preparation and evaluation to
interactive prediction and visualization.

### Objectives

1. Prepare numeric and categorical clinical features consistently.
2. Compare a linear baseline (Logistic Regression) with KNN and Random Forest.
3. Reduce evaluation bias by tuning models inside the training portions of
   cross-validation folds.
4. Report multiple classification metrics and visual diagnostics instead of
   relying on accuracy alone.
5. Provide an accessible browser UI for predictions and project visualizations.

## 3. Dataset

`dataset.csv` contains 303 rows, 13 input features, and a binary `target`
column. The inputs describe demographics, symptoms, blood measurements, ECG
results, exercise measurements, and related clinical categories.

The project removes exact duplicate records. In this dataset, `ca=4` and
`thal=0` are treated as unknown category codes; they are converted to missing
values and imputed inside the model pipeline. This interpretation must be
checked against the original dataset documentation before academic publication.

The category values used by the app follow `dataset.csv`. Some category numbers
in the supplied PDF differ, so the app does not directly use those alternate
codes.

## 4. Technology stack

| Technology | Purpose |
|---|---|
| Python | Application and model-training language |
| pandas | Load and organize tabular data |
| NumPy | Numeric processing and evaluation summaries |
| scikit-learn | Preprocessing pipelines, classifiers, cross-validation, metrics, and permutation importance |
| joblib | Save and load trained model artifacts |
| Streamlit | Browser-based prediction and results dashboard |
| Matplotlib | Correlation, ROC, confusion-matrix, and importance figures |
| Tkinter | Optional desktop UI for computers with a graphical display |
| unittest | Built-in test runner for core data and preprocessing behavior |

## 5. End-to-end project flow

```text
dataset.csv
    |
    v
training.py: load, validate, deduplicate, mark unknown category codes
    |
    v
Fold-local preprocessing:
numeric imputation + scaling
categorical imputation + one-hot encoding
    |
    v
Repeated nested stratified cross-validation
    |-- Inner folds: choose model parameters
    |-- Outer folds: estimate performance on unseen fold records
    |-- Compare Logistic Regression, KNN, and Random Forest
    |-- Calculate metrics and permutation feature importance
    |
    +--> reports/ (JSON, CSV, ROC/confusion/importance plots)
    |
    v
Final models refit using available data
    |
    +--> models/heart_disease_models.joblib
             |
             v
       app.py loads saved models
             |
             +--> User enters/selects feature values
             +--> Selected pipeline preprocesses the row
             +--> predict_proba returns the model-estimated probability
             +--> App displays the result and visual dashboards
```

The app uses saved artifacts; it does not train models at startup. Run
`training.py` first if the model file does not exist or after changing the data
or training code.

## 6. Model evaluation in plain language

The outer evaluation uses stratified 5-fold cross-validation repeated twice.
Each outer training fold gets its own inner stratified 3-fold search for
hyperparameters. Preprocessing is fitted within each training fold, which
prevents information from validation folds leaking into the scaler or
imputers.

The primary selection metric is ROC-AUC. The report also includes accuracy,
balanced accuracy, precision, recall/sensitivity, specificity, F1, Brier score,
and confusion matrices. Permutation importance estimates how much validation
ROC-AUC changes when a feature's values are shuffled; it describes predictive
association, not causation.

The final saved model is selected using 5-fold cross-validation across the
available data and then refitted on all available records. Its full-data CV
score is used for model selection, not claimed as an unbiased final test score.
Means and standard deviations across repeated outer folds are descriptive and
are not independent-sample confidence intervals.

## 7. Purpose of each project file

| File or directory | Purpose |
|---|---|
| `dataset.csv` | Input dataset used for model development and the dataset overview |
| `config.py` | Shared project paths, feature names, feature groups, and UI input ranges |
| `training.py` | Data validation/cleaning, pipelines, model search, nested evaluation, plots, and artifact saving |
| `app.py` | Main Streamlit browser app: risk prediction, model performance, and dataset overview |
| `heart1.py` | Optional Tkinter desktop version; requires a graphical desktop and the trained model |
| `requirements.txt` | Direct third-party Python dependencies used by training, reporting, or the browser UI |
| `tests/test_project.py` | Tests for dataset loading, sentinel handling, model preprocessing, and probability metrics |
| `README.md` | Installation, run instructions, evaluation details, and limitations |
| `project requirments.pdf` | Supplied project requirements; some category codes differ from the dataset |
| `models/` | Generated saved model pipelines and metadata |
| `reports/` | Generated evaluation JSON/CSV files and visualizations |
| `.gitignore` | Prevents common generated files, caches, and virtual environments from being tracked |

## 8. Run the project

From the project root, install dependencies and train the models:

```bash
python -m pip install -r requirements.txt
python training.py
```

Then start the browser interface:

```bash
streamlit run app.py
```

Open the URL printed in the terminal. In GitHub Codespaces, open forwarded port
**8501** from the **Ports** tab and choose **Open in Browser**. Run tests with:

```bash
python -m unittest discover -s tests -v
```

The optional desktop UI can be launched on a computer with a display using
`python heart1.py`. It will not run in a headless Codespace.

## 9. What the browser app contains

- **Risk prediction:** enter the 13 input values, choose a trained model, and
  view its predicted class and probability.
- **Model performance:** compare nested-CV scores and view ROC curves,
  confusion matrices, and permutation feature importance.
- **Dataset overview:** view the cleaned target distribution and feature
  correlation matrix.

The 0.5 classification threshold is illustrative, not a clinically chosen
decision threshold. A displayed probability is a model output and must not be
interpreted as a diagnosis.

## 10. Presentation outline

1. **Problem and purpose** — introduce the classification task and the
   educational scope.
2. **Dataset and inputs** — describe the 13 features, target, encoding
   consistency, and data-quality assumptions.
3. **Methodology** — explain fold-local preprocessing and repeated nested
   cross-validation.
4. **Models and metrics** — present Logistic Regression, KNN, Random Forest,
   the primary metric, and supporting metrics.
5. **Application demo** — show the prediction form, model comparison charts,
   ROC/confusion plots, and dataset overview.
6. **Limitations and future work** — discuss small sample size, source
   verification, external validation, and the need for a clearly justified
   research contribution.

### Short presentation script

> “This project demonstrates an end-to-end workflow for comparing machine
> learning models on a small tabular heart-disease dataset. It uses
> fold-specific preprocessing and repeated nested cross-validation to reduce
> evaluation bias, and compares Logistic Regression, KNN, and Random Forest.
> The saved models power a Streamlit dashboard for predictions and evaluation
> plots. The results are educational and exploratory: the dataset is small,
> independent external validation is not available, and the app is not a
> clinical diagnostic tool.”

## 11. Important limitations

- The dataset has only about 300 observations.
- Its original source, license, collection setting, and patient-level
  independence are not documented in this repository; verify and cite them
  before academic use.
- There is no independent external cohort, so clinical generalization cannot be
  claimed.
- The category-code cleaning assumption should be verified with the dataset
  source.
- A dissertation still needs a specific research question, a literature
  review, a justified contribution, advisor-approved methodology, and
  appropriate ethics/privacy review.
