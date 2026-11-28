# Heart Disease Detection

## Purpose

This educational research prototype compares Logistic Regression, K-Nearest
Neighbors (KNN), and Random Forest on the clinical features in `dataset.csv`.
It provides a reproducible evaluation workflow and a browser-based interface
for exploring model outputs. It is not a medical diagnostic or screening tool.

For a presentation-friendly explanation of the architecture, files, workflow,
and methodology, see [PROJECT_OVERVIEW.md](./PROJECT_OVERVIEW.md).

## Requirements

- Python 3.10 or newer
- Internet access for the initial Python package installation
- A browser for the Streamlit interface

The Codespaces-friendly interface is Streamlit. The optional Tkinter interface
requires a computer with a graphical desktop and will not open in a headless
Codespace.

## Installation

Open a terminal at the project root (the directory containing `training.py`).
Create and activate a virtual environment:

**Linux, macOS, or Codespaces**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then install the project's direct dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` contains only packages imported by the application, model
training, or report generation. Tkinter is part of Python's standard library
and is not installed through pip.

## Train and evaluate the models

Run this once before opening the app, or again after changing the dataset or
training code:

```bash
python training.py
```

Training performs repeated nested stratified cross-validation, tunes the
candidate models, evaluates permutation feature importance, refits deployable
models on all available records, and saves the results. It may take several
minutes.

Generated files:

- `models/heart_disease_models.joblib` — trained models and preprocessing
- `reports/evaluation.json` — detailed evaluation protocol and results
- `reports/model_comparison.csv` — model summary table
- `reports/*_roc_curve.png` and `reports/*_confusion_matrix.png` — diagnostic
  charts
- `reports/permutation_feature_importance.png` — feature importance chart

## Start the browser app

From the project root, with the virtual environment active:

```bash
streamlit run app.py
```

The app has three sections:

1. **Risk prediction** — enter feature values and choose a trained model.
2. **Model performance** — compare nested-CV results and view ROC curves,
   confusion matrices, and permutation importance.
3. **Dataset overview** — inspect the target distribution and feature
   correlations.

On a local computer, open the URL printed in the terminal, usually
`http://localhost:8501`. In GitHub Codespaces, open port **8501** from the
**Ports** tab and choose **Open in Browser**. Stop the app with `Ctrl+C`.

The app does not train models when it starts. If it reports that no model is
available, return to the project root and run `python training.py` first.

## Optional desktop app

On a computer with Tkinter and a graphical display, run:

```bash
python heart1.py
```

Do not use this command in a headless Codespace: Tkinter requires a display.

## Tests

With the virtual environment active:

```bash
python -m unittest discover -s tests -v
```

## Evaluation approach and limits

- Repeated stratified outer 5-fold cross-validation (2 repeats), with inner
  stratified 3-fold CV for model and hyperparameter selection.
- Preprocessing is fit inside each training fold to avoid leakage.
- ROC-AUC is the primary selection metric. Other reported measures include
  accuracy, balanced accuracy, precision, recall, specificity, F1, and Brier
  score.
- Means and standard deviations summarize repeated outer folds; they are
  descriptive and are not independent-sample confidence intervals.
- The final deployable model is selected using five-fold CV on all available
  records. Its full-data CV score is a selection aid, not an unbiased estimate
  of generalization performance.

The dataset has only about 300 observations. This repository does not document
its original source, license, collection setting, or patient-level
independence. Verify and cite the source before academic use. No independent
external cohort is available, so clinical generalization cannot be claimed.
The `ca=4` and `thal=0` codes are treated as unknown values and imputed; verify
this interpretation against the dataset's original documentation.

The model's 0.5 classification threshold is illustrative, not clinically
selected. Feature importance describes predictive association, not causation.
A dissertation also needs a defined research question, justified contribution,
literature review, and appropriate ethics/privacy review.

## Dataset category encodings

The application uses the codes found in `dataset.csv`, not the alternate codes
in the supplied requirements PDF:

| Feature | Values |
|---|---|
| sex | 0 = female, 1 = male |
| cp | 0 = typical angina, 1 = atypical angina, 2 = non-anginal pain, 3 = asymptomatic |
| fbs | 0 = no, 1 = yes |
| restecg | 0 = normal, 1 = ST-T abnormality, 2 = left ventricular hypertrophy |
| exang | 0 = no, 1 = yes |
| slope | 0 = upsloping, 1 = flat, 2 = downsloping |
| ca | 0–3 major vessels |
| thal | 1 = fixed defect, 2 = normal, 3 = reversible defect |

## Safety notice

For education and research only. This application does not diagnose heart
disease and must not replace advice or care from a qualified health
professional.
