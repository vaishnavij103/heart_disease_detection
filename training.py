import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURES,
    MODEL_DIR,
    MODEL_PATH,
    NUMERIC_FEATURES,
    REPORT_DIR,
)

RANDOM_STATE = 42
OUTER_SPLITS = 5
OUTER_REPEATS = 2
INNER_SPLITS = 3
PRIMARY_METRIC = "roc_auc"
CLASSIFICATION_THRESHOLD = 0.5
METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "brier_score",
)


def load_and_clean_data(path=DATA_PATH):
    df = pd.read_csv(path, encoding="utf-8-sig")

    required = set(FEATURES + ["target"])
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    df = df.loc[:, FEATURES + ["target"]].copy()
    for column in FEATURES + ["target"]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    initial_rows = len(df)
    sentinel_counts = {
        "ca=4": int(df["ca"].eq(4).sum()),
        "thal=0": int(df["thal"].eq(0).sum()),
    }
    df["ca"] = df["ca"].replace(4, np.nan)
    df["thal"] = df["thal"].replace(0, np.nan)

    duplicate_rows_removed = int(df.duplicated().sum())
    df = df.drop_duplicates()

    if df["target"].isna().any():
        raise ValueError("The target column contains missing values.")
    if set(df["target"].unique()) != {0, 1}:
        raise ValueError("Target must contain exactly binary values 0 and 1.")

    allowed_categories = {
        "sex": {0, 1},
        "cp": {0, 1, 2, 3},
        "fbs": {0, 1},
        "restecg": {0, 1, 2},
        "exang": {0, 1},
        "slope": {0, 1, 2},
        "ca": {0, 1, 2, 3},
        "thal": {1, 2, 3},
    }
    for column, allowed in allowed_categories.items():
        observed = set(df[column].dropna().unique())
        invalid = sorted(observed - allowed)
        if invalid:
            raise ValueError(
                f"Unexpected values in {column}: {invalid}. "
                f"Expected values from {sorted(allowed)} or missing."
            )

    cleaning_report = {
        "initial_rows": initial_rows,
        "duplicate_rows_removed": duplicate_rows_removed,
        "sentinel_values_treated_as_missing": sentinel_counts,
        "missing_values_after_cleaning": {
            column: int(count)
            for column, count in df.isna().sum().items()
            if count > 0
        },
        "final_rows": len(df),
        "target_counts": {
            int(label): int(count)
            for label, count in df["target"].value_counts().sort_index().items()
        },
    }
    return df, cleaning_report


def make_pipeline(classifier):
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def make_searches(cv):
    return {
        "Logistic Regression": GridSearchCV(
            make_pipeline(
                LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
            ),
            {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
            scoring=PRIMARY_METRIC,
            cv=cv,
            n_jobs=-1,
            refit=True,
        ),
        "KNN": GridSearchCV(
            make_pipeline(KNeighborsClassifier()),
            {
                "classifier__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
                "classifier__weights": ["uniform", "distance"],
                "classifier__p": [1, 2],
            },
            scoring=PRIMARY_METRIC,
            cv=cv,
            n_jobs=-1,
            refit=True,
        ),
        "Random Forest": GridSearchCV(
            make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
            {
                "classifier__n_estimators": [150],
                "classifier__max_depth": [None, 8],
                "classifier__min_samples_leaf": [1, 3],
                "classifier__max_features": ["sqrt"],
                "classifier__class_weight": [None, "balanced"],
            },
            scoring=PRIMARY_METRIC,
            cv=cv,
            n_jobs=-1,
            refit=True,
        ),
    }


def calculate_metrics(y_true, probabilities):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def summarize_fold_metrics(fold_metrics):
    summary = {}
    for metric in METRICS:
        values = np.asarray([fold[metric] for fold in fold_metrics], dtype=float)
        summary[metric] = {
            "mean": round(float(values.mean()), 4),
            "std": round(float(values.std(ddof=1)), 4) if len(values) > 1 else 0.0,
        }
    return summary


def save_diagnostic_plots(name, y_true, probabilities):
    file_stem = name.lower().replace(" ", "_")
    predictions = (np.asarray(probabilities) >= CLASSIFICATION_THRESHOLD).astype(int)

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=[0, 1],
        display_labels=["No disease", "Disease"],
        ax=ax,
        cmap="Blues",
    )
    ax.set_title(f"{name}: repeated nested CV predictions")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / f"{file_stem}_confusion_matrix.png")
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    auc = roc_auc_score(y_true, probabilities)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=f"{name}: repeated nested CV ROC",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / f"{file_stem}_roc_curve.png")
    plt.close(fig)


def save_feature_importance_plot(feature_importance):
    if not feature_importance:
        return
    names = list(feature_importance)
    means = [feature_importance[name]["mean"] for name in names]
    order = np.argsort(means)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(
        [names[index] for index in order],
        [means[index] for index in order],
        xerr=[feature_importance[names[index]]["std"] for index in order],
    )
    ax.set_xlabel("Mean decrease in validation ROC-AUC after permutation")
    ax.set_title("Nested-CV permutation importance")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "permutation_feature_importance.png")
    plt.close(fig)


def run_nested_evaluation(X, y):
    outer_cv = RepeatedStratifiedKFold(
        n_splits=OUTER_SPLITS,
        n_repeats=OUTER_REPEATS,
        random_state=RANDOM_STATE,
    )
    model_results = {
        name: {
            "fold_metrics": [],
            "y_true": [],
            "probabilities": [],
            "inner_cv_roc_auc": [],
            "outer_best_parameters": [],
        }
        for name in make_searches(
            StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        )
    }
    selection_results = {
        "selected_models": [],
        "fold_metrics": [],
        "y_true": [],
        "probabilities": [],
    }
    importance_scores = {feature: [] for feature in FEATURES}

    for fold_number, (train_indices, validation_indices) in enumerate(
        outer_cv.split(X, y), start=1
    ):
        X_train, X_validation = X.iloc[train_indices], X.iloc[validation_indices]
        y_train, y_validation = y.iloc[train_indices], y.iloc[validation_indices]
        inner_cv = StratifiedKFold(
            n_splits=INNER_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE + fold_number,
        )

        fitted_searches = {}
        for name, search in make_searches(inner_cv).items():
            search.fit(X_train, y_train)
            fitted_searches[name] = search

            probabilities = search.best_estimator_.predict_proba(X_validation)[:, 1]
            result = model_results[name]
            result["fold_metrics"].append(calculate_metrics(y_validation, probabilities))
            result["y_true"].extend(y_validation.astype(int).tolist())
            result["probabilities"].extend(probabilities.astype(float).tolist())
            result["inner_cv_roc_auc"].append(float(search.best_score_))
            result["outer_best_parameters"].append(search.best_params_)

        selected_name = max(
            fitted_searches,
            key=lambda name: fitted_searches[name].best_score_,
        )
        selected_search = fitted_searches[selected_name]
        selected_probabilities = selected_search.best_estimator_.predict_proba(
            X_validation
        )[:, 1]
        selection_results["selected_models"].append(selected_name)
        selection_results["fold_metrics"].append(
            calculate_metrics(y_validation, selected_probabilities)
        )
        selection_results["y_true"].extend(y_validation.astype(int).tolist())
        selection_results["probabilities"].extend(
            selected_probabilities.astype(float).tolist()
        )

        importance = permutation_importance(
            selected_search.best_estimator_,
            X_validation,
            y_validation,
            scoring=PRIMARY_METRIC,
            n_repeats=5,
            random_state=RANDOM_STATE + fold_number,
            n_jobs=-1,
        )
        for feature, mean in zip(FEATURES, importance.importances_mean):
            importance_scores[feature].append(float(mean))

        print(
            f"Outer fold {fold_number}/{OUTER_SPLITS * OUTER_REPEATS}: "
            f"selected {selected_name}"
        )

    comparison = {}
    for name, result in model_results.items():
        comparison[name] = {
            "outer_cv_mean_std": summarize_fold_metrics(result["fold_metrics"]),
            "pooled_outer_cv_metrics": calculate_metrics(
                result["y_true"], result["probabilities"]
            ),
            "mean_inner_cv_roc_auc": round(
                float(np.mean(result["inner_cv_roc_auc"])), 4
            ),
            "fold_metrics": result["fold_metrics"],
            "outer_best_parameters": result["outer_best_parameters"],
        }
        save_diagnostic_plots(name, result["y_true"], result["probabilities"])

    selection_frequency = pd.Series(
        selection_results["selected_models"]
    ).value_counts().to_dict()
    selection_summary = {
        "selected_model_per_outer_fold": selection_results["selected_models"],
        "selection_frequency": {
            name: int(count) for name, count in selection_frequency.items()
        },
        "outer_cv_mean_std": summarize_fold_metrics(
            selection_results["fold_metrics"]
        ),
        "pooled_outer_cv_metrics": calculate_metrics(
            selection_results["y_true"], selection_results["probabilities"]
        ),
    }

    feature_importance = {
        feature: {
            "mean": round(float(np.mean(values)), 5),
            "std": round(float(np.std(values, ddof=1)), 5)
            if len(values) > 1
            else 0.0,
        }
        for feature, values in importance_scores.items()
    }
    save_feature_importance_plot(feature_importance)
    return comparison, selection_summary, feature_importance


def train_models():
    df, cleaning_report = load_and_clean_data()
    X = df[FEATURES]
    y = df["target"].astype(int)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison, selection_summary, feature_importance = run_nested_evaluation(X, y)

    final_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    final_searches = {}
    for name, search in make_searches(final_cv).items():
        search.fit(X, y)
        final_searches[name] = search

    best_model_name = max(
        final_searches,
        key=lambda name: final_searches[name].best_score_,
    )
    fitted_models = {
        name: search.best_estimator_ for name, search in final_searches.items()
    }
    for name, search in final_searches.items():
        comparison[name]["full_data_cv_roc_auc"] = round(
            float(search.best_score_), 4
        )
        comparison[name]["final_best_parameters"] = search.best_params_

    protocol = {
        "design": "Repeated nested stratified cross-validation",
        "outer_splits": OUTER_SPLITS,
        "outer_repeats": OUTER_REPEATS,
        "inner_splits": INNER_SPLITS,
        "primary_metric": PRIMARY_METRIC,
        "threshold_metrics_use_cutoff": CLASSIFICATION_THRESHOLD,
        "preprocessing": (
            "Median numeric imputation, standard scaling, most-frequent "
            "categorical imputation, and one-hot encoding are fit inside each "
            "training fold."
        ),
        "uncertainty_note": (
            "Mean and standard deviation are across repeated outer folds. "
            "Because folds overlap, these are descriptive and are not presented "
            "as independent-sample confidence intervals."
        ),
        "final_model_selection": (
            "The deployed model is chosen using five-fold CV on all available "
            "data. Outer-fold estimates evaluate the model-selection procedure "
            "without using outer validation results to choose that fold's model."
        ),
    }
    artifact = {
        "models": fitted_models,
        "best_model_name": best_model_name,
        "feature_names": FEATURES,
        "class_labels": {0: "No heart disease", 1: "Heart disease"},
        "random_state": RANDOM_STATE,
        "cleaning_report": cleaning_report,
        "evaluation_protocol": protocol,
        "comparison": comparison,
        "model_selection": selection_summary,
        "permutation_importance": feature_importance,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)

    report = {
        "dataset": cleaning_report,
        "evaluation_protocol": protocol,
        "model_selection": selection_summary,
        "feature_importance": feature_importance,
        "models": comparison,
        "deployed_model": best_model_name,
    }
    (REPORT_DIR / "evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    comparison_rows = []
    for name, values in comparison.items():
        row = {
            "model": name,
            "full_data_cv_roc_auc": values["full_data_cv_roc_auc"],
        }
        for metric, summary in values["outer_cv_mean_std"].items():
            row[f"{metric}_mean"] = summary["mean"]
            row[f"{metric}_std"] = summary["std"]
        comparison_rows.append(row)
    pd.DataFrame(comparison_rows).to_csv(
        REPORT_DIR / "model_comparison.csv", index=False
    )

    print(json.dumps(report, indent=2))
    print(f"\nSaved nested-CV models to: {MODEL_PATH}")
    print(f"Saved research evaluation report to: {REPORT_DIR / 'evaluation.json'}")


if __name__ == "__main__":
    train_models()
