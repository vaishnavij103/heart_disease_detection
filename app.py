import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from config import FEATURES, INPUT_RANGES, MODEL_PATH, REPORT_DIR
from training import load_and_clean_data


FIELD_LABELS = {
    "age": "Age (years)",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl",
    "restecg": "Resting ECG result",
    "thalach": "Maximum heart rate (bpm)",
    "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (oldpeak)",
    "slope": "Peak exercise ST slope",
    "ca": "Major vessels colored",
    "thal": "Thalassemia",
}

FIELD_OPTIONS = {
    "sex": {"Female": 0, "Male": 1},
    "cp": {
        "Typical angina": 0,
        "Atypical angina": 1,
        "Non-anginal pain": 2,
        "Asymptomatic": 3,
    },
    "fbs": {"No": 0, "Yes": 1},
    "restecg": {
        "Normal": 0,
        "ST-T wave abnormality": 1,
        "Left ventricular hypertrophy": 2,
    },
    "exang": {"No": 0, "Yes": 1},
    "slope": {"Upsloping": 0, "Flat": 1, "Downsloping": 2},
    "ca": {"0 vessels": 0, "1 vessel": 1, "2 vessels": 2, "3 vessels": 3},
    "thal": {
        "Fixed defect": 1,
        "Normal": 2,
        "Reversible defect": 3,
    },
}


@st.cache_resource
def load_artifact(path):
    return joblib.load(path)


@st.cache_data
def load_dataset():
    return load_and_clean_data()[0]


def render_numeric_input(feature):
    low, high = INPUT_RANGES[feature]
    label = FIELD_LABELS[feature]
    if feature == "oldpeak":
        return st.number_input(
            label,
            min_value=float(low),
            max_value=float(high),
            value=1.0,
            step=0.1,
            help=f"Dataset-supported range: {low}–{high}.",
        )
    return st.number_input(
        label,
        min_value=int(low),
        max_value=int(high),
        value=int((low + high) / 2),
        step=1,
        help=f"Dataset-supported range: {low}–{high}.",
    )


def main():
    st.set_page_config(
        page_title="Heart Disease Risk Predictor",
        page_icon="❤️",
        layout="wide",
    )
    st.title("Heart Disease Risk Predictor")
    st.caption(
        "Research and educational demonstration using KNN and Random Forest."
    )

    if not MODEL_PATH.exists():
        st.error("Trained models were not found. Run `python training.py` first.")
        st.stop()

    try:
        artifact = load_artifact(str(MODEL_PATH))
    except Exception as exc:
        st.error(f"Could not load the trained model: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Prediction settings")
        model_name = st.selectbox(
            "Choose a model",
            list(artifact["models"]),
            index=list(artifact["models"]).index(artifact["best_model_name"]),
        )
        st.markdown("---")
        st.caption(
            "Input category values follow `dataset.csv`, not the alternate "
            "numbering in the supplied PDF."
        )

    prediction_tab, performance_tab, data_tab = st.tabs(
        ["Risk prediction", "Model performance", "Dataset overview"]
    )

    with prediction_tab:
        with st.form("patient_form"):
            st.subheader("Patient measurements")
            st.caption(
                "Enter the available measurements. Numeric input bounds reflect "
                "the values observed in the training dataset."
            )

            collected = {}
            columns = st.columns(2)
            for index, feature in enumerate(FEATURES):
                with columns[index % 2]:
                    if feature in FIELD_OPTIONS:
                        options = FIELD_OPTIONS[feature]
                        selected_label = st.selectbox(
                            FIELD_LABELS[feature],
                            list(options),
                            help=f"Dataset code: {', '.join(f'{key}={value}' for key, value in options.items())}.",
                        )
                        collected[feature] = options[selected_label]
                    else:
                        collected[feature] = render_numeric_input(feature)

            submitted = st.form_submit_button(
                "Estimate risk",
                type="primary",
                width="stretch",
            )

        if submitted:
            row = pd.DataFrame([collected], columns=FEATURES)
            model = artifact["models"][model_name]
            probability = float(model.predict_proba(row)[0, 1])

            st.markdown("---")
            result_columns = st.columns([1, 2])
            with result_columns[0]:
                if probability >= 0.5:
                    st.error("Model prediction: higher predicted risk")
                else:
                    st.success("Model prediction: lower predicted risk")
            with result_columns[1]:
                st.metric("Model-estimated probability", f"{probability:.1%}")
                st.progress(probability)
                st.caption(
                    f"Model: {model_name}. The 0.5 cutoff is a classification "
                    "threshold, not a medical decision threshold."
                )

    with performance_tab:
        st.subheader("Repeated nested cross-validation")
        st.caption(
            "Each outer validation fold is kept out of preprocessing, tuning, and "
            "model selection. Values below are mean ± standard deviation over "
            "repeated folds, not independent-sample confidence intervals."
        )
        comparison_rows = []
        for name, result in artifact["comparison"].items():
            row = {
                "Model": name,
                "full_data_cv_roc_auc": result["full_data_cv_roc_auc"],
            }
            for metric, summary in result["outer_cv_mean_std"].items():
                row[f"{metric}_mean"] = summary["mean"]
                row[f"{metric}_std"] = summary["std"]
            comparison_rows.append(row)
        comparison = pd.DataFrame(comparison_rows).set_index("Model")

        metric_columns = st.columns(4)
        for column, metric, label in zip(
            metric_columns,
            ("accuracy", "recall", "specificity", "roc_auc"),
            ("Accuracy", "Recall", "Specificity", "ROC-AUC"),
        ):
            column.metric(
                f"{label} · {model_name}",
                f"{comparison.loc[model_name, f'{metric}_mean']:.1%}",
                delta=f"SD {comparison.loc[model_name, f'{metric}_std']:.1%}",
            )

        selection_metrics = artifact["model_selection"]["outer_cv_mean_std"]
        st.markdown("#### Nested model-selection procedure")
        selection_columns = st.columns(4)
        for column, metric, label in zip(
            selection_columns,
            ("accuracy", "recall", "specificity", "roc_auc"),
            ("Accuracy", "Recall", "Specificity", "ROC-AUC"),
        ):
            stats = selection_metrics[metric]
            column.metric(
                label,
                f"{stats['mean']:.1%}",
                delta=f"SD {stats['std']:.1%}",
            )
        st.caption(
            "This evaluates choosing among the candidate models using only each "
            "outer training fold's inner cross-validation."
        )

        st.markdown("#### Metric comparison")
        st.bar_chart(
            comparison[
                [
                    "accuracy_mean",
                    "balanced_accuracy_mean",
                    "precision_mean",
                    "recall_mean",
                    "specificity_mean",
                    "f1_mean",
                    "roc_auc_mean",
                ]
            ],
            y_label="Score",
        )
        table = comparison[
            [
                "full_data_cv_roc_auc",
                "accuracy_mean",
                "accuracy_std",
                "balanced_accuracy_mean",
                "balanced_accuracy_std",
                "precision_mean",
                "precision_std",
                "recall_mean",
                "recall_std",
                "specificity_mean",
                "specificity_std",
                "f1_mean",
                "f1_std",
                "roc_auc_mean",
                "roc_auc_std",
                "brier_score_mean",
                "brier_score_std",
            ]
        ].rename(
            columns={
                "full_data_cv_roc_auc": "Full-data CV AUC (selection only)",
                "accuracy_mean": "Accuracy mean",
                "accuracy_std": "Accuracy SD",
                "balanced_accuracy_mean": "Balanced accuracy mean",
                "balanced_accuracy_std": "Balanced accuracy SD",
                "precision_mean": "Precision mean",
                "precision_std": "Precision SD",
                "recall_mean": "Recall mean",
                "recall_std": "Recall SD",
                "specificity_mean": "Specificity mean",
                "specificity_std": "Specificity SD",
                "f1_mean": "F1 mean",
                "f1_std": "F1 SD",
                "roc_auc_mean": "ROC-AUC mean",
                "roc_auc_std": "ROC-AUC SD",
                "brier_score_mean": "Brier score mean",
                "brier_score_std": "Brier score SD",
            }
        )
        st.dataframe(
            table.style.format("{:.3f}"),
            width="stretch",
        )

        st.markdown("#### Outer-fold ROC curves and confusion matrices")
        chart_columns = st.columns(2)
        for column, name in zip(chart_columns, artifact["models"]):
            file_stem = name.lower().replace(" ", "_")
            roc_path = REPORT_DIR / f"{file_stem}_roc_curve.png"
            matrix_path = REPORT_DIR / f"{file_stem}_confusion_matrix.png"
            with column:
                st.markdown(f"**{name}**")
                if roc_path.exists():
                    st.image(str(roc_path), caption=f"{name} ROC curve")
                if matrix_path.exists():
                    st.image(str(matrix_path), caption=f"{name} confusion matrix")
                if not roc_path.exists() and not matrix_path.exists():
                    st.info("Run `python training.py` to generate diagnostic plots.")

        st.markdown("#### Permutation feature importance")
        importance = pd.DataFrame.from_dict(
            artifact["permutation_importance"], orient="index"
        ).sort_values("mean")
        st.bar_chart(importance, x_label="Mean decrease in validation ROC-AUC")
        importance_plot = REPORT_DIR / "permutation_feature_importance.png"
        if importance_plot.exists():
            st.image(str(importance_plot))
        st.caption(
            "Importance is calculated on outer validation folds for the model "
            "selected within each corresponding training fold. It describes "
            "predictive association, not causation."
        )

    with data_tab:
        st.subheader("Target distribution")
        try:
            dataset = load_dataset()
        except Exception as exc:
            st.error(f"Could not load the dataset for visualization: {exc}")
        else:
            target_counts = (
                dataset["target"]
                .value_counts()
                .sort_index()
                .rename(index={0: "No heart disease", 1: "Heart disease"})
                .rename("Patients")
                .to_frame()
            )
            st.bar_chart(target_counts, y="Patients", y_label="Patients")
            st.caption(
                f"Showing {len(dataset)} records after the same cleaning rules "
                "used for model training."
            )

            st.subheader("Feature correlation")
            correlation = dataset.corr(numeric_only=True)
            fig, ax = plt.subplots(figsize=(11, 8))
            image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
            ax.set_xticks(range(len(correlation.columns)))
            ax.set_yticks(range(len(correlation.columns)))
            ax.set_xticklabels(correlation.columns, rotation=45, ha="right")
            ax.set_yticklabels(correlation.columns)
            fig.colorbar(image, ax=ax, label="Correlation")
            ax.set_title("Correlation matrix for cleaned dataset")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.warning(
        "This application is for research/educational use only. It is not a "
        "diagnosis, screening recommendation, or substitute for professional "
        "medical care."
    )


if __name__ == "__main__":
    main()
