import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import pandas as pd

from config import FEATURES, MODEL_PATH


FIELD_OPTIONS = {
    "sex": [
        ("0 - Female", 0),
        ("1 - Male", 1),
    ],
    "cp": [
        ("0 - Typical angina", 0),
        ("1 - Atypical angina", 1),
        ("2 - Non-anginal pain", 2),
        ("3 - Asymptomatic", 3),
    ],
    "fbs": [
        ("0 - No", 0),
        ("1 - Yes", 1),
    ],
    "restecg": [
        ("0 - Normal", 0),
        ("1 - ST-T abnormality", 1),
        ("2 - Left ventricular hypertrophy", 2),
    ],
    "exang": [
        ("0 - No", 0),
        ("1 - Yes", 1),
    ],
    "slope": [
        ("0 - Upsloping", 0),
        ("1 - Flat", 1),
        ("2 - Downsloping", 2),
    ],
    "ca": [
        ("0 vessels", 0),
        ("1 vessel", 1),
        ("2 vessels", 2),
        ("3 vessels", 3),
    ],
    "thal": [
        ("1 - Fixed defect", 1),
        ("2 - Normal", 2),
        ("3 - Reversible defect", 3),
    ],
}

FIELD_LABELS = {
    "age": "Age (years)",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl",
    "restecg": "Resting ECG result",
    "thalach": "Maximum heart rate",
    "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (oldpeak)",
    "slope": "Peak exercise ST slope",
    "ca": "Major vessels colored",
    "thal": "Thalassemia",
}

FIELD_HINTS = {
    "age": "29–77",
    "trestbps": "94–200",
    "chol": "126–564",
    "thalach": "71–202",
    "oldpeak": "0.0–6.2",
}


class HeartDiseaseApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Heart Disease Risk Predictor")
        self.root.geometry("760x760")
        self.root.minsize(680, 620)

        self.artifact = self.load_artifact()
        self.model_vars = {}

        self.configure_styles()
        self.build_ui()

    def configure_styles(self):
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"))
        style.configure("Section.TLabelframe.Label", font=("Segoe UI", 11, "bold"))
        style.configure("Result.TLabel", font=("Segoe UI", 12))
        style.configure("Predict.TButton", font=("Segoe UI", 11, "bold"), padding=8)

    def load_artifact(self):
        if not MODEL_PATH.exists():
            messagebox.showwarning(
                "Model not found",
                "No trained model was found.\n"
                "Run: python training.py",
            )
            return None
        try:
            return joblib.load(MODEL_PATH)
        except Exception as exc:
            messagebox.showerror("Could not load model", str(exc))
            return None

    def build_ui(self):
        container = ttk.Frame(self.root, padding=18)
        container.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            container,
            text="Heart Disease Risk Predictor",
            style="Title.TLabel",
        ).pack(anchor=tk.W, pady=(0, 4))
        ttk.Label(
            container,
            text="Enter patient measurements and select a trained model.",
            foreground="#555555",
        ).pack(anchor=tk.W, pady=(0, 12))

        form = ttk.LabelFrame(container, text="Patient information", style="Section.TLabelframe")
        form.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(form, borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(form, orient=tk.VERTICAL, command=canvas.yview)
        scroll_frame = ttk.Frame(canvas, padding=12)
        scroll_frame.bind(
            "<Configure>",
            lambda event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        for index, feature in enumerate(FEATURES):
            row = index // 2
            column = (index % 2) * 2
            ttk.Label(scroll_frame, text=FIELD_LABELS[feature]).grid(
                row=row, column=column, sticky=tk.W, padx=(0, 8), pady=7
            )
            hint = FIELD_HINTS.get(feature)
            if feature in FIELD_OPTIONS:
                options = FIELD_OPTIONS[feature]
                display_values = [label for label, _ in options]
                var = tk.StringVar(scroll_frame)
                widget = ttk.Combobox(
                    scroll_frame,
                    textvariable=var,
                    values=display_values,
                    state="readonly",
                    width=28,
                )
                widget.current(0)
                var._options = {label: value for label, value in options}
            else:
                var = tk.StringVar(scroll_frame)
                widget = ttk.Entry(scroll_frame, textvariable=var, width=30)
                if hint:
                    ttk.Label(scroll_frame, text=f"Range: {hint}", foreground="#777777").grid(
                        row=row, column=column + 1, sticky=tk.W
                    )
            widget.grid(row=row, column=column + 1, sticky=tk.W, pady=7)
            self.model_vars[feature] = var

        controls = ttk.Frame(container, padding=(0, 12, 0, 0))
        controls.pack(fill=tk.X)

        ttk.Label(controls, text="Model").grid(row=0, column=0, padx=(0, 8))
        model_names = []
        if self.artifact:
            model_names = list(self.artifact["models"].keys())
        self.model_choice = tk.StringVar(value=self.artifact["best_model_name"] if self.artifact else "")
        model_box = ttk.Combobox(
            controls,
            textvariable=self.model_choice,
            values=model_names,
            state="readonly",
            width=24,
        )
        model_box.grid(row=0, column=1)

        predict_button = ttk.Button(
            controls,
            text="Predict Risk",
            command=self.predict,
            style="Predict.TButton",
        )
        predict_button.grid(row=0, column=2, padx=12)

        ttk.Button(controls, text="Clear", command=self.clear).grid(row=0, column=3)

        self.result_var = tk.StringVar(
            value="Train a model or load an existing model to begin.",
        )
        result = ttk.Label(
            container,
            textvariable=self.result_var,
            style="Result.TLabel",
            anchor=tk.CENTER,
            justify=tk.CENTER,
            foreground="#333333",
            wraplength=700,
        )
        result.pack(fill=tk.X, pady=(12, 4))

        ttk.Label(
            container,
            text="Research/educational use only. This tool does not diagnose heart disease.",
            foreground="#9a3a3a",
            font=("Segoe UI", 9),
            anchor=tk.CENTER,
        ).pack(fill=tk.X, pady=(4, 0))

        root_menu = tk.Menu(self.root)
        help_menu = tk.Menu(root_menu, tearoff=0)
        help_menu.add_command(label="Encoding guide", command=self.show_encoding_guide)
        help_menu.add_command(label="About", command=self.show_about)
        root_menu.add_cascade(label="Help", menu=help_menu)
        self.root.config(menu=root_menu)

    def clear(self):
        for feature, var in self.model_vars.items():
            if feature in FIELD_OPTIONS:
                var.set(var._options and next(iter(var._options)))
            else:
                var.set("")
        self.result_var.set("Fields cleared.")

    def get_input_row(self):
        row = {}
        from config import INPUT_RANGES

        for feature in FEATURES:
            var = self.model_vars[feature]
            raw = var.get().strip()
            if not raw:
                raise ValueError(f"{FIELD_LABELS[feature]} is required.")

            if feature in FIELD_OPTIONS:
                if not hasattr(var, "_options") or raw not in var._options:
                    raise ValueError(f"Choose a valid value for {FIELD_LABELS[feature]}.")
                value = var._options[raw]
            else:
                try:
                    value = float(raw) if feature == "oldpeak" else int(raw)
                except ValueError:
                    raise ValueError(f"{FIELD_LABELS[feature]} must be numeric.")

            low, high = INPUT_RANGES[feature]
            if value < low or value > high:
                raise ValueError(
                    f"{FIELD_LABELS[feature]} must be from {low} to {high}."
                )
            row[feature] = value
        return pd.DataFrame([row], columns=FEATURES)

    def predict(self):
        if not self.artifact:
            messagebox.showerror(
                "Model unavailable",
                "Train the models first with: python training.py",
            )
            return
        try:
            row = self.get_input_row()
            model_name = self.model_choice.get()
            model = self.artifact["models"][model_name]
            probability = float(model.predict_proba(row)[0, 1])
            label = "Heart disease" if probability >= 0.5 else "No heart disease"

            if probability >= 0.8:
                confidence = "high"
            elif probability >= 0.6:
                confidence = "moderate"
            else:
                confidence = "low"

            self.result_var.set(
                f"{label}\n"
                f"Predicted risk: {probability:.1%}  •  Model confidence: {confidence}  •  "
                f"Model: {model_name}"
            )
        except (KeyError, ValueError) as exc:
            messagebox.showerror("Invalid input", str(exc))

    def show_encoding_guide(self):
        messagebox.showinfo(
            "Dataset encoding guide",
            "This application uses the repository dataset encoding:\n\n"
            "CP: 0 typical, 1 atypical, 2 non-anginal, 3 asymptomatic\n"
            "Slope: 0 upsloping, 1 flat, 2 downsloping\n"
            "Thal: 1 fixed defect, 2 normal, 3 reversible defect\n"
            "ca: 0–3 visible major vessels\n\n"
            "The supplied PDF uses alternate numbering. It is not mixed with "
            "dataset values.",
        )

    def show_about(self):
        comparison = ""
        if self.artifact:
            comparison = "\n\nHeld-out model performance:\n"
            for name, values in self.artifact["comparison"].items():
                comparison += (
                    f"{name}: AUC {values['test_metrics']['roc_auc']:.3f}, "
                    f"accuracy {values['test_metrics']['accuracy']:.3f}\n"
                )
        messagebox.showinfo(
            "About",
            "KNN and Random Forest heart disease predictor.\n"
            "The model uses 13 clinical features and stratified evaluation."
            + comparison,
        )


def main():
    root = tk.Tk()
    HeartDiseaseApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
