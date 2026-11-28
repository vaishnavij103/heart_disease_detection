import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import FEATURES
from sklearn.neighbors import KNeighborsClassifier

from training import calculate_metrics, load_and_clean_data, make_pipeline


class ProjectTests(unittest.TestCase):
    def test_dataset_loads_and_has_expected_features(self):
        df, report = load_and_clean_data()
        self.assertEqual(list(df.columns), FEATURES + ["target"])
        self.assertGreater(report["final_rows"], 280)
        self.assertEqual(set(report["target_counts"]), {0, 1})

    def test_no_duplicate_rows_after_cleaning(self):
        df, _ = load_and_clean_data()
        self.assertFalse(df.duplicated().any())

    def test_unknown_category_codes_are_retained_as_missing(self):
        df, report = load_and_clean_data()
        self.assertEqual(
            report["final_rows"],
            report["initial_rows"] - report["duplicate_rows_removed"],
        )
        self.assertGreater(report["sentinel_values_treated_as_missing"]["ca=4"], 0)
        self.assertGreater(report["sentinel_values_treated_as_missing"]["thal=0"], 0)
        self.assertGreater(df["ca"].isna().sum(), 0)
        self.assertGreater(df["thal"].isna().sum(), 0)

    def test_preprocessing_pipeline_handles_unknown_category_codes(self):
        df, _ = load_and_clean_data()
        model = make_pipeline(KNeighborsClassifier(n_neighbors=3))
        model.fit(df[FEATURES], df["target"])
        self.assertEqual(len(model.predict_proba(df[FEATURES].iloc[:1])), 1)

    def test_auc_metrics_use_probability_scores(self):
        metrics = calculate_metrics([0, 1], [0.2, 0.8])
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
