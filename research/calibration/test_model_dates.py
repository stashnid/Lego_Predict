import unittest
from unittest.mock import patch

import pandas as pd

from research.calibration.dataset import learn_on_fixed_tests
from research.calibration.run import build_outcomes, cohort_labels, rolling_h2


class ModelTimingTests(unittest.TestCase):
    def test_learning_curve_uses_original_thresholds_for_both_training_sets_and_test(self):
        rows = []
        for year, maturity, original_count, recovered_count in (
            (2016, "2020-01", 120, 40),
            (2021, "2025-01", 4, 4),
        ):
            for value in range(original_count + recovered_count):
                rows.append({
                    "set_id": f"{year}-{value}",
                    "retirement_year_proxy": year,
                    "purchase_year": year,
                    "full_exact_cohort_observation_window": True,
                    "exact_label_available_month": maturity,
                    "exact": float(value),
                    "polish_status_conflict": False,
                    "baseline_group": "original_scope" if value < original_count else "recovered_price",
                })
        observed = {}

        def check_labels(train, test):
            self.assertEqual(test.set_index("set_id").loc["2021-3", "is_top"], 1)
            for row in train.itertuples():
                self.assertEqual(row.is_top, int(row.exact >= 89.25))
            observed[len(train)] = int(train["is_top"].sum())
            return 0.5, 0.25, 0.25

        with patch("research.calibration.dataset.score", side_effect=check_labels):
            _, folds = learn_on_fixed_tests(pd.DataFrame(rows), "exact")

        self.assertEqual(folds[-1]["test_positives"], 1)
        self.assertEqual(observed[120], 30)
        self.assertEqual(observed[160], 70)

    def test_exact_cohort_does_not_require_nearby_months(self):
        sample = pd.DataFrame({
            "set_id": ["A"],
            "retirement_date_proxy": ["2022-01-15"],
            "retirement_year_proxy": [2022],
            "base_month_proxy": ["2022-01"],
            "pl_rrp_legacy_candidate": [100.0],
            "polish_status_conflict": [False],
        })
        prices = {("A", "2025-01"): 200.0, ("A", "2025-12"): 250.0}
        cpi = {"2022-01": 100.0, "2025-01": 100.0, "2025-12": 100.0}

        outcomes = build_outcomes(sample, prices, cpi, pd.Period("2025-12", "M"), 36)
        self.assertFalse(outcomes.loc[0, "full_cohort_observation_window"])
        self.assertTrue(outcomes.loc[0, "full_exact_cohort_observation_window"])
        self.assertEqual(outcomes.loc[0, "label_available_month"], "2026-04")
        self.assertEqual(outcomes.loc[0, "exact_label_available_month"], "2026-01")
        self.assertTrue(cohort_labels(outcomes, "nearby").empty)
        self.assertEqual(cohort_labels(outcomes, "exact")["label_available_month"].tolist(), ["2026-01"])

    def test_monthly_forecast_uses_only_labels_before_the_release_month(self):
        rows = []
        for cohort, release, maturity, size in (
            (2016, "2016-06", "2020-04", 60),
            (2017, "2017-06", "2021-04", 60),
            (2018, "2018-06", "2021-05", 60),
            (2021, "2021-04", "2025-04", 8),
            (2022, "2021-05", "2026-04", 8),
        ):
            for example in range(size):
                rows.append({
                    "set_id": f"{cohort}-{example}",
                    "retirement_year_proxy": cohort,
                    "purchase_year": int(release[:4]),
                    "base_month_proxy": release,
                    "label_available_month": maturity,
                    "is_top": int(example % 4 == 0),
                    "theme": "City",
                    "theme_group": "Modern day",
                    "channel": "Retail",
                    "ln_rrp": float(example),
                    "pieces_100": 1.0,
                    "minifigs_combined": 1.0,
                })
        labelled = pd.DataFrame(rows)
        predictions, folds = rolling_h2(labelled, "purchase_year", month_column="base_month_proxy")
        by_month = {fold["forecast_month"]: fold for fold in folds}

        self.assertEqual(by_month["2021-04"]["train_n"], 60)
        self.assertEqual(by_month["2021-04"]["status"], "insufficient_mature_training")
        self.assertEqual(by_month["2021-05"]["train_n"], 120)
        self.assertEqual(by_month["2021-05"]["last_train_label_month"], "2021-04")
        self.assertEqual(predictions["forecast_month"].unique().tolist(), ["2021-05"])
        self.assertEqual(len(predictions), 8)

        annual_predictions, annual_folds = rolling_h2(labelled, "purchase_year")
        self.assertTrue(annual_predictions.empty)
        self.assertEqual(annual_folds[-1]["forecast_month"], "2021-01")
        self.assertEqual(annual_folds[-1]["train_n"], 60)


if __name__ == "__main__":
    unittest.main()
