from datetime import date
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from research.calibration.dataset import calibrate_baselines
from research.calibration.historical import combined_labels, price_outcomes
from research.calibration.run import build_outcomes, rolling_h2
from update_2026.build_research_dataset import fresh_history, published_history, release_listings


class OutcomeTests(unittest.TestCase):
    def test_first_price_month_must_cover_start_of_retirement_cohort(self):
        sample = pd.DataFrame({
            "set_id": ["A", "B"],
            "retirement_date_proxy": ["2015-07-01", "2016-01-01"],
            "retirement_year_proxy": [2015, 2016],
            "base_month_proxy": ["2015-01", "2016-01"],
            "pl_rrp_legacy_candidate": [100.0, 100.0],
        })
        prices = {("A", "2018-07"): 200.0, ("B", "2019-01"): 200.0}
        cpi = dict.fromkeys(["2015-01", "2016-01", "2018-07", "2019-01"], 100.0)
        outcomes = build_outcomes(sample, prices, cpi, pd.Period("2026-10", "M"), 36)
        self.assertTrue(outcomes["exact"].notna().all())
        self.assertEqual(outcomes["full_cohort_observation_window"].tolist(), [False, True])

        before = build_outcomes(sample.iloc[:1], {("A", "2019-01"): 200.0},
                                cpi, pd.Period("2026-10", "M"), 36)
        self.assertEqual(before["outcome_status_calibrated"].tolist(), ["target_before_history"])

    def test_open_horizon_and_unfinished_nearby_window_are_not_labelled(self):
        sample = pd.DataFrame({
            "set_id": ["A", "B", "C"],
            "retirement_date_proxy": ["2021-06-15", "2021-07-02", "2021-06-01"],
            "retirement_year_proxy": [2021, 2021, 2021],
            "base_month_proxy": ["2021-01"] * 3,
            "pl_rrp_legacy_candidate": [100.0] * 3,
        })
        prices = {("A", "2026-05"): 200.0, ("A", "2026-07"): 600.0,
                  ("B", "2026-06"): 400.0, ("C", "2026-06"): 400.0}
        cpi = {"2021-01": 100.0, "2026-05": 200.0, "2026-06": 200.0, "2026-07": 200.0}
        early = build_outcomes(sample, prices, cpi, pd.Period("2026-06", "M"), 60)
        self.assertEqual(early["outcome_status_calibrated"].tolist(),
                         ["window_after_cutoff", "target_after_cutoff", "exact"])
        self.assertTrue(early.loc[:1, "nearby"].isna().all())
        self.assertAlmostEqual(early.loc[2, "exact"], np.log(2))
        mature = build_outcomes(sample, prices, cpi, pd.Period("2026-10", "M"), 60)
        self.assertEqual(mature.loc[0, "price_months"], "2026-05|2026-07")
        self.assertAlmostEqual(mature.loc[0, "nearby"], np.log(2))


class ForecastTests(unittest.TestCase):
    def test_training_requires_complete_cohort_labels_before_forecast(self):
        rows = []
        for year, cohort, maturity, size in [
            (2015, 2015, "2019-04", 50),
            (2016, 2016, "2020-04", 50),
            (2017, 2017, "2022-01", 50),
            (2022, 2022, "2026-04", 8),
        ]:
            for i in range(size):
                rows.append({
                    "set_id": f"{year}-{i}", "purchase_year": year, "retirement_year_proxy": cohort,
                    "label_available_month": maturity, "is_top": int(i % 4 == 0),
                    "theme": "City", "theme_group": "Modern day", "channel": "Retail",
                    "ln_rrp": float(i), "pieces_100": float(i % 4), "minifigs_combined": 1.0,
                })
        predictions, folds = rolling_h2(pd.DataFrame(rows), "purchase_year")
        self.assertEqual(folds[-1]["train_n"], 100)
        self.assertEqual(folds[-1]["last_train_label_month"], "2020-04")
        self.assertEqual(folds[-1]["status"], "evaluated")
        self.assertEqual(len(predictions), 8)
        self.assertTrue(predictions["p"].between(0, 1).all())
        self.assertTrue(predictions["p_platt"].isna().all())


class HistoricalTests(unittest.TestCase):
    def test_unknown_month_uses_cpi_bounds_from_the_release_year(self):
        sample = pd.DataFrame({
            "set_id": ["A"], "release_year": [2014], "purchase_year": [2015],
            "older_release": [True], "pl_release_date_listed": [None],
            "retirement_year_proxy": [2016], "retirement_date_proxy": ["2016-07-01"],
            "rrp_source": ["archived_catalogue"], "polish_status_conflict": [False],
            "candidate_status": ["older_release_date_uncertain"],
            "base_month_proxy": ["2015-01"], "pl_rrp_legacy_candidate": [100.0],
        })
        prices = pd.DataFrame({
            "set_id": ["A"], "month": ["2019-07"], "price_pln": [200.0],
            "observation_status": ["observed"], "month_in_progress": [False],
        })
        cpi = pd.Series(100.0, index=pd.period_range("2014-01", "2014-12", freq="M").astype(str))
        cpi.loc[["2014-02", "2014-10"]] = [90.0, 110.0]
        cpi.loc["2015-01"] = 105.0
        cpi.loc["2019-07"] = 100.0
        result = price_outcomes(sample, prices, cpi, 36).iloc[0]
        self.assertEqual(result["purchase_year"], 2014)
        self.assertAlmostEqual(result["growth_low"], np.log(1.8))
        self.assertAlmostEqual(result["growth_high"], np.log(2.2))

    def test_unknown_label_stays_blank_when_growth_can_cross_threshold(self):
        sample = pd.DataFrame({
            "full_window": [True] * 4, "retirement_year_proxy": [2016] * 4,
            "growth_low": [0.0, 1.0, 2.0, 3.5], "growth_high": [0.0, 1.0, 3.0, 3.5],
        })
        labels = combined_labels(sample)["is_top"]
        self.assertEqual(labels.iloc[[0, 1, 3]].tolist(), [0, 0, 1])
        self.assertTrue(pd.isna(labels.iloc[2]))


class PriceSourceTests(unittest.TestCase):
    def test_release_csv_excludes_future_release_and_collection_dates(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "listings.csv"
            pd.DataFrame({
                "set_id": ["001-1", "002-1", "003-1"],
                "set_number": ["001", "002", "003"],
                "release_date_listed": ["2026-11-28", "2026-11-29", "2026-11-01"],
                "collected_on": ["2026-11-28", "2026-11-27", "2026-11-29"],
                "name_listed": ["Set"] * 3, "pl_rrp_as_listed": [100] * 3,
                "current_offer_pln": [100] * 3, "product_url": ["product"] * 3, "source_url": ["source"] * 3,
            }).to_csv(path, index=False)
            args = SimpleNamespace(release_listings_csv=path, as_of=date(2026, 11, 28))
            listings = release_listings(args, None)
            self.assertEqual(listings["set_number"].tolist(), ["001"])

    def test_daily_prices_quarantine_month_with_mismatched_variant(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "daily.csv"
            pd.DataFrame({
                "url": ["known", "known", "known"], "set_no": ["001-1", "001-2", "001-1"],
                "date": ["2026-09-01", "2026-09-02", "2026-10-01"], "price_pln": [100, 120, 140],
            }).to_csv(path, index=False)
            args = SimpleNamespace(promoklocki_daily=path, as_of=date(2026, 11, 28))
            monthly, _ = fresh_history(args, {"known": "001-1"})
            self.assertEqual(monthly["observation_status"].tolist(), ["catalogue_identity_unverified", "observed"])
            self.assertTrue(pd.isna(monthly.loc[0, "price_pln"]))
            self.assertEqual(monthly.loc[1, "price_pln"], 140)

    def test_frozen_history_excludes_pages_collected_after_snapshot_date(self):
        with TemporaryDirectory() as folder:
            cache = Path(folder) / "prices.jsonl.gz"
            records = [
                {"source_url": "old", "retrieved_at_utc": "2026-11-28T12:00:00Z", "set_id": "A"},
                {"source_url": "future", "retrieved_at_utc": "2026-11-29T00:01:00Z", "set_id": "B"},
            ]
            with gzip.open(cache, "wt", encoding="utf-8") as stream:
                for record in records:
                    record.update(status="ok", chart=[["2026-10-01", 100.0, "month"]],
                                  published_monthly_table=[], catalogue_pln_as_displayed=60.0)
                    stream.write(json.dumps(record) + "\n")
            args = SimpleNamespace(promoklocki_cache=cache, as_of=date(2026, 11, 28))
            for table in published_history(args, {"old": "A", "future": "B"}):
                self.assertEqual(table["set_id"].tolist(), ["A"])


class BaselineTests(unittest.TestCase):
    def test_recovers_matching_price_and_flags_conflicts(self):
        sample = pd.DataFrame({
            "set_id": ["A", "B", "C", "D"],
            "category": ["Normal"] * 4, "theme": ["City"] * 4,
            "subtheme": [""] * 4, "lego_status_2023": ["Retired"] * 4,
            "licensed_theme_group_proxy": [False] * 4, "pieces": [100] * 4,
            "minifigs": [1] * 4, "rebrickable_minifigs": [1] * 4, "sales_channel": ["Retail"] * 4,
            "base_month_proxy": ["2020-01"] * 4, "release_year": [2020] * 4,
            "pl_release_date_listed": ["2020-01-01"] * 3 + ["2022-01-01"],
            "release_date_proxy": ["2020-01-01"] * 4, "retirement_date_proxy": ["2021-01-01"] * 4,
            "pl_rrp_legacy_candidate": [np.nan, 100.0, np.nan, 100.0],
            "catalogue_pln_as_displayed": [100.0, 120.0, np.nan, 100.0],
        })
        listings = pd.DataFrame({"pl_rrp_as_listed": [100.0, 120.0, 100.0, 100.0]}, index=["A", "B", "C", "D"])
        calibrated = calibrate_baselines(sample, listings)
        self.assertEqual(calibrated["candidate_status"].tolist(),
                         ["eligible", "conflicting_catalogue_price", "missing_catalogue_price", "inconsistent_release_date"])
        self.assertEqual(calibrated.loc[0, "pl_rrp_legacy_candidate"], 100.0)
        self.assertEqual(calibrated.loc[0, "rrp_source"], "promoklocki_consensus")
        self.assertTrue(calibrated.loc[[1, 2], "pl_rrp_legacy_candidate"].isna().all())


if __name__ == "__main__":
    unittest.main()
