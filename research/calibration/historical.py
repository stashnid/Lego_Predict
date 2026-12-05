"""Test whether earlier releases expand the training history without inventing release dates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import calibrate_baselines, score
from .run import CPI_LAG, ROOT, read_table


PRICE_TABLES = {
    "monthly_minimum": "promoklocki_current_monthly_min",
    "archived_monthly_maximum": "promoklocki_monthly_history",
}


def historical_candidates(snapshot):
    catalog = read_table(snapshot, "set_catalog")
    candidates = read_table(snapshot, "analysis_3y_current_candidates")
    listings = read_table(snapshot, "promoklocki_release_listings").dropna(subset=["set_id"]).set_index("set_id")
    # At a 60-month horizon even sets that retired in 2013 can have an
    # observed target. The snapshot candidate table starts at 2015.
    older = catalog.loc[catalog["retirement_year_proxy"].between(2013, 2014)].copy()
    local_date = older["pl_release_date_listed"]
    older["base_month_proxy"] = local_date.fillna(older["release_date_proxy"]).str[:7]
    older["base_month_source"] = np.where(local_date.notna(), "promoklocki_polish_release_listing",
                                          "brickset_availability_date_proxy")
    combined = pd.concat([candidates, older], ignore_index=True)
    return calibrate_baselines(combined, listings)


def price_outcomes(sets, prices, cpi, horizon):
    observed = prices.loc[
        prices["observation_status"].eq("observed") & prices["price_pln"].gt(0)
        & prices["set_id"].notna() & ~prices["month_in_progress"],
        ["set_id", "month", "price_pln"],
    ]
    observed = observed.drop_duplicates(["set_id", "month"], keep=False)
    start = pd.Period(observed["month"].min(), freq="M")
    end = pd.Period(min(observed["month"].max(), cpi.index.max()), freq="M")
    exact = sets["candidate_status"].eq("eligible")
    release_year_only = (
        sets["older_release"] & sets["pl_release_date_listed"].isna()
        & sets["release_year"].le(sets["retirement_year_proxy"])
        & sets["rrp_source"].eq("archived_catalogue") & ~sets["polish_status_conflict"]
        & sets["candidate_status"].isin(["older_release_date_uncertain", "inconsistent_release_date"])
    )
    frame = sets.loc[exact | release_year_only].copy()
    frame["release_precision"] = np.where(exact.loc[frame.index], "known_month", "catalogue_year_only")
    frame["purchase_year"] = frame["purchase_year"].where(frame["release_precision"].eq("known_month"),
                                                            frame["release_year"])
    retirement = pd.PeriodIndex(frame["retirement_date_proxy"], freq="M")
    frame["target_month"] = (retirement + horizon).astype(str)
    cohort_year = frame["retirement_year_proxy"].astype(int).astype(str)
    first_needed = pd.PeriodIndex(cohort_year + "-01", freq="M") + horizon
    last_needed = pd.PeriodIndex(cohort_year + "-12", freq="M") + horizon
    frame["full_window"] = (first_needed >= start) & (last_needed <= end)
    frame["label_available_month"] = (last_needed + CPI_LAG).astype(str)
    frame = frame.merge(observed, left_on=["set_id", "target_month"], right_on=["set_id", "month"],
                        how="left", validate="one_to_one").drop(columns="month")
    end_cpi = frame["target_month"].map(cpi)
    target = frame["target_month"].le(str(end)) & frame["price_pln"].notna() & end_cpi.notna()
    base = frame["base_month_proxy"].map(cpi)
    minimum_cpi, maximum_cpi = base.copy(), base.copy()
    for row in frame.loc[frame["release_precision"].eq("catalogue_year_only") & target].itertuples():
        year = int(row.release_year)
        through = min(f"{year}-12", row.retirement_date_proxy[:7])
        months = pd.period_range(f"{year}-01", through, freq="M").astype(str)
        values = cpi.reindex(months)
        valid = len(values) > 0 and values.notna().all()
        minimum_cpi.loc[row.Index] = values.min() if valid else np.nan
        maximum_cpi.loc[row.Index] = values.max() if valid else np.nan
    factor = frame["price_pln"].div(frame["pl_rrp_legacy_candidate"]).div(end_cpi).where(target)
    frame["growth_low"] = np.log(factor * minimum_cpi)
    frame["growth_high"] = np.log(factor * maximum_cpi)
    return frame


def assign_labels(frame, lower_threshold, upper_threshold):
    frame = frame.copy()
    top = frame["growth_low"].ge(upper_threshold)
    outside = frame["growth_high"].lt(lower_threshold)
    frame["is_top"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    frame.loc[top, "is_top"] = 1
    frame.loc[outside, "is_top"] = 0
    return frame


def combined_labels(frame):
    qualified = frame.loc[frame["full_window"]].dropna(subset=["growth_low", "growth_high"])
    grouped = qualified.groupby("retirement_year_proxy")
    low = grouped["growth_low"].transform("quantile", q=.75)
    high = grouped["growth_high"].transform("quantile", q=.75)
    return assign_labels(qualified, low, high)


def fixed_test_backtest(frame):
    qualified = frame.loc[frame["full_window"]].dropna(subset=["growth_low", "growth_high"])
    known = qualified.loc[qualified["release_precision"].eq("known_month")]
    threshold = known.groupby("retirement_year_proxy")["growth_low"].quantile(.75)
    aligned = qualified["retirement_year_proxy"].map(threshold)
    matched = assign_labels(qualified, aligned, aligned).dropna(subset="is_top")
    matched["is_top"] = matched["is_top"].astype(int)
    reference = matched.loc[matched["release_precision"].eq("known_month")]
    results = []
    for year, test in reference.groupby("purchase_year"):
        available = matched["purchase_year"].lt(year) & matched["label_available_month"].lt(f"{year}-01")
        extended = matched.loc[available]
        original = extended.loc[extended["release_precision"].eq("known_month")]
        if len(original) < 100 or original["is_top"].nunique() < 2 or test["is_top"].nunique() < 2:
            continue
        auc, _, _ = score(original, test)
        auc_extended, _, _ = score(extended, test)
        results.append({
            "purchase_year": int(year), "test_n": len(test),
            "original_train_n": len(original), "extended_train_n": len(extended),
            "complete_train_cohorts": int(original["retirement_year_proxy"].nunique()),
            "original_auc": auc, "extended_auc": auc_extended,
        })
    return results


def compare_price_measures(minimum, maximum):
    columns = ["set_id", "retirement_year_proxy", "target_month", "price_pln", "growth_low"]
    left, right = [
        frame.loc[frame["full_window"] & frame["release_precision"].eq("known_month"), columns].dropna()
        for frame in (minimum, maximum)
    ]
    both = left.merge(right, on=columns[:3], validate="one_to_one", suffixes=("_min", "_max"))
    if both.empty:
        return {"shared_sets": 0}
    groups = both.groupby("retirement_year_proxy")
    min_top = both["growth_low_min"].ge(groups["growth_low_min"].transform("quantile", q=.75))
    max_top = both["growth_low_max"].ge(groups["growth_low_max"].transform("quantile", q=.75))
    return {
        "shared_sets": len(both),
        "discordant_top_labels": int(min_top.ne(max_top).sum()),
        "median_maximum_above_minimum_pct": float(100 * (both["price_pln_max"] / both["price_pln_min"] - 1).median()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "data/snapshots/2026-11-28")
    parser.add_argument("--out", type=Path, default=ROOT / "data/work/historical_extension")
    args = parser.parse_args()
    sets = historical_candidates(args.snapshot)
    cpi = pd.read_csv(args.snapshot / "poland_cpi.csv").set_index("month")["cpi_level"]
    prices = {key: read_table(args.snapshot, path) for key, path in PRICE_TABLES.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for horizon in (36, 60):
        outcomes = {key: price_outcomes(sets, table, cpi, horizon) for key, table in prices.items()}
        report[horizon] = {
            "paired_source_comparison": compare_price_measures(
                outcomes["monthly_minimum"], outcomes["archived_monthly_maximum"],
            ),
        }
        for source, frame in outcomes.items():
            labelled = combined_labels(frame)
            vintage = frame.loc[frame["release_precision"].eq("catalogue_year_only")]
            included = labelled.loc[labelled["release_precision"].eq("catalogue_year_only")]
            complete_years = frame.loc[frame["full_window"] & frame["growth_low"].notna(), "retirement_year_proxy"]
            report[horizon][source] = {
                "older_price_rows": int(vintage["growth_low"].notna().sum()),
                "older_rows_in_full_cohorts": len(included),
                "older_stable_labels": int(included["is_top"].notna().sum()),
                "older_ambiguous_labels": int(included["is_top"].isna().sum()),
                "full_retirement_years_with_outcomes": sorted(complete_years.astype(int).unique().tolist()),
                "fixed_test_backtest": fixed_test_backtest(frame),
            }
            columns = ["set_id", "name", "release_year", "purchase_year", "theme", "theme_group",
                       "pieces_100", "minifigs_combined", "channel", "retirement_date_proxy",
                       "retirement_year_proxy", "release_precision", "base_month_proxy", "rrp_source",
                       "pl_rrp_legacy_candidate", "target_month", "price_pln", "growth_low", "growth_high",
                       "full_window", "label_available_month"]
            exports = frame.loc[frame["growth_low"].notna(), columns].rename(
                columns={"pl_rrp_legacy_candidate": "catalogue_price_pln", "base_month_proxy": "archived_base_month_proxy"},
            )
            exports["h2_top_quarter"] = exports["set_id"].map(labelled.set_index("set_id")["is_top"]).astype("Int64")
            exports["price_measure"] = source
            exports.to_csv(args.out / f"{source}_{horizon}m.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Historical extension: {args.out}")


if __name__ == "__main__":
    main()
