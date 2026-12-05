"""Calibrate historical set records and measure the effect of usable training history."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .run import (
    ROOT, build_outcomes, cohort_labels, estimate_h1, metrics, predict_logit,
    prepare_set_fields, read_inputs, read_table, rolling_h2,
)


def commercial_sets(frame):
    return ~frame["category"].isin(["Gear", "Random", "Extended"]) & ~frame["theme"].isin(["Gear", "Promotional"])


def calibrate_baselines(candidates, listings):
    sets = candidates.loc[commercial_sets(candidates)].copy()
    # The two Promoklocki fields come from the release index and product page.
    # Their agreement supports a provisional baseline, not its original date.
    sets["rrp_archive_pln"] = sets["pl_rrp_legacy_candidate"]
    sets["rrp_listing_pln"] = sets["set_id"].map(listings["pl_rrp_as_listed"])
    sets["rrp_product_pln"] = sets["catalogue_pln_as_displayed"]
    prices = ["rrp_archive_pln", "rrp_listing_pln", "rrp_product_pln"]
    available = sets[prices].where(sets[prices].ge(5))
    sets["rrp_conflict"] = available.max(axis=1).sub(available.min(axis=1)).ge(0.005)
    archive = available["rrp_archive_pln"]
    listing = available["rrp_listing_pln"]
    product = available["rrp_product_pln"]
    recovered = archive.isna() & listing.notna() & product.notna() & ~sets["rrp_conflict"]
    sets["rrp_source"] = np.select(
        [sets["rrp_conflict"], archive.notna(), recovered],
        ["conflict", "archived_catalogue", "promoklocki_consensus"], default="unavailable",
    )
    sets["pl_rrp_legacy_candidate"] = archive.fillna(listing.where(recovered))
    sets["pl_rrp_legacy_candidate"] = sets["pl_rrp_legacy_candidate"].where(~sets["rrp_conflict"])
    prepare_set_fields(sets)

    birth = pd.to_datetime(sets["pl_release_date_listed"].fillna(sets["release_date_proxy"]))
    retirement = pd.to_datetime(sets["retirement_date_proxy"])
    sets["release_date_after_retirement"] = birth.gt(retirement)
    sets["older_release"] = sets["release_year"].lt(2015)
    old_drift = sets["older_release"] & birth.dt.year.ne(sets["release_year"])
    sets["candidate_status"] = np.select(
        [birth.isna() | sets["release_year"].isna() | (birth.dt.year - sets["release_year"]).abs().gt(1)
         | sets["release_date_after_retirement"], old_drift, sets["polish_status_conflict"],
         sets["rrp_conflict"], sets["pl_rrp_legacy_candidate"].isna()],
        ["inconsistent_release_date", "older_release_date_uncertain", "retirement_disputed",
         "conflicting_catalogue_price", "missing_catalogue_price"], default="eligible",
    )
    sets["baseline_group"] = np.select(
        [sets["older_release"] & recovered, sets["older_release"], recovered],
        ["older_recovered", "older_archived", "recovered_price"], default="original_scope",
    )
    return sets


def outcome_table(sets, lookup, cpi, last, horizon):
    accepted = sets.loc[sets["candidate_status"].eq("eligible")]
    calculated = build_outcomes(accepted, lookup, cpi, last, horizon)
    fields = ["set_id", "target_month", "label_available_month", "full_cohort_observation_window",
              "exact_label_available_month", "full_exact_cohort_observation_window",
              "outcome_status_calibrated", "exact_price_pln", "exact", "nearby", "price_months"]
    frame = sets.drop(columns="target_month").merge(calculated[fields], on="set_id", how="left", validate="one_to_one")
    for column in ("full_cohort_observation_window", "full_exact_cohort_observation_window"):
        frame[column] = frame[column].eq(True)
    frame["target_month"] = (
        pd.PeriodIndex(frame["retirement_date_proxy"], freq="M") + horizon
    ).astype(str)
    frame["outcome_status_calibrated"] = frame["outcome_status_calibrated"].fillna(frame["candidate_status"])
    frame["horizon"] = horizon
    return frame


def historical_queue(snapshot, lookup):
    catalog = read_table(snapshot, "set_catalog")
    audit = read_table(snapshot, "promoklocki_url_audit")
    urls = audit.loc[audit["resolution"].eq("verified_unique_candidate")].set_index("set_id")["promoklocki_history_url"]
    # 2014 is the first full potential five-year retirement cohort, and the
    # existing Promoklocki cache starts with the 2015 retirement queue.
    old = catalog.loc[catalog["retirement_year_proxy"].eq(2014) & commercial_sets(catalog)].copy()
    month = old["pl_release_date_listed"].fillna(old["release_date_proxy"])
    valid_date = pd.to_numeric(month.str[:4]).eq(old["release_year"]) & month.le(old["retirement_date_proxy"])
    old["verified_url"] = old["set_id"].map(urls)
    cached = {sid for sid, _ in lookup}
    queue = old.loc[valid_date & old["pl_rrp_legacy_candidate"].ge(5) & old["verified_url"].notna()
                    & ~old["set_id"].isin(cached)].copy()
    queue["target_month"] = (pd.PeriodIndex(queue["retirement_date_proxy"], freq="M") + 60).astype(str)
    archive = read_table(snapshot, "promoklocki_monthly_history")
    archive_keys = pd.MultiIndex.from_frame(archive.loc[archive["observation_status"].eq("observed"), ["set_id", "month"]])
    queue["archived_max_at_target"] = pd.MultiIndex.from_frame(queue[["set_id", "target_month"]]).isin(archive_keys)
    queue["outcome_status"] = "not_collected"
    queue = queue.rename(columns={"verified_url": "promoklocki_history_url"})
    return queue[["set_id", "name", "release_year", "retirement_date_proxy", "target_month", "outcome_status",
                  "archived_max_at_target", "promoklocki_history_url"]]


def score(train, test):
    p = predict_logit(train, test)
    actual = test["is_top"].to_numpy(bool)
    positive = int(actual.sum())
    ranks = stats.rankdata(p)
    auc = (ranks[actual].sum() - positive * (positive + 1) / 2) / (positive * (len(actual) - positive))
    loss = np.mean((p - actual) ** 2)
    base_loss = np.mean((train["is_top"].mean() - actual) ** 2)
    return float(auc), float(loss), float(base_loss)


def learn_on_fixed_tests(frame, outcome):
    """Keep the evaluation rows and the definition of each label fixed."""
    labels = cohort_labels(frame, outcome)
    original_scope = labels.loc[labels["baseline_group"].eq("original_scope")]
    threshold = original_scope.groupby("retirement_year_proxy")[outcome].quantile(0.75)
    extended = labels.loc[labels["retirement_year_proxy"].isin(threshold.index)].copy()
    extended["is_top"] = extended[outcome].ge(extended["retirement_year_proxy"].map(threshold)).astype(int)
    original = extended.loc[extended["baseline_group"].eq("original_scope")]
    rng = np.random.default_rng(20261204)
    curves, folds = [], []
    for year, test in original.groupby("purchase_year"):
        as_of = f"{year}-01"
        train = original.loc[original["label_available_month"].lt(as_of) & original["purchase_year"].lt(year)]
        training_extended = extended.loc[
            extended["label_available_month"].lt(as_of) & extended["purchase_year"].lt(year)
        ]
        cohorts = int(train["retirement_year_proxy"].nunique())
        folds.append({
            "purchase_year": int(year), "test_n": len(test), "original_train_n": len(train),
            "extended_train_n": len(training_extended), "complete_train_cohorts": cohorts,
            "test_positives": int(test["is_top"].sum()),
        })
        # One mature cohort is enough for this diagnostic, but the main
        # backtest requires two cohorts to support cross-year comparison.
        if len(train) < 100 or train["is_top"].nunique() < 2 or test["is_top"].nunique() < 2:
            continue

        def record(method, subset, run):
            auc, brier, baseline = score(subset, test)
            curves.append({
                "outcome": outcome, "purchase_year": int(year), "method": method, "repetition": run,
                "n_train": len(subset), "n_test": len(test), "roc_auc": auc, "brier": brier,
                "baseline_brier": baseline,
            })

        for repetition in range(24):
            order = rng.permutation(len(train))
            for fraction in (0.25, 0.50, 0.75):
                subset = train.iloc[order[:round(len(train) * fraction)]]
                if subset["is_top"].nunique() == 2:
                    record(f"{fraction:.0%}", subset, repetition)
        record("100%", train, 0)
        record("extended_history", training_extended, 0)
    return curves, folds


def release_backtests(frame, output, horizon):
    results = {}
    for name, sample in (
        ("archived_catalogue", frame.loc[frame["rrp_source"].eq("archived_catalogue")]),
        ("with_recovered_catalogue", frame),
    ):
        results[name] = {}
        for outcome in ("exact", "nearby"):
            labelled = cohort_labels(sample, outcome)
            predictions, folds = rolling_h2(labelled, "purchase_year", month_column="base_month_proxy")
            results[name][outcome] = {"folds": folds, "raw": metrics(predictions, "p")}
            predictions.to_csv(output / f"h2_release_month_{horizon}m_{outcome}_{name}.csv", index=False)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "data/snapshots/2026-11-28")
    parser.add_argument("--out", type=Path, default=ROOT / "data/work/dataset_calibration")
    args = parser.parse_args()
    _, prices, cpi, last_month, audit = read_inputs(args.snapshot)
    candidates = read_table(args.snapshot, "analysis_3y_current_candidates")
    listings = read_table(args.snapshot, "promoklocki_release_listings").dropna(subset=["set_id"]).set_index("set_id")
    sets = calibrate_baselines(candidates, listings)
    queue = historical_queue(args.snapshot, prices)
    args.out.mkdir(parents=True, exist_ok=True)
    queue.to_csv(args.out / "historical_recovery_queue.csv", index=False)

    audit["first_price_month"] = min(month for _, month in prices)
    audit["commercial_candidates"] = len(sets)
    audit["release_date_after_retirement"] = int(sets["release_date_after_retirement"].sum())
    audit["catalogue_price_conflicts"] = int(sets["rrp_conflict"].sum())
    audit["historical_queue_2014"] = len(queue)
    audit["historical_queue_with_archived_max"] = int(queue["archived_max_at_target"].sum())
    audit["candidate_status"] = sets["candidate_status"].value_counts().to_dict()
    audit["horizons"] = {}
    curve = []
    columns = ["set_id", "name", "release_year", "purchase_year", "theme", "theme_group", "licensed_reviewed",
               "pieces_100", "minifigs_combined", "channel", "base_month_proxy", "base_month_source",
               "retirement_date_proxy", "retirement_date_proxy_region", "retirement_year_proxy",
               "rrp_archive_pln", "rrp_listing_pln", "rrp_product_pln", "pl_rrp_legacy_candidate", "rrp_source",
               "candidate_status", "baseline_group", "full_cohort_observation_window",
               "full_exact_cohort_observation_window", "target_month", "label_available_month",
               "exact_label_available_month", "price_months", "exact_price_pln", "exact", "nearby",
               "outcome_status_calibrated"]
    for horizon in (36, 60):
        frame = outcome_table(sets, prices, cpi, last_month, horizon)
        exact = frame.loc[frame["exact"].notna()].copy()
        start = pd.PeriodIndex(exact["base_month_proxy"], freq="M")
        end = pd.PeriodIndex(exact["target_month"], freq="M")
        exact["holding_years"] = (end.asi8 - start.asi8) / 12
        exact["annualized_log_growth"] = exact["exact"] / exact["holding_years"]
        exported = frame[columns].rename(columns={"pl_rrp_legacy_candidate": "rrp_selected_pln",
                                                  "exact": "real_log_growth_exact", "nearby": "real_log_growth_nearby"})
        exported[["holding_years", "annualized_log_growth"]] = exact[["holding_years", "annualized_log_growth"]]
        for outcome in ("exact", "nearby"):
            labels = cohort_labels(frame, outcome).set_index("set_id")["is_top"]
            exported[f"h2_top_quarter_{outcome}"] = exported["set_id"].map(labels).astype("Int64")
        exported.to_csv(args.out / f"calibrated_{horizon}m.csv", index=False)
        coverage = frame.groupby(["retirement_year_proxy", "baseline_group", "outcome_status_calibrated"]).size()
        coverage.rename("n").reset_index().to_csv(args.out / f"coverage_{horizon}m.csv", index=False)
        labelled = cohort_labels(frame)
        predictions, folds = rolling_h2(labelled, "purchase_year")
        audit["horizons"][horizon] = {
            "exact_by_baseline_group": frame.loc[frame["exact"].notna(), "baseline_group"].value_counts().to_dict(),
            "nearby_by_baseline_group": frame.loc[frame["nearby"].notna(), "baseline_group"].value_counts().to_dict(),
            "full_cohort_by_baseline_group": labelled["baseline_group"].value_counts().to_dict(),
            "full_retirement_years": sorted(frame.loc[frame["full_cohort_observation_window"],
                                                       "retirement_year_proxy"].astype(int).unique().tolist()),
            "h1_exact_reviewed_licence": estimate_h1(frame, "exact", "licensed_reviewed"),
            "h1_exact_archived_catalogue": estimate_h1(
                frame.loc[frame["rrp_source"].eq("archived_catalogue")], "exact", "licensed_reviewed",
            ),
            "h1_exact_annualized": estimate_h1(exact, "annualized_log_growth", "licensed_reviewed"),
            "holding_years": exact["holding_years"].agg(["min", "median", "max"]).to_dict(),
            "h2_release_nearby": {"folds": folds, "raw": metrics(predictions, "p")},
            "h2_release_month": release_backtests(frame, args.out, horizon),
        }
        if horizon == 36:
            for outcome in ("nearby", "exact"):
                results, folds = learn_on_fixed_tests(frame, outcome)
                curve.extend(results)
                audit["horizons"][horizon][f"folds_{outcome}"] = folds
    curve = pd.DataFrame(curve)
    curve.to_csv(args.out / "learning_curve_runs.csv", index=False)
    if not curve.empty:
        summary = curve.groupby(["outcome", "purchase_year", "method", "n_train", "n_test"]).agg(
            auc_median=("roc_auc", "median"), auc_q10=("roc_auc", lambda s: s.quantile(.10)),
            auc_q90=("roc_auc", lambda s: s.quantile(.90)), brier_median=("brier", "median"),
            baseline_brier_median=("baseline_brier", "median"), repetitions=("roc_auc", "size"),
        )
        summary.reset_index().to_csv(args.out / "learning_curve.csv", index=False)
    (args.out / "dataset_quality.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Calibrated tables: {args.out}")


if __name__ == "__main__":
    main()
