"""Audit H1 and H2 on a frozen snapshot and compare 36- and 60-month outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import optimize, special, stats

ROOT = Path(__file__).resolve().parents[2]
MIN_RELEASE_YEAR = 2015
WINDOW = 3
CPI_LAG = 1
MIN_TRAIN = 100


def read_table(snapshot, name):
    return pd.read_csv(snapshot / f"{name}.csv.gz", dtype={"set_id": "string"})


def read_inputs(snapshot):
    manifest = json.loads((snapshot / "manifest.json").read_text())
    catalog = read_table(snapshot, "set_catalog")
    candidates = read_table(snapshot, "analysis_3y_current_candidates")
    prices = read_table(snapshot, "promoklocki_current_monthly_min")
    listings = read_table(snapshot, "promoklocki_release_listings")
    cpi = pd.read_csv(snapshot / "poland_cpi.csv").set_index("month")["cpi_level"]
    for ids in (catalog["set_id"], candidates["set_id"]):
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError("Catalogue and candidate IDs must be present and unique.")
    if cpi.index.has_duplicates or cpi.isna().any() or cpi.le(0).any():
        raise ValueError("CPI must contain one positive index per month.")
    observed = prices.loc[
        prices["observation_status"].eq("observed") & prices["price_pln"].gt(0)
        & prices["set_id"].notna() & ~prices["month_in_progress"]
    ].copy()
    ambiguous = observed.duplicated(["set_id", "month"], keep=False)
    lookup = observed.loc[~ambiguous].set_index(["set_id", "month"])["price_pln"].to_dict()
    cutoff = pd.Timestamp(manifest["as_of"])
    complete = cutoff.to_period("M") - int(not cutoff.is_month_end)
    last_month = min(complete, pd.Period(cpi.index.max(), freq="M"))

    sample = candidates.loc[
        ~candidates["category"].isin(["Gear", "Random", "Extended"])
        & ~candidates["theme"].isin(["Gear", "Promotional"])
        & candidates["pl_rrp_legacy_candidate"].ge(5)
        & candidates["release_year"].ge(MIN_RELEASE_YEAR)
    ].copy()
    prepare_set_fields(sample)
    recent = catalog["release_year"].between(2024, 2026)
    recent_offer_ids = listings.loc[listings["current_offer_pln"].gt(0), "set_id"]
    audit = {
        "as_of": manifest["as_of"],
        "catalogue": len(catalog),
        "price_observations_including_partial_month": manifest["promoklocki_current_observed_minima"],
        "ambiguous_complete_price_rows": int(ambiguous.sum()),
        "last_complete_month_with_cpi": str(last_month),
        "retirement_candidates_2015_2023": len(candidates),
        "eligible_metadata": len(sample),
        "polish_status_conflict": int(sample["polish_status_conflict"].sum()),
        "licence_proxy_changed_in_sensitivity_check": int(
            sample["licensed"].ne(sample["licensed_reviewed"]).sum()
        ),
        "catalogue_2024_2026": int(recent.sum()),
        "catalogue_2024_2026_with_current_offer": int(
            (recent & catalog["set_id"].isin(recent_offer_ids)).sum()
        ),
        "catalogue_2024_2026_with_retirement_date": int(
            (recent & catalog["retirement_date_proxy"].notna()).sum()
        ),
    }
    return sample, lookup, cpi.to_dict(), last_month, audit


def prepare_set_fields(sample):
    # The Polish LEGO.com archive can show a product as available after the
    # last Brickset availability date in a different market.
    sample["polish_status_conflict"] = sample["lego_status_2023"].str.contains(
        r"Dostępne teraz|Chwilowo niedostępne|Wkrótce dostępne|przedsprzedaży|zamówienia oczekujące",
        regex=True, na=False,
    )
    sample["licensed"] = sample["licensed_theme_group_proxy"].astype("boolean")
    sample["licensed_reviewed"] = sample["licensed"].copy()
    sample.loc[sample["subtheme"].eq("Licensed"), "licensed_reviewed"] = True
    seasonal_brickheadz = sample["theme"].eq("BrickHeadz") & sample["subtheme"].eq("Seasonal")
    sample.loc[seasonal_brickheadz, "licensed_reviewed"] = False
    sample["ln_rrp"] = np.log(sample["pl_rrp_legacy_candidate"])
    sample["pieces_100"] = sample["pieces"] / 100
    sample["minifigs_combined"] = sample["minifigs"].fillna(sample["rebrickable_minifigs"])
    sample["purchase_year"] = pd.to_numeric(sample["base_month_proxy"].str[:4]).astype("Int64")
    sample["channel"] = sample["sales_channel"].fillna("Not specified")


def build_outcomes(sample, lookup, cpi, last_month, horizon, *, check_frozen=False):
    """Use exact prices first; expose prices within ±3 months as a sensitivity check."""
    frame = sample.copy()
    target = pd.PeriodIndex(frame["retirement_date_proxy"], freq="M") + horizon
    frame["target_month"] = target.astype(str)
    # Relative labels require the whole retirement year, including the end
    # of the search window and a month for CPI publication.
    retirement_year = frame["retirement_year_proxy"].astype(str)
    first_exact = pd.PeriodIndex(retirement_year + "-01", freq="M") + horizon
    last_exact = pd.PeriodIndex(retirement_year + "-12", freq="M") + horizon
    first_month = pd.Period(min(month for _, month in lookup), freq="M")
    frame["exact_label_available_month"] = (last_exact + CPI_LAG).astype(str)
    frame["full_exact_cohort_observation_window"] = (first_exact >= first_month) & (last_exact <= last_month)
    first_needed = first_exact - WINDOW
    last_needed = last_exact + WINDOW
    frame["label_available_month"] = (last_needed + CPI_LAG).astype(str)
    frame["full_cohort_observation_window"] = (first_needed >= first_month) & (last_needed <= last_month)

    results = []
    for row, goal in zip(frame.itertuples(index=False), target, strict=True):
        base_cpi = cpi.get(row.base_month_proxy)
        status = "target_before_history" if goal < first_month else "missing_target_offer"
        exact = close = np.nan
        exact_price = np.nan
        months = []
        if goal > last_month:
            status = "target_after_cutoff"
        elif base_cpi is None or row.base_month_proxy > str(goal):
            status = "missing_or_invalid_baseline"
        else:
            for gap in range(WINDOW + 1):
                if gap and goal + WINDOW > last_month:
                    status = "window_after_cutoff"
                    break
                offsets = (0,) if gap == 0 else (-gap, gap)
                values = []
                for offset in offsets:
                    month = str(goal + offset)
                    offer = lookup.get((row.set_id, month))
                    end_cpi = cpi.get(month)
                    if offer is not None and end_cpi is not None and month >= row.base_month_proxy:
                        values.append((offer / row.pl_rrp_legacy_candidate) / (end_cpi / base_cpi))
                        months.append(month)
                if values:
                    close = np.log(np.mean(values))
                    status = "exact" if gap == 0 else "nearby"
                    if gap == 0:
                        exact, exact_price = close, lookup[row.set_id, str(goal)]
                    break
        results.append((status, exact_price, exact, close, "|".join(months)))
    columns = ["outcome_status_calibrated", "exact_price_pln", "exact", "nearby", "price_months"]
    frame[columns] = pd.DataFrame(results, index=frame.index, columns=columns)
    if check_frozen:
        original = frame["real_log_growth_3y"]
        if not original.notna().equals(frame["exact"].notna()) or not np.allclose(
            original.astype(float), frame["exact"].astype(float), atol=1e-10, rtol=0, equal_nan=True
        ):
            raise ValueError("The reconstructed 36-month exact outcomes differ from the frozen snapshot.")
    frame["horizon"] = horizon
    return frame


def estimate_h1(frame, outcome, licences="licensed"):
    data = frame.dropna(subset=[outcome, licences, "theme"]).copy()
    data["licensed"] = data[licences].astype(int)
    licensed = data.loc[data["licensed"].eq(1), outcome]
    other = data.loc[data["licensed"].eq(0), outcome]
    welch = stats.ttest_ind(licensed, other, equal_var=False, alternative="greater")
    simple = smf.ols(f"{outcome} ~ licensed", data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["theme"]}, use_t=True,
    )
    adjusted = smf.ols(f"{outcome} ~ licensed + C(retirement_year_proxy)", data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["theme"]}, use_t=True,
    )
    pct = lambda value: 100 * np.expm1(value)
    return {
        "n": len(data), "licensed_n": len(licensed), "other_n": len(other),
        "theme_clusters": int(data["theme"].nunique()),
        "themes_with_both_licence_flags": int(data.groupby("theme")["licensed"].nunique().eq(2).sum()),
        "licensed_growth_pct": pct(licensed.mean()), "other_growth_pct": pct(other.mean()),
        "relative_difference_pct": pct(simple.params["licensed"]),
        "welch_p_greater": float(welch.pvalue),
        "cluster_ci_low_pct": pct(simple.conf_int().loc["licensed", 0]),
        "cluster_ci_high_pct": pct(simple.conf_int().loc["licensed", 1]),
        "adjusted_relative_difference_pct": pct(adjusted.params["licensed"]),
        "adjusted_ci_low_pct": pct(adjusted.conf_int().loc["licensed", 0]),
        "adjusted_ci_high_pct": pct(adjusted.conf_int().loc["licensed", 1]),
    }


def assess_h1(outcomes):
    cases = []
    for frame in outcomes:
        horizon = int(frame["horizon"].iloc[0])
        screened = frame.loc[~frame["polish_status_conflict"]]
        cases += [
            (horizon, "exact_original_filters", frame, "exact", "licensed"),
            (horizon, "exact_without_status_conflicts", screened, "exact", "licensed"),
            (horizon, "nearby_without_status_conflicts", screened, "nearby", "licensed"),
            (horizon, "exact_reviewed_licence_flags", screened, "exact", "licensed_reviewed"),
        ]
    three, five = outcomes
    same_ids = set(three.loc[three["exact"].notna(), "set_id"]) & set(
        five.loc[five["exact"].notna(), "set_id"]
    )
    three_same, five_same = [
        frame.loc[frame["set_id"].isin(same_ids) & ~frame["polish_status_conflict"]].copy()
        for frame in outcomes
    ]
    paired = five_same.copy()
    paired["change"] = paired["exact"] - paired["set_id"].map(three_same.set_index("set_id")["exact"])
    cases += [
        (36, "same_sets_exact", three_same, "exact", "licensed"),
        (60, "same_sets_exact", five_same, "exact", "licensed"),
        (60, "same_sets_change_36_to_60", paired, "change", "licensed"),
    ]
    return [
        {"horizon": horizon, "sample": name, **estimate_h1(frame, outcome, licences)}
        for horizon, name, frame, outcome, licences in cases
    ]


def fit_logit(design, outcome, penalty):
    def objective(beta):
        linear = design @ beta
        loss = (np.logaddexp(0, linear) - outcome * linear).sum()
        gradient = design.T @ (special.expit(linear) - outcome)
        return loss + (penalty * beta**2).sum() / 2, gradient + penalty * beta

    fit = optimize.minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Logit fitting failed: {fit.message}")
    return fit.x


def design_matrices(train, test):
    numeric = ["ln_rrp", "pieces_100", "minifigs_combined"]
    medians = train[numeric].median().fillna(0)
    train_numeric = train[numeric].fillna(medians)
    scale = train_numeric.std(ddof=0).replace(0, 1)
    standardized = [
        (frame[numeric].fillna(medians) - train_numeric.mean()) / scale for frame in (train, test)
    ]
    columns = [[np.ones((len(frame), 1)), values.to_numpy()] for frame, values in zip(
        (train, test), standardized, strict=True
    )]
    for variable in ("theme_group", "channel"):
        levels = train[variable].value_counts()
        seen = levels.index.tolist()
        common = levels.index[levels.ge(30)].tolist()
        for frame, design in zip((train, test), columns, strict=True):
            values = frame[variable]
            design.extend(values.eq(level).fillna(False).to_numpy()[:, None] for level in common)
            design.append((values.isin(seen) & ~values.isin(common)).to_numpy()[:, None])
    return tuple(np.column_stack(design).astype(float) for design in columns)


def cohort_labels(frame, outcome="nearby"):
    observation_window = (
        "full_exact_cohort_observation_window" if outcome == "exact" else "full_cohort_observation_window"
    )
    labelled = frame.loc[
        frame[observation_window] & frame[outcome].notna()
        & ~frame["polish_status_conflict"]
    ].copy()
    if outcome == "exact":
        labelled["label_available_month"] = labelled["exact_label_available_month"]
    quantiles = labelled.groupby("retirement_year_proxy")[outcome].transform("quantile", q=0.75)
    labelled["is_top"] = labelled[outcome].ge(quantiles).astype(int)
    return labelled


def predict_logit(train, test):
    x_train, x_test = design_matrices(train, test)
    penalty = np.ones(x_train.shape[1])
    penalty[0] = 0
    beta = fit_logit(x_train, train["is_top"].to_numpy(), penalty)
    return special.expit(x_test @ beta)


def rolling_h2(labelled, year_column, *, month_column=None):
    """Use January cutoffs by default or score sets at the start of their release month."""
    if month_column is None:
        origins = labelled[year_column].astype("Int64").astype("string") + "-01"
    else:
        months = pd.PeriodIndex(labelled[month_column], freq="M")
        origins = pd.Series(months, index=labelled.index).astype("string")
    predictions, folds = [], []
    for origin, test in labelled.groupby(origins):
        year = int(origin[:4])
        # The month itself is a release-month proxy. Labels published in that
        # same calendar month cannot be used at its start.
        train = labelled.loc[
            labelled["label_available_month"].lt(origin) & origins.lt(origin)
        ]
        status = "evaluated"
        test_cohorts = test["retirement_year_proxy"].nunique()
        train_cohorts = train["retirement_year_proxy"].nunique()
        if train_cohorts < 2 or len(train) < MIN_TRAIN or train["is_top"].nunique() < 2:
            status = "insufficient_mature_training"
        fold = {
            "forecast_year": year, "forecast_month": origin, "train_n": len(train), "test_n": len(test),
            "train_retirement_cohorts": int(train_cohorts), "test_retirement_cohorts": int(test_cohorts),
            "last_train_label_month": train["label_available_month"].max() if len(train) else None,
            "status": status, "platt_train_n": 0,
        }
        folds.append(fold)
        if status != "evaluated":
            continue
        keep = ["set_id", "theme", "retirement_year_proxy", "label_available_month", "is_top"]
        result = test[keep].sort_values("set_id").copy()
        result["forecast_year"] = year
        result["forecast_month"] = origin
        result["p"] = pd.Series(predict_logit(train, test), index=test.index).reindex(result.index)
        result["baseline_p"] = train["is_top"].mean()
        # Platt scaling is allowed only on out-of-time predictions whose
        # full cohort labels were available before this forecast.
        result["p_platt"] = np.nan
        if predictions:
            previous = pd.concat(predictions, ignore_index=True)
            calibration = previous.loc[previous["label_available_month"].lt(origin)]
            fold["platt_train_n"] = len(calibration)
            counts = calibration["is_top"].value_counts().reindex([0, 1], fill_value=0)
            if len(calibration) >= MIN_TRAIN and counts.min() >= 10:
                x_cal = np.column_stack((np.ones(len(calibration)), special.logit(calibration["p"].clip(1e-6, 1 - 1e-6))))
                coeff = fit_logit(x_cal, calibration["is_top"].to_numpy(), np.array([0.0, 1.0]))
                result["p_platt"] = special.expit(
                    coeff[0] + coeff[1] * special.logit(result["p"].clip(1e-6, 1 - 1e-6))
                )
        predictions.append(result)
    columns = ["set_id", "theme", "retirement_year_proxy", "label_available_month", "is_top",
               "forecast_year", "forecast_month", "p", "baseline_p", "p_platt"]
    combined = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(columns=columns)
    return combined, folds


def theme_bootstrap_ci(data, values):
    """Conditional interval for fixed predictions, resampling entire themes."""
    grouped = data.assign(value=values).groupby("theme", dropna=False)["value"].agg(["sum", "size"])
    sums, sizes = grouped.to_numpy().T
    sampled = np.random.default_rng(42).integers(len(grouped), size=(4000, len(grouped)))
    means = sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def metrics(frame, probability):
    data = frame.dropna(subset=[probability]).copy()
    if data.empty:
        return None
    y = data["is_top"].to_numpy(bool)
    p = data[probability].to_numpy()
    selected = p > 0.5
    tp = int((selected & y).sum())
    fp = int((selected & ~y).sum())
    positives = int(y.sum())
    n = len(y)
    ranking = data.sort_values(["forecast_year", probability, "set_id"], ascending=[True, False, True])
    in_quarter = ranking.groupby("forecast_year").cumcount().lt(
        np.ceil(ranking.groupby("forecast_year")["set_id"].transform("size") / 4)
    )
    correct_top = ranking.loc[in_quarter, "is_top"]
    ranks = stats.rankdata(p)
    auc = None
    if 0 < positives < n:
        auc = float((ranks[y].sum() - positives * (positives + 1) / 2) / (positives * (n - positives)))
    loss = (p - y) ** 2
    baseline_loss = (data["baseline_p"].to_numpy() - y) ** 2
    paired_delta = (selected & y).astype(int) - (selected & ~y).astype(int)
    bins = pd.cut(p, bins=[0, .1, .2, .3, .4, .5, .7, 1], include_lowest=True)
    reliability = data.assign(bin=bins, probability=p).groupby("bin", observed=True).agg(
        n=("is_top", "size"), mean_prediction=("probability", "mean"), observed_top_share=("is_top", "mean"),
    )
    reliability.index = reliability.index.astype(str)
    return {
        "n": n, "positive_rate": positives / n, "roc_auc": auc,
        "brier": float(loss.mean()), "baseline_brier": float(baseline_loss.mean()),
        "brier_delta_theme_bootstrap_ci": theme_bootstrap_ci(data, loss - baseline_loss),
        "accuracy": (n - positives + tp - fp) / n, "always_no_accuracy": (n - positives) / n,
        "accuracy_delta_theme_bootstrap_ci": theme_bootstrap_ci(data, paired_delta),
        "true_positives": tp, "false_positives": fp, "false_negatives": positives - tp,
        "true_negatives": n - positives - fp,
        "precision_at_0_5": tp / (tp + fp) if tp + fp else None,
        "recall_at_0_5": tp / positives if positives else None,
        "precision_at_quarter": float(correct_top.mean()), "selected_at_quarter": len(correct_top),
        "paired_p_greater_independent_sets": float(stats.binomtest(tp, tp + fp, alternative="greater").pvalue)
        if tp + fp else 1.0,
        "reliability": reliability.reset_index().to_dict("records"),
    }


def legacy_h2_audit(frame):
    labelled = frame.loc[frame["nearby"].notna()]
    train = labelled.loc[labelled["retirement_year_proxy"].le(2019)]
    test = labelled.loc[labelled["retirement_year_proxy"].ge(2020)]
    test_start = f"{test['retirement_year_proxy'].min()}-01"
    late_price = train["price_months"].str.split("|").str[-1].ge(test_start)
    return {
        "train_n": len(train), "test_n": len(test), "test_retirement_period_start": test_start,
        "train_using_prices_at_or_after_test_start": int(late_price.sum()),
        "train_with_cohort_labels_not_matured_by_test_start": int(
            train["label_available_month"].ge(test_start).sum()
        ),
        "test_released_before_retirement_test_period": int(test["purchase_year"].lt(2020).sum()),
        "test_polish_2023_status_conflicts": int(test["polish_status_conflict"].sum()),
    }


def assess_h2(frame, out):
    horizon = int(frame["horizon"].iloc[0])
    report = {}
    for outcome in ("nearby", "exact"):
        labelled = cohort_labels(frame, outcome)
        result = {"labelled_full_cohort_n": len(labelled)}
        for date, column, month_column in (
            ("purchase", "purchase_year", None),
            ("purchase_monthly", "purchase_year", "base_month_proxy"),
            ("retirement", "retirement_year_proxy", None),
        ):
            predictions, folds = rolling_h2(labelled, column, month_column=month_column)
            result[date] = {
                "folds": folds,
                "raw": metrics(predictions, "p"),
                "platt": metrics(predictions, "p_platt"),
                "raw_on_platt_test_sets": metrics(predictions.loc[predictions["p_platt"].notna()], "p"),
            }
            predictions.to_csv(out / f"h2_{horizon}m_{date}_{outcome}.csv", index=False)
        report[outcome] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "data/snapshots/2026-11-28")
    parser.add_argument("--out", type=Path, default=ROOT / "data/work/calibration")
    args = parser.parse_args()
    sample, prices, cpi, last_month, audit = read_inputs(args.snapshot)
    outcomes = [
        build_outcomes(sample, prices, cpi, last_month, months, check_frozen=(months == 36))
        for months in (36, 60)
    ]
    summary = {"data": audit, "legacy_h2_timing": legacy_h2_audit(outcomes[0]), "h1": assess_h1(outcomes), "h2": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    columns = ["set_id", "name", "theme", "subtheme", "theme_group", "licensed", "licensed_reviewed",
               "purchase_year", "base_month_proxy",
               "base_month_source", "retirement_date_proxy", "retirement_date_proxy_region", "retirement_year_proxy",
               "lego_status_2023", "polish_status_conflict", "pl_rrp_legacy_candidate", "target_month",
               "exact_price_pln", "exact", "nearby", "price_months", "outcome_status_calibrated",
               "label_available_month", "full_cohort_observation_window",
               "exact_label_available_month", "full_exact_cohort_observation_window"]
    for frame in outcomes:
        horizon = int(frame["horizon"].iloc[0])
        exported = frame[columns].rename(columns={"exact": "real_log_growth_exact", "nearby": "real_log_growth_nearby"})
        exported.to_csv(args.out / f"outcomes_{horizon}m.csv", index=False)
        coverage = frame.groupby(["retirement_year_proxy", "licensed", "outcome_status_calibrated"], dropna=False).size()
        coverage.rename("n").reset_index().to_csv(args.out / f"coverage_{horizon}m.csv", index=False)
        coverage_by_month = frame.groupby(["target_month", "outcome_status_calibrated"]).size()
        coverage_by_month.rename("n").reset_index().to_csv(args.out / f"coverage_by_month_{horizon}m.csv", index=False)
        summary["h2"][horizon] = assess_h2(frame, args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Audit results: {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
