"""Rebuild the frozen tables that can be verified offline from raw pricing inputs."""

import argparse
from datetime import date
import gzip
from io import StringIO
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

from update_2026 import build_research_dataset as builder
from update_2026.validate_research_dataset import read_table, validate
from .dataset import calibrate_baselines
from .run import ROOT


RELEASE_INPUTS = {
    "legacy_catalog": "lego_retail_price.xlsx",
    "legacy_history": "lego_data_price_history.xlsx",
    "rebrickable_sets": "rebrickable-sets.csv.gz",
    "rebrickable_themes": "rebrickable-themes.csv.gz",
    "rebrickable_inventories": "rebrickable-inventories.csv.gz",
    "rebrickable_minifigs": "rebrickable-inventory_minifigs.csv.gz",
    "gus_cpi": "gus-cpi.xlsx",
    "promoklocki_cache": "promoklocki-history.jsonl.gz",
    "release_listings_csv": "promoklocki-release-listings.csv",
}


def audit_release(snapshot, archive):
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="lego-release-rebuild-") as directory:
        work = Path(directory)
        rebuilt = work / "rebuilt"
        command = [sys.executable, "-m", "update_2026.build_research_dataset",
                   "--as-of", manifest["as_of"], "--out", str(rebuilt)]
        with ZipFile(archive) as release:
            for key, filename in RELEASE_INPUTS.items():
                destination = work / filename
                with release.open(f"inputs/{filename}") as source, destination.open("wb") as target:
                    copyfileobj(source, target)
                if builder.sha256(destination) != manifest["input_sha256"][key]:
                    raise ValueError(f"Release input {filename} differs from the frozen manifest.")
                command.extend([f"--{key.replace('_', '-')}", str(destination)])
        subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        if json.loads((rebuilt / "manifest.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError("Rebuilt manifest differs from the frozen manifest.")
        expected_tables = {path.name.split(".csv", 1)[0] for path in snapshot.glob("*.csv*")}
        tables = sorted(rebuilt.glob("*.csv"))
        if {table.stem for table in tables} != expected_tables:
            raise ValueError("Rebuilt table list differs from the frozen snapshot.")
        counts = {}
        for table in tables:
            actual = read_table(rebuilt, table.stem)
            pd.testing.assert_frame_equal(
                actual, read_table(snapshot, table.stem), check_dtype=False,
                check_exact=False, atol=1e-10, rtol=1e-12,
            )
            counts[table.stem] = len(actual)
    return {"archive_sha256": builder.sha256(archive), "verified_input_count": len(RELEASE_INPUTS),
            "reproduced_table_rows": counts}


def require_equal(actual, snapshot, name, keys):
    # Compare the CSV representation used by the builder, including nullable
    # values, dates and textual identifiers with leading zeros.
    actual = pd.read_csv(StringIO(actual.to_csv(index=False)), dtype={"set_id": "string"}, low_memory=False)
    expected = read_table(snapshot, name)
    if set(actual.columns) != set(expected.columns):
        raise ValueError(f"Rebuilt columns differ from the frozen schema for {name}.")
    expected = expected[actual.columns]
    pd.testing.assert_frame_equal(
        actual.sort_values(keys).reset_index(drop=True), expected.sort_values(keys).reset_index(drop=True),
        check_dtype=False, check_exact=False, atol=1e-9, rtol=0,
    )
    return len(actual)


def regional_date_sensitivity(candidates, listings, retirements, minimum, cpi, horizons=(36, 60)):
    eligible = calibrate_baselines(candidates, listings)
    eligible = eligible.loc[eligible["candidate_status"].eq("eligible")].set_index("set_id")
    reference = pd.to_datetime(eligible["retirement_date_proxy"])
    latest = retirements.max(axis=1).reindex(eligible.index)
    price = minimum.loc[minimum["observation_status"].eq("observed") & ~minimum["month_in_progress"]]
    price = price.set_index(["set_id", "month"])["price_pln"]
    levels = cpi.set_index("month")["cpi_level"]
    base = eligible["base_month_proxy"].map(levels)
    report = {}
    for horizon in horizons:
        growth = pd.DataFrame(index=eligible.index)
        for name, dates in (("reference", reference), ("latest_market", latest)):
            target = (dates.dt.to_period("M") + horizon).astype("string")
            prices = price.reindex(pd.MultiIndex.from_arrays([eligible.index, target])).to_numpy()
            growth[name] = np.log(prices / eligible["pl_rrp_legacy_candidate"] / (target.map(levels) / base))
        paired = growth.dropna()
        old, new = reference.loc[paired.index], latest.loc[paired.index]
        old_threshold = paired.groupby(old.dt.year)["reference"].transform("quantile", q=0.75)
        new_threshold = paired.groupby(new.dt.year)["latest_market"].transform("quantile", q=0.75)
        licensed = eligible.loc[paired.index, "licensed_reviewed"]
        effects = 100 * np.expm1(paired.loc[licensed].mean() - paired.loc[~licensed].mean())
        report[str(horizon)] = {
            "paired_sets": len(paired),
            "changed_target_month": int(old.dt.to_period("M").ne(new.dt.to_period("M")).sum()),
            "changed_retirement_year": int(old.dt.year.ne(new.dt.year).sum()),
            "changed_top_quarter_label": int(
                paired["reference"].ge(old_threshold).ne(paired["latest_market"].ge(new_threshold)).sum()
            ),
            "paired_h1_effect_pct": effects.to_dict(),
        }
    return report


def audit_sources(snapshot, originals):
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    expected_hashes = manifest["input_sha256"]
    inputs = {
        "legacy_catalog": originals / "lego_retail_price.xlsx",
        "legacy_history": originals / "lego_data_price_history.xlsx",
        "promoklocki_cache": snapshot / "promoklocki-history.jsonl.gz",
    }
    checked = {}
    for name, path in inputs.items():
        with path.open("rb") as stream:
            checked[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    with gzip.open(snapshot / "promoklocki_release_listings.csv.gz", "rb") as stream:
        checked["release_listings_csv"] = hashlib.file_digest(stream, "sha256").hexdigest()
    for name, digest in checked.items():
        if digest != expected_hashes[name]:
            raise ValueError(f"{name} SHA-256 differs from the frozen manifest.")

    args = SimpleNamespace(as_of=date.fromisoformat(manifest["as_of"]), **inputs)
    raw = pd.read_excel(args.legacy_catalog, dtype={"number": "string"})
    original_ids = raw["number"].str.strip() + "-" + raw["numberVariant"].astype("Int64").astype("string")
    if original_ids.isna().any() or not original_ids.is_unique:
        raise ValueError("Original catalogue IDs must be present and unique.")
    sets = read_table(snapshot, "set_catalog")
    legacy = sets.loc[sets["catalog_source"].eq("brickset_legacy")].set_index("set_id").loc[original_ids]
    if len(legacy) != manifest["legacy_catalog_sets"]:
        raise ValueError("Original catalogue count differs from the manifest.")
    np.testing.assert_allclose(legacy["pl_rrp_legacy_candidate"], builder.price(raw["PL_retailPrice"]), equal_nan=True)

    dates = {}
    for label, field in (("release_date_proxy", "dateFirstAvailable"), ("retirement_date_proxy", "dateLastAvailable")):
        values = pd.DataFrame({
            region: pd.to_datetime(raw[f"{region}_{field}"], utc=True, errors="coerce", format="mixed")
            .dt.tz_convert(None).dt.normalize()
            for region in ("DE", "UK", "US")
        })
        check = pd.to_datetime(legacy[label]).reset_index(drop=True)
        pd.testing.assert_series_equal(check, values.bfill(axis=1).iloc[:, 0], check_names=False)
        dates[label] = values
        sets[label] = pd.to_datetime(sets[label])
    listings = read_table(snapshot, "promoklocki_release_listings").dropna(subset="set_id")
    release_dates = listings.groupby("set_id")["release_date_listed"].agg(["first", "nunique"])
    expected = sets["set_id"].map(release_dates["first"].where(release_dates["nunique"].eq(1)))
    sets["pl_release_date_listed"] = pd.to_datetime(sets["pl_release_date_listed"])
    pd.testing.assert_series_equal(sets["pl_release_date_listed"], pd.to_datetime(expected), check_names=False)

    source, links, mapping, archive, join_rows = builder.legacy_history(args, raw, sets)
    if len(source) != manifest["legacy_published_history_rows"] or join_rows != manifest["reproduced_author_url_join_rows"]:
        raise ValueError("Both the original price history and its URL join must match manifest counts.")
    pages, chart, minimum = builder.published_history(args, mapping)
    expected_tables = (
        (links, "promoklocki_url_audit", ["set_id", "promoklocki_history_url"]),
        (archive, "promoklocki_monthly_history", ["source_url", "month"]),
        (pages, "promoklocki_current_pages", ["source_url"]),
        (chart, "promoklocki_current_chart", ["set_id", "source_url", "period_start", "period_granularity", "price_pln"]),
        (minimum, "promoklocki_current_monthly_min", ["set_id", "source_url", "month"]),
    )
    rebuilt = {name: require_equal(table, snapshot, name, keys) for table, name, keys in expected_tables}

    cpi = read_table(snapshot, "poland_cpi")
    months = pd.period_range(cpi["month"].min(), cpi["month"].max(), freq="M").astype(str)
    if cpi["month"].tolist() != months.tolist() or not cpi["cpi_month_over_previous"].gt(0).all():
        raise ValueError("Frozen CPI rates must be positive and cover consecutive months.")
    np.testing.assert_allclose(cpi["cpi_level"], cpi["cpi_month_over_previous"].div(100).cumprod().mul(100))

    for table, prefix, source_name, miss in (
        (archive, "analysis_3y", "archive_monthly_max", "missing_verified_post_2023_price"),
        (minimum, "analysis_3y_current", "promoklocki_published_monthly_min", "missing_published_minimum"),
    ):
        candidates, usable = builder.analyse(args, sets, table, cpi, missing_latest_status=miss, source_name=source_name)
        if prefix == "analysis_3y_current":
            candidates = builder.attach_current_page_metadata(candidates, pages, mapping)
            usable = candidates.loc[candidates["outcome_status"].eq("provisional_usable")]
            current_candidates = read_table(snapshot, f"{prefix}_candidates")
        for rows, label in ((candidates, "candidates"), (usable, "provisional")):
            name = f"{prefix}_{label}"
            rebuilt[name] = require_equal(rows, snapshot, name, ["set_id"])

    usable = read_table(snapshot, "analysis_3y_current_provisional")
    retirements = dates["retirement_date_proxy"].copy()
    retirements.index = original_ids
    months_since_epoch = retirements.apply(lambda col: col.dt.year * 12 + col.dt.month)
    span = months_since_epoch.max(axis=1).sub(months_since_epoch.min(axis=1)).reindex(usable["set_id"])
    totals = minimum.loc[minimum["observation_status"].eq("observed") & ~minimum["month_in_progress"]].groupby("month").size()
    neighbors = (totals.shift(1) + totals.shift(-1)) / 2
    month = totals.div(neighbors).idxmin()
    return {
        "snapshot": validate(snapshot),
        "verified_input_sha256": checked,
        "reproduced_table_rows": rebuilt,
        "original_naive_url_join_rows": join_rows,
        "usable_frozen_rows_with_base_month_after_retirement": int(
            usable["base_month_proxy"].gt(usable["retirement_date_proxy"].str[:7]).sum()
        ),
        "usable_retirement_month_span_between_archived_markets": {
            f"at_least_{months}_months": int(span.ge(months).sum()) for months in (1, 3, 12)
        },
        "latest_market_retirement_sensitivity": regional_date_sensitivity(
            current_candidates, listings.set_index("set_id"), retirements, minimum, cpi,
        ),
        "lowest_interior_month_coverage": {
            "month": month, "observed_offers": int(totals[month]), "average_adjacent_months": float(neighbors[month]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "data/snapshots/2026-11-28")
    parser.add_argument("--originals", type=Path, default=ROOT / "data/original")
    parser.add_argument("--release-zip", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data/work/project_verification/sources.json")
    args = parser.parse_args()
    summary = audit_sources(args.snapshot, args.originals)
    if args.release_zip:
        summary["full_release_rebuild"] = audit_release(args.snapshot, args.release_zip)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified source tables and hashes: {args.out}")


if __name__ == "__main__":
    main()
