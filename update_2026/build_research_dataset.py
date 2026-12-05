"""Build auditable LEGO research tables from original and current observations."""
from __future__ import annotations

import argparse
from datetime import date
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urljoin, urlsplit

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

LEGACY_END = "2023-06"
CATALOG_URL = "https://rebrickable.com/downloads/"
REFERENCE = "https://doi.org/10.34808/s25h-sx91"
GUS_URL = "https://publikacje.new.stat.gov.pl/portal-publikacje/miesieczne-wskazniki-cen-towarow-i-uslug-konsumpcyjnych-od-1982-r"
ARCHIVE_FIELDS = ("setID", "name", "year", "theme", "themeGroup", "subtheme", "category",
                  "pieces", "minifigs", "availability", "status", "PL_retailPrice",
                  "url_all_history", "url_all_retail")
PLN = re.compile(r"(?:\d{1,3}(?:[ \xa0\u202f]\d{3})+|\d+)(?:[.,]\d{1,2})?")
SET_NUMBER = re.compile(r"(?<![\w])([\w.]+)(?![\w])")
POLISH_DATE_MONTHS = dict(zip(
    "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia".split(),
    range(1, 13),
))


def price(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    text = text.where(text.str.fullmatch(PLN, na=False))
    amount = pd.to_numeric(text.str.replace(r"\s", "", regex=True).str.replace(",", "."), errors="coerce")
    return amount.where(amount.gt(0))


def catalogue(args):
    raw = pd.read_excel(args.legacy_catalog, dtype={"number": "string"})
    legacy = raw.loc[:, ARCHIVE_FIELDS].rename(columns={
        "setID": "brickset_id", "year": "release_year", "themeGroup": "theme_group",
        "availability": "sales_channel", "status": "lego_status_2023",
        "PL_retailPrice": "pl_rrp_raw_2023", "url_all_history": "promoklocki_history_url",
        "url_all_retail": "promoklocki_product_url",
    })
    legacy.insert(0, "set_id", raw["number"].str.strip() + "-" + raw["numberVariant"].astype("Int64").astype("string"))
    if legacy["set_id"].isna().any() or legacy["set_id"].duplicated().any():
        raise ValueError("Invalid or duplicate official set IDs in the original catalogue.")
    legacy["catalog_source"] = "brickset_legacy"
    legacy["pl_rrp_legacy_candidate"] = price(raw["PL_retailPrice"])
    legacy["licensed_theme_group_proxy"] = legacy["theme_group"].eq("Licensed").where(legacy["theme_group"].notna()).astype("boolean")

    for label, field in (("release_date_proxy", "dateFirstAvailable"), ("retirement_date_proxy", "dateLastAvailable")):
        values = pd.DataFrame({
            region: pd.to_datetime(raw[f"{region}_{field}"], errors="coerce", utc=True, format="mixed").dt.tz_convert(None).dt.normalize()
            for region in ("DE", "UK", "US")
        })
        legacy[label] = values.bfill(axis=1).iloc[:, 0]
        legacy[f"{label}_region"] = np.select([values[c].notna() for c in values], list(values), default="")

    current = pd.read_csv(args.rebrickable_sets, dtype={"set_num": "string"})
    themes = pd.read_csv(args.rebrickable_themes).set_index("id")["name"]
    inventories = pd.read_csv(args.rebrickable_inventories, dtype={"set_num": "string"})
    minifigs = pd.read_csv(args.rebrickable_minifigs).groupby("inventory_id")["quantity"].sum()
    latest = inventories.sort_values(["version", "id"]).drop_duplicates("set_num", keep="last").set_index("set_num")
    current["rebrickable_minifigs"] = current["set_num"].map(latest["id"].map(minifigs).fillna(0)).astype("Int64")
    current["rebrickable_theme"] = current["theme_id"].map(themes)
    current = current.rename(columns={"set_num": "set_id", "year": "release_year", "num_parts": "pieces"})
    if current["set_id"].isna().any() or current["set_id"].duplicated().any():
        raise ValueError("Invalid or duplicate Rebrickable catalogue IDs.")
    current = current[current["release_year"].le(args.as_of.year)]
    matched = current.set_index("set_id")
    for field in ("rebrickable_theme", "rebrickable_minifigs"):
        legacy[field] = legacy["set_id"].map(matched[field])
    extra = current.loc[
        current["release_year"].ge(2023) & ~current["set_id"].isin(legacy["set_id"]),
        ["set_id", "name", "release_year", "pieces", "rebrickable_theme", "rebrickable_minifigs"],
    ].copy()
    extra["catalog_source"] = "rebrickable_catalog_only"
    extra["theme"] = extra["rebrickable_theme"]
    extra["minifigs"] = extra["rebrickable_minifigs"]
    sets = pd.concat([legacy, extra], ignore_index=True)
    sets["release_year"] = sets["release_year"].astype("Int64")
    sets["retirement_year_proxy"] = sets["retirement_date_proxy"].dt.year.astype("Int64")
    return raw, sets.sort_values("set_id").reset_index(drop=True)


def canonical_map(sets):
    history_urls = sets["promoklocki_history_url"].astype("string")
    valid_host = history_urls.map(
        lambda value: urlsplit(value).hostname in {"promoklocki.pl", "www.promoklocki.pl"} if pd.notna(value) else False,
    )
    links = sets.loc[valid_host, ["set_id", "promoklocki_history_url"]].copy()
    links["base_number"] = links["set_id"].str.rsplit("-", n=1).str[0]
    links["slug_matches_number"] = [
        number.casefold() in SET_NUMBER.findall(urlsplit(url).path.casefold())
        for url, number in zip(links["promoklocki_history_url"], links["base_number"])
    ]
    candidates = links[links["slug_matches_number"]]
    counts = candidates.groupby("promoklocki_history_url")["set_id"].nunique()
    unique = candidates[candidates["promoklocki_history_url"].map(counts).eq(1)]
    selected = unique.set_index("promoklocki_history_url")["set_id"]
    links["resolution"] = np.select(
        [~links["slug_matches_number"], links["promoklocki_history_url"].map(counts).gt(1)],
        ["slug_number_mismatch", "ambiguous_variant"],
        default="verified_unique_candidate",
    )
    return links, selected


def legacy_history(args, raw, sets):
    source = pd.read_excel(args.legacy_history, dtype={"Date": "string", "url": "string"})
    history = source.rename(columns={"Date": "month", "Price": "archived_price_pln", "url": "source_url"})
    if not history["month"].str.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", na=False).all():
        raise ValueError("Invalid calendar month in original price history.")
    if history["month"].max() != LEGACY_END:
        raise ValueError("Original price archive differs from its documented cutoff.")
    history["numeric_price"] = pd.to_numeric(history["archived_price_pln"], errors="coerce")
    history["positive_price"] = history["numeric_price"].where(history["numeric_price"].gt(0))
    links, url_to_set = canonical_map(sets)
    grouped = history.groupby(["source_url", "month"], dropna=False).agg(
        source_rows=("numeric_price", "size"),
        zero_rows=("numeric_price", lambda s: s.eq(0).sum()),
        distinct_positive_prices=("positive_price", "nunique"),
        published_lower_pln=("positive_price", "min"),
        published_upper_pln=("positive_price", "max"),
    ).reset_index()
    grouped["set_id"] = grouped["source_url"].map(url_to_set)
    grouped["observation_status"] = np.select([
        grouped["set_id"].isna(),
        grouped["distinct_positive_prices"].gt(1),
        grouped["distinct_positive_prices"].eq(0),
    ], ["ambiguous_or_unmatched_set", "conflicting_positive_prices", "no_positive_offer"], default="observed")
    grouped["price_pln"] = grouped["published_upper_pln"].where(grouped["observation_status"].eq("observed"))
    grouped["source"] = "promoklocki_legacy"
    grouped["measure"] = "monthly_max_of_source_chart"
    grouped["month_in_progress"] = False
    grouped["daily_points"] = pd.NA
    # Reproduce the observed size of the authors' URL-based inner join without expanding it.
    legacy_counts = raw["url_all_history"].value_counts()
    hist_counts = history["source_url"].value_counts()
    author_join_rows = int(legacy_counts.mul(hist_counts, fill_value=0).sum())
    return source, links, url_to_set, grouped, author_join_rows


def fresh_history(args, url_to_set):
    if args.promoklocki_daily is None:
        return None, 0
    daily = pd.read_csv(args.promoklocki_daily, dtype={"url": "string", "set_no": "string"})
    daily["day"] = pd.to_datetime(daily["date"], format="%Y-%m-%d", errors="raise")
    daily["price_pln"] = pd.to_numeric(daily["price_pln"], errors="coerce")
    daily = daily[daily["day"].dt.date.le(args.as_of) & daily["price_pln"].gt(0)].copy()
    daily["set_id"] = daily["url"].map(url_to_set)
    daily["month"] = daily["day"].dt.strftime("%Y-%m")
    daily = daily[daily["month"].gt(LEGACY_END)]
    mismatched_id = daily["set_id"].notna() & ~daily["set_no"].str.strip().eq(daily["set_id"]).fillna(False)
    bad_ids = pd.MultiIndex.from_frame(daily.loc[mismatched_id, ["url", "month"]]).unique()
    counts = daily.groupby(["url", "day"])["price_pln"].transform("nunique")
    ambiguous_day_rows = int(counts.gt(1).sum())
    # A month containing a conflicting same-day chart price is held back as a unit.
    bad_groups = pd.MultiIndex.from_frame(daily.loc[counts.gt(1), ["url", "month"]]).unique()
    daily = daily.drop_duplicates(["url", "day", "price_pln"])
    monthly = daily.groupby(["url", "month"], dropna=False).agg(
        set_id=("set_id", "first"), price_pln=("price_pln", "max"),
        daily_points=("day", "nunique")
    ).reset_index().rename(columns={"url": "source_url"})
    keys = pd.MultiIndex.from_frame(monthly[["source_url", "month"]].rename(columns={"source_url": "url"}))
    monthly["observation_status"] = np.select(
        [monthly["set_id"].isna(), keys.isin(bad_ids), keys.isin(bad_groups)],
        ["ambiguous_or_unmatched_set", "catalogue_identity_unverified", "conflicting_daily_prices"],
        default="observed",
    )
    monthly["price_pln"] = monthly["price_pln"].where(monthly["observation_status"].eq("observed"))
    monthly["source"] = "promoklocki_refresh"
    monthly["measure"] = "monthly_max_of_source_chart"
    monthly["month_in_progress"] = monthly["month"].eq(args.as_of.strftime("%Y-%m")) & (
        pd.Timestamp(args.as_of) != pd.Timestamp(args.as_of) + pd.offsets.MonthEnd(0)
    )
    return monthly, ambiguous_day_rows


def cpi_table(args):
    frame = pd.read_excel(args.gus_cpi)
    records = frame[
        frame["Sposób prezentacji"].eq("Poprzedni miesiąc = 100")
        & frame["Jednostka terytorialna"].eq("Polska")
        & frame["Nazwa zmiennej"].eq("Wskaźnik cen towarów i usług konsumpcyjnych")
    ].copy()
    records["month"] = pd.to_datetime({
        "year": records["Rok"], "month": records["Miesiąc"], "day": 1
    }).dt.to_period("M")
    records = records[records["month"].le(pd.Period(args.as_of, "M"))].sort_values("month")
    last_published = records.loc[records["Wartość"].notna(), "month"].max()
    records = records[records["month"].le(last_published)]
    if records.empty:
        raise ValueError("The GUS workbook contains no published CPI months through the cutoff.")
    complete = pd.period_range(records["month"].min(), records["month"].max(), freq="M")
    if records["month"].tolist() != complete.tolist() or records["Wartość"].le(0).any() or records["Wartość"].isna().any():
        raise ValueError("CPI month-on-month index has duplicate, missing, or invalid entries.")
    records["cpi_month_over_previous"] = records["Wartość"]
    records["cpi_level"] = records["Wartość"].div(100).cumprod().mul(100)
    records["month"] = records["month"].astype("string")
    return records[["month", "cpi_month_over_previous", "cpi_level"]]


def capture_rows(cache):
    if cache is None:
        return
    if cache.is_dir():
        for path in sorted(cache.glob("*.json")):
            yield json.loads(path.read_text(encoding="utf-8"))
    else:
        with gzip.open(cache, "rt", encoding="utf-8") as snapshots:
            for line in snapshots:
                yield json.loads(line)


def published_history(args, url_to_set):
    chart_rows, monthly_rows, page_rows = [], [], []
    for record in capture_rows(args.promoklocki_cache):
        retrieved = pd.Timestamp(record["retrieved_at_utc"])
        if retrieved.tzinfo is not None:
            retrieved = retrieved.tz_convert("UTC")
        if retrieved.date() > args.as_of:
            continue
        url = record["source_url"]
        status = record["status"]
        set_id = url_to_set.get(url)
        if set_id != record["set_id"]:
            status = "catalogue_identity_unverified"
        page_rows.append((set_id, url, status, record["retrieved_at_utc"], record.get("catalogue_pln_as_displayed")))
        if status != "ok":
            continue
        for day, amount, granularity in record["chart"]:
            if day <= args.as_of.isoformat():
                chart_rows.append((set_id, url, day, amount, granularity))
                if granularity == "month":
                    monthly_rows.append((set_id, url, day[:7], amount, "monthly_chart_point"))
        for month, amount in record["published_monthly_table"]:
            if month <= args.as_of.strftime("%Y-%m"):
                monthly_rows.append((set_id, url, month, amount, "published_month_table"))

    pages = pd.DataFrame(page_rows, columns=["set_id", "source_url", "collection_status", "retrieved_at_utc", "catalogue_pln_as_displayed"])
    chart = pd.DataFrame(chart_rows, columns=["set_id", "source_url", "period_start", "price_pln", "period_granularity"])
    points = pd.DataFrame(monthly_rows, columns=["set_id", "source_url", "month", "price_pln", "extraction"])
    keys = ["set_id", "source_url", "month"]
    points["price_pln"] = pd.to_numeric(points["price_pln"], errors="coerce")
    points["price_pln"] = points["price_pln"].where(points["price_pln"].gt(0))
    table_keys = pd.MultiIndex.from_frame(points.loc[points["extraction"].eq("published_month_table"), keys])
    best = points.loc[
        points["extraction"].eq("published_month_table") | ~pd.MultiIndex.from_frame(points[keys]).isin(table_keys)
    ]
    monthly = best.groupby(keys).agg(
        price_pln=("price_pln", "min"), distinct_prices=("price_pln", "nunique"), extraction=("extraction", "first")
    ).reset_index()
    monthly["observation_status"] = np.select(
        [monthly["distinct_prices"].gt(1), monthly["price_pln"].isna()],
        ["conflicting_positive_prices", "no_positive_offer"], default="observed",
    )
    monthly["price_pln"] = monthly["price_pln"].where(monthly["observation_status"].eq("observed"))
    monthly["source"] = "promoklocki_public_history"
    monthly["measure"] = "published_monthly_minimum"
    monthly["month_in_progress"] = monthly["month"].eq(args.as_of.strftime("%Y-%m")) & (
        not pd.Timestamp(args.as_of).is_month_end
    )
    return pages, chart, monthly


def analyse(args, sets, history, cpi, *, missing_latest_status, source_name):
    candidates = sets[sets["retirement_year_proxy"].between(2015, 2023)].copy()
    candidates["target_month"] = (candidates["retirement_date_proxy"].dt.to_period("M") + 36).astype("string")
    base_date = candidates["pl_release_date_listed"].fillna(candidates["release_date_proxy"])
    candidates["base_month_proxy"] = base_date.dt.strftime("%Y-%m").astype("string")
    candidates["base_month_source"] = np.where(candidates["pl_release_date_listed"].notna(), "promoklocki_polish_release_listing", "brickset_availability_date_proxy")
    candidates["price_series"] = source_name
    observed = history.loc[history["observation_status"].eq("observed")]
    verified = observed[observed["set_id"].notna()].copy()
    duplicate_keys = verified.duplicated(["set_id", "month"], keep=False)
    bad_keys = verified.loc[duplicate_keys, ["set_id", "month"]].drop_duplicates()
    match = verified.loc[~duplicate_keys, ["set_id", "month", "price_pln", "source", "month_in_progress"]]
    candidates = candidates.merge(
        match.rename(columns={"month": "target_month", "price_pln": "price_36m_pln", "source": "price_36m_source"}),
        on=["set_id", "target_month"], how="left", validate="one_to_one",
    )
    key = pd.MultiIndex.from_frame(candidates[["set_id", "target_month"]].rename(columns={"target_month": "month"}))
    index = cpi.set_index("month")["cpi_level"]
    candidates["cpi_base"] = candidates["base_month_proxy"].map(index)
    candidates["cpi_36m"] = candidates["target_month"].map(index)
    cutoff = pd.Timestamp(args.as_of)
    last_completed = (cutoff if cutoff.is_month_end else cutoff - pd.offsets.MonthEnd(1)).strftime("%Y-%m")
    candidates["outcome_status"] = np.select(
        [candidates["target_month"].gt(last_completed), key.isin(pd.MultiIndex.from_frame(bad_keys)),
         candidates["price_36m_pln"].isna() & candidates["target_month"].gt(LEGACY_END),
         candidates["price_36m_pln"].isna(),
         candidates["pl_rrp_legacy_candidate"].isna(),
         candidates["cpi_base"].isna() | candidates["cpi_36m"].isna(),
         candidates["base_month_proxy"].gt(candidates["target_month"]).fillna(False)],
        ["target_month_incomplete", "multiple_set_month_series", missing_latest_status,
         "missing_verified_archived_price", "missing_numeric_pl_rrp", "missing_cpi_or_baseline_month", "base_month_after_outcome"],
        default="provisional_usable",
    )
    good = candidates["outcome_status"].eq("provisional_usable")
    nominal_ratio = candidates["price_36m_pln"] / candidates["pl_rrp_legacy_candidate"]
    ratio = nominal_ratio / (candidates["cpi_36m"] / candidates["cpi_base"])
    candidates["nominal_growth_pct"] = nominal_ratio.sub(1).mul(100).where(good)
    candidates["real_growth_pct"] = ratio.sub(1).mul(100).where(good)
    candidates["real_log_growth_3y"] = np.log(ratio).where(good)
    return candidates, candidates.loc[good].copy()


def listed_amount(element):
    if element is None:
        return None
    value = element.get_text(" ", strip=True).removesuffix("zł").strip()
    return float(re.sub(r"\s+", "", value).replace(",", ".")) if PLN.fullmatch(value) else None


def release_listings(args, sets):
    columns = ["set_id", "set_number", "release_date_listed", "name_listed", "pl_rrp_as_listed",
               "current_offer_pln", "collected_on", "product_url", "source_url"]
    if args.release_listings_csv is not None:
        listings = pd.read_csv(args.release_listings_csv, dtype={"set_id": "string", "set_number": "string"})[columns]
        dates = listings[["release_date_listed", "collected_on"]].apply(pd.to_datetime, format="%Y-%m-%d")
        return listings.loc[dates.le(pd.Timestamp(args.as_of)).all(axis=1)].copy()
    rows = []
    if args.release_index_dir is None:
        return pd.DataFrame(columns=columns)
    number_counts = sets["set_id"].str.rsplit("-", n=1).str[0].value_counts()
    known = set(sets["set_id"])
    for listing in sorted(args.release_index_dir.glob("*.html")):
        soup = BeautifulSoup(listing.read_bytes(), "html.parser")
        canonical = soup.select_one('link[rel="canonical"]')
        if canonical is None or not canonical["href"].startswith("https://promoklocki.pl/nowosci-lego/"):
            continue
        for info in soup.select("td.pk-col-info"):
            heading, release = info.select_one("a:has(h2)"), info.select_one("span.small strong")
            if heading is None or release is None:
                continue
            name = heading.get_text(" ", strip=True)
            prefix, divider, _ = name.partition(" - ")
            match = re.search(r"\b(\d{3,})$", prefix) if divider else None
            parts = re.fullmatch(r"(\d{1,2})\s+(\w+)\s+(\d{4})", release.get_text(" ", strip=True).casefold())
            if match is None or parts is None or parts[2] not in POLISH_DATE_MONTHS:
                continue
            release_date = date(int(parts[3]), POLISH_DATE_MONTHS[parts[2]], int(parts[1]))
            if release_date > args.as_of:
                continue
            number = match[1]
            product = urljoin(canonical["href"], heading["href"])
            if urlsplit(product).hostname != "promoklocki.pl" or number not in SET_NUMBER.findall(urlsplit(product).path):
                continue
            sid = f"{number}-1"
            row = info.parent
            rows.append((
                sid if sid in known and number_counts.get(number, 0) == 1 else None,
                number, release_date.isoformat(), name, listed_amount(row.select_one(".pk-col-rrp .pk-rrp")),
                listed_amount(row.select_one(".pk-col-price strong")), args.as_of.isoformat(), product, canonical["href"],
            ))
    return pd.DataFrame(rows, columns=columns).drop_duplicates()


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def year_counts(series):
    return {str(year): int(count) for year, count in series.value_counts().sort_index().items()}


def attach_current_page_metadata(candidates, pages, mapping):
    candidates = candidates.merge(pages.drop(columns="source_url"), on="set_id", how="left", validate="one_to_one")
    default_status = np.where(candidates["set_id"].isin(mapping), "not_collected", "no_verified_legacy_url")
    candidates["collection_status"] = candidates["collection_status"].fillna(
        pd.Series(default_status, index=candidates.index)
    )
    displayed = candidates["catalogue_pln_as_displayed"]
    archived = candidates["pl_rrp_legacy_candidate"]
    candidates["current_rrp_matches_legacy"] = (
        displayed.sub(archived).abs().lt(0.005).astype("boolean").where(displayed.notna() & archived.notna())
    )
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy-catalog", "legacy-history", "rebrickable-sets", "rebrickable-themes",
                 "rebrickable-inventories", "rebrickable-minifigs", "gus-cpi", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    parser.add_argument("--promoklocki-daily", type=Path)
    parser.add_argument("--promoklocki-cache", type=Path)
    listings_input = parser.add_mutually_exclusive_group()
    listings_input.add_argument("--release-index-dir", type=Path)
    listings_input.add_argument("--release-listings-csv", type=Path)
    args = parser.parse_args()
    raw, sets = catalogue(args)
    listings = release_listings(args, sets)
    dates = listings.dropna(subset="set_id").groupby("set_id")["release_date_listed"].agg(["first", "nunique"])
    sets["pl_release_date_listed"] = pd.to_datetime(sets["set_id"].map(dates["first"].where(dates["nunique"].eq(1))), format="%Y-%m-%d")
    source, links, mapping, history, author_join_rows = legacy_history(args, raw, sets)
    fresh, conflicting_daily_rows = fresh_history(args, mapping)
    if fresh is not None:
        history = pd.concat([history, fresh], ignore_index=True)
    live_pages, chart, live_monthly = published_history(args, mapping)
    cpi = cpi_table(args)
    candidates, usable = analyse(args, sets, history, cpi, missing_latest_status="missing_verified_post_2023_price", source_name="archive_monthly_max")
    live_candidates, _ = analyse(args, sets, live_monthly, cpi, missing_latest_status="missing_published_minimum", source_name="promoklocki_published_monthly_min")
    live_candidates = attach_current_page_metadata(live_candidates, live_pages, mapping)
    live_usable = live_candidates[live_candidates["outcome_status"].eq("provisional_usable")].copy()
    coverage = live_candidates.groupby(["retirement_year_proxy", "outcome_status"], dropna=False).size().unstack(fill_value=0)
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    for filename, table in (
        ("set_catalog.csv", sets), ("promoklocki_monthly_history.csv", history),
        ("promoklocki_url_audit.csv", links), ("poland_cpi.csv", cpi),
        ("analysis_3y_candidates.csv", candidates), ("analysis_3y_provisional.csv", usable),
        ("promoklocki_current_pages.csv", live_pages), ("promoklocki_current_chart.csv", chart),
        ("promoklocki_current_monthly_min.csv", live_monthly),
        ("analysis_3y_current_candidates.csv", live_candidates), ("analysis_3y_current_provisional.csv", live_usable),
        ("promoklocki_release_listings.csv", listings),
        ("analysis_3y_coverage_by_year.csv", coverage.reset_index()),
    ):
        table.to_csv(output / filename, index=False, date_format="%Y-%m-%d")
    archive_observed = history[history["observation_status"].eq("observed")]
    current_observed = live_monthly[live_monthly["observation_status"].eq("observed")]
    manifest = {
        "as_of": args.as_of.isoformat(),
        "reference": REFERENCE,
        "catalog_update_source": CATALOG_URL,
        "cpi_source": GUS_URL,
        "legacy_catalog_sets": len(raw),
        "legacy_published_history_rows": len(source),
        "reproduced_author_url_join_rows": author_join_rows,
        "legacy_zero_source_rows": int(pd.to_numeric(source["Price"], errors="coerce").eq(0).sum()),
        "legacy_url_month_groups": int(history["source"].eq("promoklocki_legacy").sum()),
        "monthly_observation_status": history["observation_status"].value_counts().to_dict(),
        "catalog_sets": len(sets),
        "catalog_additions_by_release_year": year_counts(sets.loc[sets["catalog_source"].eq("rebrickable_catalog_only"), "release_year"]),
        "cpi_first_month": cpi["month"].min(),
        "cpi_last_month": cpi["month"].max(),
        "comparable_price_first_month": archive_observed["month"].min() if len(archive_observed) else None,
        "comparable_price_last_month": archive_observed["month"].max() if len(archive_observed) else None,
        "verified_comparable_post_2023_06_observations": int(archive_observed["month"].gt(LEGACY_END).sum()),
        "refresh_conflicting_daily_rows": conflicting_daily_rows,
        "promoklocki_release_index_rows": len(listings),
        "promoklocki_release_index_pages": int(listings["source_url"].nunique()),
        "promoklocki_release_index_offers": int(listings["current_offer_pln"].notna().sum()),
        "promoklocki_release_index_2026_offers": int((listings["current_offer_pln"].notna() & listings["release_date_listed"].str.startswith("2026", na=False)).sum()),
        "research_candidates_with_retirement_proxy_2015_2023": len(candidates),
        "research_candidate_status": candidates["outcome_status"].value_counts().to_dict(),
        "research_usable_by_retirement_year": year_counts(usable["retirement_year_proxy"]),
        "promoklocki_current_pages": live_pages["collection_status"].value_counts().to_dict(),
        "promoklocki_current_chart_rows": len(chart),
        "promoklocki_current_observed_minima": len(current_observed),
        "promoklocki_current_observed_minima_after_2023_06": int(current_observed["month"].gt(LEGACY_END).sum()),
        "promoklocki_current_observed_minima_by_year": year_counts(current_observed["month"].str[:4]),
        "promoklocki_current_last_month": current_observed["month"].max() if len(current_observed) else None,
        "promoklocki_current_targets_usable_by_retirement_year": year_counts(live_usable["retirement_year_proxy"]),
        "promoklocki_current_targets_status": live_candidates["outcome_status"].value_counts().to_dict(),
        "input_sha256": {
            key: sha256(value)
            for key, value in vars(args).items()
            if isinstance(value, Path) and value.is_file()
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
