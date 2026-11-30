"""Step 2 - Merge external sources and engineer features.

Sources merged onto each sale:
  * PLUTO (NYC Dept. of City Planning) - lot/building characteristics + coordinates
  * MTA subway stations             - transit access
  * NYC Parks properties            - green space access
  * NYC DOE school locations        - school access
  * NYPD complaints 2019 (precinct) - crime level (pre-period => no leakage)
  * ACS 2015-19 5-year (tract)      - demographics (published Dec 2020)
  * FRED: 30y mortgage rate, NY HPI, NYC unemployment, CPI - macro context (lagged)
  * Leakage-safe neighbourhood price aggregates from PAST sales only

Output: data/processed/features.parquet
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import (EXT, INTERIM, PROCESSED, TABLES, PLUTO_CSV, SUBWAY_CSV, MORTGAGE_CSV,
                    BOROUGH_FIPS, MIDTOWN, DOWNTOWN)

LAT0 = 40.7


def to_xy(lat, lon):
    """Equirectangular projection to metres (accurate to <0.5% across NYC)."""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    return np.c_[lon * np.cos(np.radians(LAT0)) * 111_320, lat * 110_540]


def norm_addr(s):
    s = s.fillna("").str.upper().str.replace(r"\s+", " ", regex=True).str.strip()
    s = s.str.replace(r"(\d+)(ST|ND|RD|TH)\b", r"\1", regex=True)
    for a, b in [(" STREET", " ST"), (" AVENUE", " AVE"), (" ROAD", " RD"), (" PLACE", " PL"),
                 (" BOULEVARD", " BLVD"), (" DRIVE", " DR"), (" LANE", " LN"), (" PARKWAY", " PKWY"),
                 ("EAST ", "E "), ("WEST ", "W "), ("NORTH ", "N "), ("SOUTH ", "S ")]:
        s = s.str.replace(a, b, regex=False)
    return s


# ----------------------------------------------------------------------------- PLUTO
PLUTO_COLS = {
    "BBL": "pl_bbl", "borocode": "pl_boro", "Tax block": "pl_block", "Tax lot": "pl_lot",
    "address": "pl_address", "census tract 2010": "ct2010", "schooldist": "school_dist",
    "council district": "council_dist", "community board": "community_board",
    "policeprct": "precinct", "zonedist1": "zonedist1", "histdist": "histdist", "landmark": "landmark",
    "lotarea": "lot_area", "bldgarea": "bldg_area", "comarea": "com_area", "resarea": "res_area",
    "garagearea": "garage_area", "numbldgs": "num_bldgs", "numfloors": "num_floors",
    "unitsres": "pl_units_res", "unitstotal": "pl_units_total", "lotfront": "lot_front",
    "lotdepth": "lot_depth", "bldgfront": "bldg_front", "bldgdepth": "bldg_depth",
    "proxcode": "proxcode", "irrlotcode": "irregular_lot", "lottype": "lot_type", "bsmtcode": "bsmt_code",
    "builtfar": "built_far", "residfar": "resid_far", "commfar": "comm_far", "facilfar": "facil_far",
    "yearbuilt": "pl_year_built", "condono": "condo_no", "ext": "extension",
    "latitude": "lat", "longitude": "lon", "firm07_flag": "flood_2007", "pfirm15_flag": "flood_2015",
    "transitzone": "transit_zone",
}
# NOT loaded on purpose (leakage / post-sale information): assessland, assesstot, exempttot
# (assessed values set after many of the sales), yearalter1/2 (may post-date the sale),
# ownername, bldgclass/landuse (2026 snapshot; the sale file has class at time of sale).


def load_pluto():
    cache = INTERIM / "pluto.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    p = pd.read_csv(PLUTO_CSV, usecols=list(PLUTO_COLS), dtype=str)
    p = p.rename(columns=PLUTO_COLS)
    num = [c for c in p.columns if c not in
           ("pl_address", "zonedist1", "histdist", "landmark", "extension", "transit_zone", "irregular_lot")]
    for c in num:
        p[c] = pd.to_numeric(p[c].str.replace(",", "", regex=False), errors="coerce")
    p = p.dropna(subset=["pl_bbl"])
    p["pl_bbl"] = p["pl_bbl"].astype("int64")
    p["pl_block"] = p["pl_block"].astype("int64")
    p["pl_lot"] = p["pl_lot"].astype("int64")
    p["pl_boro"] = (p["pl_bbl"] // 1_000_000_000).astype(int)
    p["histdist"] = p["histdist"].notna().astype(int)
    p["landmark"] = p["landmark"].notna().astype(int)
    p["irregular_lot"] = (p["irregular_lot"].str.lower() == "true").astype(int)
    p["extension"] = p["extension"].notna().astype(int)
    p["norm_addr"] = norm_addr(p["pl_address"])
    p = p.drop_duplicates("pl_bbl")
    p.to_parquet(cache, index=False)
    return p


def match_pluto(s, p):
    """Map each sale to a PLUTO lot.
    1) exact BBL; 2) same block + same street address (condo units -> billing lot);
    3) the only condo billing lot (75xx) on the block; 4) block centroid (location only)."""
    s = s.copy()
    s["pl_bbl"] = np.where(s["bbl"].isin(set(p["pl_bbl"])), s["bbl"], np.nan)
    s["match_type"] = np.where(s["pl_bbl"].notna(), "bbl", None)

    # 2) address within block
    s["norm_addr"] = norm_addr(s["street_address"])
    addr_key = p[["pl_boro", "pl_block", "norm_addr", "pl_bbl"]].drop_duplicates(
        ["pl_boro", "pl_block", "norm_addr"])
    m = s["pl_bbl"].isna()
    t = s.loc[m, ["borough", "block", "norm_addr"]].merge(
        addr_key, left_on=["borough", "block", "norm_addr"],
        right_on=["pl_boro", "pl_block", "norm_addr"], how="left")
    s.loc[m, "pl_bbl"] = t["pl_bbl"].values
    s.loc[m & s["pl_bbl"].notna(), "match_type"] = "address"

    # 3) unique condo billing lot on block
    bill = p[p["pl_lot"].between(7501, 7599)].groupby(["pl_boro", "pl_block"])["pl_bbl"]
    uniq = bill.agg(["count", "first"]).reset_index()
    uniq = uniq[uniq["count"] == 1]
    m = s["pl_bbl"].isna()
    t = s.loc[m, ["borough", "block"]].merge(uniq, left_on=["borough", "block"],
                                             right_on=["pl_boro", "pl_block"], how="left")
    s.loc[m, "pl_bbl"] = t["first"].values
    s.loc[m & s["pl_bbl"].notna(), "match_type"] = "condo_billing_lot"

    s = s.merge(p.drop(columns=["norm_addr"]), on="pl_bbl", how="left", suffixes=("", "_pl"))

    # 4) block centroid for location only
    blk = p.groupby(["pl_boro", "pl_block"]).agg(
        blat=("lat", "mean"), blon=("lon", "mean"), bct=("ct2010", "first"),
        bpct=("precinct", "first"), bsd=("school_dist", "first")).reset_index()
    s = s.merge(blk, left_on=["borough", "block"], right_on=["pl_boro", "pl_block"], how="left",
                suffixes=("", "_blk"))
    m = s["lat"].isna()
    s.loc[m & s["match_type"].isna(), "match_type"] = "block_centroid"
    s.loc[m, "lat"] = s.loc[m, "blat"]
    s.loc[m, "lon"] = s.loc[m, "blon"]
    for a, b in [("ct2010", "bct"), ("precinct", "bpct"), ("school_dist", "bsd")]:
        s[a] = s[a].fillna(s[b])
    s["match_type"] = s["match_type"].fillna("unmatched")
    drop = [c for c in s.columns if c.endswith("_blk") or c in
            ("blat", "blon", "bct", "bpct", "bsd", "pl_boro", "pl_block", "pl_lot", "pl_address")]
    return s.drop(columns=drop)


# ----------------------------------------------------------------------------- spatial
def add_spatial(s):
    xy = to_xy(s["lat"].fillna(LAT0), s["lon"].fillna(-73.95))
    has = s["lat"].notna().values

    def nan_missing(a):
        a = a.astype(float)
        a[~has] = np.nan
        return a

    # Centre of the city
    d_mid = np.hypot(*(xy - to_xy([MIDTOWN[0]], [MIDTOWN[1]])).T)
    d_dt = np.hypot(*(xy - to_xy([DOWNTOWN[0]], [DOWNTOWN[1]])).T)
    s["dist_midtown_km"] = nan_missing(d_mid / 1000)
    s["dist_cbd_km"] = nan_missing(np.minimum(d_mid, d_dt) / 1000)

    # Subway
    sub = pd.read_csv(SUBWAY_CSV)
    sxy = to_xy(sub["GTFS Latitude"], sub["GTFS Longitude"])
    tree = cKDTree(sxy)
    d, i = tree.query(xy)
    s["dist_subway_m"] = nan_missing(d)
    s["nearest_subway_ada"] = nan_missing(sub["ADA"].values[i] > 0)
    s["nearest_subway_elevated"] = nan_missing((sub["Structure"].values[i] == "Elevated"))
    s["subway_in_800m"] = nan_missing(np.array([len(x) for x in tree.query_ball_point(xy, 800)]))
    routes = sub["Daytime Routes"].astype(str).str.split().values
    lines = []
    for idx in tree.query_ball_point(xy, 800):
        lines.append(len(set(r for k in idx for r in routes[k])))
    s["subway_lines_800m"] = nan_missing(np.array(lines))

    # Parks: distance to nearest park boundary vertex, nearest large park, park acres within 1 km
    gj = json.load(open(EXT / "parks.geojson"))
    pts, pid, acres = [], [], []
    for k, f in enumerate(gj["features"]):
        g = f.get("geometry")
        if not g:
            continue
        a = float(f["properties"].get("acres") or 0)
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            ring = np.asarray(poly[0])[::3]  # thin vertices, keeps the index small
            pts.append(ring)
            pid.append(np.full(len(ring), k))
            acres.append(np.full(len(ring), a))
    pts = np.vstack(pts)
    pid = np.concatenate(pid)
    acres = np.concatenate(acres)
    pxy = to_xy(pts[:, 1], pts[:, 0])
    ptree = cKDTree(pxy)
    s["dist_park_m"] = nan_missing(ptree.query(xy)[0])
    big = acres >= 20
    s["dist_large_park_m"] = nan_missing(cKDTree(pxy[big]).query(xy)[0])
    park_acres = dict(zip(pid, acres))
    ac = []
    for idx in ptree.query_ball_point(xy, 1000):
        ac.append(sum(park_acres[j] for j in set(pid[idx])))
    s["park_acres_1km"] = nan_missing(np.array(ac))

    # Schools
    sch = pd.read_csv(EXT / "schools.csv").dropna(subset=["latitude", "longitude"])
    stree = cKDTree(to_xy(sch["latitude"], sch["longitude"]))
    s["dist_school_m"] = nan_missing(stree.query(xy)[0])
    s["schools_in_1km"] = nan_missing(np.array([len(x) for x in stree.query_ball_point(xy, 1000)]))
    return s


# ----------------------------------------------------------------------------- ACS / crime
def add_acs(s):
    tabs = {}
    for t in ["b19013", "b01003", "b01002", "b25077", "b25064", "b25002", "b15003", "b25003", "b17001"]:
        d = pd.read_csv(EXT / "acs2019" / f"{t}.dat", sep="|", dtype={"GEO_ID": str})
        tabs[t] = d.set_index("GEO_ID")
    a = pd.DataFrame(index=tabs["b19013"].index)
    a["acs_median_income"] = tabs["b19013"]["B19013_E001"]
    a["acs_population"] = tabs["b01003"]["B01003_E001"]
    a["acs_median_age"] = tabs["b01002"]["B01002_E001"]
    a["acs_median_home_value"] = tabs["b25077"]["B25077_E001"]
    a["acs_median_rent"] = tabs["b25064"]["B25064_E001"]
    a["acs_vacancy_rate"] = tabs["b25002"]["B25002_E003"] / tabs["b25002"]["B25002_E001"]
    b = tabs["b15003"]
    a["acs_pct_bachelor_plus"] = b[["B15003_E022", "B15003_E023", "B15003_E024", "B15003_E025"]].sum(1) / b["B15003_E001"]
    a["acs_owner_occ_rate"] = tabs["b25003"]["B25003_E002"] / tabs["b25003"]["B25003_E001"]
    a["acs_poverty_rate"] = tabs["b17001"]["B17001_E002"] / tabs["b17001"]["B17001_E001"]
    a = a.where(a > -1e6)  # Census uses -666666666 etc. as "not available"
    a = a.replace([np.inf, -np.inf], np.nan)

    tract = (s["ct2010"] * 100).round()
    geo = "1400000US36" + s["borough"].map(BOROUGH_FIPS) + tract.astype("Int64").astype(str).str.zfill(6)
    s["geo_id"] = geo.where(tract.notna())
    s = s.merge(a, left_on="geo_id", right_index=True, how="left")
    return s


def add_crime(s, pluto):
    c = pd.read_csv(EXT / "nypd_2019_by_precinct.csv")
    c = c.pivot_table(index="addr_pct_cd", columns="law_cat_cd", values="count", aggfunc="sum").fillna(0)
    units = pluto.groupby("precinct")["pl_units_res"].sum()
    c = c.join(units.rename("units"), how="left")
    out = pd.DataFrame(index=c.index)
    for col, name in [("FELONY", "felony"), ("MISDEMEANOR", "misdemeanor"), ("VIOLATION", "violation")]:
        out[f"crime_{name}_per_1k_units"] = 1000 * c[col] / c["units"].clip(lower=1)
    return s.merge(out, left_on="precinct", right_index=True, how="left")


# ----------------------------------------------------------------------------- macro (lagged)
def add_macro(s):
    def series(path, col, lag):
        d = pd.read_csv(path, parse_dates=["observation_date"])
        d = d.rename(columns={"observation_date": "date", col: "v"}).dropna()
        d["v"] = pd.to_numeric(d["v"], errors="coerce")
        d["avail"] = d["date"] + lag  # date the figure was publicly available
        return d[["avail", "v"]].sort_values("avail")

    out = s[["sale_date"]].reset_index().sort_values("sale_date")
    specs = {
        # weekly rate published the same week -> available 1 week after reference date
        "mortgage_rate_30y": (MORTGAGE_CSV, "MORTGAGE30US", pd.Timedelta(days=7)),
        # FHFA quarterly HPI: published ~2 months after the quarter ends => +5 months from quarter start
        "hpi_ny_metro": (EXT / "ATNHPIUS35614Q.csv", "ATNHPIUS35614Q", pd.DateOffset(months=5)),
        # BLS monthly unemployment: released ~5-7 weeks after the month starts
        "unemployment_nyc": (EXT / "NEWY636UR.csv", "NEWY636UR", pd.DateOffset(months=2)),
        "cpi_us": (EXT / "CPIAUCSL.csv", "CPIAUCSL", pd.DateOffset(months=2)),
    }
    for name, (path, col, lag) in specs.items():
        d = series(path, col, lag)
        out = pd.merge_asof(out, d.rename(columns={"avail": "sale_date", "v": name}),
                            on="sale_date", direction="backward")
    # 12-month change in the mortgage rate (rate shock indicator)
    d = series(MORTGAGE_CSV, "MORTGAGE30US", pd.Timedelta(days=7))
    d["avail"] = d["avail"] + pd.DateOffset(years=1)
    out = pd.merge_asof(out, d.rename(columns={"avail": "sale_date", "v": "mort_1y_ago"}),
                        on="sale_date", direction="backward")
    out["mortgage_rate_chg_1y"] = out["mortgage_rate_30y"] - out["mort_1y_ago"]
    out = out.drop(columns=["mort_1y_ago"]).set_index("index").sort_index()
    for c in out.columns.drop("sale_date"):
        s[c] = out[c].values
    return s


# ----------------------------------------------------------------------------- past-sales aggregates
def add_past_sales_aggregates(s):
    """For each sale, mean log price / count of sales in the SAME group during the 12 COMPLETE
    months BEFORE the sale month. The sale's own month (and therefore the sale itself and any
    same-month or later sale) is never used -> no target leakage, also mimics the ~1 month
    publication lag of DOF sales records."""
    s["month_idx"] = (s["sale_date"].dt.year - 2020) * 12 + s["sale_date"].dt.month - 1
    n_months = s["month_idx"].max() + 1
    lp = np.log(s["price"])
    groups = {
        "nbhd": ["neighborhood"],
        "nbhd_type": ["neighborhood", "cat_group"],
        "zip": ["zip"],
        "boro_type": ["borough", "cat_group"],
        "building": ["pl_bbl"],
    }
    for name, keys in groups.items():
        g = s[keys].astype(str).agg("|".join, axis=1)
        tab = pd.DataFrame({"g": g, "m": s["month_idx"], "lp": lp})
        piv_sum = tab.pivot_table(index="g", columns="m", values="lp", aggfunc="sum").reindex(
            columns=range(n_months)).fillna(0)
        piv_cnt = tab.pivot_table(index="g", columns="m", values="lp", aggfunc="count").reindex(
            columns=range(n_months)).fillna(0)
        roll_sum = piv_sum.T.rolling(12, min_periods=1).sum().shift(1).T
        roll_cnt = piv_cnt.T.rolling(12, min_periods=1).sum().shift(1).T
        mean = (roll_sum / roll_cnt.replace(0, np.nan))
        mean_l = mean.stack(future_stack=True).rename("v").reset_index()
        cnt_l = roll_cnt.stack(future_stack=True).rename("c").reset_index()
        look = mean_l.merge(cnt_l, on=["g", "m"])
        look.columns = ["g", "month_idx", f"past_logprice_{name}", f"past_count_{name}"]
        tmp = pd.DataFrame({"g": g, "month_idx": s["month_idx"]}).merge(look, on=["g", "month_idx"], how="left")
        s[f"past_logprice_{name}"] = tmp[f"past_logprice_{name}"].values
        s[f"past_count_{name}"] = tmp[f"past_count_{name}"].fillna(0).values
    s.loc[s["pl_bbl"].isna(), ["past_logprice_building", "past_count_building"]] = np.nan

    # All earlier sales in the same building, and in the same building + apartment "line".
    # NYC apartment lines (all "A" units, all "B" units ...) are stacked vertically with the same
    # layout and size, so the line's past prices are a proxy for apartment size.
    # Expanding window over all COMPLETE months before the sale month -> leakage-safe.
    apt = s["apt"].astype(object).fillna("").astype(str).str.upper().str.replace(r"[^0-9A-Z]", "", regex=True)
    line = apt.str.extract(r"\d*([A-Z]+)$")[0].fillna(apt.str[-2:])
    s["apt_line"] = line.where((s["cat_group"] != "1-3 Family") & (apt != ""))
    for name, keys in {"bldg_all": ["pl_bbl"], "bldg_line": ["pl_bbl", "apt_line"]}.items():
        valid = s[keys].notna().all(axis=1)
        g = s[keys].astype(str).agg("|".join, axis=1)
        tab = pd.DataFrame({"g": g[valid], "m": s.loc[valid, "month_idx"], "lp": lp[valid]})
        piv_sum = tab.pivot_table(index="g", columns="m", values="lp", aggfunc="sum").reindex(
            columns=range(n_months)).fillna(0)
        piv_cnt = tab.pivot_table(index="g", columns="m", values="lp", aggfunc="count").reindex(
            columns=range(n_months)).fillna(0)
        cum_sum = piv_sum.cumsum(axis=1).shift(1, axis=1)
        cum_cnt = piv_cnt.cumsum(axis=1).shift(1, axis=1)
        mean_l = (cum_sum / cum_cnt.replace(0, np.nan)).stack(future_stack=True).rename("v").reset_index()
        cnt_l = cum_cnt.stack(future_stack=True).rename("c").reset_index()
        look = mean_l.merge(cnt_l, on=["g", "m"])
        look.columns = ["g", "month_idx", "v", "c"]
        tmp = pd.DataFrame({"g": g, "month_idx": s["month_idx"]}).merge(look, on=["g", "month_idx"], how="left")
        s[f"past_logprice_{name}"] = np.where(valid, tmp["v"].values, np.nan)
        s[f"past_count_{name}"] = np.where(valid, tmp["c"].fillna(0).values, np.nan)
    s["line_vs_bldg"] = s["past_logprice_bldg_line"] - s["past_logprice_bldg_all"]

    # Best available comparable level: building -> nbhd x type -> borough x type
    s["past_logprice_best"] = s["past_logprice_building"].where(s["past_count_building"] >= 3)
    s["past_logprice_best"] = s["past_logprice_best"].fillna(s["past_logprice_nbhd_type"]).fillna(
        s["past_logprice_boro_type"])

    # Repeat sales: previous sale of the same unit at least 30 days earlier
    s = s.sort_values("sale_date")
    prev_price = s.groupby("unit_id")["price"].shift(1)
    prev_date = s.groupby("unit_id")["sale_date"].shift(1)
    gap = (s["sale_date"] - prev_date).dt.days
    ok = gap >= 30
    s["prev_sale_logprice"] = np.where(ok, np.log(prev_price), np.nan)
    s["months_since_prev_sale"] = np.where(ok, gap / 30.44, np.nan)
    s["is_repeat_sale"] = s["prev_sale_logprice"].notna().astype(int)
    # sales of the same unit < 30 days apart are flips/corrections -> flag (dropped later)
    s["near_duplicate"] = ((gap < 30) & gap.notna()).astype(int)
    return s.sort_index()


# ----------------------------------------------------------------------------- condo unit size
# DOF Property Valuation & Assessment roll (NYC Open Data 8y4t-faws), tax year 2023, period 3.
# Only PHYSICAL fields are used (unit gross sqft, unit class); assessed/market values are never
# loaded (they are partly derived from sale prices -> leakage).
NON_RESIDENTIAL_UNIT = {"RG": "garage", "RP": "parking", "RS": "storage", "RB": "office",
                        "RK": "retail", "RH": "hotel", "RW": "warehouse"}


def add_unit_size(s):
    u = pd.read_csv(EXT / "dof_condo_units_2023.csv", dtype={"parid": str})
    u["parid"] = pd.to_numeric(u["parid"], errors="coerce")
    u = u.dropna(subset=["parid"]).drop_duplicates("parid").set_index("parid")
    condo = s["cat_group"] == "Condo"
    s["unit_class"] = np.where(condo, s["bbl"].map(u["bldg_class"]), None)
    sq = s["bbl"].map(u["gross_sqft"]).astype(float)
    s["unit_sqft"] = np.where(condo & ~s["unit_class"].isin(list(NON_RESIDENTIAL_UNIT)), sq, np.nan)
    s.loc[(s["unit_sqft"] < 150) | (s["unit_sqft"] > 20000), "unit_sqft"] = np.nan
    s["non_residential_unit"] = s["unit_class"].isin(list(NON_RESIDENTIAL_UNIT)).astype(int)
    print(f"condo sales with unit sqft: {s.loc[condo, 'unit_sqft'].notna().mean():.1%}; "
          f"non-residential condo lots (parking/storage/commercial): {s['non_residential_unit'].sum()}")
    return s


# ----------------------------------------------------------------------------- engineered
def add_engineered(s):
    s["year_built_f"] = s["year_built"].fillna(s["pl_year_built"].where(s["pl_year_built"] > 1800))
    s["building_age"] = s["sale_date"].dt.year - s["year_built_f"]
    s["sale_month"] = s["sale_date"].dt.month
    s["sale_quarter"] = s["sale_date"].dt.quarter
    s["sale_dow"] = s["sale_date"].dt.dayofweek
    s["months_since_2020"] = s["month_idx"]
    s["is_unit_sale"] = s["cat_group"].isin(["Condo", "Co-op"]).astype(int)
    s["has_apt_number"] = s["apt"].notna().astype(int)
    apt = s["apt"].astype(object).fillna("").astype(str).str.replace(r"[^0-9A-Z]", "", regex=True)
    s["is_penthouse"] = apt.str.startswith("PH").astype(int)
    lead = pd.to_numeric(apt.str.extract(r"^(\d+)")[0], errors="coerce").astype(float).values
    s["apt_floor"] = np.where(lead >= 100, lead // 100, lead)
    s.loc[s["apt_floor"] > 120, "apt_floor"] = np.nan
    s["floor_ratio"] = s["apt_floor"] / s["num_floors"].replace(0, np.nan)
    s["gross_sqft_missing"] = s["gross_sqft"].isna().astype(int)
    s["sqft_per_unit"] = s["gross_sqft"] / s["res_units"]
    # living area: own floor area for houses, unit floor area for condos, unknown for co-ops
    s["living_sqft"] = s["unit_sqft"].fillna(s["gross_sqft"].where(s["cat_group"] == "1-3 Family"))
    s["log_living_sqft"] = np.log(s["living_sqft"])
    s["bldg_area_per_unit"] = s["bldg_area"] / s["pl_units_res"].replace(0, np.nan)
    s["lot_coverage"] = (s["bldg_area"] / s["num_floors"].replace(0, np.nan)) / s["lot_area"].replace(0, np.nan)
    s["res_area_share"] = s["res_area"] / s["bldg_area"].replace(0, np.nan)
    s["far_utilisation"] = s["built_far"] / s["resid_far"].replace(0, np.nan)
    s["zone_family"] = s["zonedist1"].astype(str).str.extract(r"^([A-Z]+\d*)")[0].str[:3]
    s["zone_density"] = pd.to_numeric(s["zonedist1"].astype(str).str.extract(r"^R(\d+)")[0], errors="coerce")
    s["flood_zone"] = ((s["flood_2007"] == 1) | (s["flood_2015"] == 1)).astype(int)
    s["in_transit_zone"] = s["transit_zone"].astype(str).str.contains("Manhattan Core|Inner", na=False).astype(int)
    s["hpi_deflator"] = s["hpi_ny_metro"] / s["hpi_ny_metro"].iloc[0]
    s["past_logprice_best_adj"] = s["past_logprice_best"]  # kept for readability in the UI
    s["log_price"] = np.log(s["price"])
    return s.replace([np.inf, -np.inf], np.nan)


def main():
    s = pd.read_parquet(INTERIM / "sales_clean.parquet")
    pluto = load_pluto()
    print("PLUTO lots:", len(pluto))
    s = match_pluto(s, pluto)
    print(s["match_type"].value_counts(normalize=True).round(4).to_string())
    s["match_type"].value_counts().to_csv(TABLES / "pluto_match.csv")
    s = add_spatial(s)
    s = add_acs(s)
    s = add_crime(s, pluto)
    s = add_macro(s)
    s = add_unit_size(s)
    n_nr = len(s)
    s = s[s["non_residential_unit"] == 0].copy()  # parking/storage/commercial condo lots are not homes
    n_nr_after = len(s)
    print(f"non-residential condo units dropped: {n_nr - n_nr_after}")
    s = add_past_sales_aggregates(s)
    s = add_engineered(s)
    n0 = len(s)
    s = s[s["near_duplicate"] == 0].drop(columns=["near_duplicate"])
    print(f"near-duplicate resales (<30 days) dropped: {n0 - len(s)}")
    n1 = len(s)
    # Non-arm's-length sales hidden above $10k: price < 10% of the comparable level from
    # PAST sales (building -> nbhd x type -> borough x type). Distressed sales (30-70%) are kept.
    ratio = np.exp(s["log_price"] - s["past_logprice_best"])
    s = s[~(ratio < 0.10)]
    print(f"non-market (price < 10% of comparable level) dropped: {n1 - len(s)}")
    log = pd.read_csv(TABLES / "cleaning_log.csv")
    log = log[~log["step"].str.startswith(("Near-duplicate", "Non-market", "Non-residential"))]
    log.loc[len(log)] = ["Non-residential condo lots (parking/storage/commercial, DOF roll)", n_nr_after]
    log.loc[len(log)] = ["Near-duplicate resales of the same unit < 30 days apart", n1]
    log.loc[len(log)] = ["Non-market: price < 10% of comparable past-sales level", len(s)]
    log.to_csv(TABLES / "cleaning_log.csv", index=False)
    s.to_parquet(PROCESSED / "features.parquet", index=False)
    print("final shape", s.shape)


if __name__ == "__main__":
    main()
