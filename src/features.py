"""Feature lists, feature groups (for the leakage audit / ablation) and the preprocessing
used identically by every model, the analysis scripts and the UI."""
import numpy as np
import pandas as pd

from config import TRAIN_YEARS, VAL_YEARS, TEST_YEARS

CATEGORICAL = ["borough", "bcc_code", "tax_class", "zone_family"]

FEATURE_GROUPS = {
    "sale_record": ["res_units", "comm_units", "total_units", "land_sqft", "gross_sqft",
                    "gross_sqft_missing", "year_built_f", "building_age", "sqft_per_unit",
                    "is_unit_sale", "has_apt_number", "is_penthouse", "apt_floor", "floor_ratio",
                    "unit_sqft", "living_sqft", "log_living_sqft"],
    "pluto_building": ["lot_area", "bldg_area", "com_area", "res_area", "garage_area", "num_bldgs",
                       "num_floors", "pl_units_res", "pl_units_total", "lot_front", "lot_depth",
                       "bldg_front", "bldg_depth", "proxcode", "irregular_lot", "lot_type", "bsmt_code",
                       "built_far", "resid_far", "comm_far", "facil_far", "histdist", "landmark",
                       "extension", "bldg_area_per_unit", "lot_coverage", "res_area_share",
                       "far_utilisation", "zone_density", "flood_zone"],
    "location": ["lat", "lon", "rot45_a", "rot45_b", "dist_midtown_km", "dist_cbd_km", "in_transit_zone"],
    "amenities": ["dist_subway_m", "nearest_subway_ada", "nearest_subway_elevated", "subway_in_800m",
                  "subway_lines_800m", "dist_park_m", "dist_large_park_m", "park_acres_1km",
                  "dist_school_m", "schools_in_1km"],
    "demographics": ["acs_median_income", "acs_population", "acs_median_age", "acs_median_home_value",
                     "acs_median_rent", "acs_vacancy_rate", "acs_pct_bachelor_plus", "acs_owner_occ_rate",
                     "acs_poverty_rate", "crime_felony_per_1k_units", "crime_misdemeanor_per_1k_units",
                     "crime_violation_per_1k_units"],
    "macro_time": ["mortgage_rate_30y", "mortgage_rate_chg_1y", "hpi_ny_metro", "unemployment_nyc",
                   "cpi_us", "sale_month", "sale_quarter", "sale_dow", "months_since_2020"],
    "past_sales": ["past_logprice_nbhd", "past_count_nbhd", "past_logprice_nbhd_type", "past_count_nbhd_type",
                   "past_logprice_zip", "past_count_zip", "past_logprice_boro_type", "past_count_boro_type",
                   "past_logprice_building", "past_count_building", "past_logprice_best",
                   "prev_sale_logprice", "months_since_prev_sale", "is_repeat_sale",
                   "past_logprice_bldg_all", "past_count_bldg_all", "past_logprice_bldg_line",
                   "past_count_bldg_line", "line_vs_bldg"],
}
NUMERIC = [c for g in FEATURE_GROUPS.values() for c in g]

# columns where "missing" itself carries information -> explicit indicator
MISSING_INDICATORS = ["gross_sqft", "year_built_f", "apt_floor", "past_logprice_building",
                      "prev_sale_logprice", "acs_median_income", "bldg_area", "past_logprice_nbhd_type",
                      "living_sqft", "past_logprice_bldg_line"]

# Handful of core features for the OLS/Ridge "simple linear" baseline
CORE_LINEAR = ["borough", "bcc_code", "gross_sqft", "building_age", "dist_cbd_km",
               "past_logprice_nbhd_type", "months_since_2020"]

TOP_ZONES = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "C1", "C2", "C4", "C5", "C6", "M1"]


def add_model_columns(df):
    df = df.copy()
    df["rot45_a"] = df["lat"] + df["lon"]
    df["rot45_b"] = df["lat"] - df["lon"]
    df["borough"] = df["borough"].astype(str)
    df["tax_class"] = df["tax_class"].astype(str).str[:1]
    zf = df["zone_family"].astype(str).str.extract(r"^([A-Z]\d*)")[0]
    df["zone_family"] = zf.where(zf.isin(TOP_ZONES), "OTHER")
    return df


def split(df):
    df = add_model_columns(df)
    tr = df[df["sale_year"].isin(TRAIN_YEARS)]
    va = df[df["sale_year"].isin(VAL_YEARS)]
    te = df[df["sale_year"].isin(TEST_YEARS)]
    return tr, va, te


class Preprocessor:
    """Fitted on the TRAINING period only.
    numeric: imputation (strategy 'median' or 'group_median' by borough x property type)
             + missing-indicator columns; optional standardisation (for linear models / PCA)
    categorical: one-hot with a fixed vocabulary learned on the training data."""

    def __init__(self, numeric=None, categorical=None, impute="group_median", scale=False):
        self.numeric = list(numeric if numeric is not None else NUMERIC)
        self.categorical = list(categorical if categorical is not None else CATEGORICAL)
        self.impute = impute
        self.scale = scale

    def fit(self, df):
        X = df[self.numeric].astype(float)
        self.global_median_ = X.median()
        self.group_median_ = X.groupby([df["borough"].astype(str), df["cat_group"]]).median()
        self.indicators_ = [c for c in MISSING_INDICATORS if c in self.numeric]
        self.vocab_ = {c: sorted(df[c].dropna().astype(str).unique()) for c in self.categorical}
        Z = self._transform_raw(df)
        self.mean_ = Z.mean()
        self.std_ = Z.std().replace(0, 1)
        self.columns_ = list(Z.columns)
        return self

    def _impute(self, df):
        X = df[self.numeric].astype(float).copy()
        if self.impute == "group_median":
            keys = pd.MultiIndex.from_arrays([df["borough"].astype(str), df["cat_group"]])
            gm = self.group_median_.reindex(keys)
            gm.index = X.index
            X = X.fillna(gm)
        return X.fillna(self.global_median_).fillna(0)

    def _transform_raw(self, df):
        X = self._impute(df)
        extra = {}
        for c in self.indicators_:
            extra[f"{c}__missing"] = df[c].isna().astype(float).values
        for c in self.categorical:
            v = df[c].astype(str).values
            for level in self.vocab_[c]:
                extra[f"{c}={level}"] = (v == level).astype(float)
        return pd.concat([X, pd.DataFrame(extra, index=X.index)], axis=1)

    def transform(self, df):
        Z = self._transform_raw(df)[self.columns_]
        if self.scale:
            Z = (Z - self.mean_) / self.std_
        return Z.astype(np.float32)

    def fit_transform(self, df):
        return self.fit(df).transform(df)
