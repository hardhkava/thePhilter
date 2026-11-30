"""Step 6 - Pre-compute what the UI needs so it starts instantly.

* templates  : typical feature values per (neighbourhood, property type) from 2023-24 sales.
               A user only types the property-specific fields; the rest (building context,
               amenities, demographics) come from the neighbourhood template.
* market_now : 12-month past-sales levels as of the end of the data (Dec 2024), i.e. the
               same leakage-safe aggregates the model was trained with, for a valuation "today".
* lookup     : 2024 test-year sales with full features (for the 'real sale' explorer).
"""
import joblib
import numpy as np
import pandas as pd

from config import PROCESSED, MODELS
from features import NUMERIC, CATEGORICAL, add_model_columns


def main():
    df = add_model_columns(pd.read_parquet(PROCESSED / "features.parquet"))
    recent = df[df.sale_year >= 2023]

    num = recent.groupby(["neighborhood", "cat_group"])[NUMERIC].median()
    cat = recent.groupby(["neighborhood", "cat_group"])[CATEGORICAL + ["borough_name", "zip"]].agg(
        lambda s: s.mode().iat[0] if len(s.mode()) else np.nan)
    cnt = recent.groupby(["neighborhood", "cat_group"]).size().rename("n_recent_sales")
    templates = num.join(cat).join(cnt).reset_index()

    # current market levels: mean log price over the last 12 months of data
    last12 = df[df.sale_date > df.sale_date.max() - pd.DateOffset(months=12)]
    lv = {}
    for name, keys in {"nbhd": ["neighborhood"], "nbhd_type": ["neighborhood", "cat_group"],
                       "zip": ["zip"], "boro_type": ["borough", "cat_group"]}.items():
        lv[name] = last12.groupby(keys)["log_price"].agg(["mean", "size"])
    last = df.sort_values("sale_date").iloc[-1]
    macro = {c: float(last[c]) for c in ["mortgage_rate_30y", "mortgage_rate_chg_1y", "hpi_ny_metro",
                                         "unemployment_nyc", "cpi_us", "months_since_2020"]}
    macro["valuation_date"] = str(df.sale_date.max().date())

    lookup = df[df.sale_year == 2024].reset_index(drop=True)
    joblib.dump({"templates": templates, "levels": lv, "macro": macro}, MODELS / "app_assets.joblib", compress=3)
    lookup.to_parquet(PROCESSED / "app_lookup_2024.parquet", index=False)
    print("templates:", len(templates), "lookup rows:", len(lookup), "macro:", macro)


if __name__ == "__main__":
    main()
