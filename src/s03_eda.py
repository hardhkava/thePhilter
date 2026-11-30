"""Step 3 - Exploratory data analysis: distributions, time & space patterns, missingness,
multicollinearity (correlation + VIF) and the leakage audit table.

Outputs: reports/figures/eda_*.png, reports/tables/eda_*.csv, reports/tables/leakage_audit.csv
"""
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from statsmodels.stats.outliers_influence import variance_inflation_factor

from config import PROCESSED, TABLES
from features import FEATURE_GROUPS, NUMERIC, add_model_columns
from viz import plt, save, money, SEQ, DIV, BOROUGH_COLOR, TYPE_COLOR, SERIES, TEXT2


def main():
    s = add_model_columns(pd.read_parquet(PROCESSED / "features.parquet"))
    s["month"] = s["sale_date"].dt.to_period("M").dt.to_timestamp()

    # ------------------------------------------------------------------ summary tables
    summ = pd.DataFrame({
        "rows": [len(s)], "features_available": [len(NUMERIC) + 4],
        "date_min": [s.sale_date.min().date()], "date_max": [s.sale_date.max().date()],
        "boroughs": [s.borough_name.nunique()], "neighbourhoods": [s.neighborhood.nunique()],
        "zip_codes": [s.zip.nunique()], "median_price": [s.price.median()],
        "price_skew_raw": [s.price.skew()], "price_skew_log": [s.log_price.skew()],
    })
    summ.T.to_csv(TABLES / "eda_summary.csv", header=["value"])
    by = s.groupby(["borough_name", "cat_group"]).agg(
        sales=("price", "size"), median_price=("price", "median"),
        p90_price=("price", lambda x: x.quantile(.9))).reset_index()
    by.to_csv(TABLES / "eda_borough_type.csv", index=False)
    s.groupby(["sale_year", "borough_name"]).size().unstack().to_csv(TABLES / "eda_sales_per_year.csv")

    # ------------------------------------------------------------------ price distribution
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(s.price.clip(upper=s.price.quantile(.99)), bins=80, color=SERIES[0], edgecolor="white", linewidth=.3)
    ax[0].xaxis.set_major_formatter(FuncFormatter(money))
    ax[0].set_title(f"Sale price (skew {s.price.skew():.1f}, clipped at p99)")
    ax[0].set_ylabel("sales")
    ax[1].hist(s.log_price, bins=80, color=SERIES[0], edgecolor="white", linewidth=.3)
    ax[1].set_title(f"log(sale price) (skew {s.log_price.skew():.2f})")
    ax[1].set_xlabel("log price")
    save(fig, "eda_price_distribution")

    # ------------------------------------------------------------------ by borough and type
    fig, ax = plt.subplots(figsize=(10, 4.2))
    order = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
    types = ["1-3 Family", "Condo", "Co-op"]
    w = 0.26
    for k, t in enumerate(types):
        vals = [s[(s.borough_name == b) & (s.cat_group == t)].price.median() for b in order]
        ax.bar(np.arange(5) + (k - 1) * w, vals, width=w - 0.02, color=TYPE_COLOR[t], label=t)
    ax.set_xticks(range(5), order)
    ax.yaxis.set_major_formatter(FuncFormatter(money))
    ax.set_title("Median sale price by borough and property type")
    ax.legend(ncol=3, loc="upper right")
    save(fig, "eda_price_by_borough_type")

    # ------------------------------------------------------------------ time trends
    m = s.groupby(["month", "borough_name"]).agg(n=("price", "size"), med=("price", "median")).reset_index()
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for b in order:
        d = m[m.borough_name == b]
        ax[0].plot(d.month, d.med, color=BOROUGH_COLOR[b], label=b)
        ax[1].plot(d.month, d.n, color=BOROUGH_COLOR[b], label=b)
    ax[0].set_yscale("log")
    ax[0].yaxis.set_major_formatter(FuncFormatter(money))
    ax[0].set_title("Monthly median sale price (log scale)")
    ax[1].set_title("Sales per month")
    ax[0].legend(ncol=5, loc="upper left", fontsize=9)
    for a in ax:
        a.axvspan(pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-30"), color="#efefef", zorder=0)
    ax[1].annotate("COVID lockdown", (pd.Timestamp("2020-04-01"), ax[1].get_ylim()[1] * .9), color=TEXT2, fontsize=9)
    save(fig, "eda_time_trends")

    # seasonality
    seas = s.groupby("sale_month").agg(n=("price", "size"), med=("log_price", "median"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].bar(seas.index, seas.n, color=SERIES[0])
    ax[0].set_title("Sales volume by calendar month")
    ax[1].plot(seas.index, np.exp(seas.med), marker="o", color=SERIES[0])
    ax[1].yaxis.set_major_formatter(FuncFormatter(money))
    ax[1].set_title("Median price by calendar month")
    for a in ax:
        a.set_xticks(range(1, 13))
    save(fig, "eda_seasonality")

    # macro context
    mac = s.groupby("month")[["mortgage_rate_30y", "hpi_ny_metro"]].mean()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(mac.index, mac.mortgage_rate_30y, color=SERIES[0])
    ax[0].set_title("30-year mortgage rate at sale (%, 1-week lag)")
    ax[1].plot(mac.index, mac.hpi_ny_metro, color=SERIES[1])
    ax[1].set_title("NY metro house price index (published-lag)")
    save(fig, "eda_macro")

    # ------------------------------------------------------------------ geographic map
    g = s.dropna(subset=["lat", "lon"]).copy()
    g["ppsf_proxy"] = g["log_price"]
    fig, ax = plt.subplots(figsize=(8, 8))
    sc = ax.scatter(g.lon, g.lat, c=g.log_price.clip(12, 15.5), s=0.3, cmap=SEQ, alpha=.6, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, shrink=.6)
    cb.set_ticks(np.log([2e5, 5e5, 1e6, 2e6, 5e6]))
    cb.set_ticklabels(["$200k", "$500k", "$1M", "$2M", "$5M"])
    ax.set_aspect(1 / np.cos(np.radians(40.7)))
    ax.set_title("Sale prices across New York City, 2020-2024")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    save(fig, "eda_price_map")

    # ------------------------------------------------------------------ missingness
    cols = ["gross_sqft", "land_sqft", "year_built", "res_units", "apt_floor", "bldg_area", "num_floors",
            "past_logprice_building", "prev_sale_logprice", "acs_median_income", "past_logprice_nbhd_type"]
    miss_t = s.groupby("cat_group")[cols].apply(lambda d: d.isna().mean())
    miss_y = s.groupby("sale_year")[cols].apply(lambda d: d.isna().mean())
    miss_b = s.groupby("borough_name")[cols].apply(lambda d: d.isna().mean())
    pd.concat({"by_type": miss_t, "by_year": miss_y, "by_borough": miss_b}).to_csv(TABLES / "eda_missingness.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [3, 5, 5], "wspace": 0.25})
    for a, (nm, d) in zip(axes, [("property type", miss_t), ("year", miss_y), ("borough", miss_b)]):
        im = a.imshow(d.T.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        a.set_xticks(range(len(d)), d.index, rotation=30, ha="right")
        a.set_yticks(range(len(cols)), cols if a is axes[0] else [""] * len(cols))
        a.grid(False)
        a.set_title(f"Share missing by {nm}")
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                v = d.values[i, j]
                a.text(i, j, f"{v:.0%}", ha="center", va="center", fontsize=7,
                       color="white" if v > .55 else "#191919")
    save(fig, "eda_missingness")

    # ------------------------------------------------------------------ correlation + VIF
    corr_cols = ["gross_sqft", "land_sqft", "res_units", "bldg_area", "res_area", "lot_area", "num_floors",
                 "pl_units_res", "building_age", "dist_cbd_km", "dist_midtown_km", "dist_subway_m",
                 "subway_in_800m", "acs_median_income", "acs_median_home_value", "acs_pct_bachelor_plus",
                 "past_logprice_nbhd", "past_logprice_zip", "past_logprice_nbhd_type", "mortgage_rate_30y",
                 "hpi_ny_metro", "cpi_us", "months_since_2020", "log_price"]
    c = s[corr_cols].corr()
    c.to_csv(TABLES / "eda_correlation.csv")
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(c.values, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(c)), c.columns, fontsize=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=.7)
    ax.set_title("Correlation matrix (selected features + log price)")
    save(fig, "eda_correlation")

    vif_cols = [x for x in corr_cols if x != "log_price"]
    v = s[vif_cols].dropna().sample(30000, random_state=0)
    v = (v - v.mean()) / v.std()
    v.insert(0, "const", 1.0)
    vif = pd.DataFrame({"feature": vif_cols,
                        "VIF": [variance_inflation_factor(v.values, i + 1) for i in range(len(vif_cols))]})
    vif.sort_values("VIF", ascending=False).round(1).to_csv(TABLES / "eda_vif.csv", index=False)

    # target vs key drivers
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    smp = s.sample(30000, random_state=1)
    ax[0].scatter(np.log(smp.gross_sqft), smp.log_price, s=2, alpha=.2, color=SERIES[0])
    ax[0].set_xlabel("log gross sqft (houses)"); ax[0].set_ylabel("log price")
    ax[1].scatter(smp.dist_cbd_km, smp.log_price, s=2, alpha=.2, color=SERIES[0])
    ax[1].set_xlabel("distance to CBD (km)")
    ax[2].scatter(smp.past_logprice_nbhd_type, smp.log_price, s=2, alpha=.2, color=SERIES[0])
    ax[2].set_xlabel("past 12m mean log price (nbhd x type)")
    ax[0].set_title("Price drivers")
    save(fig, "eda_drivers")

    # ------------------------------------------------------------------ leakage audit
    audit = [
        ("Sale record: units, land/gross sqft, year built, class at sale, tax class", "Safe",
         "Physical description known at sale; class is 'at time of sale'."),
        ("Sale record: BUILDING CLASS / TAX CLASS AT PRESENT", "Dropped",
         "'Present' = after the sale (as of roll date); could reflect post-sale changes."),
        ("PLUTO physical: lot/building area, floors, frontage, FAR, zoning", "Safe (caveat)",
         "Slow-changing; 2026 snapshot may differ for lots redeveloped after the sale (rare)."),
        ("PLUTO assessed values: assessland, assesstot, exempttot", "Dropped (leakage)",
         "Set by DOF partly from recent sale prices, values post-date many sales."),
        ("PLUTO yearalter1/2, bldgclass, landuse, owner name", "Dropped",
         "Can be recorded after the sale / identify owner; class at sale used instead."),
        ("Location: lat/lon, distance to CBD, subway, parks, schools", "Safe",
         "Static geography; computed from coordinates only."),
        ("ACS 2015-19 demographics (tract)", "Safe",
         "Published Dec 2020; describes 2015-19, i.e. before the sales period."),
        ("NYPD complaints 2019 (precinct)", "Safe", "Pre-period year only."),
        ("Mortgage rate, HPI, unemployment, CPI", "Safe (lagged)",
         "Aligned to the date each figure was published (1 week / 2-5 month lags)."),
        ("Neighbourhood / zip / building past-sales means", "Safe (by construction)",
         "Only sales in the 12 full months BEFORE the sale month; own sale & same month excluded."),
        ("Condo unit floor area (DOF assessment roll 2023)", "Safe (caveat)",
         "Physical attribute of the unit; assessed/market values in the same file are NOT used."),
        ("Building / building-line past prices (all earlier months)", "Safe (by construction)",
         "Expanding mean of sales in complete months before the sale month."),
        ("Previous sale of the same unit", "Safe",
         "Only resales >= 30 days earlier (public record by then); <30-day duplicates removed."),
        ("Price per sqft, any price ratio of the current sale", "Not created", "Direct function of the target."),
        ("Mortgage amount / transfer tax / listing price", "Not available", "Not in the data; would leak."),
    ]
    pd.DataFrame(audit, columns=["feature_group", "decision", "reason"]).to_csv(TABLES / "leakage_audit.csv", index=False)

    groups = pd.DataFrame([(g, len(c)) for g, c in FEATURE_GROUPS.items()], columns=["group", "n_features"])
    groups.to_csv(TABLES / "feature_groups.csv", index=False)
    print(summ.T)
    print(vif.sort_values("VIF", ascending=False).head(10).round(1).to_string())
    print("features:", len(NUMERIC), "+ categorical", 4)


if __name__ == "__main__":
    main()
