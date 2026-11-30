# thePhilter - NYC Real Estate Price Prediction
# ML Project, Sem 5
# run from project folder:  python -m streamlit run app/app.py

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import MODELS, PROCESSED, TABLES, FIGS  # noqa: E402

st.set_page_config(page_title="thePhilter", page_icon="🏠", layout="centered")

MODEL_NAMES = ["LightGBM", "XGBoost", "Gradient Boosting", "Random Forest", "AdaBoost", "Decision Tree", "Ridge"]

# property types shown to the user -> building class code used in training
PROPERTY_TYPES = {
    "House (1 Family)": "01",
    "House (2 Family)": "02",
    "House (3 Family)": "03",
    "Condo Apartment": "13",
    "Co-op Apartment": "10",
}
TYPE_GROUP = {"01": "1-3 Family", "02": "1-3 Family", "03": "1-3 Family", "12": "Condo", "13": "Condo",
              "09": "Co-op", "10": "Co-op"}

# property age options -> age in years we put in the model
AGE_OPTIONS = {"0 to 5 Years": 2, "5 to 10 Years": 7, "10 to 25 Years": 17, "25 to 50 Years": 37,
               "50 to 100 Years": 75, "More than 100 Years": 110}


# ---------------- load everything once ----------------
@st.cache_resource
def load_models():
    pipe = joblib.load(MODELS / "pipeline.joblib")
    models = {}
    for m in MODEL_NAMES:
        models[m] = joblib.load(MODELS / f"{m.replace(' ', '_')}.joblib")
    assets = joblib.load(MODELS / "app_assets.joblib")
    explainer = shap.TreeExplainer(models["LightGBM"])
    return pipe, models, assets, explainer


@st.cache_data
def load_data():
    lookup = pd.read_parquet(PROCESSED / "app_lookup_2024.parquet")
    flags = pd.read_parquet(PROCESSED / "valuation_flags_2024.parquet")
    bench = pd.read_csv(TABLES / "benchmark_test_2024.csv")
    return lookup, flags, bench


with st.spinner("Loading models, please wait..."):
    pipe, models, assets, explainer = load_models()
    lookup, flags, bench = load_data()
pp = pipe["preprocessor"]
intervals = pipe["intervals"]


def money(x):
    return f"${x:,.0f}"


def predict(row_df, model_name="LightGBM"):
    X = pp.transform(row_df)
    return float(np.exp(models[model_name].predict(X)[0])), X


def price_range(pred, cat_group):
    # 80% range from the model's errors on 2023 sales
    q = intervals.loc[cat_group]
    return pred * np.exp(q["q10"]), pred * np.exp(q["q90"])


def nearby_sales_map(nbhd, cat_group, lat=None, lon=None):
    c = flags[(flags.neighborhood == nbhd) & (flags.cat_group == cat_group)].dropna(subset=["lat"])
    if len(c) == 0:
        st.write("No sales of this type found here in 2024.")
        return
    c = c.assign(Price=c.price.map(money))
    fig = px.scatter_map(c, lat="lat", lon="lon", hover_name="address",
                         hover_data={"Price": True, "sale_date": True, "lat": False, "lon": False},
                         center=dict(lat=float(c.lat.median()), lon=float(c.lon.median())),
                         zoom=13, height=400, map_style="open-street-map")
    fig.update_traces(marker=dict(size=10, color="#2dd4bf"))
    if lat is not None:
        fig.add_trace(go.Scattermap(lat=[lat], lon=[lon], mode="markers", name="Selected",
                                    marker=dict(size=16, color="#f97316")))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Teal dots = {len(c)} sales of this property type in {nbhd.title()} in 2024 "
               f"(median price {money(c.price.median())}). Orange dot = selected area. "
               "Hover over a dot to see the price.")


# ---------------- some css to make it look nicer ----------------
st.markdown("""
<style>
    .block-container {padding-top: 2.5rem;}
    .brand {font-size: 2.8rem; font-weight: 700; letter-spacing: -1px; line-height: 1.1;}
    .brand span {color: #2dd4bf;}
    .tagline {color: #8b98a5; font-size: 1.05rem; margin-top: 4px;}
    .section-title {font-size: 0.8rem; letter-spacing: 2px; color: #8b98a5; text-transform: uppercase;
                    margin: 0.5rem 0 0.2rem 0;}
    .price-card {background: #1a2633; border: 1px solid #2a3a4a; border-radius: 12px; padding: 22px 26px;
                 margin-top: 10px;}
    .price-label {color: #8b98a5; font-size: 0.85rem; letter-spacing: 1px; text-transform: uppercase;}
    .price-value {font-size: 2.6rem; font-weight: 700; color: #e6edf3; margin: 2px 0 10px 0;}
    .range-bar {position: relative; height: 6px; background: #2a3a4a; border-radius: 3px; margin: 14px 0 6px 0;}
    .range-fill {position: absolute; left: 0; right: 0; height: 6px; background: #2dd4bf55; border-radius: 3px;}
    .range-dot {position: absolute; left: 50%; top: -5px; width: 16px; height: 16px; margin-left: -8px;
                background: #2dd4bf; border-radius: 50%;}
    .range-text {display: flex; justify-content: space-between; color: #8b98a5; font-size: 0.85rem;}
    .pill {display: inline-block; padding: 6px 14px; border-radius: 20px; font-size: 0.9rem; margin-top: 14px;}
    .footer {color: #5c6b7a; font-size: 0.8rem; text-align: center; margin-top: 40px;}
</style>
""", unsafe_allow_html=True)

# ---------------- sidebar ----------------
st.sidebar.markdown("### the<span style='color:#2dd4bf'>Philter</span>", unsafe_allow_html=True)
st.sidebar.caption("NYC house price prediction")
page = st.sidebar.selectbox("Menu", ["Prediction", "Check a 2024 Sale", "Model Results", "About Project"])
st.sidebar.write("")
st.sidebar.caption("ML Project · Semester 5")

# =====================================================================
# PAGE 1 - PREDICTION (for users)
# =====================================================================
if page == "Prediction":
    st.markdown("<div class='brand'>the<span>Philter</span></div>"
                "<div class='tagline'>Find out what a home in New York City is really worth.</div>",
                unsafe_allow_html=True)
    st.divider()

    T = assets["templates"]
    with st.container(border=True):
        st.markdown("<p class='section-title'>Location & type</p>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        borough = c1.selectbox("Borough", ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"])
        ptype = c2.selectbox("Property Type", list(PROPERTY_TYPES.keys()))
        bcc = PROPERTY_TYPES[ptype]
        cat_group = TYPE_GROUP[bcc]
        is_apartment = cat_group != "1-3 Family"

        locations = T[(T.borough_name == borough) & (T.cat_group == cat_group) & (T.n_recent_sales >= 5)]
        locations = sorted(locations.neighborhood)
        if len(locations) == 0:
            st.warning("Not enough sales of this property type in this borough. Please choose another type.")
            st.stop()
        c1, c2 = st.columns(2)
        nbhd = c1.selectbox("Neighbourhood", locations, format_func=lambda x: x.title())
        if is_apartment:
            lift = c2.selectbox("Elevator building?", ["Yes", "No"])
            if lift == "No":
                bcc = "12" if cat_group == "Condo" else "09"
        tpl = T[(T.neighborhood == nbhd) & (T.cat_group == cat_group)].iloc[0]

        st.markdown("<p class='section-title'>Property details</p>", unsafe_allow_html=True)
        # size
        if cat_group == "1-3 Family":
            default_area = int(tpl.gross_sqft) if pd.notna(tpl.gross_sqft) else 1800
            area = st.slider("Total Area (sq ft)", 500, 6000, min(max(default_area, 500), 6000), step=50)
        elif cat_group == "Condo":
            default_area = int(tpl.unit_sqft) if pd.notna(tpl.unit_sqft) else 900
            area = st.slider("Total Area (sq ft)", 300, 5000, min(max(default_area, 300), 5000), step=25)
        else:
            area = np.nan
            st.caption("Co-op apartment sizes are not public in NYC, so area is not needed for co-ops.")

        # floors and age
        if is_apartment:
            c1, c2, c3 = st.columns(3)
            floor = c1.selectbox("Floor Number", list(range(1, 61)),
                                 index=int(min(max(tpl.apt_floor if pd.notna(tpl.apt_floor) else 4, 1), 60)) - 1)
            total_floors = c2.selectbox("Floors in Building", list(range(1, 81)),
                                        index=int(min(max(tpl.num_floors if pd.notna(tpl.num_floors) else 6, 1),
                                                      80)) - 1)
        else:
            c1, c3 = st.columns(2)
            floor = np.nan
            total_floors = c1.selectbox("Floors in House", [1, 2, 3, 4], index=1)
        age_label = c3.selectbox("Property Age", list(AGE_OPTIONS.keys()), index=4)
        penthouse = st.checkbox("Penthouse") if is_apartment else False

        st.markdown("<p class='section-title'>Optional</p>", unsafe_allow_html=True)
        asking = st.number_input("Asking price in $ (if the property is listed for sale)", 0, 200_000_000, 0,
                                 step=10000)

    # if the user changes any input, the old result should not be shown
    inputs = (borough, bcc, nbhd, area, floor, total_floors, penthouse, age_label, asking)

    if st.button("Calculate Price", type="primary", width="stretch"):
        # start from the typical values of this neighbourhood and type, then put in user inputs
        row = tpl.copy()
        lv = assets["levels"]
        units = {"01": 1, "02": 2, "03": 3}.get(bcc, np.nan)
        age = AGE_OPTIONS[age_label]
        row["bcc_code"], row["cat_group"] = bcc, cat_group
        row["tax_class"] = "1" if cat_group == "1-3 Family" else "2"
        row["year_built_f"] = 2024 - age
        row["building_age"] = age
        row["num_floors"] = total_floors
        row["is_unit_sale"] = int(is_apartment)
        row["has_apt_number"] = int(is_apartment)
        row["is_penthouse"] = int(penthouse)
        row["apt_floor"] = floor
        row["floor_ratio"] = floor / total_floors if is_apartment else np.nan
        if cat_group == "1-3 Family":
            row["gross_sqft"], row["res_units"], row["total_units"] = area, units, units
            row["sqft_per_unit"] = area / units
            row["unit_sqft"] = np.nan
        else:
            row["gross_sqft"], row["land_sqft"], row["res_units"], row["total_units"] = np.nan, np.nan, np.nan, np.nan
            row["sqft_per_unit"] = np.nan
            row["unit_sqft"] = area if cat_group == "Condo" else np.nan
        row["gross_sqft_missing"] = int(pd.isna(row["gross_sqft"]))
        row["living_sqft"] = area
        row["log_living_sqft"] = np.log(area) if pd.notna(area) else np.nan

        # market conditions = latest values in our data (Dec 2024)
        for k, v in assets["macro"].items():
            if k in row.index:
                row[k] = v
        row["months_since_2020"] = 59
        row["sale_month"], row["sale_quarter"], row["sale_dow"] = 12, 4, 2

        # recent average prices of the area (last 12 months)
        def level(name, key):
            t = lv[name]
            if key in t.index:
                return t.loc[key, "mean"], t.loc[key, "size"]
            return np.nan, 0

        row["past_logprice_nbhd"], row["past_count_nbhd"] = level("nbhd", nbhd)
        row["past_logprice_nbhd_type"], row["past_count_nbhd_type"] = level("nbhd_type", (nbhd, cat_group))
        row["past_logprice_zip"], row["past_count_zip"] = level("zip", tpl["zip"])
        row["past_logprice_boro_type"], row["past_count_boro_type"] = level("boro_type", (str(tpl.borough), cat_group))
        if pd.notna(row["past_logprice_nbhd_type"]):
            row["past_logprice_best"] = row["past_logprice_nbhd_type"]
        else:
            row["past_logprice_best"] = row["past_logprice_boro_type"]
        # we don't know which building it is, so no building history
        for c in ["past_logprice_building", "past_logprice_bldg_all", "past_logprice_bldg_line", "line_vs_bldg",
                  "prev_sale_logprice", "months_since_prev_sale"]:
            row[c] = np.nan
        for c in ["past_count_building", "past_count_bldg_all", "past_count_bldg_line", "is_repeat_sale"]:
            row[c] = 0

        price, X = predict(pd.DataFrame([row]))
        low, high = price_range(price, cat_group)
        st.session_state["result"] = dict(price=price, low=low, high=high, asking=asking, nbhd=nbhd,
                                          cat_group=cat_group, lat=tpl.lat, lon=tpl.lon, inputs=inputs)

    if "result" in st.session_state and st.session_state["result"]["inputs"] != inputs:
        del st.session_state["result"]

    if "result" in st.session_state:
        r = st.session_state["result"]

        # asking price message (shown inside the card)
        verdict = ""
        if r["asking"] > 0:
            diff = 100 * (r["asking"] / r["price"] - 1)
            if r["asking"] > r["high"]:
                text, color = f"Asking price is {diff:.0f}% above our estimate · looks overpriced", "#f87171"
            elif r["asking"] < r["low"]:
                text, color = f"Asking price is {abs(diff):.0f}% below our estimate · could be a good deal", "#fbbf24"
            else:
                text, color = f"Asking price is within the expected range ({diff:+.0f}%) · fair price", "#2dd4bf"
            verdict = (f"<div class='pill' style='background:{color}22; color:{color}; border:1px solid {color}66;'>"
                       f"{text}</div>")

        # where the estimate sits inside the range (0% = low end, 100% = high end)
        pos = 100 * (r["price"] - r["low"]) / (r["high"] - r["low"])

        st.markdown(f"""
        <div class="price-card">
            <div class="price-label">Estimated price</div>
            <div class="price-value">{money(r['price'])}</div>
            <div class="range-bar"><div class="range-fill"></div>
                 <div class="range-dot" style="left:{pos:.0f}%;"></div></div>
            <div class="range-text"><span>{money(r['low'])}</span><span>expected range</span>
                 <span>{money(r['high'])}</span></div>
            {verdict}
        </div>
        """, unsafe_allow_html=True)
        st.caption("Based on the market up to December 2024. 8 out of 10 similar homes sold within the expected range.")

        st.write("")
        st.markdown("<p class='section-title'>Recent sales nearby</p>", unsafe_allow_html=True)
        nearby_sales_map(r["nbhd"], r["cat_group"], r["lat"], r["lon"])

    st.markdown("<p class='footer'>thePhilter · Hemakshi Jadeja, Aditya Bhat, Hardh Kava, Subhadeep Das</p>",
                unsafe_allow_html=True)

# =====================================================================
# PAGE 2 - CHECK A REAL 2024 SALE (testing on unseen data)
# =====================================================================
elif page == "Check a 2024 Sale":
    st.title("Check a 2024 Sale")
    st.write("Our models were trained on 2020-2023 data. Here you can pick any real sale from 2024 "
             "(which the models never saw) and compare our prediction with the actual price.")

    b = st.selectbox("Borough", ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"])
    n = st.selectbox("Location", sorted(lookup[lookup.borough_name == b].neighborhood.unique()),
                     format_func=lambda x: x.title())
    sub = lookup[(lookup.borough_name == b) & (lookup.neighborhood == n)].sort_values("sale_date")
    labels = (sub["address"].fillna("") + "  (" + sub["cat_group"] + ", " + sub["sale_date"].dt.strftime("%b %Y")
              + ")").tolist()
    i = st.selectbox("Sale", range(len(sub)), format_func=lambda k: labels[k])
    sale = sub.iloc[[i]]

    actual = float(sale.price.iloc[0])
    pred, X = predict(sale)
    low, high = price_range(pred, sale.cat_group.iloc[0])

    col1, col2 = st.columns(2)
    col1.metric("Actual Price", money(actual))
    col2.metric("Our Prediction (LightGBM)", money(pred), f"{100 * (pred / actual - 1):+.1f}% error",
                delta_color="off")
    if low <= actual <= high:
        st.success("The actual price is inside our expected range.")
    elif actual > high:
        st.error("The buyer paid more than our expected range (possibly over-valued).")
    else:
        st.warning("The buyer paid less than our expected range (possibly under-valued).")

    st.subheader("Prediction of every model")
    preds = {m: predict(sale, m)[0] for m in MODEL_NAMES}
    d = pd.DataFrame({"Model": list(preds), "Predicted Price": list(preds.values())})
    fig = px.bar(d, x="Predicted Price", y="Model", orientation="h", template="plotly_dark", height=330)
    fig.update_traces(marker_color="#2dd4bf")
    fig.add_vline(x=actual, line_color="#f87171", line_width=3, annotation_text="Actual price")
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Why did the model predict this price? (SHAP)")
    sv = explainer.shap_values(X)[0]
    s = pd.Series(sv, index=pipe["feature_names"])
    top = s.reindex(s.abs().sort_values(ascending=False).index).head(10)[::-1]
    fig = px.bar(x=100 * (np.exp(top.values) - 1), y=top.index, orientation="h", template="plotly_dark", height=380,
                 labels={"x": "effect on price (%)", "y": ""})
    fig.update_traces(marker_color=["#2dd4bf" if v > 0 else "#f87171" for v in top.values])
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Teal = increases the price, red = decreases the price.")

    st.subheader("Nearby sales")
    nearby_sales_map(n, sale.cat_group.iloc[0], float(sale.lat.iloc[0]), float(sale.lon.iloc[0]))

# =====================================================================
# PAGE 3 - MODEL RESULTS (for viva)
# =====================================================================
elif page == "Model Results":
    st.title("Model Results")
    st.write("Settings of every model were tuned on 2023 sales (training on 2020-2022). The final models were then "
             "trained on 2020-2023 and tested on 2024 sales, which they never saw.")

    st.subheader("1. Model Comparison (test year 2024)")
    t = bench[bench.features.isin(["all", "-", "core"])][["model", "RMSE_log", "R2_log", "MAE_$", "MdAPE_%",
                                                          "within_20%"]].copy()
    t.columns = ["Model", "RMSE (log)", "R2 (log)", "MAE ($)", "Median Error %", "Within 20% (%)"]
    t["MAE ($)"] = t["MAE ($)"].map(money)
    st.dataframe(t.round(3), hide_index=True, width="stretch")
    st.image(str(FIGS / "fig_B_model_comparison.png"))

    st.subheader("2. Effect of PCA")
    st.image(str(FIGS / "fig_B_pca_effect.png"))

    st.subheader("3. Predicted vs Actual")
    st.image(str(FIGS / "fig_B_pred_vs_actual.png"))

    st.subheader("4. Where does the model make mistakes?")
    st.image(str(FIGS / "fig_E_by_borough.png"))
    st.image(str(FIGS / "fig_E_by_decile.png"))

    st.subheader("5. What affects the price?")
    st.image(str(FIGS / "fig_F_group_shap.png"))
    st.image(str(FIGS / "fig_F_partial_dependence.png"))

    st.subheader("6. Over / Under-valued Sales in 2024")
    st.write("Sales where the price was outside our expected range.")
    boro = st.selectbox("Borough ", ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"])
    f = flags[(flags.borough_name == boro) & (flags.flag != "in line with model")].dropna(subset=["lat"])
    f = f.assign(Type=np.where(f.flag.str.contains("above"), "Paid more than expected", "Paid less than expected"),
                 Price=f.price.map(money), Predicted=f.predicted_price.map(money))
    fig = px.scatter_map(f, lat="lat", lon="lon", color="Type", hover_name="address",
                         hover_data={"Price": True, "Predicted": True, "lat": False, "lon": False},
                         color_discrete_map={"Paid more than expected": "#f87171",
                                             "Paid less than expected": "#2dd4bf"},
                         center=dict(lat=float(f.lat.median()), lon=float(f.lon.median())),
                         zoom=10.5, height=450, map_style="open-street-map", opacity=0.7)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=-0.05))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{len(f):,} flagged sales in {boro}.")

# =====================================================================
# PAGE 4 - ABOUT
# =====================================================================
else:
    st.title("About thePhilter")
    st.write("""
thePhilter is our Machine Learning project for predicting the sale price of houses, condos and co-ops in
New York City.

**Data used**
- NYC Department of Finance sales data (2020 - 2024) - 238,395 sales after cleaning
- PLUTO (building and lot details) and DOF assessment roll (condo apartment sizes)
- Subway stations, parks, schools, crime data (NYC Open Data)
- Census data (income, education etc.) and FRED data (mortgage rate, house price index)

**Models compared**
Ridge Regression, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost and LightGBM
(also tried with PCA). LightGBM gave the best result: **median error of 14.5%** on 2024 sales.

**How to use**
Go to *Prediction*, fill in the details of a property and click *Calculate Price*.
If the property is listed for sale, you can also enter the asking price to check if it is fairly priced.

**Limitations**
- Data does not have number of bedrooms/bathrooms, condition or view of the property
- Co-op apartment sizes are not public, so co-op predictions are less accurate
- Prices are based on the market up to December 2024
""")
    st.write("**Team**")
    st.table(pd.DataFrame({"Name": ["Hemakshi Jadeja", "Aditya Bhat", "Hardh Kava", "Subhadeep Das"],
                           "Roll No.": ["BT2024002", "BT2024035", "BT2024041", "BT2024219"]}).set_index("Name"))
