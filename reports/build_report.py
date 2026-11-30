"""Builds docs/thePhilter_Report.docx (~10 pages) from reports/tables and reports/figures.
Run:  python reports/build_report.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "reports" / "tables"
F = ROOT / "reports" / "figures"
OUT = ROOT / "docs" / "thePhilter_Report.docx"
NAVY = RGBColor(0x0E, 0x3D, 0x7E)
GREY = RGBColor(0x66, 0x66, 0x66)

doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(0.9)
sec.top_margin = sec.bottom_margin = Inches(0.7)
WIDTH = 6.7

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.1
for s, size, before in [("Heading 1", 14, 14), ("Heading 2", 12, 9)]:
    st = doc.styles[s]
    st.font.name = "Calibri"
    st.font.size = Pt(size)
    st.font.color.rgb = NAVY
    st.paragraph_format.space_before = Pt(before)
    st.paragraph_format.space_after = Pt(4)
lb = doc.styles["List Bullet"]
lb.paragraph_format.space_after = Pt(3)


def p(text, bold=False, italic=False, size=None, align=None, after=6, color=None):
    para = doc.add_paragraph()
    r = para.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    if align is not None:
        para.alignment = align
    para.paragraph_format.space_after = Pt(after)
    return para


def rich(parts, after=6):
    """paragraph from [(text, bold), ...]"""
    para = doc.add_paragraph()
    for t, b in parts:
        para.add_run(t).bold = b
    para.paragraph_format.space_after = Pt(after)
    return para


def bullets(items):
    for it in items:
        para = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            para.add_run(it[0]).bold = True
            para.add_run(it[1])
        else:
            para.add_run(it)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def cell_margins(table, top=45, bottom=45, left=70, right=70):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for k, v in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        e = OxmlElement(f"w:{k}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tblPr.append(mar)


def table(df, widths, fmt=None, font=9, bold_row=None):
    fmt = fmt or {}
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell_margins(t)
    for j, c in enumerate(df.columns):
        cell = t.rows[0].cells[j]
        r = cell.paragraphs[0].add_run(str(c))
        r.bold = True
        r.font.size = Pt(font)
        shade(cell, "DCE9FB")
    for i, (_, row) in enumerate(df.iterrows()):
        cells = t.add_row().cells
        for j, c in enumerate(df.columns):
            v = row[c]
            s = fmt[c](v) if c in fmt and pd.notna(v) else ("" if pd.isna(v) else str(v))
            r = cells[j].paragraphs[0].add_run(s)
            r.font.size = Pt(font)
            r.bold = bold_row is not None and i == bold_row
    for row in t.rows:
        for j, w in enumerate(widths):
            row.cells[j].width = Inches(w)
            row.cells[j].paragraphs[0].paragraph_format.space_after = Pt(0)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


def figs(names, caption, total=WIDTH):
    """one or more figures side by side, one caption"""
    w = total / len(names)
    t = doc.add_table(rows=1, cols=len(names))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, n in enumerate(names):
        c = t.rows[0].cells[j]
        c.width = Inches(w)
        para = c.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_after = Pt(0)
        para.add_run().add_picture(str(F / f"{n}.png"), width=Inches(w - 0.08))
    p(caption, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=10, color=GREY)


pct = lambda v: f"{v:.1f}%"
f3 = lambda v: f"{v:.3f}"
f2 = lambda v: f"{v:.2f}"
k = lambda v: f"{v:,.0f}"
usd = lambda v: f"${v:,.0f}"

bench = pd.read_csv(T / "benchmark_test_2024.csv")
log = json.load(open(T / "run_log.json"))
summ = pd.read_csv(T / "eda_summary.csv", index_col=0)["value"]

# ============================================================================ title
p("thePhilter", bold=True, size=24, align=WD_ALIGN_PARAGRAPH.CENTER, after=0, color=NAVY)
p("Predicting Residential Sale Prices in New York City", bold=True, size=15, align=WD_ALIGN_PARAGRAPH.CENTER,
  after=4, color=NAVY)
p("Machine Learning Project Report", italic=True, size=11, align=WD_ALIGN_PARAGRAPH.CENTER, after=2, color=GREY)
p("Aditya Bhat (BT2024035)  ·  Hemakshi Jadeja (BT2024002)  ·  Hardh Kava (BT2024041)  ·  "
  "Subhadeep Das (BT2024219)", size=10, align=WD_ALIGN_PARAGRAPH.CENTER, after=2, color=GREY)
p("Code: https://github.com/hardhkava/thePhilter", size=10, align=WD_ALIGN_PARAGRAPH.CENTER, after=14, color=NAVY)
rich([("Abstract. ", True),
      ("We predict the sale price of New York City homes (1-3 family houses, condominiums and co-operatives) from "
       "238,395 real sales recorded by the NYC Department of Finance between 2020 and 2024, enriched to 108 features "
       "from eleven public sources. Every feature is available on the sale date: macro-economic series are lagged to "
       "their publication date and neighbourhood price levels use only earlier sales. With a chronological split "
       "(train 2020-22, tune 2023, test 2024) we benchmark baselines, Ridge, a Decision Tree, a Random Forest and four "
       "boosting algorithms, each with and without PCA. LightGBM reaches a median error of 14.5% on unseen 2024 sales "
       "(R² 0.81 on log price) against 35.7% for a neighbourhood-median baseline. A calibrated 80% price range flags "
       "sales that look over- or under-valued, and a Streamlit app makes the model usable.", False)], after=8)

# ============================================================================ 1
doc.add_heading("1. Problem definition", 1)
p("A property valuation firm needs reliable estimates of home values and wants to know which sales were priced far "
  "from that value. We frame the task as follows:")
bullets([("Regression (main task): ", "predict log(sale price) of a residential property at the time of sale."),
         ("Classification: ", f"predict whether a sale is 'luxury', i.e. at or above the training-period 75th "
                              f"percentile (${log['luxury_threshold']:,.0f}). A direct classifier is compared with a "
                              "classifier derived from the regression prediction."),
         ("Setting: ", "a hedonic valuation model at the moment of sale, not a forecast. Every feature must be "
                       "publicly known on the sale date."),
         ("Target transform: ", "prices are strongly right-skewed (skew 23.8); log(price) has skew 0.46, turns errors "
                                "into relative errors and stabilises the variance. Metrics are reported on both the "
                                "log and the dollar scale. Price per sqft was not used because co-ops (about a "
                                "quarter of sales) have no public floor area.")])

# ============================================================================ 2
doc.add_heading("2. Data", 1)
doc.add_heading("2.1 Sources", 2)
src = pd.DataFrame([
    ("NYC DOF Annual Sales 2020-24 (25 files)", "Sale price, date, building class, units, sqft, year built", "primary"),
    ("PLUTO (NYC City Planning, 858k lots)", "Building and lot size, floors, zoning, coordinates", "BBL / address"),
    ("DOF Property Assessment roll 2023", "Floor area of 278k condo apartments", "unit BBL"),
    ("MTA Subway Stations (496)", "Distance and number of stations / lines nearby", "KD-tree distance"),
    ("NYC Parks (2,061) and DOE schools (2,190)", "Distance to parks and schools, park area", "KD-tree distance"),
    ("NYPD complaints 2019", "Felony, misdemeanour, violation rates", "police precinct"),
    ("Census ACS 2015-19 (9 tables)", "Income, education, home value, rent, poverty", "census tract"),
    ("FRED (4 series)", "Mortgage rate, NY house price index, CPI, unemployment", "date, lagged"),
], columns=["Source", "Provides", "Joined by"])
table(src, [2.5, 2.9, 1.3])
p("All sources are public government data. Sales are linked to PLUTO by BBL (borough-block-lot). Condo units have "
  "their own lot numbers that PLUTO does not list, so they are linked by street address within the block or the "
  "building's condo billing lot; 95.6% of sales get building data and the rest get the block's location. 82.4% of "
  "condo sales get their apartment size from the assessment roll. We use every residential sale (no sampling), so "
  "regions, property types, years and price segments keep their natural shares, and the full pipeline still runs in "
  "about two hours on a laptop.")

doc.add_heading("2.2 Cleaning", 2)
cl = pd.read_csv(T / "cleaning_log.csv")
cl.columns = ["Step", "Rows remaining"]
table(cl, [5.2, 1.4], fmt={"Rows remaining": k})
bullets([("Scope: ", "building classes 01-04, 09, 10, 12, 13, 15 and 17 (houses, condos, co-ops). Whole rental "
                     "buildings (07, 08, 14) are investments priced on rent, and vacant land / garages are not homes."),
         ("Non-market sales: ", "$0 deeds and family transfers (≤ $10,000), and sales below 10% of the recent "
                                "comparable price level, are removed. Distressed sales (50-80% of value) are kept."),
         ("Implausible values ", "(sqft < 200, year built < 1800, zero units) are set to missing rather than deleting "
                                 "the sale. All coordinates fall inside New York City, so no sale is mis-geocoded."),
         ("Repeat sales ", "(6.6%) are kept as separate market events; the earlier price of the same unit becomes a "
                           "feature. Resales within 30 days are treated as corrections and removed.")])

# ============================================================================ 3
doc.add_heading("3. Exploratory data analysis", 1)
p(f"The final dataset has {int(float(summ['rows'])):,} sales from {summ['date_min']} to {summ['date_max']} across "
  f"5 boroughs, {summ['neighbourhoods']} neighbourhoods and {summ['zip_codes']} ZIP codes, with a median price of "
  f"${float(summ['median_price']):,.0f}. All areas are in square feet and prices in nominal US dollars.")
bt = pd.read_csv(T / "eda_borough_type.csv")
bt = bt.pivot_table(index="borough_name", columns="cat_group", values="median_price").join(
    bt.groupby("borough_name")["sales"].sum()).reset_index()
bt.columns = ["Borough", "1-3 Family (median)", "Co-op (median)", "Condo (median)", "Sales"]
p("Median sale price by borough and property type:", bold=True, after=2)
table(bt, [1.4, 1.5, 1.3, 1.3, 1.0], fmt={c: usd for c in bt.columns[1:4]} | {"Sales": k})
figs(["eda_price_map", "eda_time_trends"], "Figure 1. Left: prices across NYC (Manhattan, brownstone Brooklyn and "
     "north-west Queens are the most expensive). Right: monthly median price and sales volume by borough: COVID dip "
     "in 2020, boom in 2021, slowdown after the 2022 rate rise.")
p("Prices are strongly right-skewed (skew 23.8, 0.46 after log). Sales volume is seasonal, peaking in summer and "
  "December, while prices vary little by month.")

doc.add_heading("3.1 Missing values", 2)
figs(["eda_missingness"], "Figure 2. Share of missing values by property type, year and borough.")
imp = pd.read_csv(T / "imputation_comparison.csv")
imp.columns = ["Imputation", "Ridge val. RMSE (log)", "LightGBM val. RMSE (log)"]
p("Missing values are structural, not random: the sales file has no floor area for any co-op or condo, and houses "
  "have no apartment floor. Missingness therefore tells the model the property type, so we add 10 missing-indicator "
  "columns. We compared two imputation strategies on the 2023 validation year:")
table(imp, [3.0, 1.8, 1.9], fmt={"Ridge val. RMSE (log)": f3, "LightGBM val. RMSE (log)": f3})
p("The strategies tie, because the indicators already carry the group information, so we use the simpler global "
  "median. All imputation values are learned from the training period only.")

doc.add_heading("3.2 Multicollinearity", 2)
vif = pd.read_csv(T / "eda_vif.csv").head(6).set_index("feature")["VIF"]
p("Many features are correlated. The highest variance inflation factors (VIF) are "
  + ", ".join(f"{a} {b:.0f}" for a, b in vif.items()) + ". The time variables (CPI, house price index, months since 2020) are almost collinear, and so are the area "
  "variables. For linear models this makes coefficients unstable, so we use Ridge, whose penalty shrinks correlated "
  "coefficients together. Tree models keep their accuracy but share importance between correlated features, so we "
  "also report importance by feature group. PCA removes correlation entirely.")

doc.add_heading("3.3 Leakage audit", 2)
la = pd.DataFrame([
    ("Assessed / market values (PLUTO, DOF roll)", "Dropped", "Partly derived from sale prices, set after the sale"),
    ("Building and tax class 'at present'", "Dropped", "Recorded after the sale; 'at time of sale' used instead"),
    ("Year altered, owner name, current land use", "Dropped", "May post-date the sale"),
    ("Past prices of area, building, apartment line", "Safe", "Only months before the sale month are used"),
    ("Previous sale of the same unit", "Safe", "At least 30 days earlier, public record by then"),
    ("Mortgage rate, HPI, CPI, unemployment", "Safe (lagged)", "Shifted to the date each figure was published"),
    ("Census 2015-19, crime 2019", "Safe", "Published / measured before the sales"),
    ("Building physical data, condo unit area", "Safe (caveat)", "Physical facts; snapshots may miss later changes"),
    ("Price per sqft, transfer tax, mortgage amount", "Not used", "Direct functions of the target"),
], columns=["Feature group", "Decision", "Reason"])
table(la, [2.6, 1.0, 3.1], font=8.5)

# ============================================================================ 4
doc.add_heading("4. Feature engineering", 1)
fg = pd.read_csv(T / "feature_groups.csv")
fg["Examples"] = ["living area, units, age, apartment floor, penthouse",
                  "floor area, floors, lot size, density (FAR), zoning, flood zone",
                  "coordinates, rotated coordinates, distance to the CBD",
                  "subway, parks and schools nearby",
                  "income, education, home values, crime rates",
                  "mortgage rate, price index, month, months since 2020",
                  "past prices of the neighbourhood, ZIP, building and apartment line"]
fg.columns = ["Group", "Features", "Examples"]
table(fg, [1.4, 0.8, 4.5])
p("This gives 104 numeric features plus 4 categorical ones (borough, building class, tax class, zoning), 148 model "
  "columns after one-hot encoding and missing flags. Three features need explanation:")
bullets([("Past-sales price levels: ", "for each sale, the mean log price of the same neighbourhood, ZIP, building and "
                                       "borough×type over the 12 full months before the sale month. The sale's own "
                                       "month is excluded, so the sale itself and any later sale are never used. This "
                                       "is a time-safe target encoding and replaces 253 one-hot neighbourhood columns."),
         ("Apartment line: ", "units with the same letter (4A, 5A, 6A…) are stacked vertically and share a layout, so "
                              "the past prices of the same line in the same building act as a size proxy. This "
                              "matters most for co-ops, whose size is never public."),
         ("Distances: ", "coordinates are projected to metres and queried with a KD-tree for the nearest subway "
                         "station, park boundary and school, and counts within 800 m or 1 km.")])

# ============================================================================ 5
doc.add_heading("5. Validation design", 1)
p("Property markets move over time, so a random split would let the model learn from future prices and overstate "
  "its accuracy. We split by time: train on 2020-22 (154,353 sales), tune hyper-parameters and early stopping on "
  "2023 (41,646), and test once on 2024 (42,396) with the final models refit on 2020-23. Prices are not deflated; "
  "the model sees time and market features and the recent local price levels, which follow inflation.")
wf = pd.read_csv(T / "walk_forward.csv").pivot_table(index="test_year", columns="model", values="MdAPE_%").reset_index()
wf.columns.name = None
wf.columns = ["Test year"] + [f"{c} (median err.)" for c in wf.columns[1:]]
wf["Test year"] = wf["Test year"].astype(int).astype(str)
p("Walk-forward validation (train on all earlier years, test on the next year):", bold=True, after=2)
table(wf, [1.0, 1.9, 2.1, 1.7], fmt={c: pct for c in wf.columns if c != "Test year"})
pf = pd.read_csv(T / "performance_by_period.csv", dtype={"period": str})
pf = pf[pf.model.isin(["Neighbourhood median", "Decision Tree", "Random Forest", "LightGBM"])] \
    .pivot_table(index="model", columns="period", values="MdAPE_%").reset_index()
pf.columns.name = None
pf = pf[["model", "train 2020-22 (in-sample)", "2023", "2024"]]
pf.columns = ["Model (fit on 2020-22)", "Training period", "2023", "2024"]
p("Error as we move away from the training period (median abs. % error):", bold=True, after=2)
table(pf, [2.2, 1.5, 1.2, 1.2], fmt={c: pct for c in pf.columns[1:]})
p("LightGBM's error is stable across years (13-15%), and it grows only slowly as the test year moves away from the "
  "training data. Our use case is known NYC neighbourhoods. When a whole borough is held out the error rises "
  "(Manhattan 15.0% → 28.1%), so the model should not be applied to an unseen region without local data.")

# ============================================================================ 6
doc.add_heading("6. Model benchmarking", 1)
tun = log["tuned_params"]
p("All models use the same split, target and 148 columns. Hyper-parameters were chosen on 2023: Decision Tree depth "
  f"{tun['Decision Tree']['max_depth']} and minimum leaf {tun['Decision Tree']['min_samples_leaf']}; Random Forest "
  f"150 trees with {tun['Random Forest']['max_features']:.0%} of features per split; AdaBoost depth-12 trees; Gradient "
  f"Boosting {tun['Gradient Boosting']['max_leaf_nodes']} leaves; XGBoost depth {tun['XGBoost']['max_depth']} with "
  f"{tun['XGBoost']['n_estimators']:,} trees; LightGBM {tun['LightGBM']['num_leaves']} leaves with "
  f"{tun['LightGBM']['n_estimators']:,} trees (early stopping).")
main = bench[bench.features.isin(["all", "-", "core"])][
    ["model", "RMSE_log", "R2_log", "MAE_$", "MdAPE_%", "within_20%", "MdAPE_top10%", "MdAPE_bottom10%"]]
main.columns = ["Model", "RMSE (log)", "R² (log)", "MAE ($)", "Median err.", "Within 20%", "Top 10% err.",
                "Bottom 10% err."]
table(main, [1.5, 0.7, 0.65, 0.8, 0.75, 0.75, 0.8, 0.85],
      fmt={"RMSE (log)": f3, "R² (log)": f2, "MAE ($)": lambda v: f"${v / 1000:,.0f}k", "Median err.": pct,
           "Within 20%": pct, "Top 10% err.": pct, "Bottom 10% err.": pct}, font=8.5,
      bold_row=int(main.reset_index(drop=True)["RMSE (log)"].idxmin()))
p("Table: results on the 2024 test year. Median err. = median absolute percentage error; Within 20% = share of sales "
  "predicted within ±20%.", italic=True, size=9, color=GREY)
bullets(["Every learned model beats the neighbourhood-median baseline, and LightGBM cuts its median error from 35.7% "
         "to 14.5% (about 60%).",
         "The three gradient-boosting models are statistically tied (14.4-14.7%), followed by Random Forest (15.2%), "
         "the Decision Tree (17.7%) and Ridge (18.6%). Boosting reduces bias by fitting each tree to the previous "
         "errors; Random Forest reduces variance by averaging independent trees.",
         "AdaBoost is the weakest ensemble (25.5%): it up-weights the sales with the largest errors, which in "
         "transaction data are mostly unusual sales, so it chases noise.",
         "Ridge's dollar R² is negative: a linear model on log price extrapolates and gives 58 test sales "
         "predictions above $50M. Tree models cannot predict outside the range of prices they have seen.",
         "MAE in dollars ($282k for LightGBM) is dominated by expensive homes, which is why the median percentage "
         "error is our headline metric."])

doc.add_heading("6.1 PCA", 2)
figs(["fig_B_pca_variance", "fig_B_pca_effect"], "Figure 3. Left: cumulative explained variance. Right: RMSE of "
     "every model with all features vs PCA components.")
p(f"PCA was fitted on the standardised training matrix only. {log['pca_components_95']} of 148 components keep 95% "
  "of the variance. PCA made every tree model worse (LightGBM 0.342 → 0.368, Random Forest 0.356 → 0.380, Decision "
  "Tree 0.392 → 0.440) but slightly improved Ridge (0.430 → 0.417). PCA keeps the directions where the features vary "
  "most, not those that predict price, and mixing features removes the clean single-feature splits trees rely on "
  "('is a co-op', 'floor above 20'). For the linear model the uncorrelated components help.")

doc.add_heading("6.2 Luxury classification", 2)
cls = pd.read_csv(T / "classification_luxury.csv")
cls = cls[cls.model.isin(["Logistic Regression", "Random Forest clf", "LightGBM clf", "Ridge", "Random Forest",
                          "LightGBM"])][["model", "approach", "precision", "recall", "F1", "PR_AUC"]]
cls.columns = ["Model", "Approach", "Precision", "Recall", "F1", "PR-AUC"]
table(cls, [1.7, 1.8, 0.8, 0.8, 0.7, 0.8], fmt={c: f3 for c in ["Precision", "Recall", "F1", "PR-AUC"]})
p("27.7% of 2024 sales are luxury, so PR-AUC is used alongside F1. The direct LightGBM classifier is best (F1 0.837, "
  "PR-AUC 0.920). Classifiers derived from the regression are more precise but miss more luxury sales, because "
  "regression pulls expensive homes towards the mean.")

# ============================================================================ 7
doc.add_heading("7. Additional analyses", 1)
p("We chose three of the six activities: B (visualisation), E (error analysis) and F (interpretability).")
doc.add_heading("7.1 (B) Data and prediction visualisation", 2)
figs(["fig_B_pred_vs_actual"], "Figure 4. Predicted vs actual log price on 2024 sales. The Decision Tree shows "
     "piecewise-constant 'steps'; boosting is tightest around the diagonal.", total=6.0)
p("The model under-predicts 2024 by a median of 5.3%, most in the outer boroughs (Bronx -8.2%, Staten Island -8.0%, "
  "Queens -6.2%) and least in Manhattan (-1.5%). Prices kept rising in 2024 faster than the trailing averages the "
  "model learned from, so in practice it should be retrained often.")

doc.add_heading("7.2 (E) Error analysis", 2)
figs(["fig_E_by_borough", "fig_E_by_type"], "Figure 5. Median absolute % error by borough (left) and property type "
     "(right) for every model.")
figs(["fig_E_by_decile"], "Figure 6. Error and bias across actual-price deciles: all models regress to the mean.",
     total=6.0)
bullets([("How the analysis improved the model: ", "our first model had a 24.8% median error in Manhattan and 17% "
                                                  "of all sales were off by more than 40%. The large misses were "
                                                  "mostly apartments, with over-predictions outnumbering "
                                                  "under-predictions 2:1: small units in expensive buildings valued "
                                                  "like the average unit. We therefore added condo floor area from "
                                                  "the assessment roll and the apartment-line history. Manhattan fell "
                                                  "to 15.0% and the share of sales off by more than 40% to 12.2%."),
         ("Where errors remain: ", "co-ops (15.9%, no public size) are harder than houses (15.0%) and condos (12.5%). "
                                   "The extremes are hardest: luxury top 5% 23.1%, cheapest 5% 25.9%, middle 90% "
                                   "13.9%. All models over-predict cheap homes (+12% bias in the lowest decile) and "
                                   "under-predict expensive ones (-16%); the baseline is far worse (+150% / -62%)."),
         ("Across models: ", "the errors of Gradient Boosting, XGBoost and LightGBM correlate 0.90-0.93, while Ridge "
                             "(0.57) and AdaBoost (0.52) fail differently. Most remaining error comes from information "
                             "that is not in the data (bedrooms, condition, view), not from the choice of model."),
         ("Worst cases: ", "very cheap 'condo' records (e.g. $78k units in a Brooklyn tower) that are almost "
                           "certainly partial-interest or non-market transfers recorded as normal sales.")])

doc.add_heading("7.3 (F) Interpretability and explainability", 2)
figs(["fig_F_group_shap"], "Figure 7. Share of SHAP importance by feature group (LightGBM).", total=4.6)
figs(["fig_F_partial_dependence"], "Figure 8. Partial dependence: the effect of one feature with the others held "
     "fixed (LightGBM and Random Forest).")
bullets([("Drivers: ", "past local prices (35% of SHAP importance), the property itself, mainly its size (30%), and "
                       "the building (14%) dominate; demographics (9%), location (8%), amenities (2%) and market/time "
                       "(2%) follow. Macro features matter little because the recent local prices already follow "
                       "the market."),
         ("Agreement: ", "all models rank the recent comparable price first. The single Decision Tree puts about 73% "
                         "of its importance on it, while ensembles spread importance more evenly."),
         ("Economic sense check: ", "price rises with living area (+50% from 600 to 3,500 sqft), apartment floor "
                                    "(+28% from floor 1 to 40) and local income, and falls with building age (-8%), "
                                    "distance to the CBD (-14%) and distance to the subway (-2%). Every direction "
                                    "matches housing economics.")])

# ============================================================================ 8
doc.add_heading("8. Identifying over- and under-valued sales", 1)
iv = pd.read_csv(T / "prediction_interval_residuals.csv")
iv["Low end"] = iv["q10"].map(lambda v: f"{100 * (np.exp(v) - 1):+.0f}%")
iv["High end"] = iv["q90"].map(lambda v: f"{100 * (np.exp(v) - 1):+.0f}%")
iv = iv[["cat_group", "Low end", "High end"]].rename(columns={"cat_group": "Property type"})
p("For each property type we take the 10th and 90th percentiles of LightGBM's errors on 2023 (model trained on "
  "2020-22). The 80% range around a prediction is:")
table(iv, [1.8, 1.2, 1.2])
p("On 2024 the range contains 78.7% of sales, so it is well calibrated. Condos have the narrowest range because their "
  "size is known; co-ops the widest. Sales above the range are flagged as 'paid more than expected' and sales below "
  "it as 'paid less than expected':")
vs = pd.read_csv(T / "valuation_flags_summary.csv")
vs.columns = ["Borough", "In line", "Paid more", "Paid less", "Flagged"]
table(vs, [1.4, 1.1, 1.1, 1.1, 1.0], fmt={"In line": k, "Paid more": k, "Paid less": k, "Flagged": pct})
p("A flag is a prompt for a valuer to investigate, not proof of a bad deal: it can be a bargain, an overpayment, a "
  "distressed sale, a renovation the data does not capture, or a recording error.")

# ============================================================================ 9
doc.add_heading("9. User interface", 1)
p("We built a Streamlit web app on top of the trained pipeline. A sidebar menu has four pages:")
bullets([("Prediction: ", "the user selects the borough, property type, neighbourhood, area, floor and age and clicks "
                          "'Calculate Price'. The app shows the estimated price, the expected 80% range and a map of "
                          "recent sales nearby. The other features are filled from the typical values of that "
                          "property type in that neighbourhood and the latest market levels. If the property is "
                          "listed, the user can enter the asking price and the app says whether it looks overpriced, "
                          "fair or a good deal."),
         ("Check a 2024 Sale: ", "pick a real 2024 sale the models never saw and compare the actual price with every "
                                 "model's prediction, with a SHAP chart explaining the price."),
         ("Model Results and About Project: ", "the comparison table, PCA effect, error and importance charts, the "
                                               "over/under-valued map, and a short project description.")])
figs(["ui_value_property", "ui_check_real_sale"], "Figure 9. Left: the prediction page. Right: checking a real 2024 "
     "sale against every model.", total=5.6)

# ============================================================================ 10
doc.add_heading("10. Limitations and future work", 1)
bullets(["No bedrooms, bathrooms, condition or view for any home, and no floor area for co-ops (never public): the "
         "main limit on accuracy.",
         "PLUTO and the assessment roll are current snapshots, so a lot redeveloped after its sale would show the "
         "new building.",
         "Some unusual sales (e.g. partial interests) survive cleaning and cause the largest errors.",
         "The model knows the market only up to December 2024 and lags a rising market; it should be retrained "
         "monthly.",
         "The price range depends only on the property type, not on the individual property.",
         "Future work: licensed listing data (bedrooms, bathrooms, co-op size), quantile regression for "
         "property-specific ranges, and separate models per property type."])

doc.add_heading("11. Conclusion", 1)
p("Using only public data and careful leakage control, gradient boosting values NYC homes with a 14.5% median error "
  "on a future year, about 60% better than the neighbourhood-median baseline. PCA does not help tree models. The "
  "biggest improvement came not from tuning but from finding better data, apartment size, through error analysis. "
  "A calibrated price range turns the model into a practical tool for spotting sales that deserve a closer look.")

doc.add_heading("References", 1)
for r in ["NYC Department of Finance: Annual Sales Update 2020-2024; Property Valuation and Assessment Data.",
          "NYC Department of City Planning: PLUTO. MTA: Subway Stations. NYC Open Data: Parks, DOE schools, NYPD.",
          "U.S. Census Bureau: American Community Survey 2015-2019. Federal Reserve Bank of St. Louis: FRED.",
          "Ke et al. (2017), LightGBM. Chen & Guestrin (2016), XGBoost. Breiman (2001), Random Forests.",
          "Lundberg & Lee (2017), SHAP. Pedregosa et al. (2011), scikit-learn."]:
    doc.add_paragraph(r, style="List Bullet")

doc.save(OUT)
print("saved", OUT)
