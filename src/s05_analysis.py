"""Step 5 - Additional analyses (the three chosen activities) on the 2024 test year.

 B. Data & prediction visualisation  -> fig_B_*.png
 E. Error analysis                   -> fig_E_*.png, tables/error_*.csv
 F. Interpretability (SHAP, importance, partial dependence) -> fig_F_*.png, tables/interp_*.csv
 + over/under-valuation flags (the business objective) -> tables/valuation_flags_2024.csv
"""
import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from matplotlib.ticker import FuncFormatter
from sklearn.inspection import partial_dependence, permutation_importance

from config import PROCESSED, MODELS, TABLES, TARGET
from features import FEATURE_GROUPS, split
from viz import plt, save, money, SERIES, SEQ, DIV, BOROUGH_COLOR, TYPE_COLOR, TEXT2

MAIN = ["Ridge", "Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting", "XGBoost", "LightGBM"]
SHORT = {"Ridge": "Ridge", "Decision Tree": "DT", "Random Forest": "RF", "AdaBoost": "Ada",
         "Gradient Boosting": "GB", "XGBoost": "XGB", "LightGBM": "LGBM"}


def feature_group(col):
    base = col.split("__")[0].split("=")[0]
    if base in ("borough", "zone_family"):
        return "location"
    if base in ("bcc_code", "tax_class"):
        return "sale_record"
    for g, cols in FEATURE_GROUPS.items():
        if base in cols:
            return g
    return "other"


def ape(y_log, p_log):
    return np.abs(np.exp(p_log - y_log) - 1)


# ============================================================================ B
def analysis_B(P, bench, period, wf, pca_ev):
    y = P["y"].values
    # B1 predicted vs actual (hexbin) for 4 models
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharex=True, sharey=True)
    for a, m in zip(axes, ["Ridge", "Decision Tree", "Random Forest", "LightGBM"]):
        p = P[f"{m} | all"].values
        a.hexbin(y, p, gridsize=70, cmap=SEQ, bins="log", mincnt=1, extent=(11, 17.5, 11, 17.5))
        a.plot([11, 17.5], [11, 17.5], color="#ec4647", lw=1)
        a.set_title(m)
        a.set_xlabel("actual log price")
        a.grid(False)
    axes[0].set_ylabel("predicted log price")
    fig.suptitle("Predicted vs actual, 2024 test sales", x=0.01, ha="left", fontweight="bold")
    save(fig, "fig_B_pred_vs_actual")

    # B2 high-value properties (top 10%)
    top = P["price"] >= P["price"].quantile(0.9)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(P.loc[top, "price"], np.exp(P.loc[top, "LightGBM | all"]), s=4, alpha=.35, color=SERIES[0],
               label="LightGBM")
    lim = [P.loc[top, "price"].min(), P.loc[top, "price"].quantile(.995)]
    ax.plot(lim, lim, color="#ec4647", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.xaxis.set_major_formatter(FuncFormatter(money)); ax.yaxis.set_major_formatter(FuncFormatter(money))
    ax.set_xlabel("actual price"); ax.set_ylabel("predicted price")
    ax.set_title("High-value sales (top 10%, 2024), LightGBM")
    save(fig, "fig_B_high_value")

    # B3 model comparison bars
    b = bench[bench.features.isin(["all", "-", "core"])].set_index("model")
    order = ["Median predictor", "Neighbourhood median", "OLS (core features)"] + MAIN
    b = b.loc[[o for o in order if o in b.index]]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    cols = [("#9c9c9c" if m in order[:3] else SERIES[0]) for m in b.index]
    ax[0].barh(b.index, b["RMSE_log"], color=cols)
    ax[0].invert_yaxis(); ax[0].set_title("RMSE on log price (lower is better)")
    ax[1].barh(b.index, b["MdAPE_%"], color=cols)
    ax[1].invert_yaxis(); ax[1].set_yticklabels([]); ax[1].set_title("Median absolute % error")
    for a, c in zip(ax, ["RMSE_log", "MdAPE_%"]):
        for i, v in enumerate(b[c]):
            a.text(v, i, f" {v:.3f}" if c == "RMSE_log" else f" {v:.1f}%", va="center", fontsize=8, color=TEXT2)
    save(fig, "fig_B_model_comparison")

    # B4 with vs without PCA
    pv = bench[bench.model.isin(MAIN)].pivot_table(index="model", columns="features", values="RMSE_log").loc[MAIN]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(pv))
    ax.bar(x - 0.2, pv["all"], 0.38, color=SERIES[0], label="all engineered features")
    ax.bar(x + 0.2, pv["PCA"], 0.38, color=SERIES[1], label="PCA components (95% var.)")
    ax.set_xticks(x, pv.index)
    ax.set_ylabel("RMSE (log price)")
    ax.set_title("Effect of PCA on every model (2024 test)")
    ax.legend()
    save(fig, "fig_B_pca_effect")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(pca_ev.component, pca_ev.cumulative, color=SERIES[0])
    k = int((pca_ev.cumulative < 0.95).sum() + 1)
    ax.axhline(0.95, color="#9c9c9c", lw=1, ls="--")
    ax.axvline(k, color="#9c9c9c", lw=1, ls="--")
    ax.annotate(f"{k} components = 95%", (k + 2, 0.6), color=TEXT2)
    ax.set_xlabel("number of components"); ax.set_ylabel("cumulative explained variance")
    ax.set_title("PCA on the standardised feature matrix (fit on training period)")
    save(fig, "fig_B_pca_variance")

    # B5 temporal: monthly median actual vs predicted
    P["month"] = pd.to_datetime(P["sale_date"]).dt.to_period("M").dt.to_timestamp()
    mm = P.groupby("month").agg(actual=("price", "median"),
                                lgbm=("LightGBM | all", lambda s: np.exp(s).median()),
                                ridge=("Ridge | all", lambda s: np.exp(s).median()),
                                nbhd=("Neighbourhood median | -", lambda s: np.exp(s).median()))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(mm.index, mm.actual, color="#191919", label="actual")
    ax.plot(mm.index, mm.lgbm, color=SERIES[0], label="LightGBM")
    ax.plot(mm.index, mm.ridge, color=SERIES[1], label="Ridge")
    ax.plot(mm.index, mm.nbhd, color=SERIES[2], label="Neighbourhood median")
    ax.yaxis.set_major_formatter(FuncFormatter(money))
    ax.set_title("Monthly median price in 2024: actual vs predicted")
    ax.legend(ncol=4)
    save(fig, "fig_B_monthly_actual_vs_pred")

    # B6 performance by period & walk-forward
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    per_order = ["train 2020-22 (in-sample)", "2023", "2024"]
    for i, m in enumerate(["Neighbourhood median", "Decision Tree", "AdaBoost", "Random Forest", "LightGBM"]):
        d = period[period.model == m].set_index("period").loc[per_order]
        ax[0].plot(range(3), d["RMSE_log"], marker="o", color=SERIES[i], label=m)
    ax[0].set_xticks(range(3), ["train (in-sample)", "2023 (1 yr ahead)", "2024 (2 yrs ahead)"])
    ax[0].set_title("Error grows with distance from the training period")
    ax[0].set_ylabel("RMSE (log price)")
    ax[0].legend(fontsize=8)
    for i, m in enumerate(["Neighbourhood median", "Ridge", "LightGBM"]):
        d = wf[wf.model == m]
        ax[1].plot(d.test_year, d["MdAPE_%"], marker="o", color=SERIES[[0, 1, 4][i]], label=m)
    ax[1].set_xticks(sorted(wf.test_year.unique()))
    ax[1].set_title("Walk-forward validation (train on all prior years)")
    ax[1].set_ylabel("median abs % error")
    ax[1].legend(fontsize=8)
    save(fig, "fig_B_period_walkforward")

    # B7 residual map by neighbourhood (LightGBM)
    P["res"] = P["LightGBM | all"] - P["y"]
    g = P.groupby("neighborhood").agg(lat=("lat", "median"), lon=("lon", "median"), res=("res", "median"),
                                      n=("res", "size"), ape=("res", lambda r: np.median(np.abs(np.exp(r) - 1))))
    g = g[g.n >= 20]
    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    sc = ax[0].scatter(g.lon, g.lat, c=g.res, s=np.clip(g.n / 3, 10, 200), cmap=DIV, vmin=-.15, vmax=.15,
                       edgecolor="white", linewidth=.5)
    fig.colorbar(sc, ax=ax[0], shrink=.6, label="median log residual (pred - actual)")
    ax[0].set_title("Bias by neighbourhood (red = over-predicted)")
    sc = ax[1].scatter(g.lon, g.lat, c=100 * g.ape, s=np.clip(g.n / 3, 10, 200), cmap=SEQ, vmin=0, vmax=25,
                       edgecolor="white", linewidth=.5)
    fig.colorbar(sc, ax=ax[1], shrink=.6, label="median abs % error")
    ax[1].set_title("Error by neighbourhood")
    for a in ax:
        a.set_aspect(1 / np.cos(np.radians(40.7))); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    save(fig, "fig_B_residual_map")


# ============================================================================ E
def analysis_E(P):
    y = P["y"].values
    P["price_decile"] = pd.qcut(P["price"], 10, labels=[f"D{i}" for i in range(1, 11)])
    P["segment"] = np.select([P.price >= P.price.quantile(.95), P.price <= P.price.quantile(.05)],
                             ["luxury (top 5%)", "distressed/low (bottom 5%)"], "middle 90%")
    rows = []
    for m in ["Neighbourhood median"] + MAIN:
        col = f"{m} | all" if m in MAIN else f"{m} | -"
        a = ape(y, P[col].values)
        signed = P[col].values - y
        for dim in ["borough_name", "cat_group", "price_decile", "segment"]:
            t = pd.DataFrame({"k": P[dim].astype(str), "a": a, "s": signed}).groupby("k").agg(
                MdAPE=("a", "median"), bias_log=("s", "median"), n=("a", "size"))
            for k, r in t.iterrows():
                rows.append({"model": m, "dimension": dim, "group": k, "MdAPE_%": 100 * r.MdAPE,
                             "median_bias_log": r.bias_log, "n": int(r.n)})
    E = pd.DataFrame(rows)
    E.round(4).to_csv(TABLES / "error_by_group.csv", index=False)

    def heat(dim, order, name, title):
        d = E[E.dimension == dim].pivot_table(index="model", columns="group", values="MdAPE_%")
        d = d.loc[["Neighbourhood median"] + MAIN, [o for o in order if o in d.columns]]
        fig, ax = plt.subplots(figsize=(1.2 * len(d.columns) + 3, 4.2))
        im = ax.imshow(d.values, cmap=SEQ, aspect="auto")
        ax.set_xticks(range(d.shape[1]), d.columns, rotation=20, ha="right")
        ax.set_yticks(range(d.shape[0]), d.index)
        ax.grid(False)
        vmax = np.nanmax(d.values)
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                v = d.values[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 * vmax else "#191919")
        ax.set_title(title)
        save(fig, name)

    heat("borough_name", ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"], "fig_E_by_borough",
         "Median abs % error by borough (2024)")
    heat("cat_group", ["1-3 Family", "Condo", "Co-op"], "fig_E_by_type", "Median abs % error by property type")
    heat("segment", ["distressed/low (bottom 5%)", "middle 90%", "luxury (top 5%)"], "fig_E_by_segment",
         "Median abs % error by price segment")

    # error & bias across price deciles
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for i, m in enumerate(["Neighbourhood median", "Ridge", "Random Forest", "LightGBM"]):
        d = E[(E.dimension == "price_decile") & (E.model == m)].set_index("group").loc[[f"D{k}" for k in range(1, 11)]]
        ax[0].plot(range(1, 11), d["MdAPE_%"], marker="o", color=SERIES[i], label=m)
        ax[1].plot(range(1, 11), 100 * (np.exp(d["median_bias_log"]) - 1), marker="o", color=SERIES[i], label=m)
    ax[0].set_title("Error by actual-price decile"); ax[0].set_ylabel("median abs % error")
    ax[1].axhline(0, color="#9c9c9c", lw=1)
    ax[1].set_title("Bias by actual-price decile (regression to the mean)")
    ax[1].set_ylabel("median % over(+)/under(-) prediction")
    for a in ax:
        a.set_xlabel("price decile (1 = cheapest)"); a.set_xticks(range(1, 11))
    ax[0].legend(fontsize=8)
    save(fig, "fig_E_by_decile")

    # error over months of 2024
    P["month"] = pd.to_datetime(P["sale_date"]).dt.month
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, m in enumerate(["Neighbourhood median", "Ridge", "LightGBM"]):
        col = f"{m} | all" if m in MAIN else f"{m} | -"
        d = pd.Series(ape(y, P[col].values)).groupby(P["month"].values).median() * 100
        ax.plot(d.index, d.values, marker="o", color=SERIES[[0, 1, 4][i]], label=m)
    ax.set_xticks(range(1, 13)); ax.set_xlabel("month of 2024"); ax.set_ylabel("median abs % error")
    ax.set_title("Error through the test year"); ax.legend(fontsize=8)
    save(fig, "fig_E_by_month")

    # do models fail on the same sales? correlation of absolute errors
    errs = pd.DataFrame({SHORT[m]: np.abs(P[f"{m} | all"].values - y) for m in MAIN})
    c = errs.corr(method="spearman")
    c.round(3).to_csv(TABLES / "error_correlation_between_models.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(c.values, cmap=SEQ, vmin=0, vmax=1)
    ax.set_xticks(range(len(c)), c.columns); ax.set_yticks(range(len(c)), c.index); ax.grid(False)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if c.values[i, j] > .6 else "#191919")
    ax.set_title("Do models fail on the same sales?\n(Spearman corr. of abs errors)")
    save(fig, "fig_E_error_correlation")

    # worst errors of the best model
    P["lgbm_ape"] = ape(y, P["LightGBM | all"].values)
    worst = P.sort_values("lgbm_ape", ascending=False).head(25)
    worst = worst.assign(predicted=np.exp(worst["LightGBM | all"]).round(-3))[
        ["sale_date", "borough_name", "neighborhood", "cat_group", "address", "price", "predicted", "lgbm_ape",
         "is_repeat_sale"]]
    worst.to_csv(TABLES / "error_worst25_lightgbm.csv", index=False)
    return E


# ============================================================================ F
def analysis_F(te_X, te_df, models, feat_names):
    rng = np.random.RandomState(0)
    idx = rng.choice(len(te_X), size=min(4000, len(te_X)), replace=False)
    Xs = te_X.iloc[idx]

    # SHAP - LightGBM
    lg = models["LightGBM"]
    expl = shap.TreeExplainer(lg)
    sv = expl.shap_values(Xs)
    mean_abs = pd.Series(np.abs(sv).mean(0), index=feat_names).sort_values(ascending=False)
    # SHAP - XGBoost (native contributions)
    xg = models["XGBoost"]
    contrib = xg.get_booster().predict(xgb.DMatrix(Xs.values, feature_names=feat_names), pred_contribs=True)[:, :-1]
    mean_abs_x = pd.Series(np.abs(contrib).mean(0), index=feat_names)
    # impurity importance
    imp = pd.DataFrame({
        "SHAP_LightGBM": mean_abs, "SHAP_XGBoost": mean_abs_x,
        "Impurity_RandomForest": pd.Series(models["Random Forest"].feature_importances_, index=feat_names),
        "Impurity_DecisionTree": pd.Series(models["Decision Tree"].feature_importances_, index=feat_names),
        "Gain_LightGBM": pd.Series(lg.booster_.feature_importance("gain"), index=feat_names),
    })
    imp = imp / imp.sum()
    imp = imp.sort_values("SHAP_LightGBM", ascending=False)
    imp.round(5).to_csv(TABLES / "interp_feature_importance.csv")

    top = imp.head(20)
    fig, ax = plt.subplots(figsize=(10, 7))
    yy = np.arange(len(top))
    for k, (c, col) in enumerate([("SHAP_LightGBM", SERIES[0]), ("SHAP_XGBoost", SERIES[1]),
                                  ("Impurity_RandomForest", SERIES[2])]):
        ax.barh(yy + (k - 1) * 0.27, top[c], 0.26, color=col, label=c.replace("_", " "))
    ax.set_yticks(yy, top.index); ax.invert_yaxis()
    ax.set_xlabel("share of total importance")
    ax.set_title("Top 20 features: do the models agree?")
    ax.legend()
    save(fig, "fig_F_importance_compare")

    plt.figure()
    shap.summary_plot(sv, Xs, feature_names=feat_names, max_display=20, show=False, cmap=DIV)
    fig = plt.gcf(); fig.set_size_inches(9, 8)
    plt.title("SHAP values, LightGBM (4,000 test sales)", loc="left", fontweight="bold")
    save(fig, "fig_F_shap_beeswarm")

    # group-level SHAP
    grp = pd.Series(np.abs(sv).mean(0), index=feat_names).groupby(lambda c: feature_group(c)).sum()
    grp = (grp / grp.sum()).sort_values()
    grp.round(4).to_csv(TABLES / "interp_group_shap.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(grp.index, grp.values, color=SERIES[0])
    for i, v in enumerate(grp.values):
        ax.text(v, i, f" {v:.0%}", va="center", fontsize=9, color=TEXT2)
    ax.set_title("Share of |SHAP| by feature group (LightGBM)")
    save(fig, "fig_F_group_shap")

    # partial dependence (on original feature scale: undo standardisation for the x-axis)
    pp = models["_pipeline"]["preprocessor"]
    pdp_feats = ["living_sqft", "building_age", "dist_cbd_km", "dist_subway_m", "past_logprice_nbhd_type",
                 "mortgage_rate_30y", "acs_median_income", "apt_floor"]
    pdp_feats = [f for f in pdp_feats if f in feat_names]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    sub = te_X.iloc[rng.choice(len(te_X), 2000, replace=False)]
    for a, f in zip(axes.ravel(), pdp_feats):
        j = feat_names.index(f)
        for k, (nm, col) in enumerate([("LightGBM", SERIES[0]), ("Random Forest", SERIES[2])]):
            r = partial_dependence(models[nm], sub, [j], grid_resolution=30, percentiles=(0.02, 0.98))
            xs = r["grid_values"][0] * pp.std_[f] + pp.mean_[f]
            ys = r["average"][0]
            a.plot(xs, np.exp(ys - ys[0]) * 100 - 100, color=col, label=nm)
        a.set_title(f, fontsize=10)
        a.axhline(0, color="#9c9c9c", lw=.8)
    axes[0, 0].set_ylabel("% change in predicted price")
    axes[1, 0].set_ylabel("% change in predicted price")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Partial dependence: effect of one feature, others held at observed values", x=.01, ha="left",
                 fontweight="bold")
    save(fig, "fig_F_partial_dependence")

    # permutation importance by feature GROUP, across models (model-agnostic)
    y = te_df[TARGET].values
    sm = rng.choice(len(te_X), 6000, replace=False)
    Xp, yp = te_X.iloc[sm].copy(), y[sm]
    groups = {}
    for c in feat_names:
        groups.setdefault(feature_group(c), []).append(c)
    rows = []
    for nm in ["Ridge", "Decision Tree", "Random Forest", "XGBoost", "LightGBM"]:
        m = models[nm]
        base = np.sqrt(np.mean((m.predict(Xp) - yp) ** 2))
        for g, cols in groups.items():
            incs = []
            for rep in range(3):
                Xq = Xp.copy()
                perm = rng.permutation(len(Xq))
                Xq[cols] = Xq[cols].values[perm]
                incs.append(np.sqrt(np.mean((m.predict(Xq) - yp) ** 2)) - base)
            rows.append({"model": nm, "group": g, "RMSE_increase": np.mean(incs)})
    perm = pd.DataFrame(rows)
    perm.round(4).to_csv(TABLES / "interp_group_permutation.csv", index=False)
    pv = perm.pivot_table(index="group", columns="model", values="RMSE_increase")
    pv = pv.loc[pv.mean(1).sort_values().index]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    yy = np.arange(len(pv))
    cols = ["Ridge", "Decision Tree", "Random Forest", "XGBoost", "LightGBM"]
    for k, c in enumerate(cols):
        ax.barh(yy + (k - 2) * 0.16, pv[c], 0.15, color=SERIES[k], label=c)
    ax.set_yticks(yy, pv.index)
    ax.set_xlabel("increase in RMSE (log) when the group is shuffled")
    ax.set_title("Group permutation importance across models")
    ax.legend(fontsize=8)
    save(fig, "fig_F_group_permutation")
    return imp, sv, Xs


# ============================================================================ valuation flags
def valuation_flags(P, intervals):
    """Sale price outside the model's 80% interval => potentially over/under-valued deal."""
    P = P.copy()
    q = intervals.reindex(P["cat_group"]).reset_index(drop=True)
    pred = P["LightGBM | all"].values
    P["predicted_price"] = np.exp(pred)
    P["low_80"] = np.exp(pred + q["q10"].values)
    P["high_80"] = np.exp(pred + q["q90"].values)
    P["gap_%"] = 100 * (P["price"] / P["predicted_price"] - 1)
    P["flag"] = np.select([P["price"] > P["high_80"], P["price"] < P["low_80"]],
                          ["paid above model value (over-valued)", "paid below model value (under-valued)"],
                          "in line with model")
    out = P[["sale_date", "borough_name", "neighborhood", "cat_group", "address", "lat", "lon", "price",
             "predicted_price", "low_80", "high_80", "gap_%", "flag"]]
    out.to_parquet(PROCESSED / "valuation_flags_2024.parquet", index=False)
    summary = out.groupby(["borough_name", "flag"]).size().unstack(fill_value=0)
    summary["share_flagged_%"] = 100 * (1 - summary["in line with model"] / summary.sum(1))
    summary.round(1).to_csv(TABLES / "valuation_flags_summary.csv")
    out.sort_values("gap_%").head(50).to_csv(TABLES / "valuation_most_undervalued.csv", index=False)
    out.sort_values("gap_%", ascending=False).head(50).to_csv(TABLES / "valuation_most_overvalued.csv",
                                                              index=False)
    coverage = (out["flag"] == "in line with model").mean()
    print(f"80% interval empirical coverage on 2024: {coverage:.1%}")
    return out


def main():
    P = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    bench = pd.read_csv(TABLES / "benchmark_test_2024.csv")
    period = pd.read_csv(TABLES / "performance_by_period.csv", dtype={"period": str})
    wf = pd.read_csv(TABLES / "walk_forward.csv")
    pca_ev = pd.read_csv(TABLES / "pca_explained_variance.csv")
    pipe = joblib.load(MODELS / "pipeline.joblib")
    models = {m: joblib.load(MODELS / f"{m.replace(' ', '_')}.joblib") for m in MAIN}
    models["_pipeline"] = pipe

    analysis_B(P, bench, period, wf, pca_ev)
    print("B done")
    analysis_E(P)
    print("E done")
    df = pd.read_parquet(PROCESSED / "features.parquet")
    _, _, te = split(df)
    te_X = pipe["preprocessor"].transform(te)
    analysis_F(te_X, te, models, pipe["feature_names"])
    print("F done")
    valuation_flags(P, pipe["intervals"])


if __name__ == "__main__":
    main()
