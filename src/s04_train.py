"""Step 4 - Model benchmarking.

Setting : hedonic valuation at the moment of sale; target = log(sale price).
Split   : chronological - train 2020-2022, validation 2023 (tuning / early stopping),
          test 2024 (touched once, by the final models refit on 2020-2023).
Models  : median predictor, neighbourhood-median, OLS (core features), Ridge (all features),
          Decision Tree, Random Forest, AdaBoost, Gradient Boosting (sklearn histogram GBM),
          XGBoost, LightGBM  - each also trained on PCA components.
Extra   : imputation-strategy comparison, walk-forward validation, leave-one-borough-out,
          luxury classification (direct classifiers vs. derived from regression).

Outputs : reports/tables/*.csv, models/*.joblib, data/processed/test_predictions.parquet
"""
import json
import os
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor, HistGradientBoostingRegressor, RandomForestRegressor, \
    RandomForestClassifier
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from config import PROCESSED, MODELS, TABLES, RANDOM_STATE, TARGET
from features import Preprocessor, split, add_model_columns, CORE_LINEAR, NUMERIC, CATEGORICAL
from metrics import regression_metrics, classification_metrics, table

N_JOBS = max(1, os.cpu_count() - 2)
RS = RANDOM_STATE


# ----------------------------------------------------------------------------- model factory
def make_model(name, params):
    if name == "Decision Tree":
        return DecisionTreeRegressor(random_state=RS, **params)
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_samples=0.5,
                                     n_jobs=N_JOBS, random_state=RS, **params)
    if name == "AdaBoost":
        depth = params.get("max_depth", 10)
        return AdaBoostRegressor(DecisionTreeRegressor(max_depth=depth, min_samples_leaf=20),
                                 n_estimators=params.get("n_estimators", 60),
                                 learning_rate=params.get("learning_rate", 0.5), loss="linear",
                                 random_state=RS)
    if name == "Gradient Boosting":
        return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=params.get("max_iter", 800),
                                             max_leaf_nodes=params.get("max_leaf_nodes", 63),
                                             min_samples_leaf=20, l2_regularization=1.0,
                                             early_stopping=False, random_state=RS)
    if name == "XGBoost":
        return xgb.XGBRegressor(n_estimators=params.get("n_estimators", 3000), learning_rate=0.05,
                                max_depth=params.get("max_depth", 8), min_child_weight=5, subsample=0.8,
                                colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist",
                                n_jobs=N_JOBS, random_state=RS)
    if name == "LightGBM":
        return lgb.LGBMRegressor(n_estimators=params.get("n_estimators", 5000), learning_rate=0.03,
                                 num_leaves=params.get("num_leaves", 127), min_child_samples=20,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                                 n_jobs=N_JOBS, random_state=RS, verbose=-1)
    raise ValueError(name)


GRIDS = {
    "Decision Tree": [{"max_depth": d, "min_samples_leaf": l} for d in (10, 14, 18, 24) for l in (10, 30)],
    "Random Forest": [{"max_features": f} for f in (0.3, 0.5)],
    "AdaBoost": [{"max_depth": d, "learning_rate": 0.5} for d in (8, 12)],
    "Gradient Boosting": [{"max_leaf_nodes": n, "max_iter": 800} for n in (63, 127)],
    "XGBoost": [{"max_depth": d} for d in (6, 9)],
    "LightGBM": [{"num_leaves": n} for n in (63, 255)],
}
EARLY_STOP = {"XGBoost", "LightGBM"}


def fit(name, params, X, y, Xv=None, yv=None):
    m = make_model(name, params)
    if name == "XGBoost" and Xv is not None:
        m.set_params(early_stopping_rounds=100)
        m.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
        params["n_estimators"] = int(m.best_iteration + 1)
    elif name == "LightGBM" and Xv is not None:
        m.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(100, verbose=False)])
        params["n_estimators"] = int(m.best_iteration_)
    else:
        m.fit(X, y)
    return m


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def nbhd_median_baseline(train, other):
    nb = train.groupby("neighborhood")[TARGET].median()
    bt = train.groupby("borough")[TARGET].median()
    p = other["neighborhood"].map(nb)
    return p.fillna(other["borough"].map(bt)).fillna(train[TARGET].median()).values


def model_size_mb(m):
    path = MODELS / "_tmp_size.joblib"
    joblib.dump(m, path, compress=3)
    mb = path.stat().st_size / 1e6
    path.unlink()
    return mb


# ----------------------------------------------------------------------------- main
def main():
    df = pd.read_parquet(PROCESSED / "features.parquet")
    tr, va, te = split(df)
    ytr, yva, yte = tr[TARGET].values, va[TARGET].values, te[TARGET].values
    print(f"train {len(tr):,}  val {len(va):,}  test {len(te):,}")
    log = {}

    # ---------------------------------------------------------- 1. imputation comparison
    rows = []
    for strat in ("median", "group_median"):
        pp = Preprocessor(impute=strat, scale=True).fit(tr)
        Xt, Xv = pp.transform(tr), pp.transform(va)
        r = Ridge(alpha=1.0).fit(Xt, ytr)
        g = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=127, verbose=-1,
                              n_jobs=N_JOBS, random_state=RS).fit(Xt, ytr)
        rows.append({"imputation": strat, "Ridge_val_RMSE_log": rmse(yva, r.predict(Xv)),
                     "LightGBM_val_RMSE_log": rmse(yva, g.predict(Xv))})
    # LightGBM can also use NaNs natively - third option for reference
    raw_cols = NUMERIC
    g = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=127, verbose=-1,
                          n_jobs=N_JOBS, random_state=RS).fit(tr[raw_cols].astype(float), ytr)
    rows.append({"imputation": "none (LightGBM native NaN, numeric only)", "Ridge_val_RMSE_log": np.nan,
                 "LightGBM_val_RMSE_log": rmse(yva, g.predict(va[raw_cols].astype(float)))})
    imp = pd.DataFrame(rows)
    imp.to_csv(TABLES / "imputation_comparison.csv", index=False)
    print(imp.round(4).to_string())
    best_imp = imp.iloc[:2].assign(s=lambda d: d.Ridge_val_RMSE_log + d.LightGBM_val_RMSE_log) \
        .sort_values("s").iloc[0]["imputation"]
    log["imputation"] = best_imp

    # ---------------------------------------------------------- 2. features
    pp = Preprocessor(impute=best_imp, scale=True).fit(tr)
    Xtr, Xva, Xte = pp.transform(tr), pp.transform(va)  , pp.transform(te)
    feat_names = list(Xtr.columns)
    print("model matrix columns:", len(feat_names))

    pca = PCA(n_components=0.95, random_state=RS).fit(Xtr)
    Ptr, Pva = pca.transform(Xtr), pca.transform(Xva)
    full_pca = PCA(random_state=RS).fit(Xtr)
    pd.DataFrame({"component": np.arange(1, len(full_pca.explained_variance_ratio_) + 1),
                  "explained_variance_ratio": full_pca.explained_variance_ratio_,
                  "cumulative": np.cumsum(full_pca.explained_variance_ratio_)}) \
        .to_csv(TABLES / "pca_explained_variance.csv", index=False)
    log["pca_components_95"] = int(pca.n_components_)
    print("PCA components for 95% variance:", pca.n_components_, "of", Xtr.shape[1])

    # ---------------------------------------------------------- 3. tuning on 2023
    tuned, tune_rows, trainonly = {}, [], {}
    for name, grid in GRIDS.items():
        best = None
        for params in grid:
            p = dict(params)
            t0 = time.time()
            m = fit(name, p, Xtr, ytr, Xva, yva)
            score = rmse(yva, m.predict(Xva))
            tune_rows.append({"model": name, "params": json.dumps(p), "val_RMSE_log": score,
                              "fit_s": time.time() - t0})
            print(f"  tune {name:18s} {p} -> {score:.4f} ({time.time() - t0:.0f}s)")
            if best is None or score < best[0]:
                best = (score, p, m)
        tuned[name] = best[1]
        trainonly[name] = best[2]
    pd.DataFrame(tune_rows).to_csv(TABLES / "tuning_results.csv", index=False)
    log["tuned_params"] = tuned

    # ---------------------------------------------------------- 4. performance by period
    # models fitted on 2020-22 only -> how does error grow as we move away from training period?
    period_rows = []
    trainonly_val_pred = {}
    Xte_ = Xte
    for name, m in trainonly.items():
        trainonly_val_pred[name] = m.predict(Xva)
        for per, X, y in [("train 2020-22 (in-sample)", Xtr, ytr), ("2023", Xva, yva), ("2024", Xte_, yte)]:
            period_rows.append({"model": name, "period": per, "RMSE_log": rmse(y, m.predict(X)),
                                "MdAPE_%": 100 * np.median(np.abs(np.exp(m.predict(X) - y) - 1))})
    for per, d in [("train 2020-22 (in-sample)", tr), ("2023", va), ("2024", te)]:
        p = nbhd_median_baseline(tr, d)
        period_rows.append({"model": "Neighbourhood median", "period": per, "RMSE_log": rmse(d[TARGET], p),
                            "MdAPE_%": 100 * np.median(np.abs(np.exp(p - d[TARGET].values) - 1))})
    pd.DataFrame(period_rows).to_csv(TABLES / "performance_by_period.csv", index=False)

    # prediction interval: residual quantiles of train-only LightGBM on 2023, by property type
    res = yva - trainonly_val_pred["LightGBM"]
    intervals = pd.DataFrame({"cat_group": va["cat_group"].values, "res": res}) \
        .groupby("cat_group")["res"].quantile([0.1, 0.9]).unstack()
    intervals.columns = ["q10", "q90"]
    intervals.to_csv(TABLES / "prediction_interval_residuals.csv")

    # ---------------------------------------------------------- 5. final fit on 2020-2023, test on 2024
    trva = pd.concat([tr, va])
    ytrva = trva[TARGET].values
    pp_final = Preprocessor(impute=best_imp, scale=True).fit(trva)
    Xtv, Xte = pp_final.transform(trva), pp_final.transform(te)
    pca_final = PCA(n_components=log["pca_components_95"], random_state=RS).fit(Xtv)
    Ptv, Pte = pca_final.transform(Xtv), pca_final.transform(Xte)

    preds = pd.DataFrame({"y": yte})
    results, eff = [], []

    def record(name, p, variant, fit_s=np.nan, pred_s=np.nan, size=np.nan):
        r = {"model": name, "features": variant, **regression_metrics(yte, p)}
        results.append(r)
        preds[f"{name} | {variant}"] = p
        eff.append({"model": name, "features": variant, "train_s": fit_s, "predict_s": pred_s,
                    "predict_ms_per_1k": 1000 * pred_s / len(te) * 1000 if pred_s == pred_s else np.nan,
                    "size_MB": size, "RMSE_log": r["RMSE_log"], "MdAPE_%": r["MdAPE_%"]})

    # baselines
    record("Median predictor", np.full(len(te), np.median(ytrva)), "-")
    record("Neighbourhood median", nbhd_median_baseline(trva, te), "-")
    core = Preprocessor(numeric=[c for c in CORE_LINEAR if c not in CATEGORICAL],
                        categorical=[c for c in CORE_LINEAR if c in CATEGORICAL],
                        impute=best_imp, scale=True).fit(trva)
    t0 = time.time(); ols = LinearRegression().fit(core.transform(trva), ytrva); ft = time.time() - t0
    t0 = time.time(); p = ols.predict(core.transform(te)); pt = time.time() - t0
    record("OLS (core features)", p, "core", ft, pt, model_size_mb(ols))
    t0 = time.time(); ridge = Ridge(alpha=10.0).fit(Xtv, ytrva); ft = time.time() - t0
    t0 = time.time(); p = ridge.predict(Xte); pt = time.time() - t0
    record("Ridge", p, "all", ft, pt, model_size_mb(ridge))
    ridge_p = Ridge(alpha=10.0).fit(Ptv, ytrva)
    record("Ridge", ridge_p.predict(Pte), "PCA")
    final_models = {"Ridge": ridge, "OLS (core features)": ols}

    for name, params in tuned.items():
        for variant, A, B in [("all", Xtv, Xte), ("PCA", Ptv, Pte)]:
            prm = dict(params)
            if variant == "PCA" and name in EARLY_STOP:
                prm["n_estimators"] = 3000 if name == "XGBoost" else 5000
                # re-derive rounds for PCA inputs on the validation year
                tmp = fit(name, prm, pca.transform(Xtr), ytr, Pva, yva)
                del tmp
            t0 = time.time()
            m = fit(name, prm, A, ytrva)
            ft = time.time() - t0
            t0 = time.time(); p = m.predict(B); pt = time.time() - t0
            size = model_size_mb(m) if variant == "all" else np.nan
            record(name, p, variant, ft, pt, size)
            print(f"  final {name:18s} {variant:4s} RMSE_log={rmse(yte, p):.4f}  fit {ft:.0f}s")
            if variant == "all":
                final_models[name] = m

    res_tab = pd.DataFrame(results)
    res_tab.round(4).to_csv(TABLES / "benchmark_test_2024.csv", index=False)
    pd.DataFrame(eff).round(4).to_csv(TABLES / "efficiency.csv", index=False)
    print(res_tab[["model", "features", "RMSE_log", "R2_log", "MAE_$", "MdAPE_%", "within_10%"]].round(3).to_string())

    # keep everything the analysis scripts & the UI need
    keep = ["sale_date", "borough_name", "neighborhood", "cat_group", "bcc_code", "address", "apt", "lat", "lon",
            "price", "sale_year", "zip", "gross_sqft", "building_age", "dist_cbd_km", "is_repeat_sale"]
    out = pd.concat([te[keep].reset_index(drop=True), preds], axis=1)
    out.to_parquet(PROCESSED / "test_predictions.parquet", index=False)
    joblib.dump({"preprocessor": pp_final, "pca": pca_final, "feature_names": list(Xtv.columns),
                 "core_preprocessor": core, "intervals": intervals, "tuned": tuned,
                 "imputation": best_imp}, MODELS / "pipeline.joblib", compress=3)
    for name, m in final_models.items():
        joblib.dump(m, MODELS / f"{name.replace(' ', '_').replace('(', '').replace(')', '')}.joblib", compress=3)

    # ---------------------------------------------------------- 6. walk-forward validation
    wf = []
    years = sorted(df["sale_year"].unique())
    dfm = add_model_columns(df)
    for k in range(1, len(years)):
        a = dfm[dfm.sale_year < years[k]]
        b = dfm[dfm.sale_year == years[k]]
        ppw = Preprocessor(impute=best_imp, scale=True).fit(a)
        A, B = ppw.transform(a), ppw.transform(b)
        m = make_model("LightGBM", dict(tuned["LightGBM"])).fit(A, a[TARGET].values)
        r = Ridge(alpha=10.0).fit(A, a[TARGET].values)
        for nm, p in [("LightGBM", m.predict(B)), ("Ridge", r.predict(B)),
                      ("Neighbourhood median", nbhd_median_baseline(a, b))]:
            wf.append({"train_years": f"2020-{years[k - 1]}", "test_year": years[k], "model": nm,
                       **regression_metrics(b[TARGET].values, p)})
    pd.DataFrame(wf).round(4).to_csv(TABLES / "walk_forward.csv", index=False)

    # ---------------------------------------------------------- 7. leave-one-borough-out (new region)
    lobo = []
    for b in sorted(trva["borough_name"].unique()):
        a = trva[trva.borough_name != b]
        c = te[te.borough_name == b]
        ppw = Preprocessor(impute=best_imp, scale=True).fit(a)
        m = make_model("LightGBM", dict(tuned["LightGBM"])).fit(ppw.transform(a), a[TARGET].values)
        p_out = m.predict(ppw.transform(c))
        p_in = final_models["LightGBM"].predict(pp_final.transform(c))
        lobo.append({"held_out_borough": b, "RMSE_log_unseen": rmse(c[TARGET], p_out),
                     "RMSE_log_seen": rmse(c[TARGET], p_in),
                     "MdAPE_unseen_%": 100 * np.median(np.abs(np.exp(p_out - c[TARGET].values) - 1)),
                     "MdAPE_seen_%": 100 * np.median(np.abs(np.exp(p_in - c[TARGET].values) - 1))})
    pd.DataFrame(lobo).round(4).to_csv(TABLES / "leave_one_borough_out.csv", index=False)

    # ---------------------------------------------------------- 8. luxury classification
    thr_price = float(np.quantile(np.exp(ytr), 0.75))  # top quartile of TRAINING-period prices
    log["luxury_threshold"] = thr_price
    yc_trva = (np.exp(ytrva) >= thr_price).astype(int)
    yc_te = (np.exp(yte) >= thr_price).astype(int)
    cls = []
    direct = {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0),
        "Random Forest clf": RandomForestClassifier(n_estimators=150, min_samples_leaf=5, max_samples=0.5,
                                                    max_features=0.3, n_jobs=N_JOBS, random_state=RS),
        "LightGBM clf": lgb.LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=127,
                                           subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                                           n_jobs=N_JOBS, random_state=RS, verbose=-1),
    }
    for nm, c in direct.items():
        c.fit(Xtv, yc_trva)
        sc = c.predict_proba(Xte)[:, 1]
        cls.append({"model": nm, "approach": "direct classifier", **classification_metrics(yc_te, sc, 0.5)})
        if nm == "LightGBM clf":
            joblib.dump(c, MODELS / "LightGBM_classifier.joblib", compress=3)
    for col in [c for c in preds.columns if c.endswith("| all")]:
        cls.append({"model": col.split(" |")[0], "approach": "derived from regression",
                    **classification_metrics(yc_te, preds[col].values, np.log(thr_price))})
    pd.DataFrame(cls).round(4).to_csv(TABLES / "classification_luxury.csv", index=False)
    print(pd.DataFrame(cls).round(3).to_string())

    json.dump(log, open(TABLES / "run_log.json", "w"), indent=2, default=str)
    print("done")


if __name__ == "__main__":
    main()
