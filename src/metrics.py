"""Evaluation metrics on both the log scale (what the models optimise) and the original $ scale."""
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, precision_score,
                             recall_score, f1_score, average_precision_score)


def regression_metrics(y_log, p_log):
    y_log = np.asarray(y_log)
    p_log = np.asarray(p_log)
    y, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(p - y) / y
    top = y >= np.quantile(y, 0.9)
    bot = y <= np.quantile(y, 0.1)
    return {
        "RMSE_log": np.sqrt(mean_squared_error(y_log, p_log)),
        "MAE_log": mean_absolute_error(y_log, p_log),
        "R2_log": r2_score(y_log, p_log),
        "MAE_$": mean_absolute_error(y, p),
        "RMSE_$": np.sqrt(mean_squared_error(y, p)),
        "R2_$": r2_score(y, p),
        "MdAPE_%": 100 * np.median(ape),
        "within_10%": 100 * np.mean(ape <= 0.10),
        "within_20%": 100 * np.mean(ape <= 0.20),
        "MdAPE_top10%": 100 * np.median(ape[top]),
        "MdAPE_bottom10%": 100 * np.median(ape[bot]),
    }


def classification_metrics(y_true, score, threshold):
    pred = (np.asarray(score) >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "PR_AUC": average_precision_score(y_true, score),
        "positive_rate": float(np.mean(y_true)),
    }


def table(rows):
    return pd.DataFrame(rows).set_index("model").round(4)
