"""Evaluation metrics shared by the API, the experiments and the report."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def correlations(y_true: Sequence[float], y_pred: Sequence[float]) -> tuple[float, float]:
    t, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(t) < 3 or t.std() == 0 or p.std() == 0:
        return 0.0, 0.0
    return float(pearsonr(t, p)[0]), float(spearmanr(t, p)[0])


def report(name: str, y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float | str]:
    pearson, spearman = correlations(y_true, y_pred)
    return {
        "model": name,
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "pearson": pearson,
        "spearman": spearman,
    }
