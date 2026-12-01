"""Training-fitted replacements for non-finite tsfresh features."""

import numpy as np
import pandas as pd


def fit_imputation(features: pd.DataFrame) -> pd.DataFrame:
    finite = features.where(np.isfinite(features))
    return pd.DataFrame({
        "minimum": finite.min(), "maximum": finite.max(), "median": finite.median(),
    }).fillna(0.0).rename_axis("feature")


def apply_imputation(features: pd.DataFrame, statistics: pd.DataFrame) -> pd.DataFrame:
    missing = features.columns.difference(statistics.index)
    if not missing.empty:
        raise ValueError(f"Imputation statistics missing features: {missing[:5].tolist()}")
    result = features.copy()
    for column in result.columns:
        values = statistics.loc[column]
        result[column] = result[column].replace({
            np.inf: values["maximum"], -np.inf: values["minimum"],
        }).fillna(values["median"])
    return result
