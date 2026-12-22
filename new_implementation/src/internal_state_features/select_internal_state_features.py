#!/usr/bin/env python3
"""Select tsfresh features from budget-truncated CMA-ES internal states.

Example
-------
PYTHONPATH=src python -m internal_state_features.select_internal_state_features \
    --dimension 40 \
    --budget 500

The input must contain one row per CMA-ES iteration and the identifiers
``fid``, ``iid`` and ``rep``.  Each run is truncated to the requested number
of objective-function evaluations before tsfresh feature extraction.

By default, the Random Forest used to select tsfresh columns is trained on
IIDs 1 through 5 only. The resulting feature matrix still contains every
IID, leaving IIDs 6 and 7 available for downstream evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from tsfresh import extract_features

from internal_state_features.internal_state_imputation import (
    fit_imputation,
    apply_imputation,
)


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------


# The ten state channels described in the experiment: step size, summaries of
# covariance eigenvalues and evolution paths, Mahalanobis distances, and log
# likelihood. ``ps_squared`` is intentionally excluded: it is derived from
# ``ps_norm`` and is not part of that ten-dimensional state vector.
DEFAULT_CHANNELS = (
    "sigma",
    "d_norm",
    "d_mean",
    "ps_norm",
    "ps_mean",
    "pc_norm",
    "pc_mean",
    "mhl_norm",
    "mhl_mean",
    "loglikelihood",
)
IDENTIFIER_COLUMNS = ("fid", "iid", "rep")


# -----------------------------------------------------------------------------
# Path handling
# -----------------------------------------------------------------------------


def resolve_paths(
    dimension: int,
    budget: int,
    output_dir: Path | None,
) -> tuple[Path, Path, str]:
    """Resolve the input CSV, output directory and budget-specific filename suffix.

    Read the B1000 Non-elitist CMA-ES trajectory for the requested dimension.
    By default, write derived files under the matching training_data directory.
    An explicit output_dir overrides this destination.
    """
    input_csv = (
        Path("data") / f"dim_{dimension}" / "run_data" / "internal_state"
        / f"internal_state_Non-elitist_B1000_{dimension}D.csv"
    )
    output_dir = output_dir or (
        Path("data") / f"dim_{dimension}" / "training_data" / "internal_state_features"
    )
    return input_csv, output_dir, f"_B{budget}"


# -----------------------------------------------------------------------------
# Feature preparation and selection
# -----------------------------------------------------------------------------


def prepare_time_series(
    states: pd.DataFrame,
    budget: int,
    channels: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare budget-truncated CMA-ES trajectories for tsfresh extraction.

    Group states by (fid, iid, rep), sort each trajectory by evaluation and
    iteration, and retain observations through the first state reaching or
    exceeding the budget. Retain the complete trajectory if it ends earlier.
    Require at least two observations per run.

    Return the selected state channels and a run-indexed metadata table.
    """
    required = set(IDENTIFIER_COLUMNS) | {"evaluations"} | set(channels)
    missing = sorted(required - set(states.columns))
    if missing:
        raise ValueError(f"Input is missing required columns: {', '.join(missing)}")

    # A string ID is robust to tsfresh's grouping and is retained as metadata.
    states["run_id"] = states[list(IDENTIFIER_COLUMNS)].astype(str).agg("_".join, axis=1)
    states = states.sort_values(["run_id", "evaluations", "iteration"], kind="stable")

    # CMA-ES advances by a population at a time.  Keep all prior observations
    # and the first one that reaches or passes the requested evaluation budget.
    # A run that never reaches the budget is retained in full.
    def cutoff_evaluation(run: pd.DataFrame) -> int:
        """Return the evaluation count at which to truncate the run."""
        reached = run.loc[run["evaluations"] >= budget, "evaluations"]
        return reached.iloc[0] if not reached.empty else run["evaluations"].iloc[-1]

    cutoffs = states.groupby("run_id", sort=False, group_keys=False).apply(cutoff_evaluation)
    states = states.loc[states["evaluations"] <= states["run_id"].map(cutoffs)].copy()
    metadata = states.drop_duplicates("run_id").set_index("run_id")[list(IDENTIFIER_COLUMNS)]

    run_lengths = states.groupby("run_id", sort=False).size()
    if (run_lengths < 2).any():
        bad_runs = ", ".join(run_lengths[run_lengths < 2].index[:5])
        raise ValueError(
            "tsfresh needs at least two observations per run; insufficient runs: " + bad_runs
        )

    return states[["run_id", "evaluations", *channels]], metadata


def impute_features(
    features: pd.DataFrame,
    selection_mask: pd.Series,
    output_dir: Path,
    output_suffix: str,
) -> pd.DataFrame:
    """Fit and save imputation statistics using the training-instance mask.

    The statistics contain the finite minimum, maximum and median for every
    extracted feature. Apply them to all training and test rows and return
    the imputed feature matrix. Interpolation evaluation reuses the saved CSV.
    """
    stats_path = output_dir / "imputation" / f"imputation{output_suffix}.csv"
    statistics = fit_imputation(features.loc[selection_mask])
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    statistics.to_csv(stats_path)
    return apply_imputation(features, statistics)


def select_features(
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    selection_mask: pd.Series,
    threshold: float,
    n_jobs: int,
    random_state: int,
) -> tuple[pd.Index, pd.Series]:
    """Select tsfresh features using a Random Forest trained on function IDs.

    Fit the classifier on the rows identified by selection_mask. Sort all
    feature importances in descending order and retain features with importance
    strictly above the threshold.

    Return the selected feature names and the importances of all features.
    """
    classifier = RandomForestClassifier(
        n_jobs=n_jobs,
        class_weight="balanced",
        max_depth=5,
        random_state=random_state,
    )
    classifier.fit(features.loc[selection_mask], metadata.loc[selection_mask, "fid"])
    importances = pd.Series(
        classifier.feature_importances_, index=features.columns, name="importance"
    ).sort_values(ascending=False)
    selected_names = importances.index[importances > threshold]

    return selected_names, importances


def save_selected_features(
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    selected_names: pd.Index,
    importances: pd.Series,
    output_dir: Path,
    output_suffix: str,
) -> None:
    """Save the feature-selection outputs for the requested dimension and budget.

    Write the importances of all features, the names and importances of the
    selected features, and a matrix containing selected features for every
    run with (fid, iid, rep) identifiers. The selector loads the matrix, and
    interpolation evaluation loads the selected feature names.
    """
    importances_dir = output_dir / "feature_importances"
    selected_features_dir = output_dir / "selected_features"
    feature_matrices_dir = output_dir / "feature_matrices"
    for directory in (importances_dir, selected_features_dir, feature_matrices_dir):
        directory.mkdir(parents=True, exist_ok=True)
    importances.rename_axis("feature").reset_index().to_csv(
        importances_dir / f"feature_importances{output_suffix}.csv", index=False
    )
    pd.DataFrame(
        {
            "feature": selected_names,
            "importance": importances.reindex(selected_names).to_numpy(),
        }
    ).to_csv(
        selected_features_dir / f"selected_features{output_suffix}.csv",
        index=False,
    )
    selected = features.loc[:, selected_names].copy()
    for column in reversed(IDENTIFIER_COLUMNS):
        selected.insert(0, column, metadata[column].to_numpy())
    selected.to_csv(
        feature_matrices_dir / f"selected_feature_matrix{output_suffix}.csv", index=False
    )


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse the configuration for feature extraction and selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dimension",
        type=int,
        default=40,
        help="Problem dimension used to choose the default input and output paths.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        required=True,
        help="Include states through the first observation with evaluations >= this value.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--feature-order-file",
        type=Path,
        help="CSV containing the original feature column order in its 'feature' column.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=2e-3,
        help="Keep Random-Forest importances strictly above this value.",
    )
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--selection-iids",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="IIDs used to fit the feature-selection Random Forest (default: 1 2 3 4 5).",
    )
    parser.add_argument(
        "--save-series",
        action="store_true",
        help="Save the budget-truncated table passed to tsfresh as truncated_series.csv.",
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        default=list(DEFAULT_CHANNELS),
        help="State columns for tsfresh extraction (default: the 10-vector).",
    )
    return parser.parse_args()


def main() -> None:
    """Extract, impute, select and save the internal-state features for one budget."""
    args = parse_args()
    if args.budget <= 0:
        raise ValueError("--budget must be positive")

    input_csv, output_dir, output_suffix = resolve_paths(
        args.dimension, args.budget, args.output_dir
    )
    states = pd.read_csv(input_csv)
    series, metadata = prepare_time_series(states, args.budget, args.channels)

    if args.save_series:
        series_dir = output_dir / "truncated_series"
        series_dir.mkdir(parents=True, exist_ok=True)
        series.to_csv(series_dir / f"truncated_series{output_suffix}.csv", index=False)
        metadata.reset_index().to_csv(
            series_dir / f"series_metadata{output_suffix}.csv", index=False
        )

    features = extract_features(
        series,
        column_id="run_id",
        column_sort="evaluations",
        n_jobs=args.n_jobs,
    )
    # Parallel tsfresh extraction can return features in a different column order.
    # Restore the historical order when reproducing an experiment, since the
    # Random Forest's feature selection depends on column order even with a fixed seed.
    if args.feature_order_file is not None:
        feature_order = pd.Index(pd.read_csv(args.feature_order_file)["feature"])
        if not feature_order.is_unique or not features.columns.is_unique:
            raise ValueError("Feature column names must be unique")
        missing = feature_order.difference(features.columns)
        unexpected = features.columns.difference(feature_order)
        if not missing.empty or not unexpected.empty:
            raise ValueError(
                f"Feature order file does not match extracted features. "
                f"Missing: {missing[:5].tolist()}, unexpected: {unexpected[:5].tolist()}"
            )
        features = features.loc[:, feature_order]

    invalid = ~np.isfinite(features)
    print(f"Values needing imputation: {invalid.sum().sum()}")
    print(f"Features affected: {invalid.any(axis=0).sum()}")

    metadata = metadata.loc[features.index]
    selection_mask = metadata["iid"].isin(args.selection_iids)
    if not selection_mask.any():
        raise ValueError("None of the requested selection IIDs are present")

    features = impute_features(
        features, selection_mask, output_dir, output_suffix
    )
    selected_names, importances = select_features(
        features,
        metadata,
        selection_mask,
        args.threshold,
        args.n_jobs,
        args.random_state,
    )
    save_selected_features(
        features,
        metadata,
        selected_names,
        importances,
        output_dir,
        output_suffix,
    )
    print(f"Selected {len(selected_names)} features; wrote results to {output_dir}")


if __name__ == "__main__":
    main()
