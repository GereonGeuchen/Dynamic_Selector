"""
This file contains the code for the dynamic selector.
"""

import argparse
import joblib
import pandas as pd
import os

from asf.predictors import RandomForestClassifierWrapper, RandomForestRegressorWrapper
from asf.selectors import PerformanceModel
from ConfigSpace import ConfigurationSpace
from functools import partial
from sklearn.preprocessing import MinMaxScaler

# -----------------------------------------------------------------------------
# Experiment configuration
# -----------------------------------------------------------------------------


# Fixed experimental settings.
TOTAL_BUDGET = 1000
BUDGET_STEP = 50
SWITCHING_BUDGETS = [BUDGET_STEP * i for i in range(1, TOTAL_BUDGET // BUDGET_STEP + 1)]
TRAINING_SWITCHING_BUDGETS = [budget for budget in SWITCHING_BUDGETS if budget != TOTAL_BUDGET]
LOOKAHEAD_TARGET_PREFIX = "t_"
MAX_LOOKAHEAD_COUNT = TOTAL_BUDGET // BUDGET_STEP

TRAIN_IIDS = [1, 2, 3, 4, 5]
TEST_IIDS = [6, 7]

NO_SWITCH_ALGORITHM = "Non-elitist"
# A1 is the continuation/no-switch algorithm.  An A2 choice is made only
# after the switching model has decided to switch, so A1 must not appear in
# selection-model targets.
A2_ALGORITHMS = ["Elitist", "PSO", "DE", "BFGS", "MLSL"]

KEY_COLS = ["fid", "iid", "rep"]
META_COLS = ["fid", "iid", "rep", "high_level_category"]

FEATURE_STUDIES = {"ela", "ela_internal_state", "internal_state"}


def validate_feature_study(feature_study: str) -> str:
    """Validate and return one of the supported predictor-source studies."""
    if feature_study not in FEATURE_STUDIES:
        raise ValueError(
            f"Unknown feature study {feature_study!r}; expected one of "
            f"{sorted(FEATURE_STUDIES)}."
        )
    return feature_study


def configure_experiment(dimension: int = 40, metric: str = "regret") -> None:
    """Configure the dimension and metric used by all path and column helpers."""
    if dimension <= 0:
        raise ValueError("dimension must be positive")

    global DIM, METRIC, METRIC_COLUMN, ACTUAL_METRIC_COLUMN
    global PREDICTED_METRIC_COLUMN, VBS_METRIC_COLUMN
    DIM = dimension
    METRIC = metric
    METRIC_COLUMN = f"achieved_{METRIC}"
    ACTUAL_METRIC_COLUMN = f"actual_{METRIC}"
    PREDICTED_METRIC_COLUMN = f"predicted_{METRIC}"
    VBS_METRIC_COLUMN = f"vbs_{METRIC}"


configure_experiment()


# -----------------------------------------------------------------------------
# Paths and folder structure
# -----------------------------------------------------------------------------
# D = problem dimension, B = switching budget, L = lookahead count.
# Metrics are regret or auc. Studies are ela, internal_state or ela_internal_state.
#
# data/dim_<D>/
#   run_data/                         Raw outputs from data collection
#     achieved_<metric>s/
#       achieved_<metric>s_<algorithm>_B<B>_<D>D.csv
#     ela_features/<algorithm>_B<B>_<D>D/ELA_features.csv
#   training_data/
#     internal_state_features/feature_matrices/selected_feature_matrix_B<B>.csv
#     <metric>/<study>/               Prepared training data
#       selection_model_training_data/selection_model_training_data_budget_<B>.csv
#       lookahead_model_training_data/lookahead_model_training_data_budget_<B>.csv
#       switching_model_training_data/switching_model_training_data_budget_<B>.csv
#       crossvalidated_predictions.csv
#       optimal_budgets.csv
#
# models/dim_<D>/<metric>/<study>/budget_<B>/
#   selection_model.joblib
#   lookahead_models.joblib
#   feature_scaler.joblib
#   feature_columns.joblib
#   switching_models/lookahead_<L>/switching_model.joblib
#
# results/dim_<D>/<metric>/<study>/lookahead_<L>/selector_results.csv
#
# Raw data are shared across feature studies. Derived training tables, trained
# models and evaluation results are scoped by dimension, metric and feature study.

SELECTION_TRAINING_DATA_FOLDER = "selection_model_training_data"
SWITCHING_TRAINING_DATA_FOLDER = "switching_model_training_data"
LOOKAHEAD_TRAINING_DATA_FOLDER = "lookahead_model_training_data"
SWITCHING_MODELS_FOLDER = "switching_models"


def metric_scoped_path(base_path: str) -> str:
    """Return a metric-specific subdirectory under a base path, e.g. ./data/regret."""
    normalized = os.path.normpath(base_path)
    if os.path.basename(normalized) == METRIC:
        return normalized
    return os.path.join(base_path, METRIC)


def study_scoped_path(base_path: str, feature_study: str) -> str:
    """Return a study-specific path below a metric-scoped artifact directory."""
    feature_study = validate_feature_study(feature_study)
    normalized = os.path.normpath(base_path)
    if os.path.basename(normalized) == feature_study:
        return normalized
    return os.path.join(normalized, feature_study)


def dimension_directory_name() -> str:
    """Return the dimension-specific directory name, such as dim_40."""
    return f"dim_{DIM}"


def result_directory_name() -> str:
    """Return the dimension-specific directory name used for results."""
    return dimension_directory_name()


def dimension_scoped_path(base_path: str) -> str:
    """Return the dimension-specific experiment directory."""
    dimension_directory = dimension_directory_name()
    normalized = os.path.normpath(base_path)
    if os.path.basename(normalized) == dimension_directory:
        return normalized
    return os.path.join(base_path, dimension_directory)


def run_data_path(base_path: str) -> str:
    """Return the directory holding raw experiment outputs for one dataset."""
    normalized = os.path.normpath(base_path)
    if os.path.basename(normalized) == "run_data":
        return normalized
    return os.path.join(base_path, "run_data")


def training_data_path(base_path: str) -> str:
    """Return the directory holding derived training tables for one dataset."""
    normalized = os.path.normpath(base_path)
    if os.path.basename(normalized) == "training_data":
        return normalized
    return os.path.join(base_path, "training_data")


def training_metric_path_from_run_data(run_data_directory: str) -> str:
    """Return the metric-specific training-data path paired with run data."""
    normalized = os.path.normpath(run_data_directory)
    dataset_path = (
        os.path.dirname(normalized)
        if os.path.basename(normalized) == "run_data"
        else normalized
    )
    return metric_scoped_path(training_data_path(dataset_path))


def internal_state_feature_matrix_path(run_data_directory: str, budget: int) -> str:
    """Return the selected tsfresh matrix for one A1 budget."""
    normalized = os.path.normpath(run_data_directory)
    dataset_path = (
        os.path.dirname(normalized)
        if os.path.basename(normalized) == "run_data"
        else normalized
    )
    return os.path.join(
        training_data_path(dataset_path),
        "internal_state_features",
        "feature_matrices",
        f"selected_feature_matrix_B{budget}.csv",
    )

# Path helpers encode the file naming convention created by data_collection.py.
def achieved_metric_path(data_path: str, algorithm: str, budget: int) -> str:
    return os.path.join(
        data_path,
        f"achieved_{METRIC}s/achieved_{METRIC}s_{algorithm}_B{budget}_{DIM}D.csv",
    )


def ela_features_path(data_path: str, algorithm: str, budget: int) -> str:
    return os.path.join(data_path, f"ela_features/{algorithm}_B{budget}_{DIM}D/ELA_features.csv")


def selection_training_data_path(data_path: str, budget: int, feature_study: str = "ela") -> str:
    return os.path.join(
        study_scoped_path(data_path, feature_study),
        SELECTION_TRAINING_DATA_FOLDER,
        f"selection_model_training_data_budget_{budget}.csv",
    )


def switching_training_data_path(data_path: str, budget: int, feature_study: str = "ela") -> str:
    return os.path.join(
        study_scoped_path(data_path, feature_study),
        SWITCHING_TRAINING_DATA_FOLDER,
        f"switching_model_training_data_budget_{budget}.csv",
    )


def lookahead_training_data_path(data_path: str, budget: int, feature_study: str = "ela") -> str:
    return os.path.join(
        study_scoped_path(data_path, feature_study),
        LOOKAHEAD_TRAINING_DATA_FOLDER,
        f"lookahead_model_training_data_budget_{budget}.csv",
    )


def experiment_training_data_path(dataset_path: str, feature_study: str) -> str:
    return study_scoped_path(metric_scoped_path(training_data_path(dataset_path)), feature_study)


def experiment_model_path(base_path: str, feature_study: str) -> str:
    return study_scoped_path(metric_scoped_path(dimension_scoped_path(base_path)), feature_study)


def experiment_results_path(base_path: str, feature_study: str) -> str:
    return study_scoped_path(
        metric_scoped_path(os.path.join(base_path, result_directory_name())),
        feature_study,
    )


def crossvalidation_input_paths(
    data_output_path: str,
    no_switch_metric_path: str | None,
) -> tuple[str, str]:
    """Resolve the raw data directory and no-switch metric CSV for cross-validation."""
    if no_switch_metric_path is None:
        raw_data_path = data_output_path
        if os.path.basename(os.path.normpath(raw_data_path)) == METRIC:
            raw_data_path = os.path.dirname(os.path.normpath(raw_data_path))
        no_switch_metric_path = achieved_metric_path(raw_data_path, NO_SWITCH_ALGORITHM, TOTAL_BUDGET)
    else:
        raw_data_path = os.path.dirname(os.path.dirname(no_switch_metric_path))
    return raw_data_path, no_switch_metric_path


def crossvalidated_predictions_path(data_path: str, feature_study: str) -> str:
    return os.path.join(
        study_scoped_path(data_path, feature_study), "crossvalidated_predictions.csv"
    )


def optimal_budgets_path(data_path: str, feature_study: str) -> str:
    return os.path.join(study_scoped_path(data_path, feature_study), "optimal_budgets.csv")


def budget_model_path(model_path: str, budget: int) -> str:
    return os.path.join(model_path, f"budget_{budget}")


def model_file_path(model_path: str, budget: int, model_name: str) -> str:
    return os.path.join(budget_model_path(model_path, budget), f"{model_name}.joblib")


def switching_models_path(model_path: str, budget: int) -> str:
    return os.path.join(budget_model_path(model_path, budget), SWITCHING_MODELS_FOLDER)


def switching_model_variant_path(model_path: str, budget: int, lookahead_count: int) -> str:
    """Return the folder for one switch-model lookahead ablation variant."""
    return os.path.join(switching_models_path(model_path, budget), f"lookahead_{lookahead_count}")


def switching_model_file_path(model_path: str, budget: int, lookahead_count: int) -> str:
    return os.path.join(
        switching_model_variant_path(model_path, budget, lookahead_count),
        "switching_model.joblib",
    )


def selector_results_path(results_path: str, lookahead_count: int) -> str:
    return os.path.join(results_path, f"lookahead_{lookahead_count}", "selector_results.csv")


# -----------------------------------------------------------------------------
# Performance metrics
# -----------------------------------------------------------------------------


def is_no_switch_algorithm(algorithm: str) -> bool:
    return algorithm == NO_SWITCH_ALGORITHM


def switch_budget_for_algorithm(algorithm: str, switch_budget: int) -> int:
    # The no-switch baseline is stored at the total budget, not at every candidate switch budget.
    if is_no_switch_algorithm(algorithm):
        return TOTAL_BUDGET
    return switch_budget


def get_metric_value(
    metrics: pd.DataFrame,
    fid: int,
    iid: int,
    rep: int,
    algorithm: str,
    switch_budget: int,
):
    """Return the achieved metric for one run and algorithm.

    Accept a metric table or an indexed Series from metric_lookup(). The
    no-switch algorithm uses its outcome at TOTAL_BUDGET.
    """
    metric_budget = switch_budget_for_algorithm(algorithm, switch_budget)
    if isinstance(metrics, pd.Series):
        return metrics.loc[(fid, iid, rep, metric_budget, algorithm)]
    return metrics[
        (metrics["fid"] == fid) &
        (metrics["iid"] == iid) &
        (metrics["rep"] == rep) &
        (metrics["a1_budget"] == metric_budget) &
        (metrics["algname"] == algorithm)
    ][METRIC_COLUMN].values[0]


def metric_lookup(metrics: pd.DataFrame) -> pd.Series:
    """Index metrics once for fast repeated single-run evaluation lookups."""
    return metrics.set_index(
        [*KEY_COLS, "a1_budget", "algname"], verify_integrity=True
    )[METRIC_COLUMN]


def vbs_metric(metrics: pd.DataFrame | pd.Series, fid: int, iid: int, rep: int):
    """Return the virtual-best metric for one run from a table or lookup."""
    if isinstance(metrics, pd.Series):
        return metrics.xs((fid, iid, rep), level=KEY_COLS).min()
    return metrics[
        (metrics["fid"] == fid) &
        (metrics["iid"] == iid) &
        (metrics["rep"] == rep)
    ][METRIC_COLUMN].min()

# -----------------------------------------------------------------------------
# Feature handling
# -----------------------------------------------------------------------------


def selection_feature_cols(data: pd.DataFrame) -> list[str]:
    return [col for col in data.columns if col not in META_COLS + A2_ALGORITHMS]


def lookahead_feature_cols(data: pd.DataFrame) -> list[str]:
    return [
        col for col in data.columns
        if col not in META_COLS and not col.startswith(LOOKAHEAD_TARGET_PREFIX)
    ]


def lookahead_target_cols(data: pd.DataFrame) -> list[str]:
    return [col for col in data.columns if col.startswith(LOOKAHEAD_TARGET_PREFIX)]


def switching_feature_cols(data: pd.DataFrame) -> list[str]:
    return [col for col in data.columns if col not in META_COLS + ["optimal_budget"]]


def sorted_lookahead_cols(data: pd.DataFrame) -> list[str]:
    """Return lookahead columns in their temporal order (t_0, t_1, ...)."""
    return sorted(
        (col for col in data.columns if col.startswith(LOOKAHEAD_TARGET_PREFIX)),
        key=lambda col: int(col.removeprefix(LOOKAHEAD_TARGET_PREFIX)),
    )


def drop_all_nan_ela_columns(ela_features: pd.DataFrame) -> pd.DataFrame:
    """Remove ELA columns that are entirely missing in the dataframe."""
    return ela_features.dropna(axis=1, how="all")


def load_predictor_features(
    run_data_directory: str, budget: int, feature_study: str
) -> pd.DataFrame:
    """Load A1 predictor features for one budget and feature study.

    The supported studies use ELA features, internal-state features, or both.
    The combined study joins the two tables on (fid, iid, rep). Internal-state
    feature columns are prefixed with is__.
    """
    feature_study = validate_feature_study(feature_study)
    sources: list[pd.DataFrame] = []

    if feature_study in {"ela", "ela_internal_state"}:
        ela = pd.read_csv(
            ela_features_path(run_data_directory, NO_SWITCH_ALGORITHM, TOTAL_BUDGET)
        )
        ela = ela[ela["ela_budget"] == budget].copy()
        ela = ela.drop(
            columns=[
                column for column in ("a1_budget", "ela_budget", "a2_algorithm", "high_level_category")
                if column in ela.columns
            ]
        )
        ela = drop_all_nan_ela_columns(ela)
        sources.append(ela)

    if feature_study in {"internal_state", "ela_internal_state"}:
        matrix_path = internal_state_feature_matrix_path(run_data_directory, budget)
        if not os.path.exists(matrix_path):
            raise FileNotFoundError(
                f"Internal-state feature matrix for budget {budget} was not found: "
                f"{matrix_path}"
            )
        internal_state = pd.read_csv(matrix_path)
        missing_keys = set(KEY_COLS) - set(internal_state.columns)
        if missing_keys:
            raise ValueError(
                f"Internal-state feature matrix {matrix_path} is missing keys: "
                f"{sorted(missing_keys)}"
            )
        internal_state = internal_state.drop(columns=["budget"], errors="ignore")
        internal_state = internal_state.rename(
            columns={
                column: f"is__{column}"
                for column in internal_state.columns
                if column not in KEY_COLS
            }
        )
        sources.append(internal_state)

    if len(sources) == 1:
        return sources[0]
    return sources[0].merge(sources[1], on=KEY_COLS, how="inner", validate="one_to_one")


def clip_features_to_training_range(
    features: pd.DataFrame, scaler: MinMaxScaler,
) -> pd.DataFrame:
    """Clip evaluation predictors to the fitted scaler's finite training range.

    This turns ``-inf`` and ``+inf`` into the corresponding training bound and
    prevents extrapolation beyond the standard-BBOB feature domain.
    """
    if len(features.columns) != len(scaler.data_min_):
        raise ValueError("Feature columns do not match the fitted scaler")
    lower = pd.Series(scaler.data_min_, index=features.columns)
    upper = pd.Series(scaler.data_max_, index=features.columns)
    return features.clip(lower=lower, upper=upper, axis="columns")

# -----------------------------------------------------------------------------
# Model helpers
# -----------------------------------------------------------------------------


def make_default_performance_model():
    """Create an ASF performance model backed by random forest regressors.

    Each regressor uses random_state=42 and n_jobs=8.
    """

    return PerformanceModel(
        model_class=partial(
            RandomForestRegressorWrapper,
            init_params={"random_state": 42, "n_jobs": 8},
        ),
    )


def make_default_wrapper_model(wrapper_type: str = "RandomForestClassifierWrapper"):
    """Create a random forest classifier or regressor wrapper.

    The supported wrapper types are RandomForestClassifierWrapper and
    RandomForestRegressorWrapper. Both use random_state=42 and n_jobs=8.
    """
    if wrapper_type == "RandomForestClassifierWrapper":
        default_classifier = RandomForestClassifierWrapper(
            init_params={"random_state": 42, "n_jobs": 8}
        )
        return default_classifier
    else:
        default_regressor = RandomForestRegressorWrapper(
            init_params={"random_state": 42, "n_jobs": 8}
        )
        return default_regressor


def train_lookahead_models(lookahead_model_training_data: pd.DataFrame) -> dict:
    """Fit one random forest regressor per lookahead target and return them by target name."""
    # One regressor is trained per lookahead target t_0, t_1, ...
    feature_cols = lookahead_feature_cols(lookahead_model_training_data)
    X_train = lookahead_model_training_data[feature_cols].copy()

    lookahead_models = {}
    for target_col in lookahead_target_cols(lookahead_model_training_data):
        lookahead_model = make_default_wrapper_model(wrapper_type="RandomForestRegressorWrapper")
        lookahead_model.fit(X_train, lookahead_model_training_data[target_col])
        lookahead_models[target_col] = lookahead_model

    return lookahead_models


def add_lookahead_predictions(
    ela_features: pd.DataFrame,
    lookahead_models: dict,
    lookahead_count: int,
) -> pd.DataFrame:
    """Append predictions from the first lookahead_count models to a copy of the features.

    Model targets are ordered numerically as t_0, t_1, and so on.
    """
    # The switching model was trained on ELA features plus predicted future metric values.
    features_with_lookahead = ela_features.copy()
    target_cols = sorted(
        lookahead_models, key=lambda col: int(col.removeprefix(LOOKAHEAD_TARGET_PREFIX))
    )
    for target_col in target_cols[:lookahead_count]:
        lookahead_model = lookahead_models[target_col]
        features_with_lookahead[target_col] = lookahead_model.predict(ela_features)
    return features_with_lookahead

# -----------------------------------------------------------------------------
# Training data preparation
# -----------------------------------------------------------------------------


def normalise_selection_model_data(selection_model_data) -> tuple[pd.DataFrame, MinMaxScaler]:
    """Normalise the selection training table for a single budget.

    Scale A2 target metrics jointly per function to [1e-12, 1], and scale each
    predictor column across the training rows to [0, 1]. Return the normalised
    DataFrame and the fitted feature scaler for later evaluation.
    """

    algo_cols = A2_ALGORITHMS
    feature_cols = selection_feature_cols(selection_model_data)

    normalised_selection_model_data = selection_model_data.copy()

    # Normalise algo cols
    for _, group in normalised_selection_model_data.groupby("fid"):
        idx = group.index
        algo_matrix = normalised_selection_model_data.loc[idx, algo_cols].to_numpy()
        flat_vals = algo_matrix.flatten().reshape(-1, 1)

        scaler = MinMaxScaler(feature_range=(1e-12, 1))
        flat_scaled = scaler.fit_transform(flat_vals).flatten()
        normalised_selection_model_data.loc[idx, algo_cols] = flat_scaled.reshape(algo_matrix.shape)

    feature_scaler = MinMaxScaler()
    normalised_selection_model_data[feature_cols] = feature_scaler.fit_transform(
        normalised_selection_model_data[feature_cols]
    )

    return normalised_selection_model_data, feature_scaler


def create_selection_model_data(
    data_path: str,
    switching_budgets: list,
    store_data: bool = False,
    feature_study: str = "ela",
):
    """Build selection-model training tables for the candidate switching budgets.

    For each budget, join A1 predictor features from the requested feature study
    with achieved metrics for the A2 algorithms. Keep training instances and
    normalise features and targets. data_path points to the raw run_data folder.
    If store_data is True, save the tables in the metric- and study-specific
    training_data folder.

    Return the training DataFrames and fitted feature scalers, both keyed by
    switching budget.
    """
    feature_study = validate_feature_study(feature_study)
    selection_model_data = {}
    feature_scalers = {}
    for budget in switching_budgets:
        if budget == TOTAL_BUDGET:
            continue

        metrics = pd.concat(
            [
                *(pd.read_csv(achieved_metric_path(data_path, algo, budget)) for algo in A2_ALGORITHMS),
            ],
            ignore_index=True,
        )

        metrics_wide = (
            metrics
            .pivot(
                index=KEY_COLS,
                columns="algname",
                values=METRIC_COLUMN,
            )
            .rename_axis(columns=None)
            .reset_index()
        )

        predictor_features = load_predictor_features(data_path, budget, feature_study)
        selection_model_data_budget = predictor_features.merge(
            metrics_wide,
            on=KEY_COLS,
            how="inner",
            validate="one_to_one",
        )

        # Drop all rows in which iid is not in the training set
        selection_model_data_budget = selection_model_data_budget[
            selection_model_data_budget["iid"].isin(TRAIN_IIDS)
        ]

        # Drop all columns that are nan
        selection_model_data_budget = selection_model_data_budget.dropna(axis=1, how="all")

        selection_model_data[budget] = selection_model_data_budget

        selection_model_data[budget], feature_scalers[budget] = normalise_selection_model_data(
            selection_model_data_budget
        )

        if store_data:
            budget_output_path = selection_training_data_path(
                training_metric_path_from_run_data(data_path), budget, feature_study
            )
            output_path = os.path.dirname(budget_output_path)
            os.makedirs(output_path, exist_ok=True)
            selection_model_data[budget].to_csv(budget_output_path, index=False)
            print(f"Selection model training data for budget {budget} saved to {budget_output_path}")

    return selection_model_data, feature_scalers


def get_crossvalidated_predictions(
    selection_model_training_data: dict,
    store: bool = False,
    data_output_path: str = "./data",
    no_switch_metric_path: str | None = None,
    feature_study: str = "ela",
) -> pd.DataFrame:
    """Generate out-of-fold selection decisions for each switching budget.

    Use leave-one-instance-out cross-validation on the supplied per-budget
    training tables. For every run, record the selected algorithm and its raw
    achieved metric, and append the no-switch outcome at TOTAL_BUDGET.

    no_switch_metric_path supplies the baseline CSV and identifies the raw data
    folder. When omitted, the raw data folder is inferred from data_output_path.
    If store is True, write crossvalidated_predictions.csv to the requested
    feature-study directory under data_output_path.

    Return a DataFrame with run identifiers, budget, selected algorithm, and
    actual achieved metric.
    """
    raw_data_path, no_switch_metric_path = crossvalidation_input_paths(
        data_output_path, no_switch_metric_path
    )

    no_switch_metrics = pd.read_csv(no_switch_metric_path)

    # Only keep rows where iid is in the training set
    no_switch_metrics = no_switch_metrics[no_switch_metrics["iid"].isin(TRAIN_IIDS)]

    switching_budgets = sorted(selection_model_training_data.keys())

    # Selection-model targets are normalized independently per budget. Keep
    # that normalization for fitting, but use the original metric values when
    # comparing the selected outcomes across budgets.
    raw_metrics = pd.concat(
        [
            pd.read_csv(achieved_metric_path(raw_data_path, algo, budget))
            for algo in A2_ALGORITHMS
            for budget in switching_budgets
        ] + [no_switch_metrics],
        ignore_index=True,
    )

    algo_cols = A2_ALGORITHMS

    prediction_rows = []

    instances = sorted(
        selection_model_training_data[switching_budgets[0]]["iid"].unique()
    )

    for budget in switching_budgets:
        print(f"Processing budget {budget}...")
        data_budget = selection_model_training_data[budget].copy()

        feature_cols = selection_feature_cols(data_budget)

        for instance in instances:
            print(f"Processing instance {instance}...")
            cv_training_data = data_budget[data_budget["iid"] != instance]
            cv_test_data = data_budget[data_budget["iid"] == instance]

            train_keys = list(
                cv_training_data[KEY_COLS]
                .itertuples(index=False, name=None)
            )

            test_keys = list(
                cv_test_data[KEY_COLS]
                .itertuples(index=False, name=None)
            )

            X_train = cv_training_data[feature_cols].copy()
            y_train = cv_training_data[algo_cols].copy()
            X_test = cv_test_data[feature_cols].copy()

            X_train.index = train_keys
            y_train.index = train_keys
            X_test.index = test_keys

            selector = make_default_performance_model()
            selector.algorithms = algo_cols
            selector.fit(X_train, y_train)

            predictions = selector.predict(X_test)

            for (fid, iid, rep), [(algo, _)] in predictions.items():
                actual_value = get_metric_value(
                    raw_metrics, fid, iid, rep, algo, budget
                )

                prediction_rows.append({
                    "fid": fid,
                    "iid": iid,
                    "rep": rep,
                    "budget": budget,
                    "selected_algorithm": algo,
                    ACTUAL_METRIC_COLUMN: actual_value,
                })

    # Add the no-switch metric values for each instance as well
    for _, row in no_switch_metrics.iterrows():
        prediction_rows.append({
            "fid": row["fid"],
            "iid": row["iid"],
            "rep": row["rep"],
            "budget": TOTAL_BUDGET,  # We can use total budget to indicate no-switch
            "selected_algorithm": NO_SWITCH_ALGORITHM,
            ACTUAL_METRIC_COLUMN: row[METRIC_COLUMN],
        })

    res = pd.DataFrame(prediction_rows)

    res = res.sort_values(by=KEY_COLS + ["budget"]).reset_index(drop=True)

    if store:
        output_path = crossvalidated_predictions_path(data_output_path, feature_study)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        res.to_csv(output_path, index=False)
        print(f"Cross-validated predictions saved to {output_path}")

    return res


def find_optimal_budgets_per_run(
    crossvalidated_predictions: pd.DataFrame,
    tie_breaking_strategy: str = "highest_budget",
    store: bool = False,
    data_output_path: str = "./data",
    feature_study: str = "ela",
) -> dict:
    """Find the budget with the lowest actual metric for each (fid, iid, rep).

    Use cross-validated selection outcomes and the no-switch outcome. Resolve
    ties with highest_budget or lowest_budget. If store is True, write
    optimal_budgets.csv to the requested feature-study directory under
    data_output_path.

    Return a dictionary mapping each run identifier to its optimal budget.
    """

    optimal_budgets = {}

    for (fid, iid, rep), group in crossvalidated_predictions.groupby(KEY_COLS):
        min_metric = group[ACTUAL_METRIC_COLUMN].min()
        best_budgets = group[group[ACTUAL_METRIC_COLUMN] == min_metric]["budget"].tolist()

        if tie_breaking_strategy == "highest_budget":
            selected_budget = max(best_budgets)
        elif tie_breaking_strategy == "lowest_budget":
            selected_budget = min(best_budgets)
        else:
            raise ValueError(f"Invalid tie-breaking strategy: {tie_breaking_strategy}")

        optimal_budgets[(fid, iid, rep)] = selected_budget

    if store:
        output_path = optimal_budgets_path(data_output_path, feature_study)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        pd.DataFrame([
            {"fid": fid, "iid": iid, "rep": rep, "optimal_budget": budget}
            for (fid, iid, rep), budget in optimal_budgets.items()
        ]).to_csv(output_path, index=False)
        print(f"Optimal budgets saved to {output_path}")

    return optimal_budgets


def get_crossvalidated_lookahead_predictions(
    lookahead_model_training_data: pd.DataFrame,
) -> pd.DataFrame:
    """Generate out-of-fold lookahead predictions for one switching budget.

    Use leave-one-instance-out cross-validation to predict each lookahead target.
    Return a DataFrame with (fid, iid, rep) and predicted t_0, t_1, ... columns
    ordered numerically.
    """
    feature_cols = lookahead_feature_cols(lookahead_model_training_data)

    prediction_rows = []

    instances = sorted(lookahead_model_training_data["iid"].unique())

    for instance in instances:
        print(f"Processing instance {instance}...")
        cv_training_data = lookahead_model_training_data[
            lookahead_model_training_data["iid"] != instance
        ]
        cv_test_data = lookahead_model_training_data[
            lookahead_model_training_data["iid"] == instance
        ]

        train_keys = list(cv_training_data[KEY_COLS].itertuples(index=False, name=None))
        test_keys = list(cv_test_data[KEY_COLS].itertuples(index=False, name=None))

        X_train = cv_training_data[feature_cols].copy()
        y_train = cv_training_data[lookahead_target_cols(cv_training_data)].copy()
        X_test = cv_test_data[feature_cols].copy()

        X_train.index = train_keys
        y_train.index = train_keys
        X_test.index = test_keys

        for t_col in y_train.columns:
            selector = make_default_wrapper_model(wrapper_type="RandomForestRegressorWrapper")
            selector.fit(X_train, y_train[t_col])

            predictions = selector.predict(X_test)

            for (fid, iid, rep), pred in zip(X_test.index, predictions):
                prediction_rows.append({
                    "fid": fid,
                    "iid": iid,
                    "rep": rep,
                    "t_col": t_col,
                    PREDICTED_METRIC_COLUMN: pred,
                })

    # Pivot the predictions to have one column per t_col
    res = (
        pd.DataFrame(prediction_rows)
        .pivot(
            index=KEY_COLS,
            columns="t_col",
            values=PREDICTED_METRIC_COLUMN,
        )
        .reset_index()
    )

    res.columns.name = None

    # Sort t_0, t_1, ..., t_19 numerically
    t_cols = sorted(
        [col for col in res.columns if col.startswith(LOOKAHEAD_TARGET_PREFIX)],
        key=lambda x: int(x.split("_")[1]),
    )

    # Reorder the columns to have KEY_COLS first, then t_0, t_1, ..., t_19

    res = res[KEY_COLS + t_cols]

    res = res.sort_values(by=KEY_COLS).reset_index(drop=True)

    return res


def create_switch_model_data(
    selection_model_training_data: dict[int, pd.DataFrame],
    lookahead_model_training_data: dict[int, pd.DataFrame],
    tie_breaking_strategy: str = "highest_budget",
    store_final_data: bool = True,
    data_output_path: str = "./data",
    store_crossvalidated_predictions: bool = True,
    store_optimal_budgets: bool = True,
    no_switch_metric_path: str | None = None,
    feature_study: str = "ela",
) -> pd.DataFrame:
    """Build switching-model training tables from selection and lookahead outcomes.

    Use leave-one-instance-out selection predictions to find the optimal budget
    for each run, with ties resolved by tie_breaking_strategy. For each candidate
    budget, combine the corresponding predictor features with out-of-fold
    lookahead predictions. The Boolean optimal_budget target indicates whether
    the optimal switching budget has been reached or passed.

    no_switch_metric_path identifies the raw baseline CSV. The three store flags
    control whether to save the final training tables, cross-validated selection
    predictions and optimal budgets to the requested feature-study directory
    under data_output_path.

    Return the switching-model training DataFrames keyed by budget.
    """
    switching_model_training_data = {}

    switching_budgets = sorted(selection_model_training_data.keys())

    # Recompute rather than silently reusing a potentially stale table. When
    # stored, to_csv replaces the previous cross-validation output.
    crossvalidated_predictions = get_crossvalidated_predictions(
        selection_model_training_data,
        store=store_crossvalidated_predictions,
        data_output_path=data_output_path,
        no_switch_metric_path=no_switch_metric_path,
        feature_study=feature_study,
    )

    optimal_budgets_per_run = find_optimal_budgets_per_run(
        crossvalidated_predictions,
        tie_breaking_strategy=tie_breaking_strategy,
        store=store_optimal_budgets,
        data_output_path=data_output_path,
        feature_study=feature_study,
    )

    for switching_budget in switching_budgets:
        switching_model_training_data[switching_budget] = (
            selection_model_training_data[switching_budget].copy()
        )

        # Remove algo columns
        algo_cols = A2_ALGORITHMS
        switching_model_training_data[switching_budget] = switching_model_training_data[
            switching_budget
        ].drop(columns=algo_cols)

        print(f"Getting cross-validated lookahead predictions for budget {switching_budget}...")
        lookahead_predictions = get_crossvalidated_lookahead_predictions(
            lookahead_model_training_data[switching_budget]
        )

        switching_model_training_data[switching_budget] = switching_model_training_data[
            switching_budget
        ].merge(
            lookahead_predictions,
            on=KEY_COLS,
            how="left"
        )

        # Add optimal budget column. Entry is true iff the optimal budget for that
        # (fid, iid, rep) less or equal the current switching_budget
        switching_model_training_data[switching_budget]["optimal_budget"] = (
            switching_model_training_data[switching_budget].apply(
                lambda row: (
                    optimal_budgets_per_run[(row["fid"], row["iid"], row["rep"])]
                    <= switching_budget
                ),
                axis=1
            )
        )

    if store_final_data:
        output_path = os.path.dirname(
            switching_training_data_path(
                data_output_path, next(iter(switching_model_training_data)), feature_study
            )
        )
        os.makedirs(output_path, exist_ok=True)

        for budget, df in switching_model_training_data.items():
            budget_output_path = switching_training_data_path(data_output_path, budget, feature_study)
            df.to_csv(budget_output_path, index=False)
            print(f"Switching model training data for budget {budget} saved to {budget_output_path}")

    return switching_model_training_data


def create_lookahead_model_data(
    selection_model_training_data: dict[int, pd.DataFrame],
    normalize_lookahead_performances: bool = True,
    store_final_data: bool = True,
    data_output_path: str = "./data",
    feature_study: str = "ela",
) -> dict[int, pd.DataFrame]:
    """Build lookahead-model training tables from achieved performance metrics.

    For each switching budget, reuse the predictor features from the selection
    training table and attach targets t_0, t_1, ... for the current and remaining
    budgets. Each target is the best A2 outcome at that budget, with the terminal
    target being the A1 no-switch outcome at TOTAL_BUDGET.

    If normalize_lookahead_performances is True, scale targets jointly per
    function to [1e-12, 1]. data_output_path points to the raw run_data folder.
    If store_final_data is True, save the tables in the metric- and study-specific
    training_data folder.

    Return the lookahead training DataFrames keyed by switching budget.
    """
    lookahead_model_training_data = {}

    switching_budgets = SWITCHING_BUDGETS

    metrics_across_budget_and_algos = pd.concat(
        [
            pd.read_csv(achieved_metric_path(data_output_path, algo, budget))
            for algo in A2_ALGORITHMS
            for budget in switching_budgets if budget != TOTAL_BUDGET
        ],
        ignore_index=True,
    )

    metrics_no_switch = pd.read_csv(
        achieved_metric_path(data_output_path, NO_SWITCH_ALGORITHM, TOTAL_BUDGET)
    )

    metrics_across_budget_and_algos = pd.concat(
        [metrics_across_budget_and_algos, metrics_no_switch],
        ignore_index=True,
    )

    # Before budget 1000, take the best A2 outcome at that switch point.  At
    # budget 1000 the only row is A1's no-switch outcome, which is therefore
    # the terminal lookahead target and is not propagated to earlier budgets.
    metrics_across_budget_and_algos = metrics_across_budget_and_algos.groupby(
        KEY_COLS + ["a1_budget"], as_index=False
    )[METRIC_COLUMN].min()

    # Only keep rows where iid is in the training set
    metrics_across_budget_and_algos = metrics_across_budget_and_algos[
        metrics_across_budget_and_algos["iid"].isin(TRAIN_IIDS)
    ]

    # Now create the data for the lookahead models
    for budget in switching_budgets:
        if budget == TOTAL_BUDGET:
            continue
        selection_model_data_budget = selection_model_training_data[budget].copy()
        # Remove algo columns
        algo_cols = A2_ALGORITHMS
        selection_model_data_budget = selection_model_data_budget.drop(columns=algo_cols)
        # Now attach columns t_0,...,t_((1000-budget)/50) with the achieved metric values for each budget
        lookahead_budgets = list(range(budget, TOTAL_BUDGET + 1, BUDGET_STEP))
        lookahead_performances = metrics_across_budget_and_algos[
            (metrics_across_budget_and_algos["a1_budget"].isin(lookahead_budgets))
        ]

        # Pivot the lookahead performances to have one column per budget
        lookahead_performances_pivoted = lookahead_performances.pivot(
            index=KEY_COLS,
            columns="a1_budget",
            values=METRIC_COLUMN
        )

        # Rename the columns to t_0,...,t_((1000-budget)/50)
        lookahead_performances_pivoted.columns = [
            f"t_{i}" for i in range(len(lookahead_performances_pivoted.columns))
        ]

        # Merge the lookahead performances with the selection model data
        lookahead_model_data_budget = selection_model_data_budget.merge(
            lookahead_performances_pivoted,
            on=KEY_COLS,
            how="left"
        )

        if normalize_lookahead_performances:
            # Just like the normalization of the selection model data, we normalize
            # the lookahead performances per function, across all lookahead budgets
            for _, group in lookahead_model_data_budget.groupby("fid"):
                idx = group.index
                lookahead_matrix = lookahead_model_data_budget.loc[
                    idx, [f"t_{i}" for i in range(len(lookahead_budgets))]
                ].to_numpy()
                flat_vals = lookahead_matrix.flatten().reshape(-1, 1)

                scaler = MinMaxScaler(feature_range=(1e-12, 1))
                flat_scaled = scaler.fit_transform(flat_vals).flatten()
                lookahead_model_data_budget.loc[
                    idx, [f"t_{i}" for i in range(len(lookahead_budgets))]
                ] = flat_scaled.reshape(lookahead_matrix.shape)

        lookahead_model_training_data[budget] = lookahead_model_data_budget

        if store_final_data:
            output_path = os.path.dirname(
                lookahead_training_data_path(
                    training_metric_path_from_run_data(data_output_path), budget, feature_study
                )
            )
            os.makedirs(output_path, exist_ok=True)
            budget_output_path = lookahead_training_data_path(
                training_metric_path_from_run_data(data_output_path), budget, feature_study
            )
            lookahead_model_training_data[budget].to_csv(budget_output_path, index=False)
            print(f"Lookahead model training data for budget {budget} saved to {budget_output_path}")

    return lookahead_model_training_data


# Builds switching-model training data, reusing stored selection and lookahead
# tables when available and rebuilding/storing any missing intermediate tables.
def build_training_data(data_path: str, feature_study: str = "ela") -> None:
    """Prepare the selection, lookahead and switching training tables on disk.

    Reuse cached selection and lookahead tables when available, rebuild missing
    tables and recompute the switching training data. data_path is the base data
    folder, and feature_study determines the predictors and output directory.
    """
    feature_study = validate_feature_study(feature_study)
    dataset_path = dimension_scoped_path(data_path)
    raw_data_path = run_data_path(dataset_path)
    data_path = experiment_training_data_path(dataset_path, feature_study)
    selection_model_training_data = {}
    lookahead_model_training_data = {}

    missing_selection_files = []
    missing_lookahead_files = []

    for budget in TRAINING_SWITCHING_BUDGETS:
        selection_path = selection_training_data_path(data_path, budget, feature_study)
        lookahead_path = lookahead_training_data_path(data_path, budget, feature_study)

        if not os.path.exists(selection_path):
            missing_selection_files.append(selection_path)
        if not os.path.exists(lookahead_path):
            missing_lookahead_files.append(lookahead_path)

    if missing_selection_files:
        print("Selection training data missing for one or more budgets. Rebuilding selection tables...")
        selection_model_training_data, _ = create_selection_model_data(
            data_path=raw_data_path,
            switching_budgets=SWITCHING_BUDGETS,
            store_data=True,
            feature_study=feature_study,
        )
    else:
        for budget in TRAINING_SWITCHING_BUDGETS:
            selection_model_training_data[budget] = pd.read_csv(
                selection_training_data_path(data_path, budget, feature_study)
            )

    if missing_lookahead_files:
        print("Lookahead training data missing for one or more budgets. Rebuilding lookahead tables...")
        lookahead_model_training_data = create_lookahead_model_data(
            selection_model_training_data,
            normalize_lookahead_performances=True,
            store_final_data=True,
            data_output_path=raw_data_path,
            feature_study=feature_study,
        )
    else:
        for budget in TRAINING_SWITCHING_BUDGETS:
            lookahead_model_training_data[budget] = pd.read_csv(
                lookahead_training_data_path(data_path, budget, feature_study)
            )

    create_switch_model_data(
        selection_model_training_data,
        lookahead_model_training_data,
        data_output_path=data_path,
        no_switch_metric_path=achieved_metric_path(raw_data_path, NO_SWITCH_ALGORITHM, TOTAL_BUDGET),
        feature_study=feature_study,
    )

# -----------------------------------------------------------------------------
# Dynamic selector
# -----------------------------------------------------------------------------


class DynamicSelector:
    """Train, load and evaluate the budget-dependent dynamic algorithm selector."""
    def __init__(
        self,
        switching_budgets: list = SWITCHING_BUDGETS,
        data_path: str = "./data",
        results_path: str = "./results",
        model_path: str = "./models",
        load_models: bool = False,
        feature_study: str = "ela",
        lookahead_count: int | None = None,
    ):
        """Initialise the selector for one dimension, metric and feature study.

        switching_budgets defines the candidate budgets, including TOTAL_BUDGET for
        the no-switch outcome. data_path, model_path and results_path identify the
        base directories for the experiment. feature_study selects ELA features,
        internal-state features, or their combination.

        If load_models is True, load the saved models and preprocessing artifacts.
        An optional lookahead_count limits loading to that switching-model variant.
        By default, all lookahead variants are loaded.
        """
        self.feature_study = validate_feature_study(feature_study)
        self.results_path = experiment_results_path(results_path, self.feature_study)
        self.switching_budgets = list(switching_budgets)
        dataset_path = dimension_scoped_path(data_path)
        self.raw_data_path = run_data_path(dataset_path)
        self.data_path = experiment_training_data_path(dataset_path, self.feature_study)
        self.model_path = experiment_model_path(model_path, self.feature_study)

        if load_models:
            self.models = self.load_models_from_folder(lookahead_count)
        else:
            self.models = {
                budget: {
                    "selection_model": None,
                    "switching_models": {},
                    "lookahead_models": None,
                    "feature_scaler": None,
                }
                for budget in switching_budgets
            }

    def load_models_from_folder(self, lookahead_count: int | None = None) -> dict:
        """Load saved models, feature scalers and feature columns for each switching budget.

        Load all switching-model variants when lookahead_count is None, or only the
        specified variant. Return a dictionary keyed by budget.
        """
        models = {}
        for budget in self.switching_budgets:
            if budget == TOTAL_BUDGET:
                continue
            budget_path = budget_model_path(self.model_path, budget)
            selection_model_path = model_file_path(self.model_path, budget, "selection_model")
            lookahead_models_path = model_file_path(self.model_path, budget, "lookahead_models")
            feature_scaler_path = model_file_path(self.model_path, budget, "feature_scaler")
            feature_columns_path = model_file_path(self.model_path, budget, "feature_columns")
            switching_model_base_path = switching_models_path(self.model_path, budget)

            if not os.path.exists(selection_model_path) or not os.path.exists(lookahead_models_path):
                raise FileNotFoundError(f"Model files for budget {budget} not found in {budget_path}")

            if not os.path.isdir(switching_model_base_path):
                raise FileNotFoundError(
                    f"Switching-model variants not found in {switching_model_base_path}. "
                    "Retrain the models to create all lookahead variants."
                )

            selection_model = joblib.load(selection_model_path)
            lookahead_models = joblib.load(lookahead_models_path)
            feature_scaler = joblib.load(feature_scaler_path)
            feature_columns = joblib.load(feature_columns_path)
            switching_models = {}

            lookahead_counts = (
                range(MAX_LOOKAHEAD_COUNT + 1)
                if lookahead_count is None else [lookahead_count]
            )
            for count in lookahead_counts:
                variant_model_path = switching_model_file_path(self.model_path, budget, count)
                if not os.path.exists(variant_model_path):
                    raise FileNotFoundError(
                        f"Lookahead variant {lookahead_count} for budget {budget} "
                        f"is incomplete in {os.path.dirname(variant_model_path)}"
                )
                switching_models[count] = joblib.load(variant_model_path)

            models[budget] = {
                "selection_model": selection_model,
                "switching_models": switching_models,
                "lookahead_models": lookahead_models,
                "feature_scaler": feature_scaler,
                "feature_columns": feature_columns,
            }

            print(f"Models for budget {budget} loaded successfully")

        return models

    def train_models(self, training_data_is_stored: bool = False):
        """Train and save the selection, lookahead and switching models for each budget.

        When training_data_is_stored is True, load the prepared training tables and
        reuse or reconstruct the fitted feature scalers. Otherwise, generate and
        store the training tables before fitting the models.
        """
        selection_data, lookahead_data, switching_data, feature_scalers = self._prepare_training_data(
            training_data_is_stored
        )
        max_lookahead_count = MAX_LOOKAHEAD_COUNT

        for budget in self.switching_budgets:
            if budget == TOTAL_BUDGET:
                continue
            print(f"Training models for budget {budget}...")
            print(f"Training selection model for budget {budget}...")
            self._train_selection_model(budget, selection_data[budget])

            print(f"Training lookahead models for budget {budget}...")
            self.models[budget]["lookahead_models"] = train_lookahead_models(lookahead_data[budget])

            self._train_switching_models(budget, switching_data[budget], max_lookahead_count)

            self.models[budget]["feature_scaler"] = feature_scalers[budget]
            self.models[budget]["feature_columns"] = selection_feature_cols(selection_data[budget])
            self._save_budget_models(budget)

    def _prepare_training_data(self, training_data_is_stored: bool):
        """Load or create the training tables and feature scalers.

        Return the selection, lookahead and switching training tables, followed by
        the feature scalers. Each dictionary is keyed by switching budget.
        """
        if not training_data_is_stored:
            selection_model_training_data, feature_scalers = create_selection_model_data(
                data_path=self.raw_data_path,
                switching_budgets=self.switching_budgets,
                store_data=True,
                feature_study=self.feature_study,
            )
            lookahead_model_training_data = create_lookahead_model_data(
                selection_model_training_data,
                normalize_lookahead_performances=True,
                store_final_data=True,
                data_output_path=self.raw_data_path,
                feature_study=self.feature_study,
            )
            switching_model_training_data = create_switch_model_data(
                selection_model_training_data,
                lookahead_model_training_data,
                tie_breaking_strategy="highest_budget",
                store_crossvalidated_predictions=True,
                store_optimal_budgets=True,
                store_final_data=True,
                data_output_path=self.data_path,
                no_switch_metric_path=achieved_metric_path(
                    self.raw_data_path, NO_SWITCH_ALGORITHM, TOTAL_BUDGET
                ),
                feature_study=self.feature_study,
            )
        else:
            selection_model_training_data = {}
            lookahead_model_training_data = {}
            switching_model_training_data = {}
            feature_scalers = {}

            missing_scalers = []
            for budget in self.switching_budgets:
                if budget == TOTAL_BUDGET:
                    continue
                scaler_path = model_file_path(self.model_path, budget, "feature_scaler")
                if not os.path.exists(scaler_path):
                    missing_scalers.append(budget)

            # It might happen that the selection training data is stored, but the scalers
            # are not. In that case, we need to rebuild the selection training data and scalers.
            if missing_scalers:
                print(
                    "Feature scalers are missing for budgets "
                    f"{missing_scalers}. Rebuilding selection training data and scalers..."
                )
                _, feature_scalers = create_selection_model_data(
                    data_path=self.raw_data_path,
                    switching_budgets=self.switching_budgets,
                    store_data=False,
                    feature_study=self.feature_study,
                )
            else:
                for budget in self.switching_budgets:
                    if budget == TOTAL_BUDGET:
                        continue
                    feature_scalers[budget] = joblib.load(
                        model_file_path(self.model_path, budget, "feature_scaler")
                    )

            for budget in self.switching_budgets:
                if budget == TOTAL_BUDGET:
                    continue
                selection_model_training_data[budget] = pd.read_csv(
                    selection_training_data_path(self.data_path, budget, self.feature_study)
                )

            for budget in self.switching_budgets:
                if budget == TOTAL_BUDGET:
                    continue
                lookahead_model_training_data[budget] = pd.read_csv(
                    lookahead_training_data_path(self.data_path, budget, self.feature_study)
                )
                switching_model_training_data[budget] = pd.read_csv(
                    switching_training_data_path(self.data_path, budget, self.feature_study)
                )

        return (
            selection_model_training_data,
            lookahead_model_training_data,
            switching_model_training_data,
            feature_scalers,
        )

    def _train_selection_model(self, budget: int, data: pd.DataFrame) -> None:
        """Train the model that chooses an algorithm at the given budget."""
        X_train = data[selection_feature_cols(data)]
        y_train = data[A2_ALGORITHMS]

        selector = make_default_performance_model()
        selector.algorithms = A2_ALGORITHMS
        selector.fit(X_train, y_train)
        self.models[budget]["selection_model"] = selector

    def _train_switching_models(
        self, budget: int, data: pd.DataFrame, max_lookahead_count: int
    ) -> None:
        """Train and save one switching model per lookahead count."""
        y_train_switch = data["optimal_budget"]
        available_lookahead_cols = sorted_lookahead_cols(data)
        base_switching_feature_cols = [
            col for col in switching_feature_cols(data)
            if col not in available_lookahead_cols
        ]
        self.models[budget]["switching_models"] = {}

        for lookahead_count in range(max_lookahead_count + 1):
            selected_lookahead_cols = available_lookahead_cols[:lookahead_count]
            switch_feature_cols = base_switching_feature_cols + selected_lookahead_cols
            print(
                f"Training switching model for budget {budget} with "
                f"{len(selected_lookahead_cols)} lookahead predictions..."
            )

            switching_model = make_default_wrapper_model(wrapper_type="RandomForestClassifierWrapper")
            switching_model.fit(data[switch_feature_cols], y_train_switch)
            self.models[budget]["switching_models"][lookahead_count] = switching_model
            self._save_switching_model(budget, lookahead_count, switching_model)

    def _save_switching_model(self, budget: int, lookahead_count: int, switching_model) -> None:
        """Save the switching classifier for one budget and lookahead count."""
        variant_model_path = switching_model_file_path(self.model_path, budget, lookahead_count)
        os.makedirs(os.path.dirname(variant_model_path), exist_ok=True)
        joblib.dump(switching_model, variant_model_path)

    def _save_budget_models(self, budget: int) -> None:
        """Save the shared models and feature preprocessing for this budget."""
        os.makedirs(budget_model_path(self.model_path, budget), exist_ok=True)

        for model_name in ("selection_model", "lookahead_models", "feature_scaler", "feature_columns"):
            joblib.dump(
                self.models[budget][model_name],
                model_file_path(self.model_path, budget, model_name),
            )

    def _scaled_feature_row(
        self, budget: int, feature_table: pd.DataFrame, fid: int, iid: int, rep: int,
        clip_to_training_range: bool = False,
    ) -> pd.DataFrame:
        """Retrieve and scale the feature row for a run at one budget.

        Use the saved feature column order and fitted scaler. When
        clip_to_training_range is True, clip predictors to the training bounds
        before scaling.
        """
        key = (fid, iid, rep)
        if isinstance(feature_table.index, pd.MultiIndex) and list(feature_table.index.names) == KEY_COLS:
            row = feature_table.loc[[key]]
        else:
            row = feature_table[
                (feature_table["fid"] == fid)
                & (feature_table["iid"] == iid)
                & (feature_table["rep"] == rep)
            ]
        if len(row) != 1:
            raise ValueError(
                f"Expected one {self.feature_study} feature row for "
                f"(fid={fid}, iid={iid}, rep={rep}, budget={budget}); found {len(row)}."
            )
        feature_columns = self.models[budget]["feature_columns"]
        missing = set(feature_columns) - set(row.columns)
        if missing:
            raise ValueError(f"Feature row for budget {budget} is missing columns: {sorted(missing)}")
        row = row[feature_columns]
        scaler = self.models[budget]["feature_scaler"]
        if clip_to_training_range:
            row = clip_features_to_training_range(row, scaler)
        scaled = scaler.transform(row)
        return pd.DataFrame(scaled, columns=feature_columns, index=[(fid, iid, rep)])

    def simulate_single_run(
        self,
        fid: int,
        iid: int,
        rep: int,
        feature_tables: dict[int, pd.DataFrame],
        metrics: pd.DataFrame,
        lookahead_count: int,
        clip_to_training_range: bool = False,
    ) -> dict:
        """Simulate the dynamic selector for one run identified by (fid, iid, rep).

        feature_tables maps budgets to predictor tables, and metrics contains the
        achieved performance values as a DataFrame or indexed Series. lookahead_count
        selects the switching-model variant. clip_to_training_range controls clipping
        of predictors before scaling.

        Evaluate the candidate budgets in order, and select an A2 algorithm at the
        first predicted switch point. If no switch is predicted, use the A1 outcome
        at TOTAL_BUDGET. Return the run identifiers, switching budget, selected
        algorithm, achieved metric and virtual-best metric.
        """
        switch_decision = False
        switch_budget = None
        selected_algorithm = None
        achieved_metric = None

        for budget in self.switching_budgets:
            if budget == TOTAL_BUDGET:
                continue
            predictor_features = self._scaled_feature_row(
                budget, feature_tables[budget], fid, iid, rep, clip_to_training_range
            )

            switching_models = self.models[budget]["switching_models"]
            if lookahead_count not in switching_models:
                raise ValueError(
                    f"No switching model with {lookahead_count} lookahead predictions "
                    f"is loaded for budget {budget}."
                )
            switching_model = switching_models[lookahead_count]
            lookahead_models = self.models[budget]["lookahead_models"]
            switching_features = add_lookahead_predictions(
                predictor_features, lookahead_models, lookahead_count
            )

            switch_decision = switching_model.predict(switching_features)[0]

            if switch_decision:
                # Once the switch model says "now", the selection model chooses the A2 algorithm.
                selection_model = self.models[budget]["selection_model"]
                algo_predicion = selection_model.predict(predictor_features)
                predicted_algo = list(algo_predicion.values())[0][0][0]
                achieved_metric = get_metric_value(metrics, fid, iid, rep, predicted_algo, budget)

                switch_budget = budget
                selected_algorithm = predicted_algo

                break

        if not switch_decision:
            predicted_algo = NO_SWITCH_ALGORITHM
            achieved_metric = get_metric_value(metrics, fid, iid, rep, predicted_algo, TOTAL_BUDGET)

            switch_budget = TOTAL_BUDGET
            selected_algorithm = predicted_algo

        run_vbs_metric = vbs_metric(metrics, fid, iid, rep)

        return {
            "fid": fid,
            "iid": iid,
            "rep": rep,
            VBS_METRIC_COLUMN: run_vbs_metric,
            "switch_budget": switch_budget,
            "selected_algorithm": selected_algorithm,
            METRIC_COLUMN: achieved_metric,
        }

    def evaluate(self, lookahead_count: int) -> None:
        """Evaluate the loaded selector on the test instances and save the results CSV.

        lookahead_count selects the switching-model variant. Include the virtual-best
        metric, static selection baselines and no-switch outcome for each run.
        """
        self._validate_models(lookahead_count)
        metrics, feature_tables = self._load_evaluation_data()

        output_path = selector_results_path(self.results_path, lookahead_count)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if os.path.exists(output_path):
            os.remove(output_path)

        for fid in range(1, 25):
            for iid in TEST_IIDS:
                for rep in range(0, 20):
                    print(f"Evaluating on fid {fid}, iid {iid}, rep {rep}...")
                    result = self.simulate_single_run(
                        fid, iid, rep, feature_tables, metrics, lookahead_count,
                        clip_to_training_range=True,
                    )

                    result.update(
                        self._evaluate_static_baselines(fid, iid, rep, feature_tables, metrics)
                    )
                    result_df = pd.DataFrame([result])
                    result_df.to_csv(
                        output_path,
                        mode="a",
                        header=not os.path.exists(output_path),
                        index=False,
                    )

    def _validate_models(self, lookahead_count: int) -> None:
        """Check that all models needed for evaluation are loaded."""
        if lookahead_count < 0:
            raise ValueError("lookahead_count must be non-negative.")
        for budget in self.switching_budgets:
            if budget == TOTAL_BUDGET:
                continue
            if (
                self.models[budget]["selection_model"] is None
                or not self.models[budget]["switching_models"]
                or self.models[budget]["lookahead_models"] is None
                or self.models[budget]["feature_scaler"] is None
            ):
                raise ValueError(
                    f"Models for budget {budget} are not loaded. "
                    "Models must be trained and loaded before evaluation."
                )
            if lookahead_count not in self.models[budget]["switching_models"]:
                raise ValueError(
                    f"No switching model with {lookahead_count} lookahead predictions "
                    f"is loaded for budget {budget}."
                )

    def _load_evaluation_data(self) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
        """Load the achieved metrics and predictor tables for evaluation.

        Return the metric table followed by per-budget feature tables filtered to
        the test instances.
        """
        metrics = pd.concat(
            [
                pd.read_csv(achieved_metric_path(self.raw_data_path, algo, budget))
                for algo in A2_ALGORITHMS
                for budget in self.switching_budgets if budget != TOTAL_BUDGET
            ],
            ignore_index=True,
        )
        metrics_no_switch = pd.read_csv(
            achieved_metric_path(self.raw_data_path, NO_SWITCH_ALGORITHM, TOTAL_BUDGET)
        )

        metrics = pd.concat(
            [metrics, metrics_no_switch],
            ignore_index=True,
        )

        feature_tables = {
            budget: load_predictor_features(self.raw_data_path, budget, self.feature_study)
            for budget in self.switching_budgets
            if budget != TOTAL_BUDGET
        }
        for budget in feature_tables:
            feature_tables[budget] = feature_tables[budget][
                feature_tables[budget]["iid"].isin(TEST_IIDS)
            ]

        return metrics, feature_tables

    def _evaluate_static_baselines(
        self, fid: int, iid: int, rep: int,
        feature_tables: dict[int, pd.DataFrame], metrics: pd.DataFrame,
    ) -> dict:
        """Return the static selection and no-switch metrics for one run."""
        results = {}
        for budget in self.switching_budgets:
            if budget == TOTAL_BUDGET:
                continue
            selector = self.models[budget]["selection_model"]
            predictor_features = self._scaled_feature_row(
                budget, feature_tables[budget], fid, iid, rep,
                clip_to_training_range=True,
            )
            algo_prediction = selector.predict(predictor_features)
            predicted_algo = list(algo_prediction.values())[0][0][0]
            algo_metric = get_metric_value(metrics, fid, iid, rep, predicted_algo, budget)

            results[f"static_B{budget}"] = algo_metric

        results["no_switch"] = get_metric_value(
            metrics, fid, iid, rep, NO_SWITCH_ALGORITHM, TOTAL_BUDGET
        )
        return results

# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line options for data preparation, training and evaluation."""
    parser = argparse.ArgumentParser(description="Train, evaluate, or prepare data for the dynamic selector.")
    parser.add_argument(
        "--mode",
        choices=["build-switch-data", "train", "evaluate", "train-evaluate"],
        default="build-switch-data",
        help="Workflow to run. The default preserves the historical script behavior.",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=DIM,
        help="Problem dimension; selects the dim_<dimension> directory.",
    )
    parser.add_argument(
        "--metric",
        choices=["regret", "auc"],
        default=METRIC,
        help="Performance metric used for training data, models, and results.",
    )
    parser.add_argument(
        "--lookahead-count",
        type=int,
        help="Number of lookahead predictions used by switching models during evaluation.",
    )
    parser.add_argument(
        "--training-data-is-stored",
        action="store_true",
        help="Load prepared training tables instead of recreating them during training.",
    )
    parser.add_argument(
        "--feature-study",
        choices=sorted(FEATURE_STUDIES),
        default="ela",
        help="Predictor source: ELA only, internal state only, or their combination.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the workflow selected by the command-line arguments."""
    # There are four main modes:
    # build-switch-data: Simply creates the training data, but does not train nor store any models
    # train: It trains and stores models. If training_data_is_stores, this training
    # data is used. Else, new training data is created.
    # evaluate: Here we just load trained models, and evaluate the selector using these models on the test set
    # train-evaluate: First trains models, then evaluates those models on the test set.
    args = parse_args()
    configure_experiment(args.dimension, args.metric)

    if args.mode in {"evaluate", "train-evaluate"} and args.lookahead_count is None:
        raise ValueError(f"--lookahead-count is required when --mode {args.mode}")

    if args.mode == "build-switch-data":
        build_training_data("./data", args.feature_study)
        return

    if args.mode in {"train", "train-evaluate"}:
        selector = DynamicSelector(
            load_models=False,
            feature_study=args.feature_study,
        )
        selector.train_models(
            training_data_is_stored=args.training_data_is_stored,
        )
        if args.mode == "train-evaluate":
            selector.evaluate(args.lookahead_count)
        return

    if args.mode == "evaluate":
        selector = DynamicSelector(
            load_models=True,
            feature_study=args.feature_study,
        )
        selector.evaluate(args.lookahead_count)
        return


if __name__ == "__main__":
    main()
