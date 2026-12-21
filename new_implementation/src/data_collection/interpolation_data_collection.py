"""Collect selector-test data on two-function BBOB affine interpolations.

This is intentionally separate from :mod:`data_collection`: it reuses that
module's stable optimisation and ELA routines but writes exclusively below
``data/dim_<D>_interpolation``.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, fields
from pathlib import Path

import ioh
import numpy as np
import pandas as pd

from data_collection.data_collection import (
    ALGORITHM_SPECS,
    DEFAULT_ALGORITHMS,
    TrackedParameters,
    TrackedParameters_switchAlgo,
    _record_performance,
    _run_standalone_algorithm,
    _run_switched_algorithm,
    calculate_ela_features,
    safe_df_to_csv,
)


# -----------------------------------------------------------------------------
# Experiment configuration
# -----------------------------------------------------------------------------


PAIRS = (
    (2, 10),
    (24, 21),
    (21, 22),
    (24, 2),
    (1, 2),
    (3, 15),
    (8, 9),
    (10, 11),
    (5, 6),
    (23, 24),
)
ALPHAS = (0.9, 0.7, 0.5, 0.3, 0.1)
TEST_IIDS = (6, 7)


@dataclass(frozen=True)
class InterpolationSpec:
    fid_a: int
    fid_b: int
    alpha: float
    internal_fid: int

    @property
    def alpha_b(self) -> float:
        return 1.0 - self.alpha

    @property
    def experiment_id(self) -> str:
        return f"F{self.fid_a:02d}_F{self.fid_b:02d}_a{round(100 * self.alpha):03d}"

    def metadata(self) -> dict:
        return {
            "fid_a": self.fid_a,
            "fid_b": self.fid_b,
            "alpha": self.alpha,
        }


def default_specs() -> list[InterpolationSpec]:
    """Return every configured pair/interpolation combination."""
    return [
        InterpolationSpec(fid_a, fid_b, alpha, internal_fid)
        for internal_fid, (fid_a, fid_b, alpha) in enumerate(
            ((pair[0], pair[1], alpha) for pair in PAIRS for alpha in ALPHAS),
            start=1,
        )
    ]


def selected_specs(interpolation_ids=None) -> list[InterpolationSpec]:
    """Select fixed mixtures by their stable, one-based interpolation IDs."""
    all_specs = default_specs()
    if interpolation_ids is None:
        return all_specs
    ids = list(interpolation_ids)
    if not ids:
        raise ValueError("interpolation_ids must not be empty.")
    if any(not 1 <= index <= len(all_specs) for index in ids):
        raise ValueError(f"interpolation_ids must be between 1 and {len(all_specs)}.")
    return [all_specs[index - 1] for index in ids]


# -----------------------------------------------------------------------------
# Paths and folder structure
# -----------------------------------------------------------------------------
# D = problem dimension, B = switching budget (0 for standalone runs).
# Each CSV may have a suffix such as .part-1 for parallel collection jobs.
#
# data/dim_<D>_interpolation/run_data/
#   raw_evaluations/<algorithm>_B<B>_<D>D/<experiment_id>/
#   ela_features/<algorithm>_B<B>_<D>D/ELA_features<suffix>.csv
#   internal_state/internal_state_<algorithm>_B<B>_<D>D<suffix>.csv
#   achieved_<metric>s/achieved_<metric>s_<algorithm>_B<B>_<D>D<suffix>.csv
#
# Standalone runs use data/dim_<D>_interpolation_standalone/run_data/ and B0.
# Merged CSVs use the same paths without the part suffix.


def interpolation_run_data_path(dim: int, standalone: bool = False) -> Path:
    directory = (
        f"dim_{dim}_interpolation_standalone"
        if standalone else f"dim_{dim}_interpolation"
    )
    return Path("data") / directory / "run_data"


def run_name(algorithm: str, a1_budget: int, dim: int) -> str:
    return f"{algorithm}_B{a1_budget}_{dim}D"


def raw_evaluations_path(
    root: Path,
    algorithm: str,
    a1_budget: int,
    dim: int,
    experiment_id: str,
) -> Path:
    return root / "raw_evaluations" / run_name(algorithm, a1_budget, dim) / experiment_id


def ela_features_path(
    root: Path,
    algorithm: str,
    a1_budget: int,
    dim: int,
    suffix: str = "",
) -> Path:
    return root / "ela_features" / run_name(algorithm, a1_budget, dim) / f"ELA_features{suffix}.csv"


def internal_state_path(
    root: Path,
    algorithm: str,
    a1_budget: int,
    dim: int,
    suffix: str = "",
) -> Path:
    return (
        root / "internal_state"
        / f"internal_state_{run_name(algorithm, a1_budget, dim)}{suffix}.csv"
    )


def achieved_metric_path(
    root: Path,
    algorithm: str,
    a1_budget: int,
    dim: int,
    metric: str,
    suffix: str = "",
) -> Path:
    return (
        root / f"achieved_{metric}s"
        / f"achieved_{metric}s_{run_name(algorithm, a1_budget, dim)}{suffix}.csv"
    )


def collection_csv_paths(
    root: Path,
    algorithm: str,
    a1_budget: int,
    dim: int,
    suffix: str = "",
) -> dict[str, Path]:
    """Return the collection CSV paths for one algorithm, keyed by file type."""
    paths = {}
    if algorithm == "Non-elitist":
        paths["ela"] = ela_features_path(root, algorithm, a1_budget, dim, suffix)
        paths["internal_state"] = internal_state_path(root, algorithm, a1_budget, dim, suffix)
    for metric in ("regret", "auc"):
        paths[metric] = achieved_metric_path(root, algorithm, a1_budget, dim, metric, suffix)
    return paths


# -----------------------------------------------------------------------------
# Interpolation problem construction
# -----------------------------------------------------------------------------


def pair_weights(spec: InterpolationSpec) -> list[float]:
    weights = [0.0] * 24
    weights[spec.fid_a - 1] = spec.alpha
    weights[spec.fid_b - 1] = spec.alpha_b
    return weights


def create_interpolation_problem(spec: InterpolationSpec, iid: int, dim: int):
    """Create a mixture whose optimum location interpolates the endpoints."""
    endpoint_a = ioh.get_problem(spec.fid_a, iid, dim, ioh.ProblemClass.BBOB)
    endpoint_b = ioh.get_problem(spec.fid_b, iid, dim, ioh.ProblemClass.BBOB)
    xopt = (
        spec.alpha * np.asarray(endpoint_a.optimum.x)
        + spec.alpha_b * np.asarray(endpoint_b.optimum.x)
    )
    problem = ioh.problem.ManyAffine(
        xopt=list(xopt),
        weights=pair_weights(spec),
        instances=[iid] * 24,
        n_variables=dim,
    )
    # A unique ID prevents IOH logger collisions between interpolation levels.
    problem.set_id(spec.internal_fid)
    return problem


class InterpolationProblemWrapper:
    """IOH wrapper compatible with the established collection routines."""

    def __init__(self, problem):
        self.problem = problem
        self.function_evals = {}
        self.best_so_far_evals = {}
        self.best_eval_so_far = np.inf

    def __call__(self, x):
        y = self.problem(x)
        self.best_eval_so_far = min(self.best_eval_so_far, y)
        evaluation = self.problem.state.evaluations
        self.function_evals[evaluation] = (x, y)
        self.best_so_far_evals[evaluation] = (x, self.best_eval_so_far)
        return y

    def reset(self):
        self.problem.reset()
        self.function_evals = {}
        self.best_so_far_evals = {}
        self.best_eval_so_far = np.inf

    def __getattr__(self, name):
        return getattr(self.problem, name)


# -----------------------------------------------------------------------------
# Data collection
# -----------------------------------------------------------------------------


def _metrics_frame(values: dict, column: str, specs_by_fid: dict[int, InterpolationSpec]):
    rows = []
    for (internal_fid, iid, rep, a1_budget, algname), value in values.items():
        row = {
            "iid": iid,
            "rep": rep,
            "a1_budget": a1_budget,
            "algname": algname,
            column: value,
        }
        row.update(specs_by_fid[internal_fid].metadata())
        rows.append(row)
    return pd.DataFrame(rows)


def collect_interpolations(
    a1_budget: int,
    dim: int,
    algs_to_run=None,
    iids=TEST_IIDS,
    repetitions: int = 20,
    total_budget: int = 1000,
    output_suffix: str = "",
    interpolation_ids=None,
    standalone: bool = False,
) -> Path:
    """Run selected fixed interpolations, normally IIDs 6 and 7."""
    if standalone:
        a1_budget = 0
    elif not 0 < a1_budget <= total_budget:
        raise ValueError("a1_budget must be in (0, total_budget].")
    specs = selected_specs(interpolation_ids)
    if len({spec.internal_fid for spec in specs}) != len(specs):
        raise ValueError("Each interpolation spec needs a unique internal_fid.")
    algorithms = DEFAULT_ALGORITHMS if algs_to_run is None else tuple(algs_to_run)
    root = interpolation_run_data_path(dim, standalone)
    specs_by_fid = {spec.internal_fid: spec for spec in specs}
    trigger = ioh.logger.trigger.OnImprovement()

    for algorithm_class, algname in ALGORITHM_SPECS:
        if algname not in algorithms:
            continue
        if not standalone and algname == "Non-elitist" and a1_budget != total_budget:
            continue
        if not standalone and algname != "Non-elitist" and a1_budget == total_budget:
            continue

        regrets, aucs = {}, {}
        ela_rows = []
        ela_path = ela_features_path(root, algname, a1_budget, dim, output_suffix)
        if not standalone and algname == "Non-elitist" and ela_path.exists():
            os.remove(ela_path)
        params_path = internal_state_path(root, algname, a1_budget, dim, output_suffix)
        if not standalone and algname == "Non-elitist" and params_path.exists():
            os.remove(params_path)

        for spec in specs:
            logger = ioh.logger.Analyzer(
                triggers=[trigger],
                folder_name=str(
                    raw_evaluations_path(root, algname, a1_budget, dim, spec.experiment_id)
                ),
                algorithm_name=algname,
                store_positions=True,
            )
            tracked = (
                TrackedParameters()
                if algname == "Non-elitist" and not standalone
                else TrackedParameters_switchAlgo()
            )
            logger.watch(tracked, [field.name for field in fields(tracked)])
            spec_param_rows = []
            for iid in iids:
                problem = InterpolationProblemWrapper(
                    create_interpolation_problem(spec, iid, dim)
                )
                problem.attach_logger(logger)
                for rep in range(repetitions):
                    tracked.rep, tracked.iid = rep, iid
                    print(
                        f"Running {spec.experiment_id}: iid {iid}, rep {rep}, "
                        f"{algname}, B{a1_budget}"
                    )
                    np.random.seed(rep)
                    if standalone:
                        parameter_history = _run_standalone_algorithm(
                            problem, algorithm_class, algname, dim,
                            total_budget, tracked,
                        )
                    else:
                        parameter_history = _run_switched_algorithm(
                            problem, algorithm_class, algname, a1_budget, dim,
                            total_budget, tracked,
                        )
                    for state in parameter_history:
                        state.update(spec.metadata())
                    spec_param_rows.extend(parameter_history)
                    if algname == "Non-elitist" and not standalone:
                        for budget in range(50, total_budget + 1, 50):
                            evaluations = {
                                key: value for key, value in problem.function_evals.items()
                                if key <= budget
                            }
                            row = calculate_ela_features(
                                evaluations, spec.internal_fid, iid, rep,
                                a1_budget, dim, algname,
                            )
                            row.pop("fid")
                            row.pop("high_level_category")
                            row.update(spec.metadata())
                            ela_rows.append(row)
                    _record_performance(
                        problem, spec.internal_fid, iid, rep, a1_budget, algname,
                        total_budget, regrets, aucs,
                    )
                    problem.reset()
                problem.detach_logger()

            if spec_param_rows and algname == "Non-elitist":
                params_frame = pd.DataFrame(spec_param_rows)
                metadata_columns = [
                    "fid_a", "fid_b", "alpha", "iid", "rep", "iteration",
                    "evaluations",
                ]
                feature_columns = [
                    column for column in params_frame.columns
                    if column not in metadata_columns
                ]
                params_frame = params_frame[metadata_columns + feature_columns]
                safe_df_to_csv(
                    str(params_path.parent), params_path.name, params_frame, append=True,
                )

        if ela_rows:
            frame = pd.DataFrame(ela_rows)
            if dim == 40:
                frame = frame.drop(columns=["ela_meta.quad_simple.cond"], errors="ignore")
            safe_df_to_csv(str(ela_path.parent), ela_path.name, frame, append=True)
        for values, metric in ((regrets, "regret"), (aucs, "auc")):
            frame = _metrics_frame(values, f"achieved_{metric}", specs_by_fid)
            metric_path = achieved_metric_path(root, algname, a1_budget, dim, metric, output_suffix)
            safe_df_to_csv(str(metric_path.parent), metric_path.name, frame)
    return root


# -----------------------------------------------------------------------------
# Merging parallel parts
# -----------------------------------------------------------------------------


def merge_parts(dim: int, a1_budget: int, algorithms: list[str], suffixes: list[str]) -> Path:
    """Merge parallel-job CSV parts into the filenames used by the evaluator.

    ``suffixes`` must name every parallel part exactly once (for example,
    ``.part-0,.part-1,...``).  This operation only creates the unsuffixed
    combined files; individual part files are retained.
    """
    if not suffixes or any(not suffix for suffix in suffixes):
        raise ValueError("Provide one non-empty suffix for every part to merge.")
    root = interpolation_run_data_path(dim)
    for algorithm in algorithms:
        target_paths = collection_csv_paths(root, algorithm, a1_budget, dim)
        part_paths = [
            collection_csv_paths(root, algorithm, a1_budget, dim, suffix)
            for suffix in suffixes
        ]
        for part in part_paths:
            for path in part.values():
                if not path.exists():
                    raise FileNotFoundError(f"Missing parallel part: {path}")

        for file_type, target in target_paths.items():
            merged = pd.concat(
                [pd.read_csv(part[file_type]) for part in part_paths], ignore_index=True
            )
            if file_type == "ela":
                # Keep interpolation identifiers and run identifiers together
                # at the start of the schema, independent of their insertion
                # order while individual ELA rows were assembled.
                front_columns = ["fid_a", "fid_b", "alpha", "iid", "rep"]
                missing_columns = set(front_columns).difference(merged.columns)
                if missing_columns:
                    raise ValueError(
                        f"ELA part files are missing required columns: "
                        f"{', '.join(sorted(missing_columns))}"
                    )
                merged = merged[front_columns + [
                    column for column in merged.columns if column not in front_columns
                ]]
            elif file_type == "internal_state":
                front_columns = [
                    "fid_a", "fid_b", "alpha", "iid", "rep", "iteration",
                    "evaluations",
                ]
                missing_columns = set(front_columns).difference(merged.columns)
                if missing_columns:
                    raise ValueError(
                        f"Internal-state part files are missing required columns: "
                        f"{', '.join(sorted(missing_columns))}"
                    )
                merged = merged[front_columns + [
                    column for column in merged.columns if column not in front_columns
                ]]
            merged.to_csv(target, index=False)
    return root


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "a1_budget",
        type=int,
        nargs="?",
        help="A1 switch budget to collect or merge (0 in standalone mode).",
    )
    parser.add_argument("--dimension", type=int, default=40)
    parser.add_argument("--algorithms", default=",".join(DEFAULT_ALGORITHMS))
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--total-budget", type=int, default=1000)
    parser.add_argument("--suffix", default="")
    parser.add_argument(
        "--interpolation-ids",
        default=",".join(str(spec.internal_fid) for spec in default_specs()),
        help="Comma-separated one-based IDs from the configured interpolation grid.",
    )
    parser.add_argument(
        "--merge-suffixes",
        help="Comma-separated part suffixes to merge instead of collecting.",
    )
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Run each algorithm from its native initial state and save metrics with B0.",
    )
    args = parser.parse_args()
    if args.a1_budget is None and not args.standalone:
        parser.error("a1_budget is required")
    if args.merge_suffixes:
        print(merge_parts(
            args.dimension,
            args.a1_budget,
            args.algorithms.split(","),
            args.merge_suffixes.split(","),
        ))
        return
    collect_interpolations(
        args.a1_budget or 0,
        args.dimension,
        args.algorithms.split(","),
        repetitions=args.repetitions,
        total_budget=args.total_budget,
        output_suffix=args.suffix,
        interpolation_ids=[int(index) for index in args.interpolation_ids.split(",")],
        standalone=args.standalone,
    )


if __name__ == "__main__":
    main()
