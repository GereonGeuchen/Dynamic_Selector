"""Score globally fixed switching strategies on BBOB training runs.

Set ``DIMENSION`` below, then run this file.

The ``no_switch`` row contains algorithms run standalone from the start (B0),
when standalone training data exist. The B1000 Non-elitist cell is the other
no-switch baseline: continuing the initial CMA-ES for the full budget.
Ranks are computed across all available combinations for each function, with
ties receiving their average rank. Every combination must have identical run
keys, so missing observations cannot silently bias the comparison.
"""

from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIMENSION = 5
TRAIN_IIDS = (1, 2, 3, 4, 5)
KEY_COLUMNS = ["fid", "iid", "rep"]
ALGORITHMS = ("BFGS", "DE", "Elitist", "MLSL", "Non-elitist", "PSO")


def load_regrets(directory: Path, dimension: int, *, standalone: bool) -> pd.DataFrame:
    """Read merged CSVs, or their shards when the merged CSV is absent."""
    if not directory.is_dir():
        if standalone:
            return pd.DataFrame()
        raise FileNotFoundError(f"Regret directory not found: {directory}")

    pattern = re.compile(
        rf"achieved_regrets_(.+)_B(\d+)_{dimension}D(?:\.part-.+)?\.csv"
    )
    paths = []
    for path in sorted(directory.glob(f"achieved_regrets_*_{dimension}D*.csv")):
        match = pattern.fullmatch(path.name)
        if not match:
            continue
        algorithm, budget_text = match.groups()
        if algorithm not in ALGORITHMS or (standalone and int(budget_text) != 0):
            continue
        if ".part-" in path.name and path.with_name(path.name.split(".part-")[0] + ".csv").exists():
            continue
        paths.append((path, algorithm, int(budget_text)))

    frames = []
    for path, algorithm, budget in paths:
        frame = pd.read_csv(path, usecols=[*KEY_COLUMNS, "a1_budget", "algname", "achieved_regret"])
        frame = frame.loc[frame["iid"].isin(TRAIN_IIDS)].copy()
        if frame.empty:
            continue
        if not frame["algname"].eq(algorithm).all() or not frame["a1_budget"].eq(budget).all():
            raise ValueError(f"Algorithm or budget does not match filename: {path}")
        frame["switching_budget"] = "no_switch" if standalone else str(budget)
        frames.append(frame)
    if not frames:
        if standalone:
            return pd.DataFrame()
        raise ValueError(f"No training-instance regret data found in {directory}")
    return pd.concat(frames, ignore_index=True)


def load_training_regrets(dimension: int) -> pd.DataFrame:
    """Load and validate comparable regret observations for IIDs 1--5."""
    if dimension <= 0:
        raise ValueError("Dimension must be positive")
    data_root = PROJECT_ROOT / "data"
    switched = load_regrets(data_root / f"dim_{dimension}" / "run_data" / "achieved_regrets", dimension, standalone=False)
    standalone = load_regrets(
        data_root / f"dim_{dimension}_standalone" / "run_data" / "achieved_regrets",
        dimension,
        standalone=True,
    )
    if standalone.empty:
        warnings.warn("No standalone training-instance data found; the no_switch row is unavailable.")
        data = switched
    else:
        data = pd.concat([switched, standalone], ignore_index=True)

    combination = ["switching_budget", "algname"]
    if data[[*KEY_COLUMNS, "achieved_regret"]].isna().any().any():
        raise ValueError("Training data contain missing run keys or regret values")
    if not np.isfinite(data["achieved_regret"]).all():
        raise ValueError("Training data contain non-finite regret values")
    if data.duplicated([*combination, *KEY_COLUMNS]).any():
        raise ValueError("Duplicate run keys for a switching-budget/algorithm combination")

    groups = list(data.groupby(combination, sort=False))
    present = {key for key, _ in groups}
    expected = {(str(budget), algorithm) for budget in range(50, 1000, 50)
                for algorithm in ALGORITHMS if algorithm != "Non-elitist"}
    expected.add(("1000", "Non-elitist"))
    if not standalone.empty:
        expected.update(("no_switch", algorithm) for algorithm in ALGORITHMS)
    missing = sorted(expected - present)
    if missing:
        raise ValueError(f"Missing {len(missing)} expected combinations; examples: {missing[:5]}")
    reference = set(groups[0][1][KEY_COLUMNS].itertuples(index=False, name=None))
    if set(data["iid"]) != set(TRAIN_IIDS):
        raise ValueError(f"Expected all training instances {TRAIN_IIDS}; found {sorted(data['iid'].unique())}")
    for key, group in groups:
        keys = set(group[KEY_COLUMNS].itertuples(index=False, name=None))
        if keys != reference:
            raise ValueError(f"Run keys differ for {key}: {len(reference - keys)} missing, {len(keys - reference)} extra")

    return data


def order_score_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """Sort numeric budgets and put standalone algorithms first when present."""
    row_order = sorted((row for row in matrix.index if row != "no_switch"), key=int)
    if "no_switch" in matrix.index:
        row_order.insert(0, "no_switch")
    return matrix.reindex(row_order)


def compute_mean_rank(data: pd.DataFrame) -> pd.DataFrame:
    """Rank mean regrets within each function, then average those ranks."""
    combination = ["switching_budget", "algname"]
    per_function = data.groupby(["fid", *combination], as_index=False)["achieved_regret"].mean()
    per_function["rank"] = per_function.groupby("fid")["achieved_regret"].rank(method="average")
    ranks = per_function.groupby(combination)["rank"].mean().unstack("algname")
    return order_score_matrix(ranks)


def compute_mean_regret(data: pd.DataFrame) -> pd.DataFrame:
    """Average per-function min-max normalized regret across training runs.

    Bounds are shared by all runs and combinations for a function. A function
    whose regrets are all equal contributes zero for every combination.
    """
    normalized = data.copy()
    normalized["normalized_regret"] = normalized.groupby("fid")["achieved_regret"].transform(
        lambda values: MinMaxScaler().fit_transform(values.to_numpy().reshape(-1, 1)).ravel()
    )
    regrets = normalized.groupby(["switching_budget", "algname"])["normalized_regret"].mean().unstack("algname")
    return order_score_matrix(regrets)


def main() -> None:
    data = load_training_regrets(DIMENSION)
    ranks = compute_mean_rank(data)
    regrets = compute_mean_regret(data)
    output = PROJECT_ROOT / "results" / f"dim_{DIMENSION}" / "fixed_combination_scores"
    output.mkdir(parents=True, exist_ok=True)
    for name, matrix in (("sbs_rank", ranks), ("sbs_regret", regrets)):
        path = output / f"{name}.csv"
        matrix.to_csv(path)
        minimum = matrix.min().min()
        winners = matrix.stack().loc[lambda scores: scores == minimum]
        print(f"{name} (lower is better):\n{matrix.to_string()}\nBest: {winners.to_dict()}\nSaved {path}\n")


if __name__ == "__main__":
    main()
