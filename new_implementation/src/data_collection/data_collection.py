"""
This file contains the implementation of the data collection process. This includes:
- Running the optimisation algorithms on the BBOB instances and logging their evaluations.
- Extracting the regrets achieved by the algorithms for creation of the training data.
- Calculating ELA features from the logged evaluations and saving them to a CSV file for use in model training/tuning.
"""

# === First part: Running the optimisation algorithms and logging their evaluations ===
from dataclasses import asdict, dataclass, fields
import os
import sys
import time
from pathlib import Path
import pandas as pd
import warnings



import ioh
from ioh import ProblemClass
from modcma import ModularCMAES, Parameters
import numpy as np

from sklearn.metrics import auc 

from pathlib import Path

# Import the algorithms to be used in A2
from optimisation_algorithms import BFGS, DE, MLSL, PSO

# Import ELA feature calculation functions
from pflacco.classical_ela_features import (
    calculate_ela_distribution,
    calculate_ela_meta,
    calculate_ela_level,
    calculate_dispersion,
    calculate_information_content,
    calculate_nbc
)

# Wrapper class for IOH problem to store evaluations in array for ELA calculation
class IOHProblemWrapper:
    def __init__(self, *args, **kwargs):
        """Wrap a standard IOH BBOB problem and retain its evaluated points."""
        self.problem = ioh.get_problem(*args, **kwargs)
        self.function_evals = {}
        self.best_so_far_evals = {}
        self.best_eval_so_far = np.inf

    def __call__(self, x):
        y = self.problem(x)

        # Update best eval so far
        if y < self.best_eval_so_far:
            self.best_eval_so_far = y

        self.function_evals[self.problem.state.evaluations] = (x, y)
        # Update the best evaluation so far
        self.best_so_far_evals[self.problem.state.evaluations] = (x, self.best_eval_so_far)
        return y

    def reset(self):
        self.problem.reset()
        self.function_evals = {}
        self.best_so_far_evals = {}
        self.best_eval_so_far = np.inf

    def __getattr__(self, name):
        return getattr(self.problem, name)

@dataclass
class TrackedParameters:
    # Static meta info
    rep: int = -1
    iid: int = -1

    # Time series features
    sigma: float = 0
    t: int = 0
    d_norm: float = 0
    d_mean: float = 0 
    ps_norm: float = 0
    ps_mean: float = 0
    pc_norm: float = 0
    pc_mean: float = 0
    
    # Anja parameters:
    # ps_ratio: float = 0
    ps_squared: float = 0
    loglikelihood: float = 0
    
    # check if this should only be one parameter
    mhl_norm: float = 0
    mhl_mean: float = 0
    
    def update(self, parameters: Parameters):
        self.sigma = parameters.sigma
        self.t = parameters.t
        for attr in ('D', 'ps', 'pc'):
            setattr(self, f'{attr}_norm'.lower(), np.linalg.norm(getattr(parameters, attr)))
            setattr(self, f'{attr}_mean'.lower(), np.mean(getattr(parameters, attr)))

        self.ps_squared = np.sum(parameters.ps ** 2)
        # self.ps_ratio = np.sqrt(self.ps_squared) / parameters.chiN

        sigma2 = self.sigma ** 2
        
        if hasattr(parameters.population, "x"):
            delta = parameters.population.x.T - parameters.m.T
            self.loglikelihood = -.5 * (parameters.lambda_ * (
                parameters.d * np.log(2 * np.pi * sigma2) + np.log(np.prod(parameters.D) ** 2)) 
                + np.diag(delta.dot(parameters.inv_root_C / sigma2).dot(delta.T)).sum()                
            )
        else:
            delta = np.zeros((5, parameters.d))
            self.loglikelihood = 0        
        
        mhl = np.sqrt(
            np.power(np.dot(parameters.B.T, delta.T) / parameters.D, 2).sum(axis=0)
        ) / self.sigma
        self.mhl_norm = np.linalg.norm(mhl)
        self.mhl_mean = mhl.mean()

@dataclass
class TrackedParameters_switchAlgo:
    """Metadata-only tracker used for switched and Elitist CMA-ES runs."""
    rep: int = -1
    iid: int = -1

    def update(self, parameters: Parameters) -> None:
        """Match the tracker interface without recording internal-state features."""
        pass

class TrackedCMAES(ModularCMAES):
    def __init__(self, tracked_parameters=None, function=None, *args, **kwargs):
        super().__init__(function, *args, **kwargs)
        self.tracked_parameters = tracked_parameters
        self.function = function
        self.iteration = 0
        self.param_history = []
        # if self.tracked_parameters is not None:
        #     self.tracked_parameters.update(self.parameters)
        
    def step(self):
        # self.mutate()
        # self.select()
        # if self.tracked_parameters is not None:
        #     self.tracked_parameters.update(self.parameters)
        # self.recombine()
        # self.parameters.adapt()
        # self.tracked_parameters.t = self.parameters.t
        # return not any(self.break_conditions)
        res = super().step()

        self.iteration += 1

        if self.tracked_parameters is not None:
            self.tracked_parameters.update(self.parameters)

            evaluations = self.function.state.evaluations
            state = asdict(self.tracked_parameters)
            state.update({
                "iteration": self.iteration,
                "evaluations": evaluations,
            })

            self.param_history.append(state)

        return res
                    
class From_CMA_To_CMA():
    def __init__(self, tracked_parameters, a1_budget, dim, A2, total_budget=1000):
        self.a1_budget = a1_budget
        self.dim = dim
        self.A2 = A2
        self.total_budget = total_budget
        self.tracked_parameters = tracked_parameters
        self.param_history = []
        
    def __call__(self, problem, A2, hparams = {}):
        if A2 == "Non-elitist":
            budget = self.total_budget
        else:
            budget = self.a1_budget
            
        cma = TrackedCMAES(
                    self.tracked_parameters, 
                    problem, 
                    self.dim, 
                    budget= budget,
                    active=True,
                    bound_correction='saturate',
                    sigma0 = 2.0,
                    x0 = np.zeros((self.dim,1)),
                    elitist = False
                )
        cma.run()

        self.param_history = cma.param_history
        
        if A2 == "Non-elitist":
            return
        
        if A2 == "Elitist":
            cma.parameters.elitist = True
            cma.parameters.budget = self.total_budget
        cma.run()
        
        
class Switched_From_CMA():
    def __init__(self, tracked_parameters, a1_budget, dim, A2, total_budget=1000):
        self.tracked_parameters = tracked_parameters
        self.a1_budget = a1_budget
        self.dim = dim
        self.A2 = A2
        self.total_budget = total_budget
        
    def __call__(self, problem, A2, hparams = {}):


        # Only track params for FROM_CMA_TO_CMA, as this is used in Non-elitist, B1000
        cma = TrackedCMAES(
                    None, 
                    problem, 
                    self.dim, 
                    budget= self.a1_budget,
                    active=True,
                    bound_correction='saturate',
                    sigma0 = 2.0,
                    x0 = np.zeros((self.dim,1)),
                    elitist = False
                ).run()
        
        params = {}
        params['x_opt'] = cma.parameters.xopt
        params['pop'] = cma.parameters.population.x.T
        params['pop_f'] = cma.parameters.population.f
        params['stepsize'] = cma.parameters.sigma
        params['C'] = cma.parameters.C
        params['m'] = cma.parameters.m
        params['budget'] = self.total_budget
        
        
        algorithm = A2(problem, verbose = False, seed = np.random.get_state())
        # Set algorithm parameters based on parameters object
        algorithm.set_hyperparams(hparams)
        algorithm.set_params(params)
        
        def stopping_criteria():
            return problem.state.evaluations >= self.total_budget
        
        algorithm.set_stopping_criteria(stopping_criteria)
        algorithm.run()

def safe_df_to_csv(folder_path, file_name, df, append=False):
    """
    Safely saves a DataFrame to a CSV file, ensuring that the target directory exists.

    Parameters
    ----------
    folder_path : str
        The path to the folder where the CSV file should be saved.
    file_name : str
        The name of the CSV file (including .csv extension).
    df : pandas.DataFrame
        The DataFrame to be saved as a CSV file.
    append : bool, optional
        Append to an existing file when True. The default replaces it.
    """
    os.makedirs(folder_path, exist_ok=True)

    output_path = os.path.join(folder_path, file_name)

    if append:
        write_header = not os.path.exists(output_path)

        df.to_csv(
            output_path,
            mode="a",
            header=write_header,
            index=False
        )
    else:
        df.to_csv(output_path, index=False)


def get_ela_level_quantiles(budget):
    """
    Returns the quantiles to be used for ELA level calculation based on the budget. 
    For smaller budgets, not all quantiles are available, so we need to adjust accordingly.

    Parameters
    ----------
    budget : int
        The number of evaluations (budget) for which the ELA level features will be calculated.

    Returns
    -------
    list or str or None
        The quantiles to be used for ELA level calculation. None if no quantiles are available, "default" 
        pflacco's default settings are applicable.
    """
    if budget <= 16:
        return None
    if budget <= 88:
        return [0.50]
    return "default"

def get_hlc_from_fid(fid):
    """
    Returns the high level category based on the fid.

    Parameters
    ----------
    fid : int
        The function ID (fid) of the BBOB instance.

    Returns
    -------
    int
        The high level category corresponding to the given fid.
    """
    if fid in [1, 2, 3, 4, 5]:
        return 1
    elif fid in [6, 7, 8, 9]:  
        return 2
    elif fid in [10, 11, 12, 13, 14]:
        return 3
    elif fid in [15, 16, 17, 18, 19]:
        return 4
    elif fid in [20, 21, 22, 23, 24]:
        return 5

def calculate_ela_features(evaluations, fid, iid, rep, a1_budget, dim, algname):
    """
    This function calculates the ELA features from the given evaluations and returns them in a dictionary.

    Parameters
    ----------
    evaluations : dict
        A dictionary containing the evaluations, where the keys are the evaluation numbers and the values are tuples
        of the form (x, y), where x is the input and y is the objective value.
    fid : int
        The function ID (fid) of the BBOB instance from which the evaluations were obtained.
    iid : int
        The instance ID (iid) of the BBOB instance from which the evaluations were obtained.
    rep : int
        The repetition number of the run from which the evaluations were obtained.
    a1_budget : int
        The candidate switching budget to A2 (the budget at which the switch from A1 to A2 happens).
    dim : int
        The dimension of the BBOB instances to be used.
    algname : str
        The name of the algorithm which was switched to (or "Non-elitist", if no switch was made)

    Final csv will contain the following columns:
    - fid: function ID of the BBOB instance
    - iid: instance ID of the BBOB instance
    - rep: repetition number of the run
    - high_level_category: high level category of the BBOB function
    - a1_budget: the candidate switching budget to A2 (the budget at which the switch from A1 to A2 happens)
    - ela_budget: the number of evaluations (budget) from which the ELA features were calculated
    - a2_algorithm: the name of the algorithm which was switched to (or "Non-elitist" in case no switch occured)
    - Remaining columns: the calculated ELA features
    """
    # Store CPU and elapsed wall-clock time with every ELA snapshot so
    # Slurm-array shards can be merged directly.
    ela_cpu_start = time.process_time()
    ela_wall_start = time.perf_counter()

    # Prepare the data for ELA calculation
    x_cols = [f'x{i}' for i in range(dim)]
    X = np.array([eval[0] for eval in evaluations.values()])
    y = np.array([eval[1] for eval in evaluations.values()], dtype=float)

    budget = len(X)

    features = {}

    features["fid"] = fid
    features["iid"] = iid
    features["rep"] = rep
    
    # Add high level category based on fid
    features["high_level_category"] = get_hlc_from_fid(fid)

    features["a1_budget"] = a1_budget
    features["ela_budget"] = budget
    features["a2_algorithm"] = algname

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        warnings.filterwarnings("ignore", category=UserWarning)

        features.update(calculate_ela_distribution(X, y))
        features.update(calculate_ela_meta(X, y))
        
        # Need to handle different budgets, as not all quantiles are available for smaller budgets
        quantiles = get_ela_level_quantiles(budget)

        if quantiles is not None:
            if quantiles == "default":
                features.update(calculate_ela_level(X, y))
            else:
                features.update(calculate_ela_level(X, y, ela_level_quantiles=quantiles))

        features.update(calculate_dispersion(X, y))

        # Set range of epsilon values for information content to deal with early convergence
        features.update(calculate_information_content(X, y,
                                                    ic_epsilon=np.insert(10 ** np.linspace(start=-7, stop=15, num=1000), 0, 0)))
        
        if budget <= 16:
            features.update(calculate_nbc(X, y, fast_k=2))
        else:
            features.update(calculate_nbc(X, y))

        # features are inf if budget is too small  
        if budget <= 56:
            features.pop('ela_meta.quad_w_interact.adj_r2', None)
            if budget <= 16:
                features.pop('ela_meta.lin_w_interact.adj_r2', None)

        # No runtime features as we only want to consider features that characterise the landscape and do not depend on the hardware
        for key in list(features.keys()):
            if key.endswith('.costs_runtime'):
                features.pop(key)

    features["ela_cpu_time_seconds"] = time.process_time() - ela_cpu_start
    features["ela_wall_time_seconds"] = time.perf_counter() - ela_wall_start
    return features


ALGORITHM_SPECS = (
    (DE, "DE"),
    (MLSL, "MLSL"),
    (PSO, "PSO"),
    (BFGS, "BFGS"),
    (None, "Non-elitist"),
    (None, "Elitist"),
)
DEFAULT_ALGORITHMS = tuple(name for _, name in ALGORITHM_SPECS)


def _collection_root(dim, standalone):
    """Return the run-data directory for one collection mode."""
    if standalone:
        return Path("data") / f"dim_{dim}_standalone" / "run_data"
    return Path("data") / f"dim_{dim}" / "run_data"


def _run_standalone_algorithm(problem, algorithm_class, algname, dim, budget,
                              tracked_parameters):
    """Run one algorithm directly, without passing any A1 state."""
    if algname in {"Elitist", "Non-elitist"}:
        TrackedCMAES(
            tracked_parameters, problem, dim, budget=budget, active=True,
            bound_correction="saturate", sigma0=2.0,
            x0=np.zeros((dim, 1)), elitist=(algname == "Elitist"),
        ).run()
        return []

    algorithm = algorithm_class(problem, verbose=False, seed=np.random.get_state())
    algorithm.set_params({"budget": budget})
    algorithm.set_stopping_criteria(
        lambda: problem.state.evaluations >= budget
    )
    algorithm.run()
    return []


def _run_switched_algorithm(problem, algorithm_class, algname, a1_budget, dim,
                            total_budget, tracked_parameters):
    """Run the original A1-to-A2 experiment and return CMA state snapshots."""
    if algname in {"Elitist", "Non-elitist"}:
        algorithm = From_CMA_To_CMA(
            tracked_parameters, a1_budget, dim, algname, total_budget=total_budget
        )
        algorithm(problem, algname)
        return algorithm.param_history

    algorithm = Switched_From_CMA(
        tracked_parameters, a1_budget, dim, algorithm_class,
        total_budget=total_budget,
    )
    algorithm(problem, algorithm_class)
    return []


def _record_performance(problem, fid, iid, rep, budget_label, algname,
                        total_budget, achieved_regrets, achieved_aucs):
    """Append the final regret and convergence-curve AUC of one run."""
    bounded_evaluations = {
        evaluation: value
        for evaluation, value in problem.function_evals.items()
        if evaluation <= total_budget and np.all(np.abs(value[0]) <= 5)
    }
    if bounded_evaluations:
        best_value = min(bounded_evaluations.values(), key=lambda value: value[1])
        achieved_regrets[(fid, iid, rep, budget_label, algname)] = (
            best_value[1] - problem.optimum.y
        )

    convergence = {
        evaluation: value
        for evaluation, value in problem.best_so_far_evals.items()
        if evaluation <= total_budget
    }
    if convergence:
        items = sorted(convergence.items())
        x_values = [evaluation for evaluation, _ in items]
        y_values = [value[1] - problem.optimum.y for _, value in items]
        achieved_aucs[(fid, iid, rep, budget_label, algname)] = auc(x_values, y_values)


def _write_performance_metrics(data_root, algname, run_tag, dim, output_suffix,
                               achieved_regrets, achieved_aucs):
    """Persist one algorithm's performance tables with the historical schema."""
    metric_columns = ["fid", "iid", "rep", "a1_budget", "algname"]
    regrets_df = pd.DataFrame(
        [
            dict(zip(metric_columns, key), achieved_regret=value)
            for key, value in achieved_regrets.items()
        ],
        columns=[*metric_columns, "achieved_regret"],
    )
    aucs_df = pd.DataFrame(
        [
            dict(zip(metric_columns, key), achieved_auc=value)
            for key, value in achieved_aucs.items()
        ],
        columns=[*metric_columns, "achieved_auc"],
    )
    safe_df_to_csv(
        str(data_root / "achieved_regrets"),
        f"achieved_regrets_{algname}_{run_tag}_{dim}D{output_suffix}.csv",
        regrets_df,
    )
    safe_df_to_csv(
        str(data_root / "achieved_aucs"),
        f"achieved_aucs_{algname}_{run_tag}_{dim}D{output_suffix}.csv",
        aucs_df,
    )


def collect_data(a1_budget, dim, algs_to_run=None,
                 fids=range(1, 25), output_suffix="",
                 standalone=False, iids=None, repetitions=20,
                 total_budget=1000):
    """
    This function runs the optimisation algorithms on the BBOB instances and logs
    their evaluations. It additionally computes ELA features every 50 evaluations
    and saves them to a csv file for later use in model training.
    It also extracts the regrets achieved by the algorithms for creation of the training data.

    Parameters
    ----------
    a1_budget : int
        The candidate switching budget to A2 (the budget at which the switch
        from A1 to A2 happens)

    dim : int
        The dimension of the BBOB instances to be used

    algs_to_run : list of str, optional
        The list of algorithms to run. Possible values are "DE", "MLSL", "PSO", "BFGS", "Non-elitist", "Elitist". 
        If not provided, all algorithms are run. For lower budgets, for which many ELA features are computed, it might be benificial
        to distribute the computation between algorithms across different jobs.

    fids : iterable of int, optional
        Function IDs to process.  Supplying disjoint subsets makes independent
        Slurm-array tasks possible.

    output_suffix : str, optional
        Suffix for output filenames, e.g. ".part-7".  Array tasks must use a
        distinct suffix and be merged after they all complete.

    standalone : bool, optional
        If ``True``, run every algorithm directly from its own native initial
        state.  No A1 CMA-ES run is performed and ``a1_budget`` is recorded as
        zero in the metric files.  The default preserves the switched-run
        collection used by the dynamic selector.

    iids : iterable of int, optional
        Instance IDs to process.  For example, ``range(6, 8)`` runs only
        instances 6 and 7.  If omitted, standalone collection uses instances
        6 and 7; switched collection retains its historical instances 1--7.

    repetitions : int, optional
        Number of independent runs for each ``(fid, iid, algorithm)``.

    total_budget : int, optional
        Evaluation budget for a complete run.  This is the standalone budget;
        in switched mode it remains the total A1+A2 budget.
    """

    ### === 
    trigger = ioh.logger.trigger.OnImprovement()
    algs_to_run = DEFAULT_ALGORITHMS if algs_to_run is None else algs_to_run
    data_root = _collection_root(dim, standalone)
    if iids is None:
        iids = range(1, 8)

    for algorithm_class, algname in ALGORITHM_SPECS:
        if algname not in algs_to_run:
            continue

        if not standalone:
            # We only need to record Non-elitist iff A1_budget is 1000 to avoid redundancy
            if algname == "Non-elitist" and a1_budget != total_budget:
                continue
            if algname != "Non-elitist" and a1_budget == total_budget:
                continue

        # A zero switch budget explicitly denotes a run with no A1 phase,
        # while retaining the established metrics schema.
        metric_budget = 0 if standalone else a1_budget
        run_tag = "B0" if standalone else f"B{a1_budget}"

        # Keep performance results local to this algorithm so its output files
        # can never contain rows produced by another algorithm.
        achieved_regrets = {}
        achieved_aucs = {}

        if not standalone:
            # ELA rows are written once per function below. Remove a previous
            # run's file once here, then append only this run's chunks.
            ela_output_folder = data_root / "ela_features" / f"{algname}_{run_tag}_{dim}D"
            ela_filename = f"ELA_features{output_suffix}.csv"
            ela_output_path = ela_output_folder / ela_filename
            if os.path.exists(ela_output_path):
                os.remove(ela_output_path)

            # Internal state can be large, so write one function's rows at a
            # time.  Standalone baselines deliberately do not collect it.
            params_output_folder = data_root / "internal_state"
            params_filename = f"internal_state_{algname}_{run_tag}_{dim}D{output_suffix}.csv"
            params_output_path = params_output_folder / params_filename
            if os.path.exists(params_output_path):
                os.remove(params_output_path)

        logger = ioh.logger.Analyzer(
            triggers=[trigger],
            folder_name=str(data_root / "raw_evaluations" / f"{algname}_{run_tag}_{dim}D"),
            algorithm_name=algname,
            store_positions=True,
        )
        if algname == "Non-elitist" and not standalone:
            tracked_parameters = TrackedParameters()
        else:
            tracked_parameters = TrackedParameters_switchAlgo()

        logger.watch(tracked_parameters, [x.name for x in fields(tracked_parameters)])
        for fid in fids:
            ela_features = []
            fid_param_rows = []
            for iid in iids:

                problem = IOHProblemWrapper(fid, iid, dim, ProblemClass.BBOB)
        
                # Attach the logger to the problem
                problem.attach_logger(logger)

                for rep in range(repetitions):
                    tracked_parameters.rep = rep
                    tracked_parameters.iid = iid
                    mode = "standalone" if standalone else "with A1/A2 switch"
                    print(f"Running {mode}: function {fid} instance {iid} repetition {rep}, algorithm {algname}, budget {total_budget}")
                    np.random.seed(rep)

                    if standalone:
                        parameter_history = _run_standalone_algorithm(
                            problem, algorithm_class, algname, dim, total_budget,
                            tracked_parameters,
                        )
                    else:
                        parameter_history = _run_switched_algorithm(
                            problem, algorithm_class, algname, a1_budget, dim,
                            total_budget, tracked_parameters,
                        )

                    # Only switched non-elitist CMA-ES produces internal state.
                    for state in parameter_history:
                        state["fid"] = fid
                    fid_param_rows.extend(parameter_history)
            
                    # Calculate ELA features every 50 evaluations and save to csv
                    # === Only do it for Non-elitist
                    if algname == "Non-elitist" and not standalone:
                        for i in range(50, total_budget + 1, 50):
                            # If the algorithm is not Non-elitist, we only calculate features if budget > A1_budget to avoid redundancy
                            if algname != "Non-elitist" and i <= a1_budget:
                                continue

                            current_evaluations = {j: v for j, v in problem.function_evals.items() if j <= i}
                            ela_features.append(calculate_ela_features(current_evaluations, fid, iid, rep, a1_budget, dim, algname))

                     

                    _record_performance(
                        problem, fid, iid, rep, metric_budget, algname,
                        total_budget, achieved_regrets, achieved_aucs,
                    )

                    problem.reset()
                    if standalone:
                        print(f"Finished standalone: function {fid} instance {iid} repetition {rep}, algorithm {algname}", flush=True)
                
                problem.detach_logger()

            if ela_features:
                df = pd.DataFrame(ela_features)
                # If dim is too high, ela_meta.quad_simple.cond might be inf
                if dim == 40:
                    df = df.drop(columns=["ela_meta.quad_simple.cond"], errors="ignore")
                safe_df_to_csv(ela_output_folder, ela_filename, df, append=True)

            if fid_param_rows and algname == "Non-elitist":
                params_df = pd.DataFrame(fid_param_rows)
                metadata_columns = [
                    "fid", "iid", "rep", "iteration", "evaluations"
                ]
                feature_columns = [
                    column for column in params_df.columns if column not in metadata_columns
                ]
                params_df = params_df[metadata_columns + feature_columns]
                safe_df_to_csv(
                    str(params_output_folder),
                    params_filename,
                    params_df,
                    append=True,
                )

        # The internal-state rows have already been appended after each fid.
        # This keeps memory usage bounded for long experiments.

        _write_performance_metrics(
            data_root, algname, run_tag, dim, output_suffix,
            achieved_regrets, achieved_aucs,
        )


def merge_parts(a1_budget: int, algorithm: str, dim: int, suffixes: list[str]) -> Path:
    """Merge parallel standard-BBOB collection files for one budget and algorithm.

    Check that every requested part exists, sort the merged rows by run
    identifiers and save the unsuffixed CSVs. Aggregate the ELA computation
    times into separate text files and retain the original part files.
    """
    if not suffixes or any(not suffix for suffix in suffixes) or len(set(suffixes)) != len(suffixes):
        raise ValueError("Provide a unique, non-empty suffix for every part to merge.")

    root = _collection_root(dim, standalone=False)
    tag = f"{algorithm}_B{a1_budget}_{dim}D"
    files = [
        (root / "achieved_regrets" / f"achieved_regrets_{tag}.csv", ["fid", "iid", "rep"]),
        (root / "achieved_aucs" / f"achieved_aucs_{tag}.csv", ["fid", "iid", "rep"]),
    ]
    if algorithm == "Non-elitist":
        files += [
            (root / "ela_features" / tag / "ELA_features.csv", ["fid", "iid", "rep", "ela_budget"]),
            (
                root / "internal_state" / f"internal_state_{tag}.csv",
                ["fid", "iid", "rep", "evaluations", "iteration"],
            ),
        ]

    part_paths = {
        target: [target.with_name(f"{target.stem}{suffix}.csv") for suffix in suffixes]
        for target, _ in files
    }
    for parts in part_paths.values():
        for part in parts:
            if not part.exists():
                raise FileNotFoundError(f"Missing parallel part: {part}")

    for target, sort_columns in files:
        parts = part_paths[target]
        merged = (
            pd.concat([pd.read_csv(part) for part in parts], ignore_index=True)
            .sort_values(sort_columns)
            .reset_index(drop=True)
        )
        if target.name == "ELA_features.csv":
            timing_outputs = {
                "ela_cpu_time_seconds": "ELA_cpu_time_seconds.txt",
                "ela_wall_time_seconds": "ELA_wall_time_seconds.txt",
            }
            missing = set(timing_outputs) - set(merged.columns)
            if missing:
                raise ValueError(
                    f"Timing columns {sorted(missing)!r} were not found in the part files. "
                    "Run data collection with timing tracking enabled."
                )
            for timing_column, output_name in timing_outputs.items():
                (target.parent / output_name).write_text(f"{merged[timing_column].sum():.9f}\n")
            merged = merged.drop(columns=list(timing_outputs))

        merged.to_csv(target, index=False)
        print(f"Merged {len(parts)} parts ({len(merged)} rows) into {target}")

    return root


if __name__ == "__main__":
    # Read budget from command line argument, default to 500 if not provided
    if len(sys.argv) > 1:
        a1_budget = int(sys.argv[1])
    else:        
        a1_budget = 500

    if len(sys.argv) > 2:
        algorithms_to_run = sys.argv[2].split(",")
    else:
        algorithms_to_run = ["BFGS"]

    if len(sys.argv) > 3:
        dimension = int(sys.argv[3])
    else:
        dimension = 40

    if len(sys.argv) > 4 and sys.argv[4] == "--merge-suffixes":
        if len(sys.argv) != 6:
            raise ValueError("--merge-suffixes requires a comma-separated list of part suffixes")
        for algorithm in algorithms_to_run:
            merge_parts(a1_budget, algorithm, dimension, sys.argv[5].split(","))
        sys.exit(0)

    if len(sys.argv) > 4:
        function_ids = [int(fid) for fid in sys.argv[4].split(",")]
    else:
        function_ids = range(1, 25)

    if len(sys.argv) > 5:
        suffix = sys.argv[5]
    else:
        suffix = ""

    if len(sys.argv) > 6:
        standalone_arg = sys.argv[6].strip().lower()
        if standalone_arg not in {"true", "false"}:
            raise ValueError("standalone must be 'true' or 'false'")
        standalone = standalone_arg == "true"
    else:
        standalone = False

    if len(sys.argv) > 7:
        instance_ids = [int(iid) for iid in sys.argv[7].split(",")]
    else:
        instance_ids = None

    collect_data(
        a1_budget=a1_budget,
        dim=dimension,
        algs_to_run=algorithms_to_run,
        fids=function_ids,
        output_suffix=suffix,
        standalone=standalone,
        iids=instance_ids,
    )
