# Dynamic algorithm selection

## Folder structure

```text
new_implementation/
├── src/
│   ├── algorithm_selection/
│   │   ├── dynamic_selector.py          # Train and evaluate the dynamic selector
│   │   ├── static_selection_model.py   # Train and evaluate fixed-budget selectors
│   │   └── interpolation_evaluate.py   # Prepare features and evaluate on interpolations
│   ├── data_collection/                # Standard BBOB and interpolation data collection
│   ├── internal_state_features/        # tsfresh extraction, selection and imputation
│   ├── optimisation_algorithms/        # Optimizer implementations and parameters
│   ├── performance_analysis/           # Performance comparisons and plotting
│   └── pflacco/                        # ELA feature calculation
├── scripts/                            # Slurm submission and data-merging scripts
├── data/                               # Collected run data and prepared training data
├── models/                             # Trained models and preprocessing artifacts
├── results/                            # Selector evaluation results
├── plots/                              # Generated plots
└── logs/                               # Slurm job output and error logs
```

Experimental artifacts are organized by dimension, with standard BBOB data
under `dim_<D>` and interpolation data under `dim_<D>_interpolation`. Standalone
runs use the corresponding directories with the `_standalone` suffix. The
`run_data` directory contains the collected evaluations, metrics and features,
while `training_data` contains prepared model inputs. Models and selector
results are further organized by performance metric and feature study.

Run the commands below from `new_implementation` with `src` on the Python path.

## Data collection workflow

The function `collect_data()` creates the offline data used by the dynamic selector. It runs the optimization algorithms on BBOB instances, records their evaluation traces, computes performance metrics, and extracts ELA features from the observed search trajectory.

The default setup is:

- **Benchmark:** 24 BBOB functions
- **Instances:** 1–7
- **Repetitions:** 20 runs per `(fid, iid)` combination
- **Overall evaluation budget:** 1000 function evaluations
- **Candidate switching budgets:** every 50 evaluations
- **Initial algorithm (A1):** Non-elitist CMA-ES
- **Candidate A2 algorithms:**
  - Elitist CMA-ES
  - PSO
  - DE
  - BFGS
  - MLSL

Each run starts with the A1 algorithm. For every candidate switching budget, the state reached by A1 is reused to warm-start each candidate A2 algorithm. This produces the offline reference data needed to ask questions such as:

- Which algorithm would have been best if we switched at this budget?
- Would it have been better to switch now or wait for a later budget?
- What ELA features were visible at the time the selector would have had to decide?

The full-budget Non-elitist CMA-ES run provides the no-switch baseline and
the predictor features used for decisions at budgets B50 through B950.

### Standalone baselines

`collect_data()` can also collect direct, non-switched baselines by passing
`standalone=True`.  In this mode DE, MLSL, PSO, BFGS, and both CMA-ES variants
are initialized from scratch, run for the full budget, and have their raw IOH
traces, regrets, and AUCs saved.  It deliberately skips ELA extraction and
internal-state logging.  There is no A1 phase; metric rows use
`a1_budget=0` to make that explicit.  For the requested 20 runs on BBOB
instances 6 and 7, for example:

```python
collect_data(
    a1_budget=0, dim=40, standalone=True, iids=range(6, 8),
    repetitions=20,
)
```

Standalone outputs are stored below `data/dim_<D>_standalone/run_data` and use
`B0` in their file names, e.g. `achieved_aucs_DE_B0_40D.csv`.  They therefore
cannot overwrite switched-run data.

### Generated data

The data collection writes four kinds of data.

1. **Raw logger data**

   Complete IOH logger traces are stored for every

   ```
   (fid, iid, rep, A2_algorithm, switching_budget)
   ```

   combination.

2. **Performance metrics**

   CSV files contain the achieved regret and achieved AUC for every

   ```
   (fid, iid, rep, A2_algorithm, switching_budget)
   ```

   combination.

3. **ELA feature data**

   ELA feature files contain one row for every

   ```
   (fid, iid, rep, a2_algorithm, a1_budget, ela_budget)
   ```

   combination.

   Here,

   - `a1_budget` is the budget assigned to A1 (1000 in the no-switch run).
   - `ela_budget` is the number of evaluations used to compute the ELA feature vector.

   ELA features are computed at 50-evaluation checkpoints from the full-budget
   Non-elitist CMA-ES run. The same A1 predictor features can then be used for
   every candidate A2 algorithm.

4. **Internal-state data**

   Raw CMA-ES state observations from the full-budget Non-elitist run are saved
   in `run_data/internal_state/`. These trajectories are used to extract
   budget-specific tsfresh features for the internal-state feature studies.

## Running the selector

The selector is implemented in `src/algorithm_selection/dynamic_selector.py`. It uses three model types:

- **Selection models** choose the algorithm to use if a switch is made at a given budget.
- **Lookahead models** predict future performance targets `t_0`, `t_1`, ... from the current ELA features.
- **Switching models** decide whether the selector should switch now or keep waiting.

At evaluation time, the selector iterates over the candidate budgets. At each budget it computes the current ELA feature vector, augments it with lookahead predictions, asks the switching model whether to switch, and then uses the selection model to choose the A2 algorithm if a switch is made.

Run the selector from the `new_implementation` directory with `src` on the
Python path:

```bash
cd Dynamic_Selector/new_implementation
PYTHONPATH=src python -m algorithm_selection.dynamic_selector --mode build-switch-data
```

The default paths are:

```text
base data path:    ./data
base model path:   ./models
base results path: ./results
```

The command-line interface uses `./data`, `./models`, and `./results`. For the
default 40-dimensional regret experiment with ELA features, the effective
directories are:

```text
raw data:      ./data/dim_40/run_data
training data: ./data/dim_40/training_data/regret/ela
models:        ./models/dim_40/regret/ela
results:       ./results/dim_40/regret/ela
```

Raw inputs produced by `data_collection.py` are read from `run_data`. Derived
training tables, models, and results are separated by metric and feature study
(`ela`, `internal_state`, or `ela_internal_state`).

### Feature studies

Use `--feature-study` to choose the predictors given to every selection,
lookahead, and switching model. Train and evaluate a given experiment with the
same setting; its derived tables, models, and results are kept in a separate
feature-study directory.

- `ela` (default) uses the ELA features computed from the B1000 Non-elitist
  CMA-ES trajectory and truncated at the candidate budget. It needs only the
  normal collected ELA files.
- `internal_state` uses tsfresh features extracted from the recorded internal
  state of that same Non-elitist CMA-ES trajectory. Before training, create a
  matrix for every candidate budget with
  `bash scripts/select_internal_state_features.sh`. The selector reads
  `data/dim_<D>/training_data/internal_state_features/feature_matrices/selected_feature_matrix_B<B>.csv`.
- `ela_internal_state` joins both feature sets by `(fid, iid, rep)`. Internal
  state columns are stored with an `is__` prefix, so they cannot collide with
  ELA column names.

The internal-state preprocessing selects tsfresh features using only training
instances 1--5, while retaining rows for instances 6--7 for evaluation. It
requires the B1000 Non-elitist internal-state file produced by the standard
collector.

Parallel tsfresh extraction can return the same features in a different column
order between runs. Random Forest feature selection depends on the input column
order even with a fixed random seed. To reproduce an existing experiment, use
`--feature-order-file` with the original budget-specific imputation CSV, which
records the feature order used during training. The extraction, imputation
statistics and feature selection are then recomputed using that order. For
example, reproduce the dimension-5 features at budget 50 in a separate directory.

```bash
PYTHONPATH=src python -m internal_state_features.select_internal_state_features \
  --dimension 5 --budget 50 \
  --feature-order-file data/dim_5/training_data/internal_state_features/imputation/imputation_B50.csv \
  --output-dir results_check/features_D5_B50
```

The available execution modes are:

```text
build-switch-data   Build switching-model training data from stored selection and lookahead tables.
train               Train selection, lookahead, and switching models.
evaluate            Load trained models and evaluate on the test instances.
train-evaluate      Train models and then evaluate them in the same run.
```

### Training

If the intermediate training tables already exist, train the final models with:

```bash
PYTHONPATH=src python -m algorithm_selection.dynamic_selector --mode train --training-data-is-stored
```

This trains, for every switching budget:

- a selection model,
- one lookahead model per `t_*` target column,
- switching-model variants for each lookahead count, and
- the predictor feature scaler.

Trained ELA models are stored in `./models/dim_40/regret/ela` by default.

If the intermediate training tables should be recreated from the collected raw data, omit `--training-data-is-stored`:

```bash
PYTHONPATH=src python -m algorithm_selection.dynamic_selector --mode train
```

As training data, the selector uses all runs on instances **1–5**.

### Evaluation

Evaluate stored models with:

```bash
PYTHONPATH=src python -m algorithm_selection.dynamic_selector --mode evaluate --lookahead-count 0
```

`--lookahead-count` selects one of the pre-trained switching-model variants
(0--20). Evaluation loads the models from
`./models/dim_40/regret/ela` by default. Each budget directory contains:

```text
selection_model.joblib
lookahead_models.joblib
feature_scaler.joblib
feature_columns.joblib
switching_models/lookahead_<N>/switching_model.joblib
```

To train and evaluate in one run:

```bash
PYTHONPATH=src python -m algorithm_selection.dynamic_selector --mode train-evaluate \
  --training-data-is-stored --lookahead-count 0
```

The `evaluate()` method runs the selector on the test set, i.e., all runs on
instances **6** and **7**. The default ELA output is written to
`results/dim_40/regret/ela/lookahead_<N>/selector_results.csv` and contains,
for each test run,

- the performance of the VBS,
- the performance of the selector,
- the algorithm and switching budget chosen by the selector, and
- the performance of the five-choice selection model at each fixed switching budget (`static_B50` through `static_B950`), and
- the performance of the no-switch baseline (`no_switch`).

### Python API

The same workflow can be run from Python:

```python
from algorithm_selection.dynamic_selector import DynamicSelector

selector = DynamicSelector(
    data_path="./data",
    results_path="./results",
    model_path="./models",
    load_models=False,
)

selector.train_models(training_data_is_stored=True)
selector.evaluate(lookahead_count=0)
```

With the defaults above, the instance uses
`./data/dim_40/run_data`, `./data/dim_40/training_data/regret/ela`,
`./models/dim_40/regret/ela`, and `./results/dim_40/regret/ela`.

To evaluate already trained models:

```python
from algorithm_selection.dynamic_selector import DynamicSelector

selector = DynamicSelector(
    data_path="./data",
    results_path="./results",
    model_path="./models",
    load_models=True,
)

selector.evaluate(lookahead_count=0)
```

## Static algorithm selection

`src/algorithm_selection/static_selection_model.py` trains a separate
six-choice selector for each candidate budget (B50 through B950). Each model
makes one algorithm selection decision at its predetermined budget.

For a budget `B`, its candidates are the five A2 algorithms reached by
switching at `B` (`Elitist`, `PSO`, `DE`, `BFGS`, and `MLSL`) plus the
no-switch `Non-elitist` CMA-ES baseline evaluated at the full budget. The
model is trained with instances 1--5 and evaluated on instances 6--7. It uses
the same feature-study choices as the dynamic selector: `ela`,
`internal_state`, and `ela_internal_state`.

### Training

For each budget, `create_training_data()` merges the A1 predictor features
with the achieved performance of the six candidates by `(fid, iid, rep)`.
The performance targets are normalized jointly per BBOB function to
`[1e-12, 1]`, and the predictor features are MinMax-scaled across the training
runs. A random forest-based performance model learns to rank the six choices.

Train the default 40-dimensional ELA/regret models with:

```bash
PYTHONPATH=src python -m algorithm_selection.static_selection_model --mode train
```

Use the optional `--dimension`, `--metric` and `--feature-study` arguments to
configure the experiment, and `--data-path`, `--model-path` and `--results-path`
to set the base directories. Training stores one model, feature scaler and
feature column list per budget under:

```text
models/dim_40/regret/ela/static_selection_models/budget_<B>/
```

Each budget directory contains `selection_model.joblib`, `feature_scaler.joblib`
and `feature_columns.joblib`.

### Evaluation

Evaluate the saved models on standard BBOB test instances:

```bash
PYTHONPATH=src python -m algorithm_selection.static_selection_model --mode evaluate
```

Use `--mode train-evaluate` to perform both steps in a single run. During
evaluation, predictors are clipped to their training ranges and transformed
using the saved scaler. The selected algorithm determines which previously
collected performance value is retrieved. Selecting Non-elitist continues
A1 for the full 1000-evaluation budget.

Evaluation writes one row per test run and candidate budget, including the
chosen algorithm, its achieved metric, and the six-choice virtual-best-solver
metric, to:

```text
results/dim_40/static/regret/ela/selector_results.csv
```

The static VBS is the best of the six candidate outcomes at the given budget.
The dynamic VBS considers all switching budgets as well as the no-switch
outcome.

To submit the configured dimension, metric and feature-study jobs on Slurm:

```bash
bash scripts/static_selection_model.sh
```

## Interpolation experiments

Interpolation experiments are a separate selector-test dataset. Each problem
is a `ManyAffine` mixture of two BBOB functions: the repository defines ten
function pairs and five mixture weights (`alpha = 0.9, 0.7, 0.5, 0.3, 0.1`),
for 50 interpolation specifications. They use instances 6 and 7 only, so they
are evaluated with models trained on the standard BBOB collection rather than
used to train those models. Each interpolation is identified by the two BBOB
function IDs `fid_a` and `fid_b` and the weight `alpha`. The corresponding
ManyAffine weights are `alpha` and `1 - alpha`.

### Data collection

To collect the complete interpolation grid for dimensions 5, 10, 20, and 40,
submit:

```bash
bash scripts/interpolation_data_collection.sh [repetitions]
```

The script collects the five switch destinations for B50 through B950. It
also submits one B1000 Non-elitist job per interpolation specification to
produce ELA and internal-state data, then merges those shards automatically.
All outputs are kept separate from the standard collection under
`data/dim_<D>_interpolation/run_data`.

The underlying collector is
`src/data_collection/interpolation_data_collection.py`. For example, collect
the switching outcomes at budget 150 in dimension 5 with 20 repetitions:

```bash
PYTHONPATH=src python -m data_collection.interpolation_data_collection 150 \
  --dimension 5 --repetitions 20
```

### Preparing internal-state features

For `internal_state` or `ela_internal_state`, prepare the interpolation
tsfresh matrices once before evaluation. At each budget, the preparation step
extracts features from the truncated Non-elitist CMA-ES state trajectories,
keeps the standard BBOB selected feature columns and applies the imputation
statistics fitted on the standard BBOB training instances.

```bash
PYTHONPATH=src python -m algorithm_selection.interpolation_evaluate \
  --dimension 40 --prepare-internal-state-features
```

Pass `--internal-state-budget 150` to prepare a single budget. The resulting
matrices are cached under:

```text
data/dim_<D>_interpolation/training_data/internal_state_features/feature_matrices/selected_feature_matrix_B<B>.csv
```

Existing matrices are reused for every metric and lookahead count. The ELA
feature study reads its predictor features directly from the collected ELA CSV.

### Dynamic selector evaluation

First train the standard BBOB dynamic selector for the matching dimension,
metric and feature study. Then evaluate the trained models on the interpolation
data:

```bash
PYTHONPATH=src python -m algorithm_selection.interpolation_evaluate \
  --dimension 40 --metric regret --feature-study ela --lookahead-count 0
```

For the combined feature study, run after preparing the internal-state matrices:

```bash
PYTHONPATH=src python -m algorithm_selection.interpolation_evaluate \
  --dimension 40 --metric regret --feature-study ela_internal_state \
  --lookahead-count 0
```

The evaluator reuses the standard BBOB selection, lookahead and switching
models and feature scalers. It assigns internal numerical FIDs to align the
features and achieved metrics using `(fid, iid, rep)`. Predictor features are
clipped to the training ranges, and the dynamic selector is simulated using
the recorded optimization outcomes. The results restore `fid_a`, `fid_b` and
`alpha` to identify each interpolation.

Evaluation results are written to
`results/dim_<D>_interpolation/<metric>/<feature-study>/lookahead_<N>/selector_results.csv`.

### Static selector evaluation

The six-choice static selector can be evaluated on the same interpolation
functions after its standard-BBOB models have been trained. It reuses those
models under `models/dim_<D>/<metric>/<feature-study>/static_selection_models/`
and writes interpolation results to
`results/dim_<D>_interpolation/static/<metric>/<feature-study>/selector_results.csv`:

```bash
PYTHONPATH=src python -m algorithm_selection.static_selection_model \
  --mode evaluate --interpolation --dimension 40 --metric regret \
  --feature-study ela_internal_state
```

`scripts/interpolation_evaluate.sh` submits these static evaluations for every
configured dimension, metric, and feature study, with the same internal-state
feature-preparation dependency as the dynamic evaluations. It submits dynamic
evaluation jobs for lookahead counts 0–20 and prepares the required cached
matrices before starting either type of evaluation.

```bash
bash scripts/interpolation_evaluate.sh
```

For static evaluation alone, `scripts/static_selection_model_interpolation.sh`
uses the saved static models and existing feature matrices for its configured
experiments.

### Standalone interpolation baselines

To measure each optimizer on the interpolation functions from its own initial
state, submit standalone runs with:

```bash
bash scripts/interpolation_standalone.sh [dimensions] [repetitions] [interpolation_ids]
```

For example, `bash scripts/interpolation_standalone.sh 40 20` runs all 50
mixtures at dimension 40 for 20 repetitions. The six optimizers run separately
with the full evaluation budget. Their achieved regret and AUC are written
under `data/dim_<D>_interpolation_standalone/run_data/achieved_{regrets,aucs}` with
`B0` in the filename (for example, `achieved_aucs_DE_B0_40D.csv`). Metric rows use
`a1_budget=0`, and interpolation identity remains recorded in `fid_a`,
`fid_b`, and `alpha` columns. These files are distinct from the switched
`B50`–`B1000` interpolation data.
