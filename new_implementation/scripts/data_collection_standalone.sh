#!/bin/bash
# Submit one standalone-baseline collection job per algorithm.
#
# Usage:
#   ./data_collection_standalone.sh [dimensions] [function_ids] [iids]
#
# Examples:
#   ./data_collection_standalone.sh
#   ./data_collection_standalone.sh 40
#   ./data_collection_standalone.sh 5,10 1,2,3
#   ./data_collection_standalone.sh 40 1,2,3 6,7
#
# By default, dimensions 5, 10, 20, and 40 and all BBOB instances (1--7) are
# collected with 20 repetitions and a total budget of 1000 evaluations. Results
# are written below
# data/dim_<dimension>_standalone/run_data.
set -euo pipefail

ENV_PATH="/rwthfs/rz/cluster/home/p0027894/Dynamic_Selector/envs/dynamic_selector_venv"
WORKDIR="/hpcwork/p0027894/Dynamic_Selector/new_implementation"
DIMENSIONS="${1:-5,10,20,40}"
FUNCTION_IDS="${2:-$(seq -s, 1 24)}"
IIDS="${3:-$(seq -s, 1 7)}"
ALGORITHMS=("DE" "MLSL" "PSO" "BFGS" "Non-elitist" "Elitist")


mkdir -p "$WORKDIR/logs"

IFS=',' read -r -a DIMENSION_VALUES <<< "$DIMENSIONS"

for DIMENSION in "${DIMENSION_VALUES[@]}"; do
  for algorithm in "${ALGORITHMS[@]}"; do
    sbatch <<EOF
#!/bin/bash
#SBATCH -A p0027894
#SBATCH --job-name=standalone_${algorithm}_D${DIMENSION}
#SBATCH --output=${WORKDIR}/logs/standalone_${algorithm}_D${DIMENSION}_%j.out
#SBATCH --error=${WORKDIR}/logs/standalone_${algorithm}_D${DIMENSION}_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=4G
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=1

set -euo pipefail
cd "$WORKDIR"
module load GCCcore/12.2.0
module load Python/3.10.8
source "$ENV_PATH/bin/activate"

# Arguments: A1 budget, algorithms, dimension, FIDs, suffix, standalone mode,
# and IIDs. B0 is recorded automatically in standalone mode.
PYTHONPATH="$WORKDIR/src" python -m data_collection.data_collection 0 "$algorithm" "$DIMENSION" "$FUNCTION_IDS" "" true "$IIDS"
EOF
  done
done
