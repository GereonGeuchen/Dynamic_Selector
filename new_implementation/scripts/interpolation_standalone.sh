#!/bin/bash
# Submit standalone runs for each optimizer on the interpolation functions.
#
# Usage: bash scripts/interpolation_standalone.sh [dimensions] [repetitions] [interpolation_ids]
# Example: bash scripts/interpolation_standalone.sh 40 20 1,2,3
set -euo pipefail

ENV_PATH="/rwthfs/rz/cluster/home/p0027894/Dynamic_Selector/envs/dynamic_selector_venv"
WORKDIR="/hpcwork/p0027894/Dynamic_Selector/new_implementation"
DIMENSIONS="${1:-5,10,20,40}"
REPETITIONS="${2:-20}"
INTERPOLATION_IDS="${3:-$(seq -s, 1 50)}"
ALGORITHMS=("DE" "MLSL" "PSO" "BFGS" "Non-elitist" "Elitist")

mkdir -p "$WORKDIR/logs"
IFS=',' read -r -a DIMENSION_VALUES <<< "$DIMENSIONS"

for DIMENSION in "${DIMENSION_VALUES[@]}"; do
  for algorithm in "${ALGORITHMS[@]}"; do
    sbatch <<EOF
#!/bin/bash
#SBATCH -A p0027894
#SBATCH --job-name=interpolation_standalone_${algorithm}_D${DIMENSION}
#SBATCH --output=${WORKDIR}/logs/interpolation_standalone_${algorithm}_D${DIMENSION}_%j.out
#SBATCH --error=${WORKDIR}/logs/interpolation_standalone_${algorithm}_D${DIMENSION}_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=4G
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=1

set -euo pipefail
cd "$WORKDIR"
module load GCCcore/12.2.0
module load Python/3.10.8
source "$ENV_PATH/bin/activate"
PYTHONPATH="$WORKDIR/src" python -m data_collection.interpolation_data_collection \
  0 --dimension "$DIMENSION" --algorithms "$algorithm" \
  --repetitions "$REPETITIONS" --interpolation-ids "$INTERPOLATION_IDS" --standalone
EOF
  done
done
