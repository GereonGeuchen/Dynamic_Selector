#!/bin/bash
#SBATCH -A p0027894
#SBATCH --job-name=plots
#SBATCH --output=logs/plots_%j.out
#SBATCH --error=logs/plots_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=8G
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=1

set -euo pipefail

cd /hpcwork/p0027894/Dynamic_Selector/new_implementation
module load GCCcore/12.2.0
module load Python/3.10.8
source /hpcwork/p0027894/Dynamic_Selector/envs/plot_venv/bin/activate

python -u src/performance_analysis/plots.py
