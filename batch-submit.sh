#!/bin/bash
# Submit from the repository directory: sbatch batch-submit.sh
#SBATCH --job-name=tokenizer-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=8:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:1
#SBATCH --output=output_logs.txt
#SBATCH --error=output_logs.txt
#SBATCH --mail-user=m4sedagh@uwaterloo.ca
#SBATCH --mail-type=ALL

# Stop if environment setup or a command fails.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"

# Initialize Conda explicitly for the non-interactive batch shell.
# source /opt/anaconda3/etc/profile.d/conda.sh
# conda activate mlp

exec uv run cs336_basics/pretokenization_example.py train.py
