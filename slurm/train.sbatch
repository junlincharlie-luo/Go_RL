#!/bin/bash
#SBATCH --job-name=alphago_zero
#SBATCH --partition=gpu-ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

# Load modules
module load cuda/12.5

# Set up conda
export PATH="$HOME/miniconda3/bin:$PATH"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate alphago_zero

# Set working directory
cd "$SLURM_SUBMIT_DIR"

# Create output directories
mkdir -p logs checkpoints

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Start time: $(date)"

# Run training pipeline
python3 scripts/run_full_pipeline.py \
    --config config/default.yaml \
    ${RESUME:+--resume $RESUME}

echo "End time: $(date)"
