#!/bin/bash
# Step 2: MACE-MH-1 relaxation of the gathered shards, one GPU array task per shard.
# Submit from the repository root:
#   mkdir -p mace_benchmark/logs && sbatch mace_benchmark/relax_array.sbatch
# Adjust the GPU request and the environment activation to your cluster.
#SBATCH --job-name=mace_relax
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4000
#SBATCH --time=24:00:00
#SBATCH --array=0-19
#SBATCH --requeue
#SBATCH --output=mace_benchmark/logs/relax-%A_%a.out

# conda activate puckerflow-mace
export MACE_HEAD=omol                       # MACE-MH-1 head used in the paper
# export MACE_MODEL=/path/to/mace-mh-1.model  # default: models/mace-mh-1.model
python -u mace_benchmark/relax_shard.py "$SLURM_ARRAY_TASK_ID"   # resumable; safe to requeue
