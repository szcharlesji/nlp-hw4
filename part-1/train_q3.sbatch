#!/bin/bash
#SBATCH --account=csci_ga_2590_001-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --job-name=nlp_hw4_part1
#SBATCH --output=q3.out
#SBATCH --requeue

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start: $(date)"
echo "Partition: $SLURM_JOB_PARTITION"
echo "GPUs: $SLURM_GPUS_ON_NODE"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "---"

singularity exec --nv --overlay /scratch/cj2220/nlp_hw4/part-1/overlay-15GB-500K.ext3:rw /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif /bin/bash -c "
source /ext3/env.sh && conda activate nlp_hw4 && \
python3 main.py --train_augmented --eval_transformed && \
python3 main.py --eval --model_dir out_augmented
"

echo "---"
echo "Exit code: $?"
echo "End: $(date)"