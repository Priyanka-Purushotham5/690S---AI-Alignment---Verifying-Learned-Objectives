#!/bin/bash
#SBATCH -J varcert-gen
#SBATCH -p gpu-preempt,gpu
#SBATCH --gpus=1
#SBATCH --constraint=a100|l40s|a40
#SBATCH --mem=48G
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH -o logs/gen-%j.out

set -x
mkdir -p logs
module load python/3.11 2>/dev/null || module load python
source ~/venvs/varcert/bin/activate
cd ~/varcert

python scripts/gpu/01_generate.py \
    --prompts data/prompts.jsonl \
    --n 256 \
    --out candidates/ \
    --vllm
