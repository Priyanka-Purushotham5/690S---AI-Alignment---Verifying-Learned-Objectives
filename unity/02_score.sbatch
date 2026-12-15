#!/bin/bash
#SBATCH -J varcert-score
#SBATCH -p gpu-preempt,gpu
#SBATCH --gpus=1
#SBATCH --constraint=a100|l40s|a40
#SBATCH --mem=64G
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH -o logs/score-%j.out

set -x
mkdir -p logs
module load python/3.11 2>/dev/null || module load python
source ~/venvs/varcert/bin/activate
cd ~/varcert

python scripts/gpu/02_score_and_features.py \
    --candidates candidates/ \
    --out scored/ \
    --gold Skywork/Skywork-Reward-V2-Llama-3.1-8B \
    --gold2 internlm/internlm2-7b-reward \
    --backbone Qwen/Qwen2.5-1.5B-Instruct \
    --batch 8
