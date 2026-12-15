#!/bin/bash
#SBATCH --job-name=morphem_extraction
#SBATCH --account=aip-gregorys
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/project/aip-gregorys/shared/AML_dtp_morpho/logs/morphem_%j.out
#SBATCH --error=/project/aip-gregorys/shared/AML_dtp_morpho/logs/morphem_%j.err

set -euo pipefail

module --force purge
module load StdEnv/2023 python/3.11.5
module load scipy-stack
module load opencv

source /project/6101831/yyx01056/morphem_env/bin/activate

export HF_HOME="/project/6101831/yyx01056/hf_cache"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo "Python: $(which python)"

nvidia-smi

python -u /project/aip-gregorys/shared/AML_dtp_morpho/script/extract_blast_morphem.py \
    --hf-home "$HF_HOME" \
    --patients P51 P52 P53 P56 P57 P58 \
    --crop-size 80 \
    --min-size-px 400 \
    --max-size-px 8000 \
    --batch-size 128

echo "End time: $(date)"


