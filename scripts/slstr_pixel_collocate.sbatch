#!/bin/bash
# Slurm array job: SLSTR-pixel × ACM-CAP/A-CTH collocation, one day per task.
#
#   sbatch --export=ALL,MONTH=2025-12 --array=1-31 scripts/slstr_pixel_collocate.sbatch
#   sbatch --export=ALL,MONTH=2026-04,PLATFORM=slstrb --array=1-30 scripts/slstr_pixel_collocate.sbatch
#
# Writes per-frame CSVs to validation_data/slstr_pixel_acmcap_<platform>_<month>/<DD>/
# and one merged CSV per day next to them. Resumes cleanly: frames whose CSV
# already exists are skipped.

#SBATCH --partition=standard
#SBATCH --account=nceo_aerosolfire
#SBATCH --job-name=slstr-pixel
#SBATCH --time=03:00:00
#SBATCH --mem=8000
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/slurm-%x-%A_%a.out
#SBATCH --error=logs/slurm-%x-%A_%a.err
#SBATCH --qos=short

set -euo pipefail

MONTH=${MONTH:?set MONTH=YYYY-MM}
PLATFORM=${PLATFORM:-slstra}
SLSTR_ROOT=/gws/ssde/j25a/cloud_ecv/data_out/slstr/v5.1_new_snowice/${PLATFORM}/l2b

DAY=$(printf "%02d" "$SLURM_ARRAY_TASK_ID")
START="${MONTH}-${DAY}T00:00:00Z"
END=$(date -u -d "${MONTH}-${DAY} +1 day" +%Y-%m-%dT%H:%M:%SZ)

cd /gws/pw/j07/nceo_aerosolfire/rsong/project/cloud_cci
OUT_ROOT="validation_data/slstr_pixel_acmcap_${PLATFORM}_${MONTH}"
mkdir -p "$OUT_ROOT/$DAY" logs

echo "[$(date)] task=${SLURM_ARRAY_TASK_ID} platform=${PLATFORM} start=${START} end=${END}"

python3 -u -m validation slstr-pixel-collocate \
    --start "$START" \
    --end "$END" \
    --slstr-root "$SLSTR_ROOT" \
    --out "$OUT_ROOT/$DAY" \
    --merged "$OUT_ROOT/${PLATFORM}_acmcap_pixels_${MONTH}-${DAY}.csv"

echo "[$(date)] task=${SLURM_ARRAY_TASK_ID} done"
