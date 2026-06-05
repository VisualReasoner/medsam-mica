#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p runs

DATASETS=(
  flare22_ct
  msd_prostate_mri
  msd_hippocampus_mri
  camus_us
  kvasir_seg_endoscopy
)

for DATASET_NAME in "${DATASETS[@]}"; do
  OUTPUT_DIR="${REPO_ROOT}/runs/stage1_eval_${DATASET_NAME}"
  JOB_ID="$(
    sbatch --parsable \
      --job-name="mica_${DATASET_NAME}" \
      --output="${REPO_ROOT}/runs/slurm-stage1-${DATASET_NAME}-%j.out" \
      --export=ALL,DATASETS="${DATASET_NAME}",OUTPUT_DIR="${OUTPUT_DIR}",SKIP_PREPARE=1 \
      slurm/submit_rtx6000_stage1_eval.sbatch
  )"
  echo "${DATASET_NAME}=${JOB_ID}"
done
