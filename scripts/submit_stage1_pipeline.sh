#!/bin/bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p runs

ASSETS_JOB_ID="$(sbatch --parsable slurm/submit_stage1_download_prepare.sbatch)"
EVAL_JOB_ID="$(sbatch --parsable --dependency=afterok:${ASSETS_JOB_ID} slurm/submit_rtx6000_stage1_eval.sbatch)"

echo "assets_job_id=${ASSETS_JOB_ID}"
echo "eval_job_id=${EVAL_JOB_ID}"
