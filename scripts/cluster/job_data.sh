#!/bin/bash
#SBATCH --job-name rewire_data
#SBATCH -p zen4_0768
#SBATCH --qos zen4_0768
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# The datasets, fetched on a compute node without a GPU:  bash scripts/cluster/submit.sh data
# It can be submitted again: what is complete is not fetched twice, and an interrupted download continues.
# If this node cannot reach the network, the job says so at once; then run the same on the login node instead:
#   nohup bash scripts/cluster/get_data.sh > "$SCRATCH/rewire_work/logs/get_data_login.out" 2>&1 &
REPO="${REPO:-${DATA:?DATA is not set}/rewire_clinic}"; . "$REPO/scripts/cluster/paths.sh" || exit 2; activate_env || exit 2; cd "$REPO" || exit 2
job_header "datasets"
if ! curl -sI --max-time 30 https://zenodo.org/records/5640517 >/dev/null 2>&1; then
  echo "[STOP] this node cannot reach zenodo.org. Run it on the login node instead:"
  echo "       nohup bash $REPO/scripts/cluster/get_data.sh > $WORK/logs/get_data_login.out 2>&1 &"; exit 3
fi
bash scripts/cluster/get_data.sh; rc=$?
echo "===== the data job ended with code $rc at $(date '+%Y-%m-%d %H:%M:%S') (0: all three datasets are in place) ====="; exit $rc
