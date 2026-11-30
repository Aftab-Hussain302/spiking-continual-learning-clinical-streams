#!/bin/bash
#SBATCH --job-name rewire_campaign
#SBATCH -p zen4_0768_h100x4
#SBATCH --qos zen4_0768_h100x4
# (the cards are asked for by submit.sh: a whole node with its four cards, or CARDS=1, 2 or 3 cards of a shared node)
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# The complete campaign on one whole node (four cards, all its cores and memory):  bash scripts/cluster/submit.sh campaign
#   TUEV_LABEL=window bash scripts/cluster/submit.sh campaign      another labelling rule of hospital 2 (centre, window or pattern)
#   ONLY_PREPARE=1 bash scripts/cluster/submit.sh campaign --time=03:00:00     caches and checks only, nothing trained
#   CARDS=2 bash scripts/cluster/submit.sh campaign                            two cards of a shared node (the launcher uses every card it gets)
# What it does, in this order:
#   A  steps 1 to 4 of scripts/run_everything.py: the machine and the tests; the caches of streams A (hospital 1), B (hospitals 1
#      and 2) and C (mass spectra), with the encoder chosen on the development cohort; the data check against the releases
#   B  if the records of the earlier campaign are in $ARCHIVE: are the caches of streams A and C the ones that campaign used?
#   C  steps 5 to 7: pre-flight (every learner and stage once on short streams), then the 498 units (A 381, B 61, C 56),
#      spread over the cards; figures, tables and zips
#   D  if the earlier records are there: every unit of streams A and C against its record on the other machine
#   E  the final zips, copied to $KEEP: REWIRE_final_<stamp>.zip (results, records, logs) and REWIRE_figures_<stamp>.zip
# The same command continues a job that ended early (time limit, node failure): finished units and caches are kept.
REPO="${REPO:-${DATA:?DATA is not set}/rewire_clinic}"; . "$REPO/scripts/cluster/paths.sh" || exit 2; activate_env || exit 2; cd "$REPO" || exit 2
MAX_HOURS="${MAX_HOURS:-20}"           # no new training unit is started after this many hours of training; the job's own limit is 24 h
READERS="${READERS:-96}"               # CPU processes that read and filter the recordings
job_header "campaign"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader 2>&1
for d in "$HMS/train_eegs" "$TUEV/edf" "$DRIAMS/DRIAMS-A"; do [ -d "$d" ] || { echo "[STOP] no such folder: $d  (bash scripts/cluster/submit.sh data fetches hospital 1 and the spectra)"; exit 2; }; done
[ -f "$ENVDIR/pip_freeze.txt" ] && cp "$ENVDIR/pip_freeze.txt" "$WORK/cache/environment.txt"
RUN="$WORK/runs/$RUN_NAME"; LOG="$WORK/logs/rewire_campaign_${SLURM_JOB_ID:-0}.out"
ARGS=(--hms "$HMS" --driams "$DRIAMS" --tuev "$TUEV" --work "$WORK" --name "$RUN_NAME" --max-hours "$MAX_HOURS" --workers "$READERS" --skip-verify --tuev-label "${TUEV_LABEL:-centre}")
[ "${FORCE:-0}" = 1 ] && ARGS+=(--force)

OLD=""                                 # the earlier campaign, for the comparison of the two machines
REC=$(ls "$ARCHIVE"/*REWIRE_records_*.zip 2>/dev/null | sort | tail -1)
if [ -n "$REC" ]; then
  OLD="$WORK/earlier_campaign"; [ -d "$OLD/clinic_final/parts" ] || { mkdir -p "$OLD" && python3 -m zipfile -e "$REC" "$OLD" && echo "earlier campaign unpacked: $REC"; }
  OLD=$(dirname "$(find "$OLD" -maxdepth 3 -name cache_id.json | head -1)" 2>/dev/null); [ -f "$OLD/cache_id.json" ] || OLD=""
fi

echo; echo "===== A: machine, caches, data check ====="
python3 scripts/run_everything.py "${ARGS[@]}" --only-prepare; rc=$?
[ $rc -eq 0 ] || { echo "===== stopped in the preparation (code $rc); nothing was trained ====="; exit $rc; }

if [ -n "$OLD" ]; then
  echo; echo "===== B: the caches of streams A and C against the earlier campaign ($OLD) ====="
  python3 scripts/check_resume.py check --run "$OLD" --cache "$WORK/cache" --report "$WORK/cache/cache_vs_a6000.txt"
  echo "(code $?; 0: the same data and the same streams as the earlier campaign. A difference does not stop this run: it is a complete campaign of its own, and step D shows what the difference does to the numbers.)"
fi
[ "${ONLY_PREPARE:-0}" = 1 ] && { echo "ONLY_PREPARE=1: stopping here, nothing was trained"; exit 0; }

echo; echo "===== C: pre-flight, training, results ====="
python3 scripts/run_everything.py "${ARGS[@]}"; rc=$?
echo; echo "===== run_everything.py ended with code $rc at $(date '+%Y-%m-%d %H:%M:%S') ====="
python3 scripts/clinic_status.py "$RUN" 2>/dev/null | head -60

if [ -n "$OLD" ] && [ -d "$RUN/parts" ]; then
  echo; echo "===== D: every unit of streams A and C against its record of the earlier campaign ====="
  python3 scripts/check_resume.py compare-runs --old "$OLD" --new "$RUN" --report "$WORK/cache/machine_comparison.txt" | tail -70
fi

echo; echo "===== E: the final zips ====="
if [ -d "$RUN/parts" ]; then
  python3 scripts/make_results_zip.py --run "$RUN" --cache "$WORK/cache" --out "$WORK/results" --bundle --logs "$LOG" "$WORK/logs/rewire_check_*.out" "$WORK/logs/rewire_data_*.out" 2>&1 | tail -30
  for k in final figures results records; do f=$(ls -t "$WORK"/results/REWIRE_${k}_*.zip 2>/dev/null | head -1); [ -n "$f" ] && cp -p "$f" "$KEEP/" && echo "copied: $KEEP/$(basename "$f")  ($(du -h "$f" | cut -f1))"; done
  f=$(ls -t "$KEEP"/REWIRE_final_*.zip 2>/dev/null | head -1); [ -n "$f" ] && echo "the one file to download: $f      the figures alone: $(ls -t "$KEEP"/REWIRE_figures_*.zip 2>/dev/null | head -1)"
else echo "no run records in $RUN: no zips"; fi
echo "===== the campaign job ended with code $rc at $(date '+%Y-%m-%d %H:%M:%S') ====="; exit $rc
