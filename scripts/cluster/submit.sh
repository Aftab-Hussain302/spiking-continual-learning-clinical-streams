#!/bin/bash
# Submit one of the batch jobs of this folder, from the right place and with the right folders.
#   bash scripts/cluster/submit.sh data        the datasets: hospital 1 from Kaggle, the mass spectra from the public record (no GPU)
#   bash scripts/cluster/submit.sh check       tests, the four cards, a smoke campaign on stand-in data, the reader of hospital 2 on the
#                                              real files: under an hour; nothing of the campaign is touched
#   bash scripts/cluster/submit.sh campaign    the complete campaign (streams A, B and C) on one whole node with four cards
# Anything after the name goes to sbatch:      bash scripts/cluster/submit.sh campaign --time=12:00:00
# Settings go in front:                        TUEV_LABEL=window bash scripts/cluster/submit.sh campaign
#                                              CARDS=2 bash scripts/cluster/submit.sh campaign      two cards of a shared node instead of a whole node
REPO="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"; . "$REPO/scripts/cluster/paths.sh" || exit 2
job="${1:-}"; [ $# -gt 0 ] && shift
[ -n "$job" ] && [ -f "$REPO/scripts/cluster/job_$job.sh" ] || { echo "usage: bash scripts/cluster/submit.sh data|check|campaign [options for sbatch]"; exit 2; }
[ -f "$ENVDIR/bin/activate" ] || { echo "[STOP] no Python environment yet: bash $REPO/scripts/cluster/setup_env.sh"; exit 2; }
cd "$WORK" || exit 2
gpu=()                                 # MUSICA takes two shapes of a GPU job: a whole node with its four cards, or 1 to 3 cards of a shared node (then without --nodes)
case "$job" in check|campaign) case "${CARDS:-4}" in 4) gpu=(--nodes=1 --gres=gpu:4) ;; 1|2|3) gpu=(--gres=gpu:"$CARDS") ;; *) echo "CARDS has to be 1, 2, 3 or 4"; exit 2 ;; esac ;; esac
msg="$WORK/logs/sbatch_messages.txt"                                         # what the batch system says while it takes the job (it goes to another channel than the job number)
out=$(sbatch --parsable --export=ALL,REPO="$REPO" ${ACCOUNT:+--account="$ACCOUNT"} "${gpu[@]}" "$@" "$REPO/scripts/cluster/job_$job.sh" 2>"$msg") || { echo "[STOP] the batch system refused the job: $(cat "$msg")"; exit 2; }
id=$(printf '%s\n' "$out" | tail -1); id="${id%%;*}"
case "$id" in ''|*[!0-9_]*) echo "[CHECK] the batch system did not answer with a job number: $out $(cat "$msg")"; exit 2 ;; esac
grep -v '^$' "$msg" | sed 's/^sbatch: //; s/^/   batch system: /' | head -12
echo "submitted: job $id (rewire_$job)"
echo "its output:  $WORK/logs/rewire_${job}_$id.out"
echo "look:        bash $REPO/scripts/cluster/status.sh          follow:  tail -f $WORK/logs/rewire_${job}_$id.out"
