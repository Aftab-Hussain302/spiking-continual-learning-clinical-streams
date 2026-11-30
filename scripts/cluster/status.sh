#!/bin/bash
# Where things stand, as a short text. Reads only; can be called on the login node at any time.
#   bash scripts/cluster/status.sh            the queue, the marks of the newest log of each job, the launcher's last note, the zips
#   bash scripts/cluster/status.sh full       also the status report of the run folder (times per unit, results so far)
REPO="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"; . "$REPO/scripts/cluster/paths.sh" || exit 2
echo "== $(date '+%Y-%m-%d %H:%M')  jobs of $USER"
squeue -u "$USER" -o "%.10i %.16j %.9T %.11M %.11l %.20S %R" 2>&1
echo "== the last jobs (three days)"
sacct -X -u "$USER" --starttime now-3days --format=JobID%10,JobName%16,State%12,Elapsed%10,Timelimit%10,ExitCode%8,NodeList%12 2>&1 | tail -8
for job in data check campaign; do
  LOG=$(ls -t "$WORK"/logs/rewire_${job}_*.out 2>/dev/null | head -1); [ -n "$LOG" ] || { echo "== no log of the $job job yet"; continue; }
  echo "== $job job: $LOG"
  if [ "$job" = check ] && grep -q "CHECK SUMMARY" "$LOG"; then sed -n '/CHECK SUMMARY/,$p' "$LOG"
  else grep -E "^===== |ESTIMATE|STOPPED|TIME LIMIT|ALL DONE|TESTS FAILED|tests passed|\[STOP\]|\[CHECK\]|\[ok\]|FAILED |Traceback|all units finished|the one file to download|copied: " "$LOG" | tail -14 | cut -c1-230; echo "   last line: $(tail -1 "$LOG" | cut -c1-200)"; fi
done
S="$WORK/runs/$RUN_NAME/status.json"
[ -f "$S" ] && { echo "== the launcher's last note ($S)"; python3 - "$S" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print("  %s of %s units finished, %s running, %s queued, %s failed; updated %s" % (s.get("finished"), s.get("total"), len(s.get("running", [])), s.get("queued", s.get("remaining")), len(s.get("failed", [])), s.get("updated")))
for k in ("gpu_util_by_card", "workers_by_card", "eta_finish"):
    if k in s: print("  %s: %s" % (k, s[k]))
for u in s.get("failed", []): print("  failed:", u)
PY
}
if [ "${1:-}" = full ] && [ -d "$WORK/runs/$RUN_NAME/parts" ]; then . "$ENVDIR/bin/activate" 2>/dev/null; ( cd "$REPO" && python3 scripts/clinic_status.py "$WORK/runs/$RUN_NAME" 2>&1 | head -90 ); fi
echo "== zips so far"; ls -lt "$KEEP"/REWIRE_*.zip "$WORK"/results/REWIRE_*.zip 2>/dev/null | head -8 | awk '{printf "  %7.1f MB  %s %s %s  %s\n", $5 / 2^20, $6, $7, $8, $9}'
