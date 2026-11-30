#!/bin/bash
# Stop a run started with scripts/start_gpu.sh. Finished units are kept; the same start command continues later.
PIDFILE="$HOME/.rewire_run.pid"
[ -f "$PIDFILE" ] && kill "$(cat "$PIDFILE")" 2>/dev/null; rm -f "$PIDFILE"; sleep 1
pkill -f "python3 scripts/run_everything.py"; pkill -f "scripts/run_clinic.py --"; pkill -f "scripts/verify_driams_site.py --site"; sleep 1; pkill -f "rewire.clinic.worker --stream"; sleep 1
echo "stopped. Units that had finished are kept; start again with: bash $(cd "$(dirname "$0")" && pwd)/start_gpu.sh"
