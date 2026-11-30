#!/bin/bash
# Start the whole clinical study in the background on the GPU machine, so that it goes on when the terminal closes.
#   bash scripts/start_gpu.sh                      streams A and C from ~/data/hms and ~/data/driams
#   bash scripts/start_gpu.sh --max-hours 12       start no new training unit after twelve hours of training
#   bash scripts/start_gpu.sh --tuev ~/data/tuev/v2.0.1     with stream B
# Other folders:  HMS=/path DRIAMS=/path bash scripts/start_gpu.sh
# The same command continues a run that was stopped. Output: ~/rewire_run.log   Stop: bash scripts/stop_gpu.sh
cd "$(dirname "$0")/.." || exit 1
PIDFILE="$HOME/.rewire_run.pid"
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null && tr '\0' ' ' < "/proc/$(cat "$PIDFILE")/cmdline" 2>/dev/null | grep -q "run_everything.py"; then
  echo "a run is already going (process $(cat "$PIDFILE")): tail -f ~/rewire_run.log   (stop it first with: bash scripts/stop_gpu.sh)"; exit 1
fi
python3 -m pip install -q pytest pyedflib 2>&1 | grep -v "already satisfied" | tail -2
if ! fc-list 2>/dev/null | grep -qi "liberation sans\|arial"; then (sudo -n apt-get install -y -q fonts-liberation >/dev/null 2>&1 && rm -rf ~/.cache/matplotlib && echo "installed the Liberation fonts for the figures") || echo "note: no Arial-like font and no rights to install one; the figures can be drawn again later from summary.json"; fi
HMS="${HMS:-$HOME/data/hms}"; DRIAMS="${DRIAMS:-$HOME/data/driams}"; ARGS=()
[ -d "$HMS" ] && ARGS+=(--hms "$HMS"); [ -d "$DRIAMS" ] && ARGS+=(--driams "$DRIAMS")
echo "===== started $(date '+%Y-%m-%d %H:%M:%S'): run_everything.py ${ARGS[*]} $* =====" >> ~/rewire_run.log
nohup python3 scripts/run_everything.py "${ARGS[@]}" "$@" >> ~/rewire_run.log 2>&1 &
echo $! > "$PIDFILE"; sleep 2; echo "started in the background (process $(cat "$PIDFILE"))."; echo "watch it:   tail -f ~/rewire_run.log      (Ctrl-C leaves the display, the run goes on)"; echo "stop it:    bash $(pwd)/scripts/stop_gpu.sh"
