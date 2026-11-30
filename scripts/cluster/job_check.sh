#!/bin/bash
#SBATCH --job-name rewire_check
#SBATCH -p zen4_0768_h100x4
#SBATCH --qos zen4_0768_h100x4
# (the cards are asked for by submit.sh: a whole node with its four cards, or CARDS=1, 2 or 3 cards of a shared node)
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Everything that can be tested before the campaign, on the node type of the campaign:  bash scripts/cluster/submit.sh check
#   1  the tests of the package (38)
#   2  the four cards: driver, whether this build of torch can use them, a matrix product on each
#   3  a smoke campaign on stand-in data: every learner and every stage once for streams A, B and C, started by the launcher
#      of the campaign on all cards of the job; then figures, tables and zips from its records (stand-in data: never results)
#   4  the reader of hospital 2 on the real files against the published table of the corpus, with the three labelling rules
# Nothing of the campaign is touched (its own folder is $WORK/check). Fewer cards: CARDS=1 bash scripts/cluster/submit.sh check
# What to send back: the part of the output from the line "CHECK SUMMARY" on (bash scripts/cluster/status.sh shows it).
REPO="${REPO:-${DATA:?DATA is not set}/rewire_clinic}"; . "$REPO/scripts/cluster/paths.sh" || exit 2; activate_env || exit 2; cd "$REPO" || exit 2
job_header "check"; C="${WORK:?}/check"; rm -rf "$C"; mkdir -p "$C"; t0=$(date +%s)
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv 2>&1

echo; echo "===== 1 the tests of the package ====="
python3 -m pytest tests -q -p no:cacheprovider 2>&1 | tail -15 | tee "$C/tests.txt"
T1=$(grep -E "passed|failed|error" "$C/tests.txt" | tail -1)

echo; echo "===== 2 the cards ====="
python3 - <<'PY' 2>&1 | tee "$C/cards.txt"
import time, torch
print("torch", torch.__version__, "built for CUDA", torch.version.cuda, "| CUDA available:", torch.cuda.is_available(), "| cards visible:", torch.cuda.device_count())
if not torch.cuda.is_available():
    print("[STOP] torch cannot use the cards. If the driver is older than this CUDA build needs, make the environment again with an older build:  TORCH_CUDA=cu128 FRESH=1 bash scripts/cluster/setup_env.sh"); raise SystemExit(2)
for i in range(torch.cuda.device_count()):
    d = torch.device(f"cuda:{i}"); torch.manual_seed(0); x = torch.randn(4096, 4096, dtype=torch.float64).to(d); t = time.time(); y = (x @ x.T).diagonal().sum().item(); torch.cuda.synchronize(d)
    print("card %d: %s, %.0f GB, 64-bit matrix product %.9e in %.2f s" % (i, torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i).total_memory / 2 ** 30, y, time.time() - t))
from rewire.clinic.gpu import usable_cpus
print("CPU cores of this job:", usable_cpus())
PY
T2=$(grep -c "^card " "$C/cards.txt"); python3 scripts/gpu_check.py 2>&1 | tail -30

echo; echo "===== 3 a smoke campaign on stand-in data (never results) ====="
if grep -q "\[STOP\]" "$C/cards.txt" && [ "${CHECK_WITHOUT_GPU:-0}" != 1 ]; then
  echo "left out: torch cannot use the cards (section 2), and a smoke campaign on the CPU would not fit into this job"; T3="left out, because torch cannot use the cards"; T3b=""; T3c=""
else
  python3 scripts/prepare_clinic_data.py --synthetic --out "$C/cache" > "$C/prepare.txt" 2>&1 && tail -1 "$C/prepare.txt"
  python3 scripts/run_clinic.py --cache "$C/cache" --smoke --out "$C/runs" --name smoke --streams A B C 2>&1 | tee "$C/smoke.txt" | grep --line-buffered -E "^(run folder|started .* \(1 running|finished .*\(([0-9]*0)/|ESTIMATE|all units finished|FAILED|failed|Traceback)" | cut -c1-220
  T3=$(grep -E "all units finished" "$C/smoke.txt" | tail -1 | sed 's/; GPU packing.*//'); [ -n "$T3" ] || T3="the launcher did not finish: $(tail -1 "$C/smoke.txt" | cut -c1-160)"
  python3 scripts/make_results_zip.py --run "$C/runs/smoke" --cache "$C/cache" --out "$C/results" --no-records > "$C/zips.txt" 2>&1; tail -14 "$C/zips.txt"
  T3b=$(grep -E "^lettering check" "$C/zips.txt" | tail -1); T3c=$(grep -E "^streams with records" "$C/zips.txt" | tail -1)
fi

echo; echo "===== 4 the reader of hospital 2 on the real files ====="
if [ -d "$TUEV/edf" ]; then
  python3 scripts/tuev_dryrun.py --tuev "$TUEV" --out "$WORK/cache" --windows --compare-readers 12; T4="ended with code $? (0: no line says STOP; 2: a line says STOP)"
else echo "[STOP] no edf/ folder in $TUEV"; T4="not run: no data in $TUEV"; fi

echo; echo "===== CHECK SUMMARY ($(date '+%Y-%m-%d %H:%M:%S'), $(( ($(date +%s) - t0) / 60 )) min, job ${SLURM_JOB_ID:-none} on $(hostname)) ====="
echo "1 tests:        ${T1:-no result line}"
echo "2 cards:        $T2 card(s) answered$(grep -q '\[STOP\]' "$C/cards.txt" && echo '  [STOP] see section 2')"
echo "3 smoke:        $T3"
echo "                ${T3b:-no figures were written}; ${T3c:-}"
echo "4 hospital 2:   dry run $T4"
grep -E "^ *\[(STOP|CHECK)\]" "$WORK/cache/tuev_dryrun.txt" 2>/dev/null | sed 's/^ *//; s/\]  */] /' | awk '!seen[substr($0, 1, 70)]++' | head -12 | cut -c1-260 | sed 's/^/                /'
echo "the three labelling rules of hospital 2 are counted in section 4 of $WORK/cache/tuev_dryrun.txt; the campaign uses TUEV_LABEL (default: centre)"
bad=0                                  # the job ends with code 1 if a part did not come out as it should, so that a job that waits for it does not start
echo "${T1:-}" | grep -q "passed" && ! echo "${T1:-}" | grep -qE "failed|error" || bad=1
grep -q '\[STOP\]' "$C/cards.txt" && bad=1
echo "$T3" | grep -q "failed: 0" || bad=1
echo "${T3b:-}" | grep -q " 0 places" || bad=1
echo "$T4" | grep -q "code 0" || bad=1
echo "===== end of the check: $([ $bad -eq 0 ] && echo 'every part came out as it should' || echo 'at least one part needs a look (see the summary)') ====="; exit $bad
