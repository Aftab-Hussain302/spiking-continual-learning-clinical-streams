# Where things are on the cluster. Sourced by every script in this folder. Change a place by setting the variable in front of
# the call (WORK=/other/path bash scripts/cluster/submit.sh check) or by editing the defaults here.
#   REPO      this package: the folder that holds rewire/, scripts/ and tests/
#   DATASETS  one folder for the three datasets:  hms/  (hospital 1)   tuev/v2.0.1/  (hospital 2)   driams/  (mass spectra)
#   ENVDIR    the Python environment that setup_env.sh creates
#   WORK      cache/, runs/, results/ and logs/ of the campaign (fast scratch storage)      DL   downloaded archives (scratch)
#   KEEP      where the final zips are copied when a job ends (not scratch)
#   ARCHIVE   records and results of the earlier campaign on another machine, kept for the comparison of the two machines
: "${DATA:?DATA is not set (on MUSICA it is /data/<project>/<user>); set it and call again}"
: "${SCRATCH:?SCRATCH is not set (on MUSICA it is /scratch/<project>/<user>); set it and call again}"
REPO="${REPO:-$DATA/rewire_clinic}"
DATASETS="${DATASETS:-$DATA/datasets}"
HMS="${HMS:-$DATASETS/hms}"
TUEV="${TUEV:-$DATASETS/tuev/v2.0.1}"
DRIAMS="${DRIAMS:-$DATASETS/driams}"
ENVDIR="${ENVDIR:-$DATA/rewire_env}"
WORK="${WORK:-$SCRATCH/rewire_work}"
DL="${DL:-$SCRATCH/rewire_downloads}"
KEEP="${KEEP:-$DATA/rewire_results}"
ARCHIVE="${ARCHIVE:-$DATA/rewire_archive/a6000_2026-11-24}"
RUN_NAME="${RUN_NAME:-clinic_final}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$WORK/.matplotlib}" PIP_CACHE_DIR="${PIP_CACHE_DIR:-$SCRATCH/pip_cache}" PYTHONUNBUFFERED=1
[ -f "$REPO/rewire/clinic/__init__.py" ] || { echo "[STOP] the package is not in $REPO (no rewire/clinic there); set REPO to the folder that holds rewire/ and scripts/"; return 2 2>/dev/null || exit 2; }
mkdir -p "$WORK/logs" "$WORK/cache" "$WORK/runs" "$WORK/results" "$KEEP" "$DL" "$MPLCONFIGDIR" 2>/dev/null

activate_env() {   # the module that provided Python when the environment was made (none on MUSICA), then the environment itself
  if [ ! -f "$ENVDIR/bin/activate" ]; then echo "[STOP] no Python environment in $ENVDIR: run  bash $REPO/scripts/cluster/setup_env.sh  on the login node first"; return 2; fi
  local m=""; [ -f "$ENVDIR/python_module.txt" ] && m=$(tr -d '[:space:]' < "$ENVDIR/python_module.txt")
  if [ -n "$m" ]; then
    if ! command -v module >/dev/null 2>&1; then for f in /etc/profile.d/lmod.sh /etc/profile.d/z00_lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do [ -r "$f" ] && . "$f" && break; done; fi
    command -v module >/dev/null 2>&1 && { module load "$m" 2>/dev/null || echo "note: module $m could not be loaded here; going on with the environment alone"; }
  fi
  # shellcheck disable=SC1091
  . "$ENVDIR/bin/activate"
}

job_header() {     # what a log should say first: when, where, with what
  echo "===== $1: $(date '+%Y-%m-%d %H:%M:%S') on $(hostname); batch job ${SLURM_JOB_ID:-none} (partition ${SLURM_JOB_PARTITION:-?}, QoS ${SLURM_JOB_QOS:-?}), CPUs on this node ${SLURM_CPUS_ON_NODE:-?}, GPUs ${CUDA_VISIBLE_DEVICES:-none} ====="
  echo "package $REPO; datasets $DATASETS; work folder $WORK; environment $ENVDIR"
  python3 - <<'PY'
import sys, platform
print("python", sys.version.split()[0], "on", platform.platform())
for name in ("numpy", "scipy", "pandas", "pyarrow", "pyedflib", "matplotlib", "torch"):
    try: m = __import__(name); print(f"  {name} {m.__version__}")
    except Exception as e: print(f"  {name}: NOT IMPORTABLE ({type(e).__name__}: {e})")
PY
}
