#!/bin/bash
# The Python environment of the campaign, made once on the login node (it needs the network; compute nodes may not have it).
#   bash scripts/cluster/setup_env.sh                 torch 2.12.1 built for CUDA 13.0, numpy 2.5.0: the versions of the earlier campaign
#   TORCH_CUDA=cu128 bash scripts/cluster/setup_env.sh   the same torch built for an older CUDA, if the GPU check says the driver is too old for cu130
#   FRESH=1 bash scripts/cluster/setup_env.sh         delete the environment and make it again
#   PYTHON=/path/to/python3 bash scripts/cluster/setup_env.sh   another Python than the one the script would take
# It prints what it installed and keeps the full list in <environment>/pip_freeze.txt. Nothing is trained and no GPU is used
# here; the cards are tested by the check job (bash scripts/cluster/submit.sh check).
REPO="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"; . "$REPO/scripts/cluster/paths.sh" || exit 2
TORCH="${TORCH:-2.12.1}"; NUMPY="${NUMPY:-2.5.0}"; TORCH_CUDA="${TORCH_CUDA:-cu130}"
echo "===== setup_env.sh $(date '+%Y-%m-%d %H:%M') on $(hostname): environment $ENVDIR, torch $TORCH ($TORCH_CUDA), numpy $NUMPY ====="
[ "${FRESH:-0}" = 1 ] && rm -rf "$ENVDIR"
PYMOD=""; PY="${PYTHON:-}"
# 1. the Python 3.12 of the machine itself, if it can make an environment: on MUSICA it is 3.12.13, the version in the records
#    of streams A and C, and the compute nodes have the same one; 2. else a Python 3.12 module; 3. else whatever python3 is.
if [ -z "$PY" ] && [ -x /usr/bin/python3.12 ] && /usr/bin/python3.12 -c 'import venv, ensurepip' 2>/dev/null; then PY=/usr/bin/python3.12; fi
if [ -z "$PY" ]; then
  if ! command -v module >/dev/null 2>&1; then for f in /etc/profile.d/lmod.sh /etc/profile.d/z00_lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do [ -r "$f" ] && . "$f" && break; done; fi
  if command -v module >/dev/null 2>&1; then
    PYMOD=$(module -t avail Python/3.12 2>&1 | grep -E '^Python/3\.12' | sort -V | tail -1)
    [ -z "$PYMOD" ] && PYMOD=$(module -t avail Python/3.1 2>&1 | grep -E '^Python/3\.1[1-3]' | sort -V | tail -1)
    if [ -n "$PYMOD" ]; then module load "$PYMOD" && echo "module loaded: $PYMOD" || PYMOD=""; fi
  fi
  PY=$(command -v python3.12 || command -v python3)
fi
"$PY" - <<'PYEOF' || { echo "[STOP] Python 3.10 or newer is needed; none was found (module avail Python)"; exit 2; }
import sys
print("python for the environment:", sys.executable, sys.version.split()[0])
sys.exit(0 if sys.version_info >= (3, 10) else 1)
PYEOF
if [ ! -x "$ENVDIR/bin/python" ]; then "$PY" -m venv "$ENVDIR" || { echo "[STOP] the environment could not be made in $ENVDIR"; exit 2; }; fi
echo "$PYMOD" > "$ENVDIR/python_module.txt"
. "$ENVDIR/bin/activate"; python -m pip install -q --upgrade pip
printf 'torch==%s\nnumpy==%s\n' "$TORCH" "$NUMPY" > "$ENVDIR/constraints.txt"
if [ "$TORCH_CUDA" = pypi ]; then python -m pip install -q "torch==$TORCH" || { echo "[STOP] torch $TORCH could not be installed"; exit 2; }
else python -m pip install -q "torch==$TORCH" --index-url "https://download.pytorch.org/whl/$TORCH_CUDA" || { echo "[STOP] torch $TORCH for $TORCH_CUDA could not be installed (see above); try TORCH_CUDA=cu128 or TORCH_CUDA=pypi"; exit 2; }; fi
python -m pip install -q "numpy==$NUMPY" scipy pandas pyarrow pyedflib matplotlib pytest kaggle six -c "$ENVDIR/constraints.txt" || { echo "[STOP] a package could not be installed (see above)"; exit 2; }
# The Kaggle tool has to start, not only to be installed: a release of it can import a module that it does not ask pip for.
for _ in 1 2 3 4 5 6; do
  ans=$(kaggle --version 2>&1); mod=$(printf '%s\n' "$ans" | sed -n "s/.*No module named '\([^']*\)'.*/\1/p" | tail -1); [ -n "$mod" ] || break
  case "${mod%%.*}" in slugify) pkg=python-slugify ;; dateutil) pkg=python-dateutil ;; google) pkg=protobuf ;; yaml) pkg=pyyaml ;; *) pkg="${mod%%.*}" ;; esac
  echo "the Kaggle tool needs the module $mod, which was not installed with it: installing $pkg"; python -m pip install -q "$pkg" -c "$ENVDIR/constraints.txt" || break
done
if kaggle --version 2>&1 | grep -q "No module named"; then echo "[CHECK] the Kaggle tool does not start: $(kaggle --version 2>&1 | tail -1)"; else echo "the Kaggle tool starts"; fi
echo "----- installed"
python - <<'PYEOF'
import sys
print("python", sys.version.split()[0])
for name in ("torch", "numpy", "scipy", "pandas", "pyarrow", "pyedflib", "matplotlib", "pytest", "kaggle"):
    try:
        m = __import__(name); print(f"  {name} {getattr(m, '__version__', '')}")
    except Exception as e: print(f"  {name}: NOT IMPORTABLE ({type(e).__name__}: {e})")
import torch
print("  torch was built for CUDA", torch.version.cuda, "| a GPU is visible from this node:", torch.cuda.is_available(), "(the login node has none; the check job tests the cards)")
PYEOF
echo "the earlier campaign (24 November, another machine) ran with: python 3.12.13, torch 2.12.1+cu130, numpy 2.5.0"
{ echo "# environment $ENVDIR made $(date '+%Y-%m-%d %H:%M') on $(hostname) with $(python --version 2>&1)"; python -m pip freeze 2>/dev/null; } > "$ENVDIR/pip_freeze.txt"; cp "$ENVDIR/pip_freeze.txt" "$WORK/cache/environment.txt"; echo "full list of what is installed: $ENVDIR/pip_freeze.txt ($(($(wc -l < "$ENVDIR/pip_freeze.txt") - 1)) packages)"
( cd "$REPO" 2>/dev/null && python - <<'PYEOF'
import os, sys
sys.path.insert(0, os.getcwd())
try:
    import rewire.clinic as c; print("the package imports:", c.OVERLAY)
except Exception as e: print(f"[STOP] the package does not import from {os.getcwd()}: {type(e).__name__}: {e}")
PYEOF
)
echo "===== done. Next:  bash $REPO/scripts/cluster/kaggle_token.sh   (your Kaggle token, typed once on this machine), then  bash $REPO/scripts/cluster/submit.sh data  and  bash $REPO/scripts/cluster/submit.sh check ====="
