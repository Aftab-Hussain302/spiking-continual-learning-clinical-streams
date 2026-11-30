#!/bin/bash
# Hospital 1: the Kaggle competition "HMS - Harmful Brain Activity Classification" -> $HMS/train.csv and $HMS/train_eegs/.
#   bash scripts/cluster/get_hms.sh              called by get_data.sh; it needs the network; can be called again, it continues
# Before the first call, on this machine and never in a chat:
#   1. on kaggle.com, signed in: open the competition page once and accept its rules ("Late Submission" or "Join");
#   2. Settings -> API -> create a token, and put it on this machine in one of the ways the Kaggle CLI reads:
#        kaggle auth login                                   (opens a sign-in in your browser), or
#        the token in the file ~/.kaggle/access_token        (then: chmod 600 ~/.kaggle/access_token), or
#        the older file ~/.kaggle/kaggle.json                (chmod 600 as well).
# The easy way for step 2:  bash scripts/cluster/kaggle_token.sh  (asks for the token without showing it, and tests it).
# The script prints file counts and sizes only. It never prints a credential.
REPO="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"; . "$REPO/scripts/cluster/paths.sh" || exit 2; activate_env || exit 2
[ -z "${KAGGLE_API_TOKEN:-}" ] && [ -s "$HOME/.kaggle/access_token" ] && export KAGGLE_API_TOKEN="$(cat "$HOME/.kaggle/access_token")"     # both ways the Kaggle CLI reads a token
COMP=hms-harmful-brain-activity-classification; mkdir -p "$DL" "$HMS"
echo "===== get_hms.sh $(date '+%Y-%m-%d %H:%M'): $COMP -> $HMS (download folder $DL) ====="
if [ -f "$HMS/train.csv" ] && [ "$(find "$HMS/train_eegs" -name '*.parquet' 2>/dev/null | wc -l)" -ge 17089 ]; then echo "already there; counting only"
else
  for f in "$HOME/.kaggle/access_token" "$HOME/.kaggle/kaggle.json"; do [ -f "$f" ] && chmod 600 "$f"; done
  if ! kaggle competitions files "$COMP" >"$DL/kaggle_answer.txt" 2>&1; then
    if grep -qE "No module named|ModuleNotFoundError|ImportError" "$DL/kaggle_answer.txt"; then echo "[STOP] the Kaggle tool itself does not start: $(tail -1 "$DL/kaggle_answer.txt")  (complete the environment: bash scripts/cluster/setup_env.sh)"; exit 2; fi
    echo "[STOP] Kaggle refused the request. Its answer: $(tail -2 "$DL/kaggle_answer.txt" | tr '\n' ' ')"
    echo "       401 or 'Unauthenticated': no valid credentials on this machine (bash scripts/cluster/kaggle_token.sh). 403 or 'Forbidden': accept the rules of the competition on its web page first."; exit 2
  fi
  echo "free space: $(df -h --output=avail "$DL" | tail -1) in the download folder, $(df -h --output=avail "$HMS" | tail -1) in the data folder (the archive and its EEG files need several tens of GB)"
  if [ -f "$DL/$COMP.zip" ] && python -m zipfile -l "$DL/$COMP.zip" >/dev/null 2>&1; then echo "the archive is here already and complete"
  else kaggle competitions download "$COMP" -p "$DL" -o || { echo "[STOP] the download did not finish; call the script again"; exit 2; }
  fi
  ls -l "$DL/$COMP.zip" | awk '{printf "archive: %.1f GB\n", $5 / 2^30}'
  python - "$DL/$COMP.zip" "$HMS" <<'PYEOF' || { echo "[STOP] the archive could not be unpacked"; exit 2; }
import os, sys, zipfile
z = zipfile.ZipFile(sys.argv[1]); out = sys.argv[2]
want = [n for n in z.namelist() if n == "train.csv" or (n.startswith("train_eegs/") and n.endswith(".parquet"))]     # the reader uses these and nothing else
if "train.csv" not in want or len(want) < 2:
    print("[STOP] the archive does not hold train.csv and train_eegs/ at its top level; its first names:", z.namelist()[:6]); sys.exit(1)
todo = [n for n in want if not os.path.exists(os.path.join(out, n)) or os.path.getsize(os.path.join(out, n)) != z.getinfo(n).file_size]
print(f"archive holds {len(z.namelist())} files; needed: train.csv and {len(want) - 1} files of train_eegs/; to unpack now: {len(todo)}", flush=True)
for i, n in enumerate(todo):
    z.extract(n, out)
    if i and i % 4000 == 0: print(f"  {i} of {len(todo)}", flush=True)
PYEOF
fi
python - "$HMS" <<'PYEOF'
import os, sys
import pandas as pd
root = sys.argv[1]; t = pd.read_csv(os.path.join(root, "train.csv")); ids = t["eeg_id"].unique(); have = {f[:-8] for f in os.listdir(os.path.join(root, "train_eegs")) if f.endswith(".parquet")}
missing = [i for i in ids if str(i) not in have]; size = sum(os.path.getsize(os.path.join(root, "train_eegs", f)) for f in os.listdir(os.path.join(root, "train_eegs")))
ok = len(t) == 106800 and len(ids) == 17089 and not missing
print(f"train.csv: {len(t)} rows (the release has 106,800), {len(ids)} recordings (17,089), {t['patient_id'].nunique()} patients (1,950); train_eegs: {len(have)} files, {size / 2 ** 30:.1f} GB; recordings of train.csv without a file: {len(missing)}")
print("[ok] hospital 1 is complete" if ok else "[CHECK] the counts differ from the release: send this output")
sys.exit(0 if ok else 3)
PYEOF
rc=$?
echo "===== done. The archive in $DL can be deleted once the job has built the caches:  rm $DL/$COMP.zip ====="
exit $rc
