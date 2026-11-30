#!/bin/bash
# The three datasets, in one folder ($DATASETS): checked where they are, fetched where that can be done without you.
#   bash scripts/cluster/submit.sh data          as a batch job (the usual way: the downloads take hours)
#   bash scripts/cluster/get_data.sh             directly, on a node with the network; can be called again, it continues
#   ONLY="tuev hms" bash scripts/cluster/get_data.sh     some of the three
# What it does:
#   tuev    hospital 2, TUH EEG Events v2.0.1: only counted. It comes from the Neural Engineering Data Consortium with your
#           personal access and cannot be fetched by a script; it has to be in $TUEV already.
#   hms     hospital 1, the Kaggle competition: fetched with your Kaggle credential (bash scripts/cluster/kaggle_token.sh first)
#   driams  the mass spectra: the four archives of the public record 5640517 at zenodo.org (the mirror of the Dryad dataset
#           doi:10.5061/dryad.bzkh1899q), 145 GB in all; the MD5 of each archive is compared with the published one and only
#           the two folders the study reads (id/ and binned_6000/) are unpacked
REPO="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"; . "$REPO/scripts/cluster/paths.sh" || exit 2; activate_env || exit 2
ONLY="${ONLY:-tuev hms driams}"; mkdir -p "$DATASETS" "$HMS" "$DRIAMS" "$DL"
echo "===== get_data.sh $(date '+%Y-%m-%d %H:%M') on $(hostname): datasets in $DATASETS, downloads in $DL ====="
echo "free space: $(df -h --output=avail "$DATASETS" | tail -1 | tr -d ' ') for the datasets, $(df -h --output=avail "$DL" | tail -1 | tr -d ' ') for the downloads"
tuev=0; hms=0; dri=0; hpid=""
case " $ONLY " in *" hms "*)                                     # in the background, beside the spectra
  bash "$REPO/scripts/cluster/get_hms.sh" > "$WORK/logs/get_hms.out" 2>&1 & hpid=$!; echo "hospital 1 (Kaggle) started in the background; its output follows at the end ($WORK/logs/get_hms.out)" ;; esac
case " $ONLY " in *" tuev "*)
  echo; echo "----- hospital 2: TUH EEG Events v2.0.1 in $TUEV"
  if [ -d "$TUEV/edf" ]; then
    nf=$(find "$TUEV/" -type f | wc -l); ne=$(find "$TUEV/" -name '*.edf' | wc -l); nr=$(find "$TUEV/" -name '*.rec' | wc -l)
    echo "files: $nf (the release: 23,830); recordings: $ne (518); annotation files: $nr (518); patient folders: $(find "$TUEV/edf/train/" -mindepth 1 -maxdepth 1 -type d | wc -l) for training, $(find "$TUEV/edf/eval/" -mindepth 1 -maxdepth 1 -type d | wc -l) for evaluation"
    if [ "$ne" = 518 ] && [ "$nr" = 518 ]; then echo "[ok] every recording of the release is here with its annotation file (the check job tests the reader on them)"; else tuev=1; echo "[CHECK] the counts differ from the release"; fi
  else tuev=1; echo "[STOP] no edf/ folder in $TUEV. This dataset cannot be fetched by a script: it needs your personal access at the Neural Engineering Data Consortium."; fi ;; esac
case " $ONLY " in *" driams "*)
  echo; echo "----- mass spectra: DRIAMS in $DRIAMS (four laboratories, fetched side by side)"
  python3 - "$DRIAMS" "$DL" <<'PYEOF'
import hashlib, os, shutil, subprocess, sys, tarfile, time
from concurrent.futures import ThreadPoolExecutor
dest, dl = sys.argv[1], sys.argv[2]
MD5 = dict(A="ca32ee8893afd57f6e80f4d7f3a37cf1", B="86ef245c53b1a2cf547d04dee1dc79ea", C="b11fd90a8986bc679434ab9468759f9c", D="21483b6232da155edc324febe5208ee1")   # as published with the record
GB = dict(A=86.2, B=3.7, C=12.4, D=42.6)                                     # size of each archive on the record
say = lambda *a: (sys.stdout.write(time.strftime("%H:%M ") + " ".join(str(x) for x in a) + "\n"), sys.stdout.flush())    # one write for each line: four laboratories report side by side


def fetch(site):
    here = os.path.join(dest, f"DRIAMS-{site}"); arch = os.path.join(dl, f"DRIAMS_{site}.tar.gz"); mark = os.path.join(here, ".fetched_and_verified")
    if os.path.exists(mark): say(f"laboratory {site}: here already, from an archive with the published checksum"); return 0
    say(f"laboratory {site}: fetching the archive ({GB[site]} GB; an interrupted download continues where it stopped)")
    rc = subprocess.call(["curl", "-L", "-C", "-", "--retry", "8", "--retry-delay", "20", "-sS", "-o", arch, f"https://zenodo.org/records/5640517/files/DRIAMS_{site}.tar.gz?download=1"])
    if rc != 0: say(f"[CHECK] laboratory {site}: the download did not finish (curl code {rc}); call the script again, it continues"); return 1
    h = hashlib.md5()
    with open(arch, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""): h.update(block)
    if h.hexdigest() != MD5[site]: say(f"[STOP] laboratory {site}: the archive has MD5 {h.hexdigest()}, the record publishes {MD5[site]}; nothing was unpacked (delete {arch} and call again)"); return 1
    say(f"laboratory {site}: checksum as published; unpacking id/ and binned_6000/"); n = 0
    with tarfile.open(arch, "r|gz", bufsize=1 << 20) as t:                   # only what the reader uses: the tables in id/ and the binned spectra
        for m in t:
            name = "/" + m.name
            if m.isfile() and ("/id/" in name or "/binned_6000/" in name) and not os.path.isabs(m.name) and ".." not in m.name.split("/"):
                dst = os.path.join(dest, m.name); os.makedirs(os.path.dirname(dst), exist_ok=True); n += 1
                with t.extractfile(m) as src, open(dst, "wb") as f: shutil.copyfileobj(src, f, 1 << 20)
    if not os.path.isdir(here): say(f"[CHECK] laboratory {site}: {n} files unpacked, but no folder DRIAMS-{site} came out of the archive"); return 1
    open(mark, "w").write(MD5[site] + "\n"); os.remove(arch); say(f"[ok] laboratory {site}: {n} files in {here}; the archive was deleted"); return 0


with ThreadPoolExecutor(4) as pool: bad = sum(pool.map(fetch, "ABCD"))
for site in "ABCD":
    here = os.path.join(dest, f"DRIAMS-{site}")
    if os.path.isdir(here): print(f"   DRIAMS-{site}: {sum(len(fs) for _, _, fs in os.walk(here)) - 1} files")
sys.exit(1 if bad else 0)
PYEOF
  dri=$? ;; esac
if [ -n "$hpid" ]; then wait "$hpid"; hms=$?; echo; echo "----- hospital 1: HMS (Kaggle) in $HMS"; cat "$WORK/logs/get_hms.out"; fi
all=$(( tuev + hms + dri ))
st() { case " $ONLY " in *" $1 "*) [ "$2" -eq 0 ] && echo ok || echo "NOT ok" ;; *) echo "not asked" ;; esac; }
echo; echo "===== get_data.sh ended $(date '+%Y-%m-%d %H:%M'): hospital 2 $(st tuev $tuev), hospital 1 $(st hms $hms), mass spectra $(st driams $dri)$([ "$all" -eq 0 ] || echo ' (see the lines marked [STOP] or [CHECK]; the same command continues)') ====="
du -sh "$DATASETS"/* 2>/dev/null | sed 's/^/   /'
[ "$all" -eq 0 ]
