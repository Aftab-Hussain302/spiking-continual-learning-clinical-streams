#!/usr/bin/env python3
"""A clean copy of this package as one zip named with date and time, for reviewers or as a record of the code a run used:

    python3 scripts/make_code_zip.py --out <folder>

Taken are the files git tracks plus new files that git does not ignore; caches, run folders, results, data and compiled files
are left out. Without git the files are taken from the folder with the same exclusions. The benchmark reference under
records/ is part of the code and is included."""
import argparse, os, subprocess, sys, time, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", "runs", "cache", "results", "data", "paper_figures", ".ipynb_checkpoints"}; HEAVY = {"paper_results"}


def files(full):
    try:
        out = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard"], cwd=str(ROOT), text=True, stderr=subprocess.DEVNULL).splitlines()
    except Exception:
        out = [os.path.relpath(os.path.join(d, f), ROOT) for d, _, fs in os.walk(ROOT) for f in fs]
    keep = []
    for f in out:
        parts = Path(f).parts
        if set(parts) & SKIP_DIRS or f.endswith((".pyc", ".npz", ".npy", ".zip")) or (not full and parts and parts[0] in HEAVY): continue
        if (ROOT / f).is_file(): keep.append(f)
    return sorted(set(keep))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--out", default="~/results"); ap.add_argument("--full", action="store_true")
    a = ap.parse_args(); out = Path(os.path.expanduser(a.out)); out.mkdir(parents=True, exist_ok=True); path = out / f"REWIRE_code_{time.strftime('%Y-%m-%d_%H%M')}.zip"; fs = files(a.full)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in fs: z.write(ROOT / f, os.path.join("rewire_clinic", f))
    print(f"{path}   ({len(fs)} files, {path.stat().st_size / 2 ** 20:.1f} MB" + "" + ")"); return 0


if __name__ == "__main__": sys.exit(main())
