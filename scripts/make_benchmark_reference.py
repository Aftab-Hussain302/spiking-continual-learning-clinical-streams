#!/usr/bin/env python3
"""The benchmark reference of the clinical study, taken from the records of the benchmark study.

    python3 scripts/make_benchmark_reference.py --bench <benchmark repository>/records/results_2026-10-29_1457 --out records

The clinical study compares its ranking of the learners with their ranking on the six benchmarks (Fig. 3a to 3c) and reads
the fidelity gate of two baselines (Extended Data Table 2). Both come from the run records of the benchmark study, which
are large. This script copies the part that is used and nothing else:
  <dataset>/shift_none/rows.json   one row per learner and seed with the final accuracy, from <dataset>/shift_none/metrics.csv
                                   (the table that the benchmark campaign wrote beside its rows.json; same numbers)
  native/native_summary.csv        the native-protocol results behind the fidelity gate, unchanged
  ENVIRONMENT.md                   the machine of the benchmark campaign, unchanged
  SOURCE.json                      where each file came from, with the SHA-256 of every source file
rewire/clinic/report.py reads this folder exactly as it reads the full records."""
import argparse, csv, hashlib, json, os, shutil, sys
KEEP = ("arm", "seed", "dataset", "shift_mode", "n_recur", "group", "run_id", "schedule_sha256", "final_acc", "bwt")
DATASETS = ("mnist", "nmnist", "cifar10", "cifar100", "shd", "tinyimagenet")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="results folder of the benchmark campaign"); ap.add_argument("--out", required=True, help="folder that gets <name of the results folder>/")
    ap.add_argument("--commit", default="", help="commit of the benchmark repository the records were taken from"); ap.add_argument("--repository", default="")
    a = ap.parse_args(argv); bench = os.path.abspath(a.bench); out = os.path.join(a.out, os.path.basename(bench)); src = {}; n = 0
    for d in DATASETS:
        f = os.path.join(bench, d, "shift_none", "metrics.csv")
        if not os.path.exists(f): sys.exit(f"[STOP] {f} is missing: this is not the results folder of the benchmark campaign")
        rows = []
        for r in csv.DictReader(open(f)):
            row = {k: r[k] for k in KEEP if k in r}
            row["seed"] = int(row["seed"]); row["final_acc"] = float(row["final_acc"])
            for k in ("bwt",):
                if k in row: row[k] = float(row[k]) if row[k] not in ("", "nan") else None
            if "n_recur" in row: row["n_recur"] = int(float(row["n_recur"]))
            rows.append(row)
        os.makedirs(os.path.join(out, d, "shift_none"), exist_ok=True); json.dump(rows, open(os.path.join(out, d, "shift_none", "rows.json"), "w"), indent=0)
        src[f"{d}/shift_none/rows.json"] = dict(made_from=f"{d}/shift_none/metrics.csv", sha256_of_source=sha(f), rows=len(rows), learners=len({r["arm"] for r in rows}), seeds=sorted({r["seed"] for r in rows})); n += len(rows)
    for rel in ("native/native_summary.csv", "ENVIRONMENT.md"):
        f = os.path.join(bench, rel)
        if not os.path.exists(f): sys.exit(f"[STOP] {f} is missing")
        os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True); shutil.copyfile(f, os.path.join(out, rel)); src[rel] = dict(copied_unchanged=True, sha256_of_source=sha(f))
    json.dump(dict(what="extract of the run records of the benchmark study: final accuracy per learner, benchmark and seed, and the native-protocol summary",
                   results_folder=os.path.basename(bench), repository=a.repository, commit=a.commit, files=src), open(os.path.join(out, "SOURCE.json"), "w"), indent=1)
    print(f"benchmark reference in {out}: {n} rows of {len(DATASETS)} benchmarks, native-protocol summary, environment, SOURCE.json")


if __name__ == "__main__": main()
