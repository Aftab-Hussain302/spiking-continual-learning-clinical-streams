#!/usr/bin/env python3
"""From the records of a campaign to time-stamped zips, without any training:

    python3 scripts/make_results_zip.py --run ~/runs/clinic_final --cache ~/cache
    python3 scripts/make_results_zip.py --run ~/runs/clinic_final --cache ~/cache --paper ~/overleaf.zip    # also fills the manuscript
    python3 scripts/make_results_zip.py --summary summary.json                                              # figures again, on any computer

Writes into --out (default ~/results), each name ending in the date and time of the call:
  REWIRE_results_<stamp>.zip   figures/ (every figure as EPS for the paper and PNG for viewing), tables/ and results/values.tex
                               (the tables and every number of the text), results/summary.json (all figures can be drawn again
                               from this one file), RESULTS.md (the headline numbers and what is still a stand-in), and the
                               reports of the run (data check, census, encoder grid, status, GPU use, time estimate)
  REWIRE_figures_<stamp>.zip   the figures alone (EPS and PNG, flat, under the names the manuscript includes) and figure_check.txt
  REWIRE_records_<stamp>.zip   the run records themselves (rows.json, DONE, ops.json, offline.json, attribution maps, test
                               predictions of the main grid, logs of failed units): enough to rebuild the summary on another computer
  REWIRE_overleaf_<stamp>.zip  with --paper: the manuscript project with numbers, tables and figures written into it
  REWIRE_final_<stamp>.zip     with --bundle: ONE file to download, holding results/ (the content of the results zip),
                               records/ (the content of the records zip) and logs/ (the files and folders named by --logs,
                               such as the output of the batch job), with a list of its files and their checksums
figures/figure_check.txt in the results lists every place where lettering touches other lettering, a line or the edge of a
figure (rewire/clinic/figcheck.py); it has to say "0 places to look at" before the figures go into the paper.
It can be called while a campaign is running: it reads what has finished."""
import argparse, glob, hashlib, json, os, shutil, sys, time, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))


def zip_dir(folder, path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for d, _, files in os.walk(folder):
            for f in sorted(files): p = os.path.join(d, f); z.write(p, os.path.join(os.path.basename(folder), os.path.relpath(p, folder)))
    return path


def record_files(run, cache):
    """(file, name inside the zip) of every record of a run: what is needed to build the summary again elsewhere."""
    out = []; keep = lambda p: p.name in ("rows.json", "DONE", "ops.json", "offline.json") or p.name.startswith("explain_") or (p.name.startswith("pred_") and "/main/" in p.as_posix())   # offline.json: the result of a unit of the offline network (left out before final f)
    for p in sorted(run.rglob("*")):
        if p.is_file() and (keep(p) if "parts" in p.parts else p.suffix in (".json", ".txt", ".csv")): out.append((p, os.path.join(run.name, p.relative_to(run))))
    for name in json.load(open(run / "status.json")).get("failed", []) if (run / "status.json").exists() else []:
        lg = run / "logs" / (name.replace(" ", "_") + ".log")
        if lg.exists(): out.append((lg, os.path.join(run.name, "logs", lg.name)))
    if cache:
        for f in sorted(cache.glob("*.json")) + sorted(cache.glob("*.txt")): out.append((f, os.path.join("cache", f.name)))
        for f in sorted((cache / "from_records").glob("*")) if (cache / "from_records").is_dir() else []: out.append((f, os.path.join("cache", "from_records", f.name)))   # the reports the earlier part of the campaign was computed on
    return out


def log_files(given):
    """(file, name inside the zip) of the logs named on the command line: files, folders or patterns."""
    out = []
    for g in given or []:
        for p in sorted(glob.glob(os.path.expanduser(g))) or [os.path.expanduser(g)]:
            p = Path(p)
            if p.is_dir(): out += [(q, os.path.join(p.name, q.relative_to(p))) for q in sorted(p.rglob("*")) if q.is_file() and q.stat().st_size < 64 * 2 ** 20]
            elif p.is_file(): out.append((p, p.name))
            else: print(f"  ! no such log: {p}")
    return out


def results_md(S, stamp, checks):
    from rewire.clinic import paperkit as pk
    L = S["learners"]; ST = S.get("streams") or list("ABC"); out = [f"# REWIRE clinical study: results of {stamp}", "", "Written by `scripts/make_results_zip.py` from the run records. Nothing here is typed by hand.", ""]
    run = S.get("run", {}); out += [f"- Run folder: `{run.get('folder', '?')}`; finished units: {run.get('units', '?')}; stages with records: {', '.join(run.get('stages', []))}",
                                    f"- Streams with records: {', '.join(ST)}" + (f"; without records (their values in the manuscript stay marked stand-ins): {', '.join(S.get('pending_streams', []))}" if S.get("pending_streams") else ""),
                                    "- Seeds per stream: " + "; ".join(f"{s}: {v}" for s, v in run.get("seeds", {}).items()),
                                    "- Parts of the study that still show stand-in values: " + (", ".join(S.get("pending", [])) or "none"), ""]
    if "main" not in S.get("pending", []):
        A = [k for k in pk.admitted(S)]; out += ["## Main grid (mean over seeds)", "", "| Learner | " + " | ".join(f"{s}: BA % | {s}: retention % | {s}: energy mJ" for s in ST) + " |", "|---|" + "---|" * (3 * len(ST))]
        for k in sorted(A, key=lambda k: -pk.m(S, k, ST[0], "ba")):
            out.append(f"| {pk.lab(S, k)} | " + " | ".join(f"{pk.m(S, k, s, 'ba'):.1f} | {pk.m(S, k, s, 'ret'):.1f} | {pk.m(S, k, s, 'energy'):.2f}" for s in ST) + " |")
        out += ["", "Joint training (reference): " + ", ".join(f"{s} {S['refs']['joint'][s]:.1f} %" for s in ST), ""]
    if checks: out += ["## Data check", "", "```", checks.strip(), "```", ""]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run"); ap.add_argument("--cache"); ap.add_argument("--summary", help="draw from a summary.json instead of a run folder"); ap.add_argument("--bench", help="results folder of the benchmark campaign (default: the newest under records/)")
    ap.add_argument("--out", default="~/results"); ap.add_argument("--paper", help="manuscript project (folder or zip) to fill"); ap.add_argument("--formats", nargs="+", default=["png", "eps"]); ap.add_argument("--tag", default="")
    ap.add_argument("--no-records", action="store_true", help="do not write the records zip")
    ap.add_argument("--bundle", action="store_true", help="also write REWIRE_final_<stamp>.zip: results, records and logs in one file"); ap.add_argument("--logs", nargs="*", default=[], help="with --bundle: log files, folders or patterns to put into logs/ (the output of the batch job, the dry-run report)")
    ap.add_argument("--reports", help="with --summary: the reports folder of the results zip the summary came from (default: ../reports beside it)")
    a = ap.parse_args(argv); out = Path(os.path.expanduser(a.out)); out.mkdir(parents=True, exist_ok=True); stamp = time.strftime("%Y-%m-%d_%H%M") + (("_" + a.tag) if a.tag else "")
    from rewire.clinic import paperkit as pk, figkit
    run = Path(os.path.expanduser(a.run)) if a.run else None; cache = Path(os.path.expanduser(a.cache)) if a.cache else None
    bench = a.bench or next(iter(sorted(glob.glob(str(ROOT / "records" / "results_*")), reverse=True)), None)
    if a.summary:
        from rewire.clinic.report import upgrade_summary
        src = Path(os.path.expanduser(a.summary)); S = json.load(open(src)); rep_dir = Path(os.path.expanduser(a.reports)) if a.reports else src.parent.parent / "reports"
        S = upgrade_summary(S, bench, str(rep_dir) if rep_dir.is_dir() else None)       # a summary of an earlier copy: fidelity gate, rank comparison and hypotheses again
        for line in S.get("upgraded", []): print("summary of an earlier copy, brought up to date: " + line)
    elif run and cache:
        from rewire.clinic.report import build_summary
        S = build_summary(str(run), str(cache), bench)
        json.dump(S, open(run / "summary.json", "w"), indent=1, default=float)
    else: ap.error("give --run and --cache, or --summary")
    stand_in = bool(S.get("placeholder", False)); res = out / f"REWIRE_results_{stamp}"; (res / "figures").mkdir(parents=True, exist_ok=True); made = []
    files = pk.build_all(S, str(res), stand_in, formats=tuple(a.formats)); font = figkit.font_in_use(); checks = ""
    lettering = figkit.layout_report(); places = sum(len(v) for v in figkit.LAYOUT.values()); fdir = Path(os.path.dirname(files[0])) if files else res / "figures"
    sizes = []
    for f in sorted(files):
        if f.endswith(".eps"): c = figkit.check_eps(f); sizes.append("%-22s %5.1f x %5.1f mm, %4d kB, text kept as text (TrueType outlines, no bitmap fonts): %s" % (os.path.basename(f), c["width_mm"], c["height_mm"], c["kb"], "yes" if c["eps"] and c["type3"] == 0 and c["type42"] > 0 else "CHECK"))
    open(fdir / "figure_check.txt", "w").write("\n".join([f"Lettering of the figures of {stamp} (rewire/clinic/figcheck.py): text against text, against the lines and markers drawn, and against the edge of the figure;", "and what the PostScript writer reported (EPS has no transparency: an artist it had to make opaque would be listed here).", f"Text set in {font}.", ""] + lettering + ["", "The EPS files:"] + sizes) + "\n")
    for src, name in ([(cache / f, f) for f in ("prepare_report.txt", "data_check.txt", "A_census.json", "B_census.json", "C_census.json", "encoder_grid.json", "A_meta.json", "B_meta.json", "C_meta.json", "A_reader.json", "B_reader.json", "C_reader.json",
                                                "A_preview.json", "B_preview.json", "C_preview.json", "driams_C_verification.json", "tuev_dryrun.txt", "tuev_dryrun.json", "tuev_census.json", "resume_check.txt", "replication_check.txt", "cache_vs_a6000.txt", "machine_comparison.txt", "environment.txt")] if cache else []) + \
                     ([(run / f, f) for f in ["status_report.txt", "gpu_packing.json", "gpu_log.csv", "ETA.txt", "status.json", "cache_id.json", "machines.json"] + sorted(q.name for q in run.glob("gpu_log_card*.csv"))] if run else []):
        if src.exists(): (res / "reports").mkdir(exist_ok=True); shutil.copy2(src, res / "reports" / name)
    if cache and (cache / "data_check.txt").exists(): checks = open(cache / "data_check.txt").read()
    open(res / "RESULTS.md", "w").write(results_md(S, stamp, checks)); shutil.copy2(res / "RESULTS.md", ROOT / "RESULTS_CLINIC.md")
    bad = [os.path.basename(f) for f in files if f.endswith(".eps") and not (lambda c: c["eps"] and c["type3"] == 0)(figkit.check_eps(f))]
    made.append(zip_dir(str(res), str(out / f"REWIRE_results_{stamp}.zip"))); records = record_files(run, cache) if run else []
    figs = out / f"REWIRE_figures_{stamp}.zip"                               # the figures alone, flat, under the names the manuscript includes: to drop into the manuscript project
    with zipfile.ZipFile(figs, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(fdir.glob("*")):
            if p.is_file() and not (p.stem == "edfig5_hardware" and "hardware" in S.get("pending", [])): z.write(p, p.name)   # a figure without records behind it is not handed on
    made.append(str(figs))
    if run and not a.no_records:
        rec = out / f"REWIRE_records_{stamp}.zip"
        with zipfile.ZipFile(rec, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p, name in records: z.write(p, name)
        made.append(str(rec))
    if a.bundle:                                                           # one file to download: results, records and logs
        one = out / f"REWIRE_final_{stamp}.zip"; lines = []; top = f"REWIRE_final_{stamp}"
        with zipfile.ZipFile(one, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            parts = [(p, os.path.join("results", p.relative_to(res))) for p in sorted(res.rglob("*")) if p.is_file()] + [(p, os.path.join("records", n)) for p, n in records] + [(p, os.path.join("logs", n)) for p, n in log_files(a.logs)]
            for p, name in parts:
                z.write(p, os.path.join(top, name)); lines.append("%s  %10d  %s" % (hashlib.sha256(open(p, "rb").read()).hexdigest(), os.path.getsize(p), name))
            head = [f"REWIRE clinical study, final results of {stamp}", "", "results/   figures (EPS for the paper, PNG to look at), figures/figure_check.txt, tables/, results/summary.json and values.tex, RESULTS.md, reports/",
                    "records/   the run records (rows.json, DONE, test predictions of the main grid, attribution maps, ops.json, offline.json, machines.json) and the reports of the caches", "logs/      the logs named when the zip was written", "",
                    f"lettering check of the figures: {places} places to look at", "parts of the study that still show stand-in values: " + (", ".join(S.get("pending", [])) or "none") + "; streams without records: " + (", ".join(S.get("pending_streams", [])) or "none"), "",
                    "sha256, size in bytes and name of every file:"]
            z.writestr(os.path.join(top, "MANIFEST.txt"), "\n".join(head + lines) + "\n")
        made.append(str(one))
    shutil.rmtree(res, ignore_errors=True)
    rs, hw = None, True                                                    # the streams the manuscript reports, and whether it has the hardware part
    if a.paper:
        src = Path(os.path.expanduser(a.paper)); tmp = out / f"REWIRE_overleaf_{stamp}"; shutil.rmtree(tmp, ignore_errors=True)
        if src.is_dir(): shutil.copytree(src, tmp)
        else:
            with zipfile.ZipFile(src) as z: z.extractall(tmp)
        inner = tmp if (tmp / "main.tex").exists() else next((p.parent for p in tmp.rglob("main.tex")), None)
        if inner is None: print(f"  ! no main.tex found in {src}: the manuscript was not filled")
        else:
            txt = open(inner / "main.tex", encoding="utf-8").read(); rs = pk.manuscript_streams(txt); hw = "edfig5_hardware" in txt
            pk.build_all(S, str(inner), stand_in, formats=tuple(a.formats)); made.append(zip_dir(str(inner), str(out / f"REWIRE_overleaf_{stamp}.zip")))
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nwritten ({time.strftime('%Y-%m-%d %H:%M')}):")
    for m in made: print(f"  {m}   ({os.path.getsize(m) / 2 ** 20:.1f} MB)")
    print(f"figures: {len([f for f in files if f.endswith('.eps')])} as EPS and PNG, text set in {font}" + ("" if font in ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "FreeSans") else "  (no Arial-like font on this machine: install fonts-liberation, or draw the figures again elsewhere from summary.json)"))
    if bad: print("  ! check these EPS files (text not kept as text): " + ", ".join(bad))
    print(lettering[-1] + ("" if not places else "  -> figures/figure_check.txt in the results names each place"))
    for line in lettering[:-1][:40]: print("  " + line)
    left = ["stream " + s for s in "ABC" if rs and s not in rs] + ([] if hw else ["hardware"])
    still = [p for p in S.get("pending", []) if hw or p != "hardware"] + ["stream " + s for s in S.get("pending_streams", []) if not rs or s in rs]
    print("streams with records: " + ", ".join(S.get("streams") or "ABC") + "; still stand-in: " + (", ".join(still) or "nothing") + ("; left out of the manuscript: " + ", ".join(left) if left else ""))
    return made


if __name__ == "__main__": main()
