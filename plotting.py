#!/usr/bin/env python3
"""plotting.py: the final figures of the paper from a finished campaign, as PNG and EPS, ready for the manuscript.

After training:

    python plotting.py --run runs/clinic_2027-03-01_0900 --cache cache --paper ~/overleaf/project

writes into the manuscript folder, beside main.tex,
    fig3_transfer   fig4_stressors   fig5_returns                             (main text, .png and .eps each)
    edfig1_census ... edfig6_encoder                                          (Extended Data)
and rewrites, inside main.tex and supplementary.tex, the block of numbers and the generated tables (the parts between
the marker lines "% >>> name (written by plotting.py ...) >>>" and "% <<< name <<<"). No folder is created. The
manuscript then compiles with the new results as it is. (A manuscript folder that has a figures/ subfolder is written in
the older layout with results/, tables/ and figures/.) Each figure already merges its panels (a, b, c, ...) at the
final size of 180 mm, so nothing has to be assembled by hand.

Other uses:

    python plotting.py --run RUN --cache cache --out my_figures         figures only, into a folder of your choice
    python plotting.py --summary results/summary.json --out my_figures  redraw from a saved summary, no run folder needed
    python plotting.py --placeholder --out my_figures                   stand-in values, to judge the layout before any run
    python plotting.py ... --only fig3 edfig2                           some of the figures
    python plotting.py ... --formats png eps pdf                        PDF as well

Figures 1 and 2 are schematics and do not come from results: their editable masters are fig1_streams.svg and
fig2_method.svg in the manuscript folder (scripts/make_schematics.py regenerates them). A figure whose part of the study has no records yet keeps stand-in values and is stamped; the
script lists those at the end.
"""
import argparse, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))

KEYS = ["fig3", "fig4", "fig5", "edfig1", "edfig2", "edfig3", "edfig4", "edfig5", "edfig6"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="run folder of scripts/run_clinic.py"); ap.add_argument("--cache", help="cache folder of scripts/prepare_clinic_data.py")
    ap.add_argument("--bench", default=None, help="results folder of the benchmark campaign (for the benchmark ranks)")
    ap.add_argument("--summary", help="a summary.json written by an earlier call"); ap.add_argument("--placeholder", action="store_true", help="draw with the stand-in summary")
    ap.add_argument("--paper", help="manuscript folder: figures, tables and values are written into it"); ap.add_argument("--out", default="paper_figures", help="folder for the figures when --paper is not given")
    ap.add_argument("--formats", nargs="+", default=["png", "eps"], choices=["png", "eps", "pdf", "svg"]); ap.add_argument("--only", nargs="+", choices=KEYS, help="draw only these")
    a = ap.parse_args(argv)
    from rewire.clinic import paperkit as pk, figkit
    if a.placeholder: S = json.load(open(ROOT / "rewire" / "clinic" / "placeholder_summary.json")); stand_in = True
    elif a.summary:
        from rewire.clinic.report import upgrade_summary
        import glob
        S = json.load(open(a.summary)); stand_in = bool(S.get("placeholder", False)); rep_dir = Path(a.summary).resolve().parent.parent / "reports"
        bench = a.bench or next(iter(sorted(glob.glob(str(ROOT / "records" / "results_*")), reverse=True)), None)
        S = upgrade_summary(S, bench, str(rep_dir) if rep_dir.is_dir() else None)      # a summary written by an earlier copy: fidelity gate, rank comparison and hypotheses again
        for line in S.get("upgraded", []): print("summary of an earlier copy, brought up to date: " + line)
    elif a.run and a.cache:
        from rewire.clinic.report import build_summary
        S = build_summary(a.run, a.cache, a.bench); stand_in = False
    else: ap.error("give --run and --cache, or --summary, or --placeholder")
    if a.run and not a.placeholder and not a.summary: json.dump(S, open(os.path.join(a.run, "summary.json"), "w"), indent=1, default=float)
    if a.paper:
        files = pk.build_all(S, a.paper, stand_in, formats=tuple(a.formats), only=a.only); where = os.path.dirname(files[0]) if files else a.paper
    else: files = figkit.build_figures(S, a.out, lambda *b: pk.pend(S, stand_in, *b), formats=tuple(a.formats), only=a.only); where = a.out

    font = figkit.font_in_use(); print("\nfigures in %s  (text set in %s)" % (where, font))
    for f in sorted(files):
        if f.endswith(".eps"):
            c = figkit.check_eps(f); ok = c["eps"] and c["type3"] == 0 and c["type42"] > 0
            print("  %-26s %5.1f x %5.1f mm  %4d kB  text kept as text: %s" % (os.path.basename(f), c["width_mm"], c["height_mm"], c["kb"], "yes" if ok else "CHECK"))
    print("  plus %d files in the other formats (%s)" % (sum(not f.endswith(".eps") for f in files), ", ".join(x for x in a.formats if x != "eps")))
    if font not in ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "FreeSans"):
        print("  note: no Arial- or Helvetica-like font was found, so the text is in %s; install Arial or Liberation Sans and run again" % font)
    for line in figkit.layout_report(): print(("  " if line.startswith(" ") else "") + line)        # lettering that touches other lettering, a line or the edge (rewire/clinic/figcheck.py)
    if a.paper: print("numbers and tables: values and 5 tables written into the manuscript")
    pend = "everything (stand-in summary)" if stand_in else (", ".join(S.get("pending", [])) or "none")
    print("still stand-in values (no records yet): " + pend)
    return files


if __name__ == "__main__": main()
