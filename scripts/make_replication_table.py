#!/usr/bin/env python3
"""Two complete campaigns side by side: the table and the numbers of the Supplementary Note on replication.

    python3 scripts/make_replication_table.py --old <earlier records>/clinic_final --old-cache <earlier records>/cache \\
            --new <records>/clinic_final --new-cache <records>/cache --out <folder> \\
            [--old-summary <earlier summary.json> --new-summary <summary.json>] [--paper <manuscript folder>]

Reads the per-run records (rows.json) of the main grid of both run folders and the encoder grids of both caches. Writes
  stab_replication.tex    the table: mean final balanced accuracy of every learner on each stream both campaigns ran
  replication.json        the numbers the note quotes (largest and mean absolute change, rank agreement, encoder choice)
  replication.txt         the same as text
With the two summaries it also compares what the text of the article says in words: the outcome of every hypothesis in
both campaigns, the statements of direction (rewire.clinic.paperkit.claims) that hold in one campaign and not in the
other, the paired tests, and the row of the write-only learners in the matrix of stressors.
  replication_values.tex, replication_statements.tex    the numbers and the list of statements that the note prints
With --paper the three .tex pieces are written between their marker lines in <manuscript folder>/supplementary.tex.
Nothing is typed by hand: every number comes from the records of the two campaigns."""
import argparse, glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from rewire.clinic.config import LABELS                                      # the names the manuscript uses for the learners
from rewire.clinic.paperkit import kendall_tau, claims, gradient_trained


def main_grid(run):
    acc = {}
    for f in sorted(glob.glob(os.path.join(run, "parts", "*", "main", "s*", "*", "rows.json"))):
        s = os.path.relpath(f, os.path.join(run, "parts")).split(os.sep)[0]
        for r in json.load(open(f)): acc.setdefault(s, {}).setdefault(r["arm"], []).append(100 * r["final_ba"])
    return {s: {k: float(np.mean(v)) for k, v in d.items()} for s, d in acc.items()}, {s: {k: len(v) for k, v in d.items()} for s, d in acc.items()}


def encoder(cache):
    g = json.load(open(os.path.join(cache, "encoder_grid.json"))); sel = g.get("selected") or {}
    top = sorted(g["grid"], key=lambda r: -r["balanced_acc"])[:3]
    return dict(selected=dict(encoder=sel.get("encoder"), theta=sel.get("enc_theta", sel.get("theta")), T=sel.get("enc_T", sel.get("T"))),
                best_three=[dict(encoder=r["encoder"], theta=r["enc_theta"], T=r["enc_T"], score=round(100 * r["balanced_acc"], 2)) for r in top])


def machine(run):
    f = os.path.join(run, "machines.json")
    if os.path.exists(f):
        m = json.load(open(f))[0]; return dict(gpu=m.get("gpu"), cards=m.get("cards"), versions=m.get("versions"))
    r = json.load(open(sorted(glob.glob(os.path.join(run, "parts", "*", "main", "s*", "*", "rows.json")))[0]))[0]
    return dict(gpu=None, cards=None, versions=r.get("versions"))


def settings(old, new):
    """Recorded settings, schedule and withheld class of every result that both run folders hold."""
    import collections
    diff = collections.Counter(); n = same = 0; ex = {}
    for f in sorted(glob.glob(os.path.join(old, "parts", "*", "*", "s*", "*", "rows.json"))):
        g = os.path.join(new, os.path.relpath(f, old))
        if not os.path.exists(g): continue
        R1 = {(r["arm"], r.get("ablation")): r for r in json.load(open(g))}
        for r in json.load(open(f)):
            q = R1.get((r["arm"], r.get("ablation")))
            if q is None: continue
            n += 1; same += r.get("schedule") == q.get("schedule") and r.get("holdout") == q.get("holdout")
            for k in set(r["config"]) | set(q["config"]):
                if k != "out" and r["config"].get(k) != q["config"].get(k): diff[k] += 1; ex.setdefault(k, [r["config"].get(k), q["config"].get(k)])
    return dict(results_in_both=n, same_schedule_and_withheld_class=int(same), settings_that_differ={k: dict(results=v, earlier=ex[k][0], this_study=ex[k][1]) for k, v in sorted(diff.items())})


def in_words(old, new):
    """What the two summaries say about the statements the article makes in words."""
    S0, S1 = json.load(open(old)), json.load(open(new)); c0, c1 = dict(claims(S0)), dict(claims(S1)); both = [t for t in c1 if t in c0]
    def tests(S):
        P = {k: S["paired"][k] for k in gradient_trained(S) if k in S["paired"]}
        return dict(pairs=S["stats"]["pairs"], gradient_trained=len(P), smallest=round(min(v[0] for v in P.values()), 2), largest=round(max(v[0] for v in P.values()), 2),
                    below_0_05=sum(v[3] < 0.05 for v in P.values()), not_below_0_05=sorted(k for k, v in P.items() if v[3] >= 0.05), largest_p=round(max(v[3] for v in P.values()), 4))
    row = lambda S: {k: round(v, 2) for k, v in S["stressors"]["matrix"]["write"].items()}
    return dict(streams_old=S0.get("streams"), streams_new=S1.get("streams"),
                hypotheses={h["id"]: dict(old=o.get("outcome"), old_observed=o.get("observed"), new=h.get("outcome"), new_observed=h.get("observed"))
                            for h in S1["hypotheses"] for o in S0["hypotheses"] if o["id"] == h["id"]},
                same_wording=all(o["statement"] == h["statement"] and o["criterion"] == h["criterion"] for h in S1["hypotheses"] for o in S0["hypotheses"] if o["id"] == h["id"]),
                statements=dict(of_this_study=len(c1), hold_in_this_study=sum(c1.values()), can_be_checked_in_the_earlier_run=len(both), hold_in_both=sum(c0[t] and c1[t] for t in both),
                                hold_only_in_this_study=[t for t in both if c1[t] and not c0[t]], hold_only_in_the_earlier_run=[t for t in both if c0[t] and not c1[t]]),
                paired_old=tests(S0), paired_new=tests(S1), write_only_row_old=row(S0), write_only_row_new=row(S1),
                tau_old=round(S0["tau"]["all"][0], 2), tau_new=round(S1["tau"]["all"][0], 2))


def tex(t):
    for a, b in (("%", "\\%"), ("&", "\\&"), ("_", "\\_"), ("<", "$<$"), (">", "$>$")): t = t.replace(a, b)
    return t


def enum(xs):
    xs = [str(x) for x in xs]; return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def note_pieces(J, S0, S1):
    """The numbers of the note as macros, and the statements that hold in one campaign only as a list."""
    W = J["in_words"]; st = W["statements"]; q = J["settings"]; A, C = J["per_stream"].get("A"), J["per_stream"].get("C"); sg = lambda v: "0.0" if abs(v) < 0.05 else "$%s%.1f$" % ("+" if v > 0 else "-", abs(v)); low = lambda n: n if n.split()[0].isupper() or "+" in n.split()[0] else n[0].lower() + n[1:]
    w0, w1 = S0["stressors"]["matrix"]["write"], S1["stressors"]["matrix"]["write"]                # not rounded
    fr = q["settings_that_differ"].get("enc_T", dict(results=0, earlier="--", this_study="--")); other = sorted(k for k in q["settings_that_differ"] if k not in ("enc_T", "T"))
    eo, en = J["encoder_old"]["best_three"], J["encoder_new"]["best_three"]; hy = W["hypotheses"]; po, pn = W["paired_old"], W["paired_new"]
    same = [k for k, v in hy.items() if v["old"] == v["new"]]; opened = [k for k, v in hy.items() if v["old"] == "open"]; flipped = [k for k, v in hy.items() if v["old"] != v["new"] and v["old"] != "open"]
    ns = [dict(name=low(LABELS.get(k, k)), d=S0["paired"][k][0], p=S0["paired"][k][3]) for k in po["not_below_0_05"]]
    M = dict(rUnitsOld=S0["run"]["units"], rShared=q["results_in_both"], rSharedSchedule=q["same_schedule_and_withheld_class"], rFramesResults=fr["results"], rFramesOld=fr["earlier"], rFramesNew=fr["this_study"],
             rOtherSettings="none" if not other else enum(other), rEncScoresOld=enum("%.1f" % r["score"] for r in eo), rEncFramesOld=enum(r["T"] for r in eo), rEncScoresNew=enum("%.1f" % r["score"] for r in en), rEncFramesNew=enum(r["T"] for r in en),
             rEncThetaSame=enum(sorted({"%g" % r["theta"] for r in eo + en})), rLearners=A["learners"], rAmean="%.1f" % A["mean_abs_change"], rAmax="%.1f" % A["largest_change"], rAtau="%.2f" % A["kendall_tau"],
             rCsame=C["unchanged_to_0_05"], rCmax="%.1f" % C["largest_change"], rCtau="%.2f" % C["kendall_tau"], rTauOld="%.2f" % W["tau_old"], rTauNew="%.2f" % W["tau_new"],
             rStatements=st["of_this_study"], rCheckable=st["can_be_checked_in_the_earlier_run"], rHoldBoth=st["hold_in_both"], rOnlyNew=len(st["hold_only_in_this_study"]), rOnlyOld=len(st["hold_only_in_the_earlier_run"]),
             rPairsOld=po["pairs"], rPairsNew=pn["pairs"], rGradTrained=po["gradient_trained"], rSigOld=po["below_0_05"], rSigNew=pn["below_0_05"],
             rNotSigOld=enum("%s (%s points, $P=%.2f$)" % (n["name"], sg(n["d"]), n["p"]) for n in ns) if ns else "none",
             rDisOld=sg(w0["disagree"]), rDisNew=sg(w1["disagree"]), rBndOld=sg(w0["boundary"]), rBndNew=sg(w1["boundary"]),      # change from the benchmark form to the clinical form, as in the matrix of stressors
             rLeakOld="%.1f" % -w0["leakage"], rLeakNew="%.1f" % -w1["leakage"], rNovOld="%.1f" % w0["novelty"], rNovNew="%.1f" % w1["novelty"],   # points gained by a segment-wise split; points lost with redrawn returns
             rHypSame=enum(same) if same else "none", rHypOpen=enum(opened) if opened else "none", rHypFlipped=enum(flipped) if flipped else "none",
             rHypFlippedDetail=enum("%s (%s in the earlier run, %s; %s here, %s)" % (k, hy[k]["old"], hy[k]["old_observed"], hy[k]["new"], hy[k]["new_observed"]) for k in flipped) if flipped else "none")
    vals = "% WRITTEN BY A SCRIPT (scripts/make_replication_table.py); do not edit by hand.\n" + "".join("\\newcommand{\\%s}{%s}\n" % (k, v) for k, v in M.items())
    lst = "% WRITTEN BY A SCRIPT (scripts/make_replication_table.py); do not edit by hand.\n"
    both = [("this campaign only", t) for t in st["hold_only_in_this_study"]] + [("the earlier run only", t) for t in st["hold_only_in_the_earlier_run"]]
    lst += ("\\begin{itemize}\n" + "".join("\\item %s (holds in %s).\n" % (tex(t[0].upper() + t[1:]), w) for w, t in both) + "\\end{itemize}\n") if both else "None.\n"
    return vals, lst


def into_paper(folder, pieces):
    p = os.path.join(folder, "supplementary.tex"); s = open(p, encoding="utf-8").read()
    for name, body in pieces.items():
        a = "% >>> " + name; b = "% <<< " + name + " <<<"
        if a not in s or b not in s: raise SystemExit("supplementary.tex has no block '%s'" % name)
        i = s.index("\n", s.index(a)) + 1; s = s[:i] + body.rstrip("\n") + "\n" + s[s.index(b):]
    open(p, "w", encoding="utf-8").write(s); print("supplementary.tex: " + ", ".join(pieces) + " written")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--old", "--old-cache", "--new", "--new-cache", "--out"): ap.add_argument(k, required=True)
    ap.add_argument("--old-name", default="earlier run"); ap.add_argument("--new-name", default="this study"); ap.add_argument("--old-summary"); ap.add_argument("--new-summary"); ap.add_argument("--paper")
    a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True)
    A0, n0 = main_grid(a.old); A1, n1 = main_grid(a.new); streams = [s for s in sorted(A1) if s in A0]; J = dict(streams=streams, old=machine(a.old), new=machine(a.new), encoder_old=encoder(a.old_cache), encoder_new=encoder(a.new_cache), per_stream={})
    order = sorted(set().union(*[set(A1[s]) & set(A0[s]) for s in streams]), key=lambda k: -np.mean([A1[s][k] for s in streams if k in A1[s]]))
    for s in streams:
        ks = [k for k in order if k in A0[s] and k in A1[s]]; d = np.array([A1[s][k] - A0[s][k] for k in ks]); r0 = sorted(ks, key=lambda k: -A0[s][k]); r1 = sorted(ks, key=lambda k: -A1[s][k])
        tau = kendall_tau([r0.index(k) for k in ks], [r1.index(k) for k in ks])
        J["per_stream"][s] = dict(learners=len(ks), seeds=sorted({n1[s][k] for k in ks}), largest_change=float(np.abs(d).max()), mean_abs_change=float(np.abs(d).mean()), unchanged_to_0_05=int((np.abs(d) < 0.05).sum()),
                                  kendall_tau=float(tau), top_old=r0[0], top_new=r1[0], best_ranked_old=[k for k in r0 if k != "joint"][:3], best_ranked_new=[k for k in r1 if k != "joint"][:3])
    with open(os.path.join(a.out, "stab_replication.tex"), "w") as f:
        f.write("% WRITTEN BY A SCRIPT (scripts/make_replication_table.py); do not edit by hand.\n")
        f.write("\\begin{tabular}{@{}l" + "rrr" * len(streams) + "@{}}\n\\toprule\n & " + " & ".join("\\multicolumn{3}{c}{Stream %s}" % s for s in streams) + " \\\\\n")
        f.write("".join("\\cmidrule(lr){%d-%d}" % (2 + 3 * i, 4 + 3 * i) for i in range(len(streams))) + "\nLearner & " + " & ".join("%s & %s & change" % (a.old_name, a.new_name) for _ in streams) + " \\\\\n\\midrule\n")
        for k in order:
            cells = []
            for s in streams:
                cells += ["%.1f" % A0[s][k], "%.1f" % A1[s][k], "$%+.1f$" % (A1[s][k] - A0[s][k])] if k in A0[s] and k in A1[s] else ["--", "--", "--"]
            f.write("%s & %s \\\\\n" % (LABELS.get(k, k), " & ".join(cells)))
        f.write("\\bottomrule\n\\end{tabular}\n")
    J["settings"] = settings(a.old, a.new)
    if a.old_summary and a.new_summary: J["in_words"] = in_words(a.old_summary, a.new_summary)
    json.dump(J, open(os.path.join(a.out, "replication.json"), "w"), indent=1)
    L = ["two complete campaigns, main grid, mean final balanced accuracy over the seeds", "earlier: %s  encoder chosen: %s" % (J["old"], J["encoder_old"]["selected"]), "this:    %s  encoder chosen: %s" % (J["new"], J["encoder_new"]["selected"]),
         "best three settings of the encoder grid (score on the development cohort, %%): earlier %s; this %s" % (J["encoder_old"]["best_three"], J["encoder_new"]["best_three"])]
    for s, v in J["per_stream"].items(): L.append("stream %s: %d learners; largest change of a mean %.2f points, mean absolute change %.2f; unchanged to 0.05 points: %d; Kendall tau between the two orders %.2f; best three ranked learners earlier %s, now %s" % (s, v["learners"], v["largest_change"], v["mean_abs_change"], v["unchanged_to_0_05"], v["kendall_tau"], v["best_ranked_old"], v["best_ranked_new"]))
    q = J["settings"]; L += ["", "results that both run folders hold: %d; schedule and withheld class identical in %d; recorded settings that differ (the output folder aside): %s" % (
        q["results_in_both"], q["same_schedule_and_withheld_class"], "; ".join("%s in %d results (%s earlier, %s in this study)" % (k, v["results"], v["earlier"], v["this_study"]) for k, v in q["settings_that_differ"].items()) or "none")]
    if "in_words" in J:
        W = J["in_words"]; st = W["statements"]
        L += ["", "what the article says in words, in both campaigns (streams of the earlier run: %s)" % ", ".join(W["streams_old"]),
              "hypotheses (wording identical in both summaries: %s):" % W["same_wording"]] + ["  %s  earlier: %-5s (%s)   this study: %-5s (%s)" % (k, v["old"], v["old_observed"], v["new"], v["new_observed"]) for k, v in W["hypotheses"].items()]
        L += ["statements of direction: %d in this study, %d hold; %d can be checked in the earlier run, %d hold in both" % (st["of_this_study"], st["hold_in_this_study"], st["can_be_checked_in_the_earlier_run"], st["hold_in_both"])]
        L += ["  holds only in this study: " + t for t in st["hold_only_in_this_study"]] + ["  holds only in the earlier run: " + t for t in st["hold_only_in_the_earlier_run"]]
        for name, t in (("earlier", W["paired_old"]), ("this study", W["paired_new"])):
            L.append("paired tests against the %d gradient-trained learners, %s: %d pairs; differences %+.2f to %+.2f points; Holm P below 0.05 for %d (not for: %s); largest P %.4f" % (t["gradient_trained"], name, t["pairs"], t["smallest"], t["largest"], t["below_0_05"], ", ".join(t["not_below_0_05"]) or "none", t["largest_p"]))
        L += ["write-only learners in the matrix of stressors (points): earlier %s; this study %s" % (W["write_only_row_old"], W["write_only_row_new"]), "Kendall tau between benchmark and clinical ranking, all streams of a run: earlier %.2f, this study %.2f" % (W["tau_old"], W["tau_new"])]
    open(os.path.join(a.out, "replication.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
    pieces = dict(stab_replication=open(os.path.join(a.out, "stab_replication.tex")).read())
    if "in_words" in J:
        vals, lst = note_pieces(J, json.load(open(a.old_summary)), json.load(open(a.new_summary))); open(os.path.join(a.out, "replication_values.tex"), "w").write(vals); open(os.path.join(a.out, "replication_statements.tex"), "w").write(lst)
        pieces.update(replication_values=vals, replication_statements=lst)
    if a.paper: into_paper(a.paper, pieces)


if __name__ == "__main__": main()
