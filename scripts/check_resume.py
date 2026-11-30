#!/usr/bin/env python3
"""Continue a campaign on another machine: bring its records back, check that the caches rebuilt there are the ones the
records were computed on, and measure how far the two machines differ. No record of the campaign is changed.

    python3 scripts/check_resume.py restore   --zip REWIRE_records_<stamp>.zip --results REWIRE_results_<stamp>.zip --work <work>   # run folder -> <work>/runs/, reports of the caches -> <work>/cache/
    python3 scripts/check_resume.py check     --run <work>/runs/clinic_final --cache <work>/cache   # after the caches were rebuilt
    python3 scripts/check_resume.py replicate --run <work>/runs/clinic_final --cache <work>/cache --unit A/main/s0/analytic --out <work>/replication
    python3 scripts/check_resume.py compare   --old <run>/parts/A/main/s0/analytic --new <folder>   # two records of one unit
    python3 scripts/check_resume.py compare-runs --old <run folder> --new <run folder>              # every unit that two run folders both hold

restore    unpacks a records zip written by scripts/make_results_zip.py. The run folder goes to <work>/runs/<name>. The
           reports of the caches go to <work>/cache/from_records/ (kept for the comparison); those of a stream that is not
           rebuilt on this machine (the spectra) and the encoder grid go into <work>/cache itself, so that a rebuilt cache of
           stream A keeps the encoder the results were computed with and the summary finds the census of every stream.
           --results names the results zip (or its summary.json) written with the records. A records zip written before
           final f does not hold the result files of the offline network (offline.json of its units): the mean accuracy of
           that reference is then taken from the summary of the same campaign and written to offline.json of the run folder,
           where the summary builder reads it, with a note of where it came from (offline_source.json). No value is typed.
check      1. the identifier of every rebuilt cache against cache_id.json of the run folder (what run_clinic.py compares
              before it continues a stream), with the counts that differ when it does not match;
           2. stream A itself: for every seed with records, the schedule drawn from the rebuilt cache (classes, admissions
              and returns, withheld class, patients drawn twice) and its test cohort (patients, majority labels and numbers
              of votes of every test window, in order) against the records. Equal counts with other windows would pass 1
              and fail 2.
replicate  computes one unit of the records again on this machine, into a folder of its own (the run folder is not
           touched), with the command the launcher used, and compares the two (as 'compare').
compare    balanced accuracy, retention and the energy count of every learner of one unit against the record of the same
           unit: how far two machines (two GPUs, two builds of the libraries) differ. The energy is a count of operations,
           so it is the same number wherever no decision of a learner changed.
Lines start with [ok], [CHECK] or [STOP]; the exit code is 2 when a line says [STOP]. --report FILE also writes the lines to a file."""
import argparse, glob, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
BAD, OUT = [], []
STREAM_KEYS = ("n_recur", "chunk_target", "chunk_context", "recur_gap_min", "n_holdout", "max_per_patient", "split", "min_votes", "natural_prevalence", "new_patients", "patient_split", "boundaries",
               "calib_n", "hosp2_chunks", "label_mode", "fs", "window_s", "encoder", "enc_theta", "enc_T")
NOT_COMPARED = ("out", "_overrides", "device", "workers")                  # entries of a unit's settings that name a place or a machine


def say(text=""): OUT.append(text); print(text, flush=True)


def line(level, text):
    if level != "ok": BAD.append(level)
    say(("  [ok]     " if level == "ok" else "  [CHECK]  " if level == "CHECK" else "  [STOP]   ") + text)


def same(a, b):
    """Two settings as they come back from JSON: a tuple and a list with the same entries are the same setting."""
    return json.dumps(a, sort_keys=True, default=list) == json.dumps(b, sort_keys=True, default=list)


def restore(a):
    work = Path(os.path.expanduser(a.work)); tmp = work / "_records_unpacked"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    with zipfile.ZipFile(os.path.expanduser(a.zip)) as z: z.extractall(tmp)
    runs = [p for p in tmp.iterdir() if p.is_dir() and (p / "parts").is_dir()]
    if len(runs) != 1: sys.exit(f"the zip holds {len(runs)} run folders (folders with parts/); expected one")
    dest = work / "runs" / (a.name or runs[0].name)
    if dest.exists() and not a.force: sys.exit(f"{dest} exists already: nothing was changed (give --force to replace it, or --name for another folder)")
    shutil.rmtree(dest, ignore_errors=True); dest.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(runs[0]), str(dest))
    cache = work / "cache"; kept = cache / "from_records"; kept.mkdir(parents=True, exist_ok=True); live = []
    known = json.load(open(dest / "cache_id.json")) if (dest / "cache_id.json").exists() else {}; rebuilt = set(a.rebuild)
    for f in sorted((tmp / "cache").glob("*")) if (tmp / "cache").is_dir() else []:
        if not f.is_file(): continue
        shutil.copy2(f, kept / f.name); stream = f.name[0] if f.name[1:2] == "_" and f.name[0] in "ABC" else ("C" if f.name.startswith("driams_C") else None)
        if (stream and stream not in rebuilt) or f.name == "encoder_grid.json":
            if not (cache / f.name).exists(): shutil.copy2(f, cache / f.name); live.append(f.name)
    shutil.rmtree(tmp, ignore_errors=True); done = len(list(dest.glob("parts/*/*/s*/*/DONE")))
    say(f"run folder: {dest}  ({done} finished units; caches it was computed on: " + ", ".join(f"{s} {v}" for s, v in known.items()) + ")")
    off_units = sorted(dest.glob("parts/*/offline/s*/offline/DONE")); off_files = sorted(dest.glob("parts/*/offline/s*/offline/offline.json"))
    if off_units and len(off_files) < len(off_units) and not (dest / "offline.json").exists():      # the offline network ran, but its result files are not in the zip
        S = None; src = os.path.expanduser(a.results) if a.results else None
        if src and zipfile.is_zipfile(src):
            with zipfile.ZipFile(src) as z:
                name = next((n for n in z.namelist() if n.endswith("results/summary.json")), None) or next((n for n in z.namelist() if n.endswith("summary.json")), None); S = json.loads(z.read(name)) if name else None
        elif src and os.path.exists(src): S = json.load(open(src))
        ref = (S or {}).get("refs", {}).get("offline"); units_then = (S or {}).get("run", {}).get("units")
        if S is None or not ref or "offline" in S.get("pending", []) or S.get("placeholder"):
            say(f"  [CHECK]  the {len(off_units)} units of the offline network have finished, but the zip holds {len(off_files)} of their result files (a records zip written before final f leaves them out). Give --results <the results zip or summary.json of the same campaign> "
                "so that the reference is taken from its summary; without it the offline reference of the merged results stays a marked stand-in, or delete the DONE files of these units to compute them again here.")
        else:
            json.dump(ref, open(dest / "offline.json", "w"), indent=1)
            json.dump(dict(taken_from=os.path.basename(src), summary_of_run=S.get("run", {}).get("folder"), units_in_that_summary=units_then, units_in_this_zip=done, offline=S.get("offline"), refs_offline=ref,
                           note="mean balanced accuracy of the offline network over its seeds, as the summary of the campaign recorded it; the per-seed result files were not part of the records zip"), open(dest / "offline_source.json", "w"), indent=1)
            say(f"  offline reference: the zip holds no result file of its {len(off_units)} finished units; taken from the summary in {os.path.basename(src)}: " + ", ".join(f"stream {s} {v:.2f} %" for s, v in ref.items())
                + (f" ({S['offline'][next(iter(ref))]['seeds']} seeds, s.d. {S['offline'][next(iter(ref))]['sd']:.2f})" if S.get("offline") else "") + ("" if units_then == done else f"   [CHECK] that summary counts {units_then} finished units, this zip {done}: are they from the same campaign?"))
    say(f"reports of the caches kept for comparison: {kept}"); say(f"put into {cache}: " + (", ".join(live) or "nothing (already there)"))
    say(f"streams to rebuild here: {', '.join(sorted(rebuilt))}. Next: build the caches (scripts/prepare_clinic_data.py or scripts/run_everything.py), then\n  python3 scripts/check_resume.py check --run {dest} --cache {cache}")


def check(a):
    from run_clinic import cache_id
    from rewire.clinic import data
    from rewire.clinic.config import clinic_config
    from rewire.clinic.streams import make_clinic_stream
    run = Path(os.path.expanduser(a.run)); cache = Path(os.path.expanduser(a.cache)); known = json.load(open(run / "cache_id.json")) if (run / "cache_id.json").exists() else {}
    say(f"caches against the records ({time.strftime('%Y-%m-%d %H:%M')}): run folder {run}; caches {cache}"); J = lambda p: json.load(open(p)) if os.path.exists(p) else None
    if not known: line("CHECK", "the run folder has no cache_id.json: nothing to compare with (a new run folder)")
    for s, want in known.items():
        if not (cache / f"{s}.npz").exists():
            line("ok", f"stream {s}: not rebuilt on this machine; its records stay as they are" + ("" if (cache / f"{s}_census.json").exists() else f" (note: {s}_census.json is not in the cache folder; the summary reads it)")); continue
        got = cache_id(str(cache), s)
        if got == want: line("ok", f"stream {s}: cache identifier {got} equals the one of the run folder"); continue
        line("STOP", f"stream {s}: cache identifier {got}, the run folder was computed on {want}"); old_c, new_c = J(cache / "from_records" / f"{s}_census.json"), J(cache / f"{s}_census.json"); old_m, new_m = J(cache / "from_records" / f"{s}_meta.json"), J(cache / f"{s}_meta.json")
        if old_c and new_c:
            for k in ("windows", "patients", "by_site"):
                if old_c.get(k) != new_c.get(k): say(f"             {k}: {new_c.get(k)} here, {old_c.get(k)} in the records")
            for k in sorted(set(old_c.get("per_class", {})) | set(new_c.get("per_class", {}))):
                o, n = old_c.get("per_class", {}).get(k, {}), new_c.get("per_class", {}).get(k, {})
                if (o.get("windows"), o.get("patients")) != (n.get("windows"), n.get("patients")): say(f"             {k}: {n.get('windows')} windows of {n.get('patients')} patients here, {o.get('windows')} of {o.get('patients')} in the records")
        if old_m and new_m:
            for k in ("encoder", "enc_theta", "enc_T", "dev_months", "dev_spectra"):
                if old_m.get(k) != new_m.get(k): say(f"             {k}: {new_m.get(k)} here, {old_m.get(k)} in the records")
        if not (old_c and new_c): say(f"             (the counts of the records are not in {cache / 'from_records'}: unpack the records zip with 'restore' to see what differs)")
    # ---- stream A itself: schedules and test cohorts of every seed against the records
    seeds = sorted(int(os.path.basename(p)[1:]) for p in glob.glob(str(run / "parts" / "A" / "main" / "s*")) if os.path.basename(p)[1:].isdigit())
    if (cache / "A.npz").exists() and seeds:
        D = data.load_cache(str(cache / "A.npz"), skip=("X",)); meta = J(cache / "A_meta.json") or {}; over = {k: v for k, v in meta.items() if k in ("encoder", "enc_theta", "enc_T")}
        old_m = J(cache / "from_records" / "A_meta.json")
        if old_m and meta.get("scale") is not None and old_m.get("scale") is not None:
            rel = abs(meta["scale"] - old_m["scale"]) / abs(old_m["scale"])
            line("ok" if rel < 1e-6 else ("CHECK" if rel < 1e-3 else "STOP"), f"stream A: amplitude scale of the development cohort {meta['scale']:.6f} (records: {old_m['scale']:.6f}); share of event bins filled {100 * meta.get('fill', 0):.3f} % (records: {100 * old_m.get('fill', 0):.3f} %)"
                 + ("" if rel < 1e-6 else ": the filtered windows differ in their last digits between the two machines (other builds of the signal libraries); the classes and patients below still have to agree"))
        n_ok = 0; first_bad = None
        for seed in seeds:
            rows = next((json.load(open(f)) for f in sorted(glob.glob(str(run / "parts" / "A" / "main" / f"s{seed}" / "*" / "rows.json")))), None)
            if not rows: continue
            r = rows[0]; cfg = clinic_config("A", dict(over, seeds=[seed])); diff = [k for k in STREAM_KEYS if k in r.get("config", {}) and k in cfg and not same(r["config"][k], cfg[k])]
            if diff: first_bad = first_bad or f"seed {seed}: settings of the stream differ from the record: " + ", ".join(f"{k} {cfg[k]} here, {r['config'][k]} in the record" for k in diff); continue
            st = make_clinic_stream(D, seed, cfg); sched = [[-1 if isinstance(c["cls"], list) else int(c["cls"]), c["kind"], int(c["site"])] for c in st["chunks"]]; old = [[-1 if isinstance(x[0], list) else int(x[0]), x[1], int(x[2])] for x in r["schedule"]]
            agree = sched == old and [int(h) for h in st["holdout"]] == [int(h) for h in r["holdout"]] and int(st["reused"]) == int(r["reused_patients"]) and len(st["chunks"]) == int(r["n_chunks"])
            if not agree: first_bad = first_bad or f"seed {seed}: the schedule drawn here differs from the record (" + ("another order of classes" if len(sched) == len(old) else f"{len(sched)} chunks here, {len(old)} in the record") + f"; withheld {list(st['holdout'])} here, {r['holdout']} in the record; patients drawn twice {st['reused']} here, {r['reused_patients']} in the record)"; continue
            pf = sorted(glob.glob(str(run / "parts" / "A" / "main" / f"s{seed}" / "*" / f"pred_*_s{seed}.npz")))
            if pf:
                z = np.load(pf[0], allow_pickle=False); ix = np.asarray(st["test"][1]); te = ix[np.isin(D["y"][ix], st["stream_classes"]) & ~D["tie"][ix]]
                eq = len(te) == len(z["y"]) and np.array_equal(D["patient"][te], z["patient"]) and np.array_equal(D["y"][te], z["y"]) and np.array_equal(D["n_votes"][te], z["n_votes"])
                if not eq: first_bad = first_bad or f"seed {seed}: the test cohort differs from the record ({len(te)} windows here, {len(z['y'])} in {os.path.basename(pf[0])}" + ("" if len(te) != len(z["y"]) else f"; patients equal: {np.array_equal(D['patient'][te], z['patient'])}, labels equal: {np.array_equal(D['y'][te], z['y'])}, votes equal: {np.array_equal(D['n_votes'][te], z['n_votes'])}") + ")"; continue
            n_ok += 1
        if first_bad: line("STOP", f"stream A: {n_ok} of {len(seeds)} seeds agree with the records; " + first_bad)
        else: line("ok", f"stream A, seeds {seeds}: the schedule drawn from the rebuilt cache (classes, admissions, returns, withheld class) and the test cohort (patient, majority label and number of votes of every test window, in order) equal the records")
    elif seeds: line("ok", "stream A: not rebuilt on this machine")
    stop = BAD.count("STOP"); say(f"==== {'the caches are the ones the records were computed on' if not BAD else str(stop) + ' lines stop the run, ' + str(len(BAD) - stop) + ' to look at'}"); return 2 if stop else 0


def compare(a, old=None, new=None):
    old, new = Path(os.path.expanduser(old or a.old)), Path(os.path.expanduser(new or a.new))
    if not (new / "rows.json").exists(): line("STOP", f"no rows.json in {new}: the unit did not finish there"); return 2
    R0 = {r["arm"]: r for r in json.load(open(old / "rows.json"))}; R1 = {r["arm"]: r for r in json.load(open(new / "rows.json"))}; arms = [k for k in R0 if k in R1]
    if not arms: line("STOP", "the two units have no learner in common"); return 2
    v0, v1 = R0[arms[0]].get("versions", {}), R1[arms[0]].get("versions", {}); say(f"one unit on two machines ({time.strftime('%Y-%m-%d %H:%M')})"); say(f"record: {old}\n        {v0}"); say(f"here:   {new}\n        {v1}")
    c0, c1 = R0[arms[0]].get("config", {}), R1[arms[0]].get("config", {}); diff = [k for k in sorted(set(c0) | set(c1)) if k not in NOT_COMPARED and not same(c0.get(k), c1.get(k))]
    line("ok" if not diff else "STOP", "settings of the unit: " + ("the same in both records" if not diff else "they differ, so the numbers below do not compare two machines: " + ", ".join(f"{k} {c1.get(k)!r} here, {c0.get(k)!r} in the record" for k in diff[:8])))
    if R0[arms[0]].get("schedule") != R1[arms[0]].get("schedule"): line("STOP", "the two records were computed on different streams (their schedules differ): check the caches first (check_resume.py check)")
    say("  learner                          balanced accuracy (%)     retention (%)        lifetime energy (mJ)       same test predictions")
    worst_acc, worst_e, flips = 0.0, 0.0, []
    for k in arms:
        a0, a1 = R0[k], R1[k]; ba = 100 * (a1["final_ba"] - a0["final_ba"]); rt = 100 * (a1["retention_mean"] - a0["retention_mean"]); e0, e1 = a0["lifetime_energy_uJ"], a1["lifetime_energy_uJ"]; de = abs(e1 - e0) / max(abs(e0), 1e-30)
        agree = ""; p0, p1 = sorted(old.glob(f"pred_{k}_s*.npz")), sorted(new.glob(f"pred_{k}_s*.npz"))
        if p0 and p1:
            z0, z1 = np.load(p0[0]), np.load(p1[0]); agree = "%.2f %%" % (100 * np.mean(z0["pred"] == z1["pred"])) if len(z0["pred"]) == len(z1["pred"]) else "other test set"
        w0 = [bool(v.get("wrote")) for v in a0.get("visits", [])]; w1 = [bool(v.get("wrote")) for v in a1.get("visits", [])]
        if w0 != w1: flips.append(k)
        say(f"  {k:30s} {100 * a0['final_ba']:6.2f} -> {100 * a1['final_ba']:6.2f} ({ba:+.2f})   {100 * a0['retention_mean']:6.2f} -> {100 * a1['retention_mean']:6.2f} ({rt:+.2f})   {e0 / 1e3:10.4f} -> {e1 / 1e3:10.4f} ({de:.1e})   {agree}")
        worst_acc = max(worst_acc, abs(ba)); worst_e = max(worst_e, de) if k not in flips else worst_e
    line("ok" if worst_acc <= a.tolerance else "CHECK", f"balanced accuracy of the {len(arms)} learners differs by at most {worst_acc:.2f} points between the two machines (tolerance {a.tolerance} points)")
    line("ok" if worst_e <= 1e-9 else "CHECK", f"lifetime energy of the learners whose decisions did not change: largest relative difference {worst_e:.1e} (a count of operations: it does not depend on the card)")
    if flips: line("CHECK", "learners whose gate decided differently at some chunk on the two machines (their energy then differs by those writes): " + ", ".join(flips))
    return 2 if "STOP" in BAD else 0


def compare_runs(a):
    """Two run folders, unit by unit: every learner record that both hold (two machines, or two launches of one campaign)."""
    old, new = Path(os.path.expanduser(a.old)), Path(os.path.expanduser(a.new)); num = lambda x: float("nan") if x is None else float(x)
    U0 = {q.parent.relative_to(old / "parts").as_posix(): q for q in sorted((old / "parts").glob("*/*/s*/*/rows.json"))}
    U1 = {q.parent.relative_to(new / "parts").as_posix(): q for q in sorted((new / "parts").glob("*/*/s*/*/rows.json"))}
    both = [u for u in U0 if u in U1]; say(f"two campaigns, unit by unit ({time.strftime('%Y-%m-%d %H:%M')})")
    say(f"earlier: {old}  ({len(U0)} units with learner records)"); say(f"this:    {new}  ({len(U1)} units with learner records)")
    if not both: line("STOP", "the two run folders have no finished unit in common"); return 2
    rec = []; ver = [None, None]
    for u in both:
        s, stage = u.split("/")[:2]; R0 = {r["arm"]: r for r in json.load(open(U0[u]))}; R1 = {r["arm"]: r for r in json.load(open(U1[u]))}
        for k in R0:
            if k not in R1: continue
            a0, a1 = R0[k], R1[k]; ver = [ver[0] or a0.get("versions"), ver[1] or a1.get("versions")]; c0, c1 = a0.get("config", {}), a1.get("config", {})
            w0 = [bool(v.get("wrote")) for v in a0.get("visits", [])]; w1 = [bool(v.get("wrote")) for v in a1.get("visits", [])]; e0, e1 = num(a0.get("lifetime_energy_uJ")), num(a1.get("lifetime_energy_uJ"))
            rec.append(dict(unit=u, stream=s, stage=stage, arm=k, ba0=100 * num(a0.get("final_ba")), ba1=100 * num(a1.get("final_ba")), de=abs(e1 - e0) / max(abs(e0), 1e-30), gate=w0 == w1,
                            stream_same=a0.get("schedule") == a1.get("schedule"), cfg=[x for x in sorted(set(c0) | set(c1)) if x not in NOT_COMPARED and not same(c0.get(x), c1.get(x))]))
    say(f"libraries: {ver[0]}  ->  {ver[1]}"); say(f"units in both: {len(both)}; learner records compared: {len(rec)}")
    for s in sorted({r["stream"] for r in rec}):
        R = [r for r in rec if r["stream"] == s]; d = np.array([abs(r["ba1"] - r["ba0"]) for r in R]); d = d[d == d]; ns = sum(not r["stream_same"] for r in R); cf = sorted({x for r in R for x in r["cfg"]})
        line("ok" if ns == 0 else "STOP", f"stream {s}: {len(R)} records, {len(R) - ns} of them computed on identical streams (same schedule)" + ("" if ns == 0 else f"; the other {ns} do not compare two machines: check the caches first (check_resume.py check)"))
        if cf: line("CHECK", f"stream {s}: settings that differ between the two campaigns: " + ", ".join(cf[:10]))
        if len(d): line("ok" if d.max() <= a.tolerance else "CHECK", f"stream {s}: balanced accuracy differs by at most {d.max():.2f} points, {d.mean():.3f} on average; the same to 0.005 points in {int((d < 0.005).sum())} of {len(d)} records (tolerance {a.tolerance} points)")
        e = [r["de"] for r in R if r["gate"] and r["de"] == r["de"]]; flips = sorted({r["arm"] for r in R if not r["gate"]})
        if e: line("ok" if max(e) <= 1e-9 else "CHECK", f"stream {s}: lifetime energy of the records whose write decisions did not change: largest relative difference {max(e):.1e} (a count of operations: it does not depend on the card)")
        if flips: line("CHECK", f"stream {s}: learners whose gate decided differently at some chunk in {sum(not r['gate'] for r in R)} records: " + ", ".join(flips))
    say(""); say("means over the seeds of the main grid, the numbers an article reports: balanced accuracy (%), earlier -> this")
    for s in sorted({r["stream"] for r in rec if r["stage"] == "main"}):
        M = [r for r in rec if r["stream"] == s and r["stage"] == "main"]; m = {k: (float(np.mean([r["ba0"] for r in M if r["arm"] == k])), float(np.mean([r["ba1"] for r in M if r["arm"] == k])), sum(r["arm"] == k for r in M)) for k in {r["arm"] for r in M}}
        o0 = sorted(m, key=lambda k: (-m[k][0], k)); o1 = sorted(m, key=lambda k: (-m[k][1], k))
        for k in o0: say(f"  {s}  {k:26s} {m[k][0]:6.2f} -> {m[k][1]:6.2f} ({m[k][1] - m[k][0]:+.2f})   {m[k][2]} seeds")
        line("ok" if o0 == o1 else "CHECK", f"stream {s}: the order of the {len(m)} learners by mean accuracy is " + ("the same in both campaigns" if o0 == o1 else "not the same: " + ", ".join(f"{k} {o0.index(k) + 1} -> {o1.index(k) + 1}" for k in o0 if o0.index(k) != o1.index(k))))
    top = sorted((r for r in rec if r["ba1"] == r["ba1"] and r["ba0"] == r["ba0"]), key=lambda r: -abs(r["ba1"] - r["ba0"]))[:10]
    if top and abs(top[0]["ba1"] - top[0]["ba0"]) >= 0.005:
        say(""); say("the largest differences of single records (unit, learner: earlier -> this):")
        for r in top: say(f"  {r['unit']:28s} {r['arm']:22s} {r['ba0']:6.2f} -> {r['ba1']:6.2f} ({r['ba1'] - r['ba0']:+.2f})")
    return 2 if "STOP" in BAD else 0


def replicate(a):
    from run_clinic import plan, ARMS
    from rewire.clinic.gpu import resolve_cards
    run = Path(os.path.expanduser(a.run)); cache = os.path.expanduser(a.cache); parts = a.unit.strip("/").split("/")
    if len(parts) != 4 or not parts[2].startswith("s"): sys.exit("--unit is stream/stage/s<seed>/<tag> as under parts/ of the run folder, for example A/main/s0/analytic")
    s, stage, seed, tag = parts[0], parts[1], int(parts[2][1:]), parts[3]; old = run / "parts" / s / stage / f"s{seed}" / tag
    if not (old / "rows.json").exists(): sys.exit(f"{old} holds no record to compare with")
    unit = next((u for u in plan([s], [seed], [stage] if stage in ("main", "ops", "offline") else ["gate", "ablations"], list(ARMS)) if (u[3], u[4]) == (stage, tag)), None)
    if unit is None: sys.exit(f"the launcher plans no unit {a.unit}")
    new = Path(os.path.expanduser(a.out)) / "_".join(parts); fast = bool(json.load(open(old / "DONE")).get("fast")) if (old / "DONE").exists() else False
    if (new / "DONE").exists() and not a.again: say(f"computed before: {new}")
    else:
        shutil.rmtree(new, ignore_errors=True); new.mkdir(parents=True); c = resolve_cards(a.gpu)[0]; gpu = c["cuda"]; card = c if c.get("name") else None
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_VISIBLE_DEVICES=str(gpu))   # as scripts/run_clinic.py starts a unit
        cmd = [sys.executable, "-m", "rewire.clinic.worker", "--stream", s, "--seed", str(seed), "--stage", stage, "--cache", cache, "--out", str(new)] + (["--arms", *unit[5]] if unit[5] else []) + (["--fast"] if fast else [])
        say(f"computing {a.unit} again on " + (f"{card['name']} (driver {card['driver']})" if card else "this machine") + f": {' '.join(cmd)}"); t0 = time.time()
        with open(new / "worker.log", "w") as log: rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
        say(f"worker ended with code {rc} after {(time.time() - t0) / 60:.1f} min (the record took {json.load(open(old / 'DONE')).get('seconds', float('nan')) / 60:.1f} min); its output: {new / 'worker.log'}")
        if rc != 0:
            for l in open(new / "worker.log").read().splitlines()[-25:]: say("    " + l)
            line("STOP", "the unit did not finish on this machine"); return 2
        json.dump(dict(unit=a.unit, card=card, host=os.uname().nodename, batch_job=os.environ.get("SLURM_JOB_ID"), time=time.strftime("%Y-%m-%d %H:%M")), open(new / "machine.json", "w"), indent=1)
    return compare(a, old, new)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("restore"); p.add_argument("--zip", required=True); p.add_argument("--work", required=True); p.add_argument("--name"); p.add_argument("--force", action="store_true")
    p.add_argument("--results", help="the results zip (or its summary.json) written together with the records zip")
    p.add_argument("--rebuild", nargs="*", default=["A", "B"], help="streams whose caches are built again on this machine (default: A B)")
    p = sub.add_parser("check"); p.add_argument("--run", required=True); p.add_argument("--cache", required=True)
    p = sub.add_parser("compare"); p.add_argument("--old", required=True); p.add_argument("--new", required=True); p.add_argument("--tolerance", type=float, default=0.5)
    p = sub.add_parser("compare-runs"); p.add_argument("--old", required=True); p.add_argument("--new", required=True); p.add_argument("--tolerance", type=float, default=0.5)
    p = sub.add_parser("replicate"); p.add_argument("--run", required=True); p.add_argument("--cache", required=True); p.add_argument("--unit", default="A/main/s0/analytic"); p.add_argument("--out", required=True)
    p.add_argument("--gpu", default=None); p.add_argument("--again", action="store_true", help="compute the unit again even if the folder holds it"); p.add_argument("--tolerance", type=float, default=0.5)
    for q in sub.choices.values(): q.add_argument("--report", help="also write the lines to this file")
    a = ap.parse_args(); rc = {"restore": restore, "check": check, "compare": compare, "compare-runs": compare_runs, "replicate": replicate}[a.cmd](a) or 0
    if a.report: os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.report))), exist_ok=True); open(os.path.expanduser(a.report), "w").write("\n".join(OUT) + "\n")
    return rc


if __name__ == "__main__": sys.exit(main())
