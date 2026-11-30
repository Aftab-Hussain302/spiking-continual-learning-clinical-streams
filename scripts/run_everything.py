#!/usr/bin/env python3
"""The whole clinical study in one unattended run: check, prepare, train, plot, pack.

    python3 scripts/run_everything.py --hms ~/data/hms --driams ~/data/driams                 # streams A and C
    python3 scripts/run_everything.py --hms ~/data/hms --driams ~/data/driams --tuev ~/data/tuev/v2.0.1    # adds stream B
    python3 scripts/run_everything.py ... --max-hours 12       # start no new training unit after twelve hours of training
(scripts/start_gpu.sh starts it in the background, so that it survives a closed terminal.)

Steps, each with a line "STEP n" in the output; a step that has been done is not repeated when the command is given again:
  1 machine      what the launcher sees of the GPU; the tests of the repository (their result is recorded, it does not stop the run)
  2 site C       in the background: DRIAMS laboratory C is fetched from the public record, its MD5 is compared with the
                 published one, and its files are compared with the copy here (scripts/verify_driams_site.py)
  3 caches       the datasets are read once and cached; the encoder is chosen on the development cohort
  4 data check   the counts are compared with what the releases are known to hold; the run stops here if they are far off
  5 pre-flight   every learner and every stage once, on short streams; the run stops here if any unit fails
  6 training     the main grid for five seeds, then the check of the operations, the offline reference, the gate
                 thresholds and the ablations.
                 Zips are written after the main grid and at the end (and every --zip-hours hours in between).
  7 results      figures (EPS and PNG), tables, numbers, summary.json and the reports, in zips named with date and time
Everything is resumable: the same command continues where the last one stopped. Stop it with scripts/stop_gpu.sh.

A campaign that is continued on another machine (the records of streams A and C exist; stream B is added on a cluster):
    python3 scripts/check_resume.py restore --zip REWIRE_records_<stamp>.zip --work <work>        # once
    python3 scripts/run_everything.py --hms <hms> --tuev <tuev> --work <work> --replicate A/main/s0/analytic A/main/s0/replay_iso --bundle
The caches of streams A and B are built from the data; step 4b compares the cache of stream A with the records before
anything is trained; the pre-flight runs the streams that still have units to compute; step 5b computes units of the
records again on this machine and reports how far the two machines differ; training computes only the units without a
record; --bundle writes one zip with results, records and logs (scripts/cluster/ holds the batch scripts)."""
import argparse, json, os, subprocess, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
PY = sys.executable


def say(*a): print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *a, flush=True)


def step(n, title): print(flush=True); say(f"===== STEP {n}: {title} =====")


def call(cmd, log=None, **kw):
    """Run a command of this repository; its output goes to this output (and to `log`). Returns the exit code."""
    say("$ " + " ".join(str(c) for c in cmd)); p = subprocess.Popen([str(c) for c in cmd], cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw); f = open(log, "a") if log else None
    for line in p.stdout:
        sys.stdout.write(line); sys.stdout.flush()
        if f: f.write(line); f.flush()
    if f: f.close()
    return p.wait()


def data_check(cache, streams):
    """Counts of the caches against what the releases are known to hold. Returns (lines, fatal)."""
    L, fatal = [], []; J = lambda f: json.load(open(cache / f)) if (cache / f).exists() else None
    def item(ok, text, stop=False):
        L.append(("  [ok]       " if ok else "  [STOP]     " if stop else "  [CHECK]    ") + text)
        if not ok and stop: fatal.append(text)
    if "A" in streams:
        r, c, m = J("A_reader.json"), J("A_census.json"), J("A_meta.json")
        if not (r and c and m): item(False, "stream A: the cache or its reports are missing", True)
        else:
            item(r["rows_in_train_csv"] == 106800, f"HMS train.csv has {r['rows_in_train_csv']} rows (the release has 106,800)"); item(r["recordings"] == 17089, f"HMS has {r['recordings']} labelled recordings (the release has 17,089)")
            item(r["recordings_missing"] == 0 and r["recordings_failed"] <= 0.02 * r["recordings"], f"recordings without a file: {r['recordings_missing']}; unreadable: {r['recordings_failed']}", r["recordings_missing"] + r["recordings_failed"] > 0.02 * r["recordings"])
            item(1900 <= c["patients"] <= 1950, f"patients with at least one window: {c['patients']} (the release has 1,950 patients)"); item(c["windows"] >= 10000, f"windows read: {c['windows']}; without a majority label: {c.get('windows_without_majority')}", c["windows"] < 3000)
            lost = r["windows_with_missing_samples"] + r["windows_past_the_end"]; item(lost <= 0.05 * max(1, r["segments_after_thinning"]), f"windows left out: {r['windows_with_missing_samples']} with missing samples, {r['windows_past_the_end']} past the end of the recording, of {r['segments_after_thinning']}")
            item(len(c["per_class"]) == 6, "classes with windows: " + ", ".join(f"{k} {v['windows']} ({v['patients']} patients)" for k, v in c["per_class"].items()), len(c["per_class"]) < 6)
            item(m.get("fill", 0) <= 0.6, f"encoder {m.get('encoder')}, theta {m.get('enc_theta')}, T {m.get('enc_T')} ({m.get('chosen_by')}): {100 * m.get('fill', 0):.0f} % of the event bins are filled, reconstruction error {m.get('nrmse', float('nan')):.3f}")
    if "B" in streams:
        r, c, m, ma, ca, pv = J("B_reader.json"), J("B_census.json"), J("B_meta.json"), J("A_meta.json"), J("A_census.json"), J("B_preview.json")
        if not (r and c and m): item(False, "stream B: the cache or its reports are missing", True)
        else:
            part = r.get("recordings_by_partition", {}); site2 = lambda v: v.get("by_site", {}).get("2", v.get("by_site", {}).get(2, 0)); h2 = {k: site2(v) for k, v in c["per_class"].items()}; need = ("spsw", "lpd", "gpd", "other")
            item(r["recordings"] == 518, f"TUEV has {r['recordings']} recordings (the release has 518: 359 for training, 159 for evaluation); here: " + (", ".join(f"{k} {v}" for k, v in sorted(part.items())) or "not counted by partition"), r["recordings"] < 400)
            bad = r["recordings_failed"] + r.get("recordings_without_rec", 0) + r.get("recordings_without_events", 0)
            item(bad == 0, f"TUEV recordings that could not be read: {r['recordings_failed']}; without a .rec file: {r.get('recordings_without_rec', 0)}; without a readable annotation: {r.get('recordings_without_events', 0)}", bad > 0.02 * max(1, r["recordings"]))
            item(all(h2.get(k, 0) > 0 for k in need), f"windows of hospital 2 per class (rule '{r.get('label_rule', 'centre')}'): " + ", ".join(f"{k} {h2.get(k, 0)}" for k in need) + f"; patients of hospital 2: {c.get('patients_by_site', {}).get('2', '?')}", any(h2.get(k, 0) == 0 for k in need))
            if ca: item(c.get("by_site", {}).get("1") == ca["windows"], f"hospital 1 inside stream B: {c.get('by_site', {}).get('1')} windows (stream A has {ca['windows']})", c.get("by_site", {}).get("1") != ca["windows"])
            if ma:
                same = all(m.get(k) == ma.get(k) for k in ("encoder", "enc_theta", "enc_T")) and abs(m.get("scale", 0) - ma.get("scale", 1)) <= 1e-6 * abs(ma.get("scale", 1))
                item(same, f"encoder of stream B: {m.get('encoder')}, theta {m.get('enc_theta')}, T {m.get('enc_T')}, amplitude scale {m.get('scale'):.4f} (stream A: {ma.get('encoder')}, {ma.get('enc_theta')}, {ma.get('enc_T')}, {ma.get('scale'):.4f})", not same)
                sp = r.get("window_spread_uv")
                if sp: ratio = sp["median"] / ma["scale"]; item(0.2 < ratio < 5, f"amplitude of hospital 2: median spread of a recording {sp['median']:.1f} microvolts, {ratio:.2f} times the scale of hospital 1 that sets the encoder threshold" + ("" if 0.2 < ratio < 5 else "  -> check the unit of the recordings"))
            item(m.get("fill", 0) <= 0.6, f"event bins filled in stream B: {100 * m.get('fill', 0):.0f} %")
            if pv:
                reused = {s: v["reused"] for s, v in pv.items()}; c2 = {s: v.get("chunks_by_site", {}).get("2", 0) for s, v in pv.items()}; pa = J("A_preview.json") or {}
                at2 = {s: v.get("reused_by_site_and_class", {}).get("2", {}) for s, v in pv.items()}; rep2 = {s: v.get("chunks_with_repeated_windows", {}).get("2", {}) for s, v in pv.items()}; n2 = sum(sum(d.values()) for d in at2.values())
                item(n2 == 0, "patients drawn a second time by a return or an admission, per seed: " + ", ".join(f"{s}: {v}" for s, v in reused.items()) + (" (stream A, hospital 1 alone: " + ", ".join(f"{s}: {v['reused']}" for s, v in pa.items()) + ")" if pa else "")
                     + "; of these at hospital 2, by class: " + ("none" if n2 == 0 else "; ".join(f"seed {s}: " + ", ".join(f"{k} {n}" for k, n in d.items()) for s, d in at2.items() if d))
                     + "; chunks from hospital 2 per seed: " + ", ".join(f"{s}: {v}" for s, v in c2.items()))
                n_rep = sum(sum(d.values()) for d in rep2.values())
                item(n_rep == 0, "chunks of hospital 2 that had to repeat windows (a class with fewer than 80 usable windows, at most 8 per patient): " + ("none" if n_rep == 0 else "; ".join(f"seed {s}: " + ", ".join(f"{k} {n}" for k, n in d.items()) for s, d in rep2.items() if d)
                     + "  -> decide before training: say so in the Methods, or take the labelling rule 'window' (more pattern windows), or shorten the chunks of hospital 2"))
    if "C" in streams:
        r, c, m = J("C_reader.json"), J("C_census.json"), J("C_meta.json")
        if not (r and c and m): item(False, "stream C: the cache or its reports are missing", True)
        else:
            item(r["spectra_unreadable"] == 0, f"panel spectra listed {r['spectra_listed']}, read {r['spectra_read']}, missing or unreadable {r['spectra_unreadable']}", r["spectra_unreadable"] > 0.02 * max(1, r["spectra_listed"]))
            for site, want in (("B 2018", 711), ("C 2018", 2020), ("D 2018", 4145)):
                t = r["tables"].get(site); item(bool(t) and t["panel_spectra"] == want, f"laboratory {site[0]}: {t['panel_spectra'] if t else 'no table'} panel spectra (the describe report of 23 November counted {want})")
            a = c.get("calendar", {}).get("A", {}); item(bool(a) and a["spectra"] >= 3000, f"laboratory A: {a.get('spectra')} panel spectra from {a.get('cases')} cases, {a.get('dated')} with an acquisition date, {len(a.get('months', {}))} months", not a or a.get("spectra", 0) < 500)
            if a: item(a["dated"] >= 0.98 * a["spectra"], f"laboratory A, spectra with a date: {a['dated']} of {a['spectra']}" + ("" if a["dated"] >= 0.98 * a["spectra"] else "  -> the others were placed inside their year by a fixed draw; the Methods must say so"))
            item(m.get("dev_spectra", 0) >= 512, f"development data of stream C: {m.get('dev_spectra')} spectra (the calibration asks for 512)", m.get("dev_spectra", 0) < 50)
            v = J("driams_C_verification.json"); item(bool(v) and v["status"] in ("identical", "replaced"), "laboratory C against the published archive: " + (f"{v['status']} ({v.get('note', '')})" if v else "not checked"))
    return L, fatal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hms"); ap.add_argument("--driams"); ap.add_argument("--tuev"); ap.add_argument("--work", default="~", help="folder that gets cache/, runs/ and results/")
    ap.add_argument("--name", default="clinic_final", help="name of the run folder under <work>/runs"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--max-hours", type=float, default=0.0, help="start no new training unit after this many hours of training (0: no limit)"); ap.add_argument("--zip-hours", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=0, help="CPU processes for reading the data (default: all cores)"); ap.add_argument("--max-workers", type=int, default=0, help="most training processes at once (default: cores minus one)")
    ap.add_argument("--paper", help="manuscript project (zip or folder) to fill with the results"); ap.add_argument("--fast", action="store_true"); ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--skip-tests", action="store_true"); ap.add_argument("--skip-verify", action="store_true"); ap.add_argument("--skip-preflight", action="store_true"); ap.add_argument("--rebuild", action="store_true", help="read the datasets again even if caches exist")
    ap.add_argument("--verify-url", help="another address of DRIAMS_C.tar.gz (a mirror); default: the public record"); ap.add_argument("--verify-md5", help="the MD5 published for that file")
    ap.add_argument("--only-prepare", action="store_true", help="stop after the data check"); ap.add_argument("--force", action="store_true", help="go on after a failed data check or pre-flight")
    ap.add_argument("--replicate", metavar="UNIT", nargs="*", default=[], help="compute these units of the records again on this machine and compare (step 5b), e.g. A/main/s0/analytic A/main/s0/replay_iso; needs a run folder with records")
    ap.add_argument("--bundle", action="store_true", help="at the end also write REWIRE_final_<stamp>.zip: results, records and logs in one file"); ap.add_argument("--logs", nargs="*", default=[], help="with --bundle: log files or folders to put into the zip (the output of the batch job)")
    ap.add_argument("--tuev-label", choices=["centre", "window", "pattern"], help="how a window of hospital 2 gets its class (default: 'centre'; scripts/tuev_dryrun.py counts all three rules)")
    a = ap.parse_args(); work = Path(os.path.expanduser(a.work)); cache, runs, res = work / "cache", work / "runs", work / "results"
    for d in (cache, runs, res): d.mkdir(parents=True, exist_ok=True)
    from rewire.clinic import OVERLAY
    say(f"REWIRE clinical study, code of {OVERLAY}; repository {ROOT}; work folder {work}"); t_all = time.time(); from rewire.clinic.gpu import usable_cpus; ncpu = usable_cpus(); readers = a.workers or max(1, ncpu - 1)
    X = lambda p: os.path.expanduser(p) if p else None; hms, driams, tuev = X(a.hms), X(a.driams), X(a.tuev)
    for name, p in (("--hms", hms), ("--driams", driams), ("--tuev", tuev)):
        if p and not os.path.isdir(p): sys.exit(f"{name} {p}: no such folder")

    step(1, "machine and tests"); call([PY, "scripts/gpu_check.py"])
    import glob as _glob
    bench = sorted(_glob.glob(str(ROOT / "records" / "results_*")))          # the benchmark campaign: the ranks that Fig. 3a to 3c and the hypotheses compare the clinic with
    say(f"benchmark records: {bench[-1]} ({len(_glob.glob(os.path.join(bench[-1], '*', 'shift_none', 'rows.json')))} benchmarks with rows)" if bench else
        f"[CHECK] no benchmark records under {ROOT / 'records'} (results_*): the comparison of benchmark and clinical ranks (Fig. 3a to 3c) and the hypotheses will stay marked stand-ins until the summary is built again where the records are (scripts/make_results_zip.py --run ... --cache ... --bench <folder>)")
    if a.skip_tests or (res / "tests_output.txt").exists(): say("tests: " + ("skipped" if a.skip_tests else "done before: " + open(res / "tests_output.txt").read().strip().splitlines()[-1]))
    else:
        rc = call([PY, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], log=res / "tests_output.txt.part"); os.replace(res / "tests_output.txt.part", res / "tests_output.txt")
        say("tests passed" if rc == 0 else "TESTS FAILED (recorded in results/tests_output.txt). They were written on a CPU; the run goes on, and the pre-flight below is the test on this machine.")

    step(2, "DRIAMS laboratory C against the published archive (in the background)"); verify = None; vrec = cache / "driams_C_verification.json"
    done_v = vrec.exists() and json.load(open(vrec)).get("status") in ("identical", "replaced")
    if not driams or a.skip_verify or done_v: say("not needed" if not driams else "skipped" if a.skip_verify else "done before: " + json.load(open(vrec))["status"])
    else:
        vlog = open(res / "verify_site_C.log", "a"); verify = subprocess.Popen([PY, "scripts/verify_driams_site.py", "--site", "C", "--data", driams, "--out", str(cache), "--limit-min", "45"] + (["--url", a.verify_url] if a.verify_url else []) + (["--md5", a.verify_md5] if a.verify_md5 else []), cwd=str(ROOT), stdout=vlog, stderr=subprocess.STDOUT)
        say(f"started (about 20 minutes, 45 at most; its output is in {res / 'verify_site_C.log'}). If the archive cannot be fetched, the run goes on with the copy as it is and the data check says 'not verified'.")

    step(3, "caches"); streams = []
    if hms:
        if (cache / "A.npz").exists() and (cache / "A_events.npy").exists() and (cache / "A_reader.json").exists() and not a.rebuild: say("stream A: cache exists, not rebuilt")
        elif call([PY, "scripts/prepare_clinic_data.py", "--hms", hms, "--out", cache, "--workers", readers, "--encoder-grid"]) != 0: sys.exit("the cache of stream A could not be built; see the lines above")
        streams.append("A")
    if tuev and hms:
        if (cache / "B.npz").exists() and not a.rebuild: say("stream B: cache exists, not rebuilt"); streams.append("B")
        elif call([PY, "scripts/prepare_clinic_data.py", "--tuev", tuev, "--out", cache, "--workers", readers] + (["--tuev-label", a.tuev_label] if a.tuev_label else [])) == 0: streams.append("B")
        else: say("stream B could not be built from the TUEV folder; the run goes on without it")
    if driams:
        replaced = False
        if verify is not None:
            say("waiting for the check of laboratory C before the spectra are read ..."); verify.wait(); v = json.load(open(vrec)) if vrec.exists() else dict(status="not verified", note="no record written")
            say(f"laboratory C: {v['status']}; {v.get('note', '')}"); replaced = v["status"] == "replaced"
        if vrec.exists() and (cache / "C.npz").exists() and json.load(open(vrec)).get("status") == "replaced" and (cache / "C.npz").stat().st_mtime < vrec.stat().st_mtime: replaced = True   # the cache is older than the repaired files
        if (cache / "C.npz").exists() and (cache / "C_reader.json").exists() and not a.rebuild and not replaced: say("stream C: cache exists, not rebuilt")
        elif call([PY, "scripts/prepare_clinic_data.py", "--driams", driams, "--out", cache, "--workers", readers]) != 0: sys.exit("the cache of stream C could not be built; see the lines above")
        streams.append("C")
    if not streams: sys.exit("no dataset folder was given (--hms, --driams)")

    step(4, "data check"); lines, fatal = data_check(cache, streams); text = "\n".join([f"data check of {time.strftime('%Y-%m-%d %H:%M')}, streams {', '.join(streams)}"] + lines); print(text, flush=True); open(cache / "data_check.txt", "w").write(text + "\n")
    if fatal and not a.force: sys.exit("STOPPED at the data check: " + "; ".join(fatal) + "\nNothing was trained. Send the output above; --force goes on regardless.")
    if (runs / a.name / "cache_id.json").exists():                           # a run folder is continued (here, or restored from a records zip on another machine): are these the caches it was computed on?
        step("4b", "the caches against the records of the run folder that is continued")
        if call([PY, "scripts/check_resume.py", "check", "--run", runs / a.name, "--cache", cache, "--report", cache / "resume_check.txt"]) != 0 and not a.force:
            sys.exit("STOPPED: a cache differs from the one the run folder was computed on (lines marked [STOP] above).\nNothing was trained. Send the output above; --force goes on regardless, and run_clinic.py will still refuse a stream whose cache id differs.")
    if a.only_prepare: say("--only-prepare: stopping here"); return

    run = runs / a.name; common = ["--cache", cache, "--streams", *streams] + (["--fast"] if a.fast else []) + (["--max-workers", a.max_workers] if a.max_workers else []) + (["--set", *a.set] if a.set else [])
    step(5, "pre-flight: every learner and every stage once, on short streams")
    sys.path.insert(0, str(ROOT / "scripts")); from run_clinic import plan, unit_dir, ARMS
    open_ = [s for s in streams if any(not (unit_dir(run, u) / "DONE").exists() for u in plan(streams, a.seeds, ["main", "ops", "offline", "gate", "ablations"], list(ARMS)) if u[1] == s)]   # streams that still have units to compute
    if not open_: say("every unit of streams " + ", ".join(streams) + " has a record already: nothing is left to train")
    pre = ["--cache", cache, "--streams", *(open_ or streams)] + common[3 + len(streams):]
    if a.skip_preflight or (runs / "preflight_ok.json").exists() or not open_: say("skipped" if a.skip_preflight else "passed before" if open_ else "not needed")
    else:
        if len(open_) < len(streams): say("streams with complete records are not run again in the pre-flight: " + ", ".join(s for s in streams if s not in open_))
        pf = runs / f"preflight_{time.strftime('%Y-%m-%d_%H%M')}"; rc = call([PY, "scripts/run_clinic.py", "--smoke", "--out", runs, "--name", pf.name, *pre]); call([PY, "scripts/clinic_status.py", pf])
        if rc != 0 and not a.force: sys.exit(f"STOPPED at the pre-flight: a unit failed (see the end of its log above, and {pf}/logs).\nNothing of the campaign was started. Send the output above; --force goes on regardless.")
        json.dump(dict(folder=str(pf), ok=rc == 0, time=time.strftime("%Y-%m-%d %H:%M")), open(runs / "preflight_ok.json", "w"))

    if a.replicate:
        step("5b", "units of the records computed again on this machine: " + ", ".join(a.replicate)); parts = []
        from rewire.clinic.gpu import resolve_cards
        cards = resolve_cards(); have = [u for u in a.replicate if (run / "parts" / u / "rows.json").exists()]; rep_of = lambda unit: cache / ("replication_" + unit.strip("/").replace("/", "_") + ".txt")
        for unit in a.replicate:
            if unit not in have: say(f"the run folder holds no record of {unit}: skipped")
        base = [PY, "scripts/check_resume.py", "replicate", "--run", str(run), "--cache", str(cache), "--out", str(work / "replication")]
        if len(cards) > 1 and len(have) > 1:                                # one unit on each card, side by side
            say(f"{len(have)} units side by side on {min(len(have), len(cards))} cards; their output follows when they have ended"); jobs = []
            for i, unit in enumerate(have):
                logp = cache / ("replication_" + unit.strip("/").replace("/", "_") + ".log"); f = open(logp, "w")
                jobs.append((unit, logp, f, subprocess.Popen(base + ["--unit", unit, "--gpu", str(cards[i % len(cards)]["cuda"]), "--report", str(rep_of(unit))], cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)))
            done_rc = [(unit, logp, f, p.wait()) for unit, logp, f, p in jobs]
        else: done_rc = [(unit, None, None, call(base + ["--unit", unit, "--report", str(rep_of(unit))])) for unit in have]
        for unit, logp, f, rc in done_rc:
            if f is not None: f.close(); sys.stdout.write(open(logp).read()); sys.stdout.flush()
            say(f"{unit}: " + ("compared; the lines above say how far the two machines differ" if rc == 0 else "could not be computed or compared here (lines marked [STOP] above); the campaign goes on"))
            if rep_of(unit).exists(): parts.append(open(rep_of(unit)).read())
        if parts: open(cache / "replication_check.txt", "w").write("\n".join(parts))      # one report for the results zip

    step(6, f"training: streams {', '.join(streams)}, seeds {a.seeds}"); t0 = time.time(); stop = threading.Event(); lock = threading.Lock()
    def pack(tag):
        cmd = [PY, "scripts/make_results_zip.py", "--run", run, "--cache", cache, "--out", res, "--tag", tag] + (["--paper", os.path.expanduser(a.paper)] if a.paper else []) + ((["--bundle"] + (["--logs", *a.logs] if a.logs else [])) if a.bundle and tag == "final" else [])
        with lock:                                                         # one packing at a time
            try: return call(cmd)
            except Exception as e: say(f"packing failed ({e}); the records are untouched in {run}"); return 1
    def periodic():
        while not stop.wait(3600 * a.zip_hours):
            if (run / "parts").is_dir(): say("interim zip of what has finished so far"); pack("interim")
    if a.zip_hours > 0: threading.Thread(target=periodic, daemon=True).start()
    for i, stages in enumerate((["main"], ["main", "ops", "offline", "gate"], ["main", "ops", "offline", "gate", "ablations"])):
        left = (a.max_hours - (time.time() - t0) / 3600) if a.max_hours else 0.0
        if a.max_hours and left <= 0.02: say("the time limit is used up: the remaining stages wait for the next call"); break
        where = ["--resume", run] if run.exists() else ["--out", runs, "--name", a.name]
        rc = call([PY, "scripts/run_clinic.py", *where, "--seeds", *a.seeds, "--stages", *stages, *common] + (["--max-hours", f"{left:.3f}"] if a.max_hours else []))
        say(f"stages {', '.join(stages)}: " + ("no unit failed" if rc == 0 else "ended with failed units (listed above); the run goes on")); call([PY, "scripts/clinic_status.py", run])
        if i == 0: step("6b", "zip after the main grid"); pack("main_grid")
    stop.set()

    step(7, "results"); rc = pack("final")
    try: call([PY, "scripts/make_code_zip.py", "--out", res])
    except Exception as e: say(f"the code zip could not be written ({e})")
    print(flush=True); say(f"ALL DONE in {(time.time() - t_all) / 3600:.1f} h. Download the zips in {res}:")
    for f in sorted(res.glob("REWIRE_*.zip"), key=lambda p: p.stat().st_mtime)[-8:]: print(f"    {f.name}   {f.stat().st_size / 2 ** 20:.1f} MB", flush=True)
    say(("REWIRE_final_..._final.zip is the one file to download: results (figures as EPS and PNG, tables, summary.json), records and logs. " if a.bundle else "The newest REWIRE_results_..._final.zip holds the figures (EPS and PNG), the tables and summary.json. ") + "When the zips are on your computer, the machine can be shut down.")
    sys.exit(0 if rc == 0 else 1)


if __name__ == "__main__": main()
