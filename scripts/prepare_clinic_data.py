#!/usr/bin/env python3
"""Read the public datasets once, write the caches the campaign uses, and print the census.

    python3 scripts/prepare_clinic_data.py --hms ~/data/hms --driams ~/data/driams --out ~/cache --workers 6 --encoder-grid
    python3 scripts/prepare_clinic_data.py --tuev ~/data/tuev/v2.0.1 --out ~/cache     # later: stream B, from the saved hospital-1 cache
    python3 scripts/prepare_clinic_data.py --synthetic --out cache_synth               # a stand-in for tests and smoke runs, never for results

Writes, per stream S in A (hospital 1), B (hospitals 1 and 2), C (mass spectra):
  S.npz          windows or spectra, vote shares, patients, sites, months
  S_events.npy   EEG streams: the windows as binned ON/OFF events (uint8), encoded on the GPU with the chosen encoder
  S_meta.json    encoder settings and fidelity (EEG) or the standardization of the spectra, fixed on the development data
  S_census.json  patients and windows per class and per number of expert votes: compare with the dataset papers first
  S_reader.json  what the reader found and what it left out (files it could not read, windows with missing samples, ...)
and prepare_report.txt, which holds everything this script printed. Reading and filtering run on --workers CPU processes;
the spike encoding runs on the GPU. --encoder-grid chooses encoder, threshold and frames on the development cohort of hospital 1."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from rewire.clinic import data                                              # noqa: E402
from rewire.clinic.config import clinic_config, ALL_CLASSES, SHORT          # noqa: E402
from rewire.clinic.gpu import usable_cpus                                   # noqa: E402

LOG = None


def say(*parts):
    line = " ".join(str(p) for p in parts); print(line, flush=True)
    if LOG: LOG.write(line + "\n"); LOG.flush()


def encoder_grid(D, dev, cfg, scale, out):
    """Balanced accuracy of the write-only learner on the development cohort (fit on half of its patients, test on the other
    half) for every encoder setting of the grid fixed in advance; the best setting is used for the whole study."""
    import torch
    from rewire.clinic.encode import encode, band_scales
    from rewire.models.arms import build
    from rewire.modules import DEV, balanced_acc
    pats = np.unique(D["patient"][dev]); rng = np.random.RandomState(0); rng.shuffle(pats); a = dev[np.isin(D["patient"][dev], pats[: len(pats) // 2])]; b = dev[~np.isin(D["patient"][dev], pats[: len(pats) // 2])]
    a, b = a[~D["tie"][a]], b[~D["tie"][b]]                                 # windows without a majority label carry no class to fit or to score
    ya, yb = torch.as_tensor(D["y"][a], device=DEV), torch.as_tensor(D["y"][b], device=DEV); rows = []
    say(f"[A] encoder grid on the development cohort: {len(pats)} patients, fit on {len(a)} windows, scored on {len(b)}")
    for enc in ("delta", "band"):
        for theta in (0.5, 1.0, 2.0):
            for T in (50, 100, 200):
                c = clinic_config("A", dict(encoder=enc, enc_theta=theta, enc_T=T)); c["n_classes"] = int(D["votes"].shape[1]); c["n_stream_classes"] = c["n_classes"]
                bs = band_scales(D["X"][dev], c, scale) if enc == "band" else None
                Fa, st = encode(D["X"][a], c, scale, bs); Fb, _ = encode(D["X"][b], c, scale, bs); arm = build("rewire", c, 0, Fa[:256]); arm.write(Fa, ya)
                pred = arm.predict(Fb, count=False).argmax(1); ba = float(np.mean([balanced_acc(pred, yb, k) for k in torch.unique(yb).tolist()]))
                rows.append(dict(encoder=enc, enc_theta=theta, enc_T=T, balanced_acc=ba, nrmse=st["nrmse"], events_per_channel_s=st["events_per_channel_s"], fill=st["fill"]))
                say(f"  grid  {enc:5s} theta {theta:3.1f}  T {T:3d}   balanced accuracy {100 * ba:5.1f} %   reconstruction error {st['nrmse']:.3f}   {st['events_per_channel_s']:6.1f} events per channel per s   {100 * st['fill']:3.0f} % of bins filled")
                del Fa, Fb, arm
    best = max(rows, key=lambda r: r["balanced_acc"]); json.dump(dict(grid=rows, selected=best, rule="highest balanced accuracy on the development cohort", fit_windows=int(len(a)), test_windows=int(len(b))), open(out, "w"), indent=1)
    say(f"[A] selected: {best['encoder']}, theta {best['enc_theta']}, T {best['enc_T']} ({100 * best['balanced_acc']:.1f} %)"); return best


def show_census(name, cen, classes):
    short = lambda c: SHORT.get(c, c); say(f"[{name}] {cen['windows']} samples from {cen['patients']} patients or cases; without a majority label: {cen['windows_without_majority']}")
    for c in classes:
        v = cen["per_class"].get(c)
        if v: say(f"    {short(c):44s} {v['windows']:7d} samples  {v['patients']:6d} patients or cases   by site: " + ", ".join(f"{s}: {n}" for s, n in v["by_site"].items()) + (f"   with 10 or more votes: {v['windows_10_votes']}" if name != "C" else ""))
    if name != "C": say("    share of windows by number of expert votes (per cent): " + ", ".join(f"{k}: {v}" for k, v in cen["votes"].items()))


def finish(name, D, out, args, info=None):
    """Save one stream's cache, its census and what the learners will read (events or standardized spectra)."""
    import torch
    from rewire.clinic.streams import patient_split
    t0 = time.time(); path = os.path.join(out, f"{name}.npz"); data.save_cache(path, D); D = data.load_cache(path); cfg = clinic_config(name)
    classes = [str(c) for c in D["classes"]] if "classes" in D else ALL_CLASSES; cen = data.census(D, classes); cen["classes"] = list(classes)
    if info: json.dump(info, open(os.path.join(out, f"{name}_reader.json"), "w"), indent=1, default=str)
    if name == "C":
        from rewire.clinic.streams import dev_steps
        cal = data.calendar_table(D); cen["calendar"] = cal; dev_m, run_m = dev_steps(D, cfg); months = list(dev_m) + list(run_m); n_dev = len(dev_m)
        if len(run_m) < 2: raise SystemExit(f"[C] laboratory A has only {len(months)} time steps; too few for a stream after the {n_dev} that form the development data")
        dev = np.where((D["site"] == 1) & np.isin(D["time"], dev_m))[0]; label = lambda t: f"{2015 + int(t) // 12}-{int(t) % 12 + 1:02d}"
        json.dump(cen, open(os.path.join(out, "C_census.json"), "w"), indent=1); show_census(name, cen, classes)
        for s, v in cal.items():
            say(f"    laboratory {s}: {v['spectra']} spectra, {v['cases']} cases, {v['dated']} with an acquisition date" + ("" if s != "A" else f"; {len(v['months'])} time steps:"))
            if s == "A": say("      " + "  ".join(f"{k}: {n}" + ("" if n == d else f" ({d} dated)") for k, (n, d) in v["months"].items()))
        a = cal.get("A", {})
        if a and a["dated"] < a["spectra"]: say(f"[C] NOTE: {a['spectra'] - a['dated']} spectra of laboratory A have no acquisition date. They keep the order of the years and were placed inside their year by a fixed draw (see calendar_time). Tell the methods text.")
        say(f"[C] development data: the first {n_dev} months of laboratory A ({label(dev_m[0])} to {label(dev_m[-1])}): {len(dev)} spectra" + (f"   NOTE: more than the {cfg.get('dev_months', 3)} months of the plan were needed to reach {cfg.get('dev_min')} spectra; the Methods must say so" if n_dev > int(cfg.get("dev_months", 3)) else "")
            + ("" if len(dev) >= cfg["calib_n"] else f"   WARNING: fewer than the {cfg['calib_n']} the calibration asks for") + f"; the stream then runs over {len(run_m)} months and the other laboratories")
        json.dump(dict(mean=D["X"][dev].mean(0).tolist(), std=(D["X"][dev].std(0) + 1e-6).tolist(), dev_months=[int(m) for m in months[:n_dev]], dev_spectra=int(len(dev)), dated_in_A=a.get("dated"), spectra_in_A=a.get("spectra")), open(os.path.join(out, "C_meta.json"), "w"))
        say(f"[C] cache written in {time.time() - t0:.0f} s: {path} ({os.path.getsize(path) / 2 ** 30:.2f} GB)"); return
    json.dump(cen, open(os.path.join(out, f"{name}_census.json"), "w"), indent=1); show_census(name, cen, classes)
    from rewire.clinic.encode import encode, robust_std, band_scales
    dev, pool, test = patient_split(D, 1, cfg)
    if len(dev) < 32 or len(pool) < 200: raise SystemExit(f"[{name}] hospital 1 gives {len(dev)} development windows and {len(pool)} stream windows: too few to continue. Check the reader report above.")
    scale = robust_std(D["X"][dev]); sel = {}
    say(f"[{name}] hospital 1 by patient: development {len(np.unique(D['patient'][dev]))} patients ({len(dev)} windows), stream pool {len(np.unique(D['patient'][pool]))} ({len(pool)}), test {len(np.unique(D['patient'][test]))} ({len(test)})")
    gridf = os.path.join(out, "encoder_grid.json"); pick = lambda r: {k: v for k, v in r.items() if k in ("encoder", "enc_theta", "enc_T")}
    if args.encoder_grid and name == "A" and os.path.exists(gridf) and not getattr(args, "regrid", False):
        sel = pick(json.load(open(gridf))["selected"]); say(f"[A] encoder taken from the grid already in {gridf}: {sel} (give --regrid to run the grid again)")   # a rebuilt cache keeps the choice the results were computed with
    elif args.encoder_grid and name == "A": sel = pick(encoder_grid(D, dev, cfg, scale, gridf))
    elif os.path.exists(os.path.join(out, "A_meta.json")): sel = {k: v for k, v in json.load(open(os.path.join(out, "A_meta.json"))).items() if k in ("encoder", "enc_theta", "enc_T")}   # stream B uses stream A's encoder
    cfg = clinic_config(name, sel); bs = band_scales(D["X"][dev], cfg, scale) if cfg["encoder"] == "band" else None
    ev, st = encode(D["X"], cfg, scale, bs, keep_on_device=False); np.save(os.path.join(out, f"{name}_events.npy"), ev.reshape(ev.shape[0], ev.shape[1], ev.shape[2]).to(torch.uint8).cpu().numpy())
    json.dump(dict(st, enc_theta=st["theta"], enc_T=st["T"], scale=scale, band_scale=None if bs is None else [float(v) for v in bs], chosen_by="encoder grid" if (args.encoder_grid and name == "A") else ("stream A" if sel else "default setting")),
              open(os.path.join(out, f"{name}_meta.json"), "w"), indent=1)
    say(f"[{name}] encoder {st['encoder']}: theta {st['theta']}, T {st['T']}, reconstruction error {st['nrmse']:.3f}, {st['events_per_channel_s']:.1f} events per channel per second, {100 * st['fill']:.0f} % of bins hold an event")
    if st["fill"] > 0.6: say(f"[{name}] WARNING: the binned events are close to saturation; raise the threshold or the number of frames (--encoder-grid chooses them on the development cohort)")
    say(f"[{name}] cache written in {time.time() - t0:.0f} s: {path} ({os.path.getsize(path) / 2 ** 30:.2f} GB), events {ev.shape[0]} x {ev.shape[1]} x {ev.shape[2]}")


def preview(name, out, seeds=(0, 1, 2, 3, 4)):
    """The streams the campaign will draw from this cache, one line per seed: no learner runs, the schedule only."""
    from rewire.clinic.streams import make_clinic_stream
    D = data.load_cache(os.path.join(out, f"{name}.npz"), skip=("X",)); classes = [str(c) for c in D["classes"]] if "classes" in D else ALL_CLASSES; short = lambda k: SHORT.get(classes[k], classes[k].replace("Escherichia coli", "E. coli").replace("Klebsiella pneumoniae", "K. pn.").replace("Staphylococcus aureus", "S. aureus"))
    say(f"[{name}] the streams of the campaign (schedule only):"); rec = {}
    for seed in seeds:
        st = make_clinic_stream(D, seed, clinic_config(name)); ch = st["chunks"]; size = [len(c["target"]) + len(c["context"]) for c in ch]; pats = [len(np.unique(D["patient"][c["target"]])) for c in ch]
        kinds = {k: sum(c["kind"] == k for c in ch) for k in ("intro", "recur")}; sites = sorted({c["site"] for c in ch}); tests = ", ".join(f"site {s}: {len(v)}" for s, v in st["test"].items())
        say(f"    seed {seed}: {len(ch)} chunks ({kinds['intro']} admissions, {kinds['recur']} returns) at sites {sites}; samples per chunk {min(size)} to {max(size)} (median {int(np.median(size))}); patients or cases per chunk at least {min(pats)}; "
            f"withheld: {', '.join(short(k) for k in st['holdout']) or 'none'}; returns that had to reuse a patient: {st['reused']}; development {len(st['dev'])}; test {tests}")
        seen, again, short_of = {}, {}, {}                                   # which class at which site had to draw a patient a second time (the stream reports the sum only)
        for c in ch if name != "C" else []:
            tp = set(int(q) for q in D["patient"][c["target"]]); key = "+".join(short(k) for k in c["cls"]) if isinstance(c["cls"], list) else short(c["cls"]); s_ = int(c["site"])
            if c["kind"] == "intro" or clinic_config(name).get("new_patients", True):
                n_old = len(tp & seen.get(s_, set()))
                if n_old: again.setdefault(str(s_), {}); again[str(s_)][key] = again[str(s_)].get(key, 0) + n_old
            if len(tp) * clinic_config(name)["max_per_patient"] < len(c["target"]) or len(set(int(i) for i in c["target"])) < len(c["target"]): short_of.setdefault(str(s_), {}); short_of[str(s_)][key] = short_of[str(s_)].get(key, 0) + 1
            seen.setdefault(s_, set()).update(tp)
            for i in c["context"]: seen.setdefault(int(D["site"][i]), set()).add(int(D["patient"][i]))
        rec[str(seed)] = dict(chunks=len(ch), admissions=int(kinds["intro"]), returns=int(kinds["recur"]), sites=[int(s) for s in sites], chunks_by_site={str(s): int(sum(c["site"] == s for c in ch)) for s in sites}, samples_min=int(min(size)), samples_max=int(max(size)),
                              patients_min=int(min(pats)), reused=int(st["reused"]), reused_by_site_and_class=again, chunks_with_repeated_windows=short_of, withheld=[short(k) for k in st["holdout"]], test={str(s): int(len(v)) for s, v in st["test"].items()},
                              test_by_class={str(s): {short(k): int((D["y"][np.asarray(v)] == k).sum()) for k in sorted(set(int(q) for q in D["y"][np.asarray(v)]))} for s, v in st["test"].items()} if name != "C" else {},
                              schedule=[[(short(c["cls"]) if not isinstance(c["cls"], list) else "+".join(short(k) for k in c["cls"])) if name != "C" else "", c["kind"], int(c["site"])] for c in ch])
    json.dump(rec, open(os.path.join(out, f"{name}_preview.json"), "w"), indent=1)
    if name == "C":
        st = make_clinic_stream(D, 0, clinic_config(name)); say("    seed 0, chunk by chunk (month or laboratory: samples, classes present): " + "  ".join(
            (f"{2015 + c['month'] // 12}-{c['month'] % 12 + 1:02d}" if c["site"] == 1 else "lab " + "ABCD"[c["site"] - 1]) + f": {len(c['target'])}, {len(c['cls']) if isinstance(c['cls'], list) else 1}" for c in st["chunks"]))


def show_reader(name, info):
    if name == "hms":
        say(f"[hospital 1] train.csv: {info['rows_in_train_csv']} rows, {info['recordings']} recordings; {info['segments_after_thinning']} segments left after thinning to non-overlapping windows; {info['windows']} windows read")
        say(f"    left out: {info['recordings_missing']} recordings without a file, {info['recordings_failed']} that could not be read, {info['windows_past_the_end']} windows past the end of their recording, {info['windows_with_missing_samples']} windows with missing samples")
    elif name == "tuev":
        say(f"[hospital 2] {info['recordings']} EDF files in {info['patients']} patient folders (" + ", ".join(f"{k}: {v} files of {info['patients_by_partition'].get(k, 0)} patients" for k, v in sorted(info.get('recordings_by_partition', {}).items())) + f"); {info['windows']} windows read from {info.get('recordings_with_windows')} files of {info.get('patients_with_windows')} patients")
        say(f"    left out: {info['recordings_failed']} files that could not be read, {info.get('recordings_without_rec', 0)} without a .rec file, {info.get('recordings_without_events', 0)} without a readable annotation; annotation lines not readable: {info.get('unreadable_lines', 0)} of {info.get('events', 0) + info.get('unreadable_lines', 0)}")
        say(f"    a window takes its class by the rule '{info.get('label_rule')}'; annotated seconds per class of the release (channels merged): " + ", ".join(f"{k.upper()}: {v}" for k, v in sorted(info.get('annotated_seconds', {}).items())))
        for reason, d in info.get("seconds_left_out", {}).items(): say(f"    annotated seconds that are not the centre of a window, {reason.replace('_', ' ')}: " + ", ".join(f"{SHORT.get(k, k)}: {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])))
        say("    sampling rates (Hz): " + ", ".join(f"{k}: {v} files" for k, v in info.get("sampling_rates", {}).items()) + "; read by: " + ", ".join(f"{k}: {v}" for k, v in info.get("readers", {}).items()) + "; physical dimension: " + ", ".join(f"{k}: {v}" for k, v in info.get("dimensions", {}).items()))
        sp = info.get("window_spread_uv")
        if sp: say(f"    spread of the windows (1.4826 x median absolute deviation, per recording): median {sp['median']:.1f} microvolts, 5th to 95th percentile {sp['low']:.1f} to {sp['high']:.1f}")
        for f in info.get("refused_by_a_reader", [])[:5]: say("    read by a later reader: " + f)
    else:
        say(f"[spectra] {info['spectra_listed']} panel spectra listed in the tables, {info['spectra_read']} read, {info['spectra_unreadable']} missing or unreadable")
        for k, r in info["tables"].items():
            if "skipped" in r: say(f"    {k}: skipped ({r['skipped']})"); continue
            say(f"    {k}: {r['rows']} rows, {r['panel_spectra']} panel spectra ({r['dated']} dated; dates: {r['date_format']}); case identifier: {r['case_id']}"
                + (f"; listed twice: {r['duplicate_rows']}" if r["duplicate_rows"] else "") + (f"; two different labels, left out: {r['conflicting_labels']}" if r["conflicting_labels"] else "")
                + (f"; other label values, left out: {r['other_label_values']}" if r["other_label_values"] else "") + (f"; no column: {r['absent_columns']}" if r["absent_columns"] else ""))
            say(f"        columns besides the drugs: {', '.join(r['descriptive_columns'])}" + (f"; acquisition_date filled in {r['dates_filled']} of {r['rows']} rows, read as a date in {r['dates_read_in_table']}, written like: {r['dates_written_like']}" if r["dates_filled"] else ""))
            for pair, v in r["per_pair"].items(): say(f"        {pair}: susceptible {v['susceptible']}, resistant or intermediate {v['resistant_or_intermediate']}")
    for f in info.get("failures", [])[:5]: say("    could not read " + f)
    for f in info.get("unreadable_examples", [])[:5]: say("    could not read " + f)


def main():
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hms"); ap.add_argument("--tuev"); ap.add_argument("--driams"); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=max(1, usable_cpus() - 1), help="CPU processes for reading (default: the cores this job may use, less one)")
    ap.add_argument("--tuev-label", choices=["centre", "window", "pattern"], help="how a window of hospital 2 gets its class (default: 'centre', TUEV_LABEL of rewire/clinic/data.py; scripts/tuev_dryrun.py counts all three rules)")
    ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--encoder-grid", action="store_true"); ap.add_argument("--regrid", action="store_true", help="run the encoder grid again even if its result is in the output folder"); a = ap.parse_args()
    a.out = os.path.expanduser(a.out); os.makedirs(a.out, exist_ok=True); LOG = open(os.path.join(a.out, "prepare_report.txt"), "a"); t0 = time.time()
    from rewire.clinic import OVERLAY
    say(f"==== prepare_clinic_data.py (clinical extension of {OVERLAY})  {time.strftime('%Y-%m-%d %H:%M')}  " + " ".join(sys.argv[1:])); cfg = clinic_config("A", dict(tuev_label=a.tuev_label) if a.tuev_label else None); h1 = h2 = None; fresh_h1 = False; built = []
    if a.synthetic:
        h1 = data.synthetic_eeg(90, 14, 1, 0); h2 = data.synthetic_eeg(40, 12, 2, 1, classes=["lpd", "gpd", "other", "spsw"], pid0=10_000_000); h2["X"] = (h2["X"].astype(np.float32) * 1.3 + 0.2).astype(np.float16); fresh_h1 = True
        finish("C", data.synthetic_spectra(), a.out, a); built.append("C")
    else:
        for name in ("hms", "tuev", "driams"):
            root = getattr(a, name)
            if root and not os.path.isdir(os.path.expanduser(root)): raise SystemExit(f"--{name} {root}: no such folder")
        if a.driams:
            info = {}; D = data.load_driams(os.path.expanduser(a.driams), cfg, a.workers, info); show_reader("driams", info); finish("C", D, a.out, a, info); built.append("C"); del D
        if a.hms:
            info1 = {}; h1 = data.load_hms(os.path.expanduser(a.hms), cfg, a.workers, info1); show_reader("hms", info1); fresh_h1 = True
        if a.tuev:
            info2 = {}; h2 = data.load_tuev(os.path.expanduser(a.tuev), cfg, a.workers, info2); show_reader("tuev", info2); saved = os.path.join(a.out, "A.npz")
            if h1 is None:                                                 # hospital 1 was read before: take its windows from the saved cache
                if not os.path.exists(saved): raise SystemExit(f"stream B needs hospital 1 as well: give --hms, or build stream A into {a.out} first")
                z = np.load(saved, allow_pickle=False); h1 = {k: z[k] for k in data.BASE_KEYS}; say(f"[B] hospital 1 taken from {saved}: {len(h1['X'])} windows")
    if h1 is not None and fresh_h1: finish("A", h1, a.out, a, None if a.synthetic else info1); built.append("A")
    if h1 is not None and h2 is not None: finish("B", data.concat([h1, h2]), a.out, a, None if a.synthetic else info2); built.append("B")
    for name in "ABC":
        if name in built:
            try: preview(name, a.out)
            except Exception as e: say(f"[{name}] the stream could not be drawn from this cache: {type(e).__name__}: {e}")
    say(f"==== done in {(time.time() - t0) / 60:.1f} min; caches in {a.out}: " + ", ".join(sorted(f for f in os.listdir(a.out) if f.endswith(".npz"))))


if __name__ == "__main__": main()
