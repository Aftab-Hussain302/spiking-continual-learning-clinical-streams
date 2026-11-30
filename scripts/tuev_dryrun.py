#!/usr/bin/env python3
"""Dry run of the hospital-2 reader on the TUH EEG Events release: what is there, what the reader will cut from it, and how
that compares with the published description of the corpus. Nothing is trained and no cache is written.

    python3 scripts/tuev_dryrun.py --tuev $DATA/tuev/v2.0.1                        # layout, annotations, EDF headers, planned windows (minutes, no GPU)
    python3 scripts/tuev_dryrun.py --tuev $DATA/tuev/v2.0.1 --windows --workers 20   # also the reader itself on every recording (a compute node)
    python3 scripts/tuev_dryrun.py ... --compare-readers 12                        # read 12 recordings with every EDF reader installed and compare the samples

Writes tuev_dryrun.txt (everything printed) and tuev_dryrun.json into --out (default ./tuev_dryrun). Each check ends in a
line that starts with [ok], [CHECK] (look at it; the run can go on) or [STOP] (the reader does not fit the release: nothing
should be trained before this is settled). The published numbers are those of the corpus description: 359 training and 159
evaluation recordings, annotated per channel in one-second events (Golmohammadi et al., Front. Hum. Neurosci. 13:76, 2019, Table 1)."""
import argparse, collections, glob, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from rewire.clinic import data                                              # noqa: E402
from rewire.clinic.config import clinic_config, ALL_CLASSES, SHORT, TUEV_CODE, BIPOLAR   # noqa: E402
from rewire.clinic.gpu import usable_cpus                                   # noqa: E402

PUBLISHED = dict(recordings=dict(train=359, eval=159),
                 events=dict(train=dict(spsw=645, gped=6184, pled=11254, eyem=1170, artf=11053, bckg=53726), eval=dict(spsw=567, gped=1998, pled=4677, eyem=329, artf=2204, bckg=19646)))
RAW = ["spsw", "gped", "pled", "eyem", "artf", "bckg"]; MAPPED = ["spsw", "gpd", "lpd", "other"]
LOG, NOTES = None, []


def say(*parts):
    line = " ".join(str(p) for p in parts); print(line, flush=True)
    if LOG: LOG.write(line + "\n"); LOG.flush()


def verdict(level, text):
    """level: 'ok', 'CHECK' or 'STOP'."""
    NOTES.append((level, text)); say(("  [ok]     " if level == "ok" else "  [CHECK]  " if level == "CHECK" else "  [STOP]   ") + text)


def head(path, n=3):
    try:
        with open(path, encoding="latin-1") as f: return [next(f).rstrip("\n")[:100] for _ in range(n)]
    except StopIteration: return ["(fewer than %d lines)" % n]
    except Exception as e: return [f"(could not be read: {type(e).__name__})"]


def partition(key): p = key.replace(os.sep, "/").split("/"); return p[1] if len(p) >= 3 else "edf"


def main():
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tuev", required=True, help="folder of the release: the one that holds edf/"); ap.add_argument("--out", default="tuev_dryrun"); ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--windows", action="store_true", help="run the reader on every recording (filtering and resampling: use a compute node)")
    ap.add_argument("--compare-readers", type=int, default=0, metavar="N", help="read N recordings with every EDF reader that is installed and compare")
    ap.add_argument("--cache", help="cache folder of stream A (A_meta.json): the amplitude of hospital 1 is printed beside that of hospital 2")
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides of the configuration (JSON values), e.g. tuev_label='\"window\"'")
    a = ap.parse_args(); root = os.path.expanduser(a.tuev); out = os.path.expanduser(a.out); os.makedirs(out, exist_ok=True); LOG = open(os.path.join(out, "tuev_dryrun.txt"), "w"); t0 = time.time()
    workers = a.workers or usable_cpus(); cfg = clinic_config("B", {kv.split("=", 1)[0]: json.loads(kv.split("=", 1)[1]) for kv in a.set}); W = int(cfg["window_s"]); R = dict(root=root)
    from rewire.clinic import OVERLAY
    say(f"==== TUEV dry run (clinical extension of {OVERLAY})  {time.strftime('%Y-%m-%d %H:%M')}  {root}")
    if not os.path.isdir(os.path.join(root, "edf")): verdict("STOP", f"{root} has no folder edf/: give the folder of the release that holds edf/train and edf/eval"); return finish(out, R, t0)

    # ------------------------------------------------------------------ 1. layout
    say("\n1. Layout"); ext = collections.Counter()
    for d, _, fs in os.walk(root):
        for f in fs: ext[(os.path.splitext(f)[1].lower() or "(none)") if "_ch" not in f else "_chNNN" + os.path.splitext(f)[1].lower()] += 1
    say("   files by kind: " + ", ".join(f"{k}: {v}" for k, v in sorted(ext.items(), key=lambda kv: -kv[1])) + f"   (all: {sum(ext.values())})")
    listed = data.tuev_files(root); by_part, pats = collections.Counter(), {}
    for f, key in listed: by_part[partition(key)] += 1; pats.setdefault(partition(key), {}).setdefault(os.path.basename(key), []).append(f)
    R["recordings"] = dict(by_part); R["patient_folders"] = {p: len(v) for p, v in pats.items()}
    for p in sorted(by_part):
        want = PUBLISHED["recordings"].get(p); per = sorted(len(v) for v in pats[p].values())
        say(f"   edf/{p}: {by_part[p]} recordings in {len(pats[p])} patient folders (recordings per folder: {per[0]} to {per[-1]}, median {per[len(per) // 2]}); a folder is named like '{sorted(pats[p])[0]}', a recording like '{os.path.basename(pats[p][sorted(pats[p])[0]][0])}'")
        if want is None: verdict("CHECK", f"edf/{p} is not a partition of the published release (train, eval)")
        else: verdict("ok" if by_part[p] == want else "CHECK", f"edf/{p}: {by_part[p]} recordings (published: {want})")
    for p, want in PUBLISHED["recordings"].items():
        if p not in by_part: verdict("STOP", f"edf/{p} is missing or holds no .edf file (published: {want} recordings)")
    both = sorted(set(pats.get("train", {})) & set(pats.get("eval", {})))
    verdict("ok" if not both else "CHECK", f"folder names that occur in both partitions: {len(both)}" + (f" ({', '.join(both[:6])}): the reader counts them as different patients; if they are the same people, the patient-wise split of hospital 2 leaks" if both else ""))
    no_rec = [f for f, _ in listed if not os.path.exists(f[:-4] + ".rec")]; R["without_rec"] = len(no_rec)
    verdict("ok" if not no_rec else ("STOP" if len(no_rec) > 0.02 * len(listed) else "CHECK"), f"recordings without a .rec file beside them: {len(no_rec)}" + (f" (first: {os.path.relpath(no_rec[0], root)})" if no_rec else ""))
    one = next((f for f, _ in listed if os.path.exists(f[:-4] + ".rec")), None)
    if one:
        say(f"   a .rec file as it is written ({os.path.relpath(one[:-4] + '.rec', root)}):"); [say("       " + l) for l in head(one[:-4] + ".rec")]
        lab = sorted(glob.glob(one[:-4] + "_ch*.lab"))
        if lab: say(f"   a per-channel .lab file as it is written ({os.path.basename(lab[0])}; {len(lab)} such files for this recording; the reader does not use them):"); [say("       " + l) for l in head(lab[0])]

    # ------------------------------------------------------------------ 2. annotations
    say("\n2. Annotations (.rec files: channel, start in seconds, stop in seconds, label code)")
    EV = {}; bad_lines = 0; codes, chans = collections.Counter(), collections.Counter(); length = []; ev_by = {p: collections.Counter() for p in by_part}
    for f, key in listed:
        if not os.path.exists(f[:-4] + ".rec"): continue
        ev, bad = data.tuev_events(f[:-4] + ".rec"); EV[f] = ev; bad_lines += bad
        for c, s0, s1, code in ev: codes[code] += 1; chans[c] += 1; length.append(s1 - s0); ev_by[partition(key)][data.TUEV_NAMES.get(code, f"code {code}")] += 1
    length = np.array(length) if length else np.zeros(1); n_ev = int(sum(codes.values())); unknown = sorted(c for c in codes if c not in TUEV_CODE)
    say(f"   {n_ev} events in {len(EV)} files; lines that could not be read: {bad_lines}; label codes: " + ", ".join(f"{c}: {n}" for c, n in sorted(codes.items())) + f"; channel numbers {min(chans) if chans else '-'} to {max(chans) if chans else '-'}")
    say(f"   length of an event: {length.min():.2f} to {length.max():.2f} s, median {np.median(length):.2f} s; one second long: {100 * np.mean(np.abs(length - 1) < 1e-6):.1f} %")
    verdict("ok" if n_ev and not bad_lines else ("STOP" if not n_ev or bad_lines > 0.01 * (n_ev + bad_lines) else "CHECK"), f"annotation lines read: {n_ev}, not readable: {bad_lines}")
    verdict("ok" if not unknown else "CHECK", "label codes outside 1 to 6: " + (", ".join(f"{c} ({codes[c]} events)" for c in unknown) or "none"))
    verdict("ok" if np.mean(np.abs(length - 1) < 1e-6) > 0.99 else "CHECK", f"events are one second long in {100 * np.mean(np.abs(length - 1) < 1e-6):.1f} % of the rows (the reader assigns an event to the second that holds its midpoint; a longer event to every second it covers)")
    say("   events per class (rows of the .rec files), against the published table:")
    say("       class      train  published     eval  published")
    for c in RAW: say(f"       {c.upper():6s} {ev_by.get('train', {}).get(c, 0):9d} {PUBLISHED['events']['train'][c]:10d} {ev_by.get('eval', {}).get(c, 0):8d} {PUBLISHED['events']['eval'][c]:10d}")
    tot = {p: sum(ev_by.get(p, {}).values()) for p in ("train", "eval")}; pub = {p: sum(PUBLISHED["events"][p].values()) for p in ("train", "eval")}
    say(f"       all    {tot['train']:9d} {pub['train']:10d} {tot['eval']:8d} {pub['eval']:10d}"); R["events"] = {p: dict(v) for p, v in ev_by.items()}
    for p in ("train", "eval"):
        if p not in ev_by: continue
        dev = max(abs(ev_by[p].get(c, 0) - PUBLISHED["events"][p][c]) / max(1, PUBLISHED["events"][p][c]) for c in RAW); far = abs(tot[p] - pub[p]) / pub[p]
        verdict("ok" if dev <= 0.02 else ("CHECK" if far <= 0.25 else "STOP"), f"edf/{p}: events per class against the published table: the largest difference of a class is {100 * dev:.1f} % (all events: {tot[p]} here, {pub[p]} published)"
                + ("" if dev <= 0.02 else "; the table describes the first release, so a later version may differ: say in the Methods which version was read" if far <= 0.25 else "; the files are read in another unit than the table counts, or the label column is not where the reader expects it"))

    # ------------------------------------------------------------------ 3. EDF headers
    say("\n3. Recordings (EDF headers; no samples are read)")
    need = sorted({e for pair in BIPOLAR for e in pair}); H = {}; fails = []; rate, nsig, dims, kinds = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(); miss = []; dur = []
    for f, key in listed:
        try:
            h = data.edf_header(f); keep, fs = data._edf_pick(h["labels"], list(h["fs"])); have = {data._norm(h["labels"][i]) for i in keep}; lack = [e for e in need if e not in have]
            n_in = int(h["records"] * h["n"][keep[0]]) if keep else 0; H[f] = dict(fs=fs, n_in=n_in, n_out=int(-(-n_in * cfg["fs"] // int(round(fs)))) if fs else 0, seconds=n_in / fs if fs else 0.0)
            rate[f"{fs:g}"] += 1; nsig[len(h["labels"])] += 1; kinds[h["kind"]] += 1; dur.append(H[f]["seconds"])
            for i in keep: dims[h["dimension"][i] or "(none written)"] += 1
            if lack: miss.append((os.path.relpath(f, root), lack, [l for l in h["labels"]][:6]))
        except Exception as e: fails.append((os.path.relpath(f, root), type(e).__name__ + ": " + str(e)[:100]))
    dur = np.array(dur) if dur else np.zeros(1)
    say(f"   sampling rate of the electrode channels (Hz): " + ", ".join(f"{k}: {v} files" for k, v in sorted(rate.items(), key=lambda kv: -kv[1])) + f"; signals per file: " + ", ".join(f"{k}: {v}" for k, v in sorted(nsig.items())))
    say(f"   length of a recording: {dur.min():.0f} to {dur.max():.0f} s, median {np.median(dur):.0f} s; together {dur.sum() / 3600:.1f} h; file type: " + ", ".join(f"{k}: {v}" for k, v in kinds.items()) + "; physical dimension of the electrode channels: " + ", ".join(f"{k}: {v}" for k, v in dims.items()))
    R["headers"] = dict(rates=dict(rate), hours=float(dur.sum() / 3600), dimensions=dict(dims), unreadable=len(fails), without_montage=len(miss))
    verdict("ok" if not fails else ("STOP" if len(fails) > 0.02 * len(listed) else "CHECK"), f"headers that the plain reader could not read: {len(fails)}" + (f" (first: {fails[0][0]}: {fails[0][1]})" if fails else ""))
    verdict("ok" if not miss else ("STOP" if len(miss) > 0.02 * len(listed) else "CHECK"), f"recordings that lack an electrode of the 16-derivation montage: {len(miss)}" + (f" (first: {miss[0][0]} lacks {', '.join(miss[0][1])}; its first labels: {', '.join(miss[0][2])})" if miss else ""))
    odd = [k for k in dims if k.lower() not in ("uv", "µv", "μv")]
    verdict("ok" if not odd else "CHECK", "physical dimension of the electrode channels: " + (", ".join(dims) or "none") + ("" if not odd else "; values not written in microvolts are converted when the unit is mV, V or nV, and left as they are otherwise"))
    short = sum(1 for v in H.values() if v["seconds"] < W); verdict("ok" if short <= 0.05 * max(1, len(H)) else "CHECK", f"recordings shorter than one {W}-s window: {short} of {len(H)} (they give no window)")

    # ------------------------------------------------------------------ 4. planned windows
    say(f"\n4. Windows the reader will cut ({W} s at {cfg['fs']} Hz, centred on an annotated second, no overlap within a recording)")
    plans = {}; pid = {key: i for i, key in enumerate(dict.fromkeys(k for _, k in listed))}
    raw_rec, raw_pat = collections.Counter(), {c: set() for c in RAW}       # recordings and patients that hold at least one annotated second of a class of the release
    for f, key in listed:
        for c in {data.TUEV_NAMES[code] for _, _, _, code in EV.get(f, []) if code in data.TUEV_NAMES}: raw_rec[c] += 1; raw_pat[c].add(pid[key])
    say("   classes of the release, before they are mapped (SPSW stays, GPED becomes GPD, PLED becomes LPD; EYEM, ARTF and BCKG become Other):")
    say("       class   recordings  patients   that hold at least one annotated second of it")
    for c in RAW: say(f"       {c.upper():6s} {raw_rec[c]:10d} {len(raw_pat[c]):9d}")
    R["release_classes"] = {c: dict(recordings=int(raw_rec[c]), patients=len(raw_pat[c])) for c in RAW}
    for rule in data.TUEV_RULES:
        c2 = dict(cfg, tuev_label=rule); win, lost, secs = [], {}, {}; inside = 0; other_by = collections.Counter()
        for f, key in listed:
            if f not in EV or f not in H or not EV[f]: continue
            plan, lo, se = data.tuev_plan(EV[f], H[f]["n_out"], c2); data._add(lost, lo); data._add(secs, se); win += [(pid[key], c, partition(key), f) for _, c in plan]
            raw_by = {}
            for _, s0, s1, code in EV[f]:
                for s_ in data._seconds_of(s0, s1): raw_by.setdefault(s_, set()).add(data.TUEV_NAMES.get(code, "?"))
            for sec, c in plan:
                if c == "other": names = raw_by.get(sec, set()); other_by["eyem" if "eyem" in names else "artf" if "artf" in names else "bckg"] += 1
            if True:                                                       # windows named Other that hold an annotated pattern away from their centre
                by = {}
                for _, s0, s1, code in EV[f]:
                    if code in TUEV_CODE and TUEV_CODE[code] != "other":
                        for s in data._seconds_of(s0, s1): by[s] = 1
                inside += sum(1 for sec, c in plan if c == "other" and any((sec + k) in by for k in range(-(W // 2) + 1, W // 2)))
        plans[rule] = dict(win=win, lost=lost, secs=secs, inside=inside, other_by=dict(other_by))
        mark = "  <- the setting of this run" if rule == cfg.get("tuev_label", data.TUEV_LABEL) else ""
        say(f"   rule '{rule}'{mark}: {len(win)} windows from {len({w[3] for w in win})} recordings of {len({w[0] for w in win})} patients")
        say("       class     windows  train   eval  recordings  patients")
        for c in MAPPED:
            ws = [w for w in win if w[1] == c]; say(f"       {SHORT[c]:6s} {len(ws):9d} {sum(w[2] == 'train' for w in ws):6d} {sum(w[2] == 'eval' for w in ws):6d} {len({w[3] for w in ws}):10d} {len({w[0] for w in ws}):9d}")
        say("       windows named Other, by what their central second holds: " + ", ".join(f"{k.upper()}{' only' if k == 'bckg' else ''}: {other_by.get(k, 0)}" for k in ("bckg", "artf", "eyem")))
        for reason, d in lost.items(): say(f"       annotated seconds left out, {reason.replace('_', ' ')}: " + ", ".join(f"{SHORT.get(k, k)}: {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])))
    P = plans[cfg.get("tuev_label", data.TUEV_LABEL)]; say("   annotated seconds per class of the release (channels merged): " + ", ".join(f"{c.upper()}: {P['secs'].get(c, 0)}" for c in RAW))
    R["planned"] = {rule: dict(windows=len(v["win"]), by_class={c: sum(w[1] == c for w in v["win"]) for c in MAPPED}, patients_by_class={c: len({w[0] for w in v["win"] if w[1] == c}) for c in MAPPED},
                                 left_out=v["lost"], annotated_seconds=v["secs"], other_windows_holding_a_pattern=v["inside"], other_windows_by_central_second=v["other_by"]) for rule, v in plans.items()}
    win = P["win"]; n_cls = {c: sum(w[1] == c for w in win) for c in MAPPED}
    verdict("ok" if all(n_cls[c] > 0 for c in MAPPED) else "STOP", "windows per class of hospital 2: " + ", ".join(f"{SHORT[c]} {n_cls[c]}" for c in MAPPED))
    setting = cfg.get("tuev_label", data.TUEV_LABEL); ins = P["inside"]; n_o = max(1, n_cls["other"]); pat_sec = sum(P["secs"].get(c, 0) for c in ("spsw", "gped", "pled")); pat_win = sum(n_cls[c] for c in ("spsw", "gpd", "lpd"))
    verdict("ok" if ins <= 0.02 * n_o else "CHECK", f"windows labelled Other that hold an annotated pattern away from their centre: {ins} of {n_cls['other']} ({100 * ins / n_o:.1f} %)"
            + ("" if ins <= 0.02 * n_o else "; the rules 'window' and 'pattern' do not give such windows (tables above). Decide before the cache of stream B is built: --tuev-label of scripts/prepare_clinic_data.py and scripts/run_everything.py, TUEV_LABEL for the batch job"))
    verdict("ok" if pat_win >= 0.5 * max(1, pat_sec / W) else "CHECK", f"pattern windows: {pat_win} from {pat_sec} annotated pattern seconds (windows may not overlap, so at most one in {W} consecutive seconds)")
    spsw = {rule: sum(w[1] == "spsw" for w in v["win"]) for rule, v in plans.items()}; say("   SPSW windows under each rule: " + ", ".join(f"'{k}': {v}" for k, v in spsw.items()) + f"   (annotated SPSW seconds: {P['secs'].get('spsw', 0)})")

    # ------------------------------------------------------------------ 5. what stream B needs
    say("\n5. What stream B needs from hospital 2 (cohorts drawn by patient exactly as the campaign draws them), under each rule")
    from rewire.clinic.streams import patient_split
    T, cap = int(cfg["chunk_target"]), int(cfg["max_per_patient"]); R["cohorts"], R["chunks_the_pool_fills"] = {}, {}
    say(f"   a chunk has {T} windows of its class, at most {cap} from one patient; the stream appends {cfg['hosp2_chunks']} chunks from hospital 2. 'chunks' below: how many the pool fills before a patient has to be drawn a second time")
    for rule in data.TUEV_RULES:
        wr = plans[rule]["win"]
        if not wr: say(f"   rule '{rule}': no windows"); continue
        y = np.array([ALL_CLASSES.index(w[1]) for w in wr]); D = dict(site=np.full(len(wr), 2, np.int8), patient=np.array([w[0] for w in wr], np.int64), y=y); dev, pool, test = patient_split(D, 2, cfg)
        say(f"   rule '{rule}'" + ("  <- the setting of this run" if rule == setting else "") + ":"); say("       cohort    patients  windows   " + "  ".join(f"{SHORT[c]:>6s}" for c in MAPPED)); R["cohorts"][rule] = {}; fills = {}
        for name, ix in (("develop.", dev), ("pool", pool), ("test", test)):
            say(f"       {name:9s} {len(np.unique(D['patient'][ix])):8d} {len(ix):8d}   " + "  ".join(f"{int((y[ix] == ALL_CLASSES.index(c)).sum()):6d}" for c in MAPPED)); R["cohorts"][rule][name] = {c: int((y[ix] == ALL_CLASSES.index(c)).sum()) for c in MAPPED}
        for c in MAPPED:
            m = pool[y[pool] == ALL_CLASSES.index(c)]; per = np.minimum(np.bincount(np.unique(D["patient"][m], return_inverse=True)[1]) if len(m) else np.zeros(0, int), cap)
            fills[c] = int(per.sum() // T); say(f"       {SHORT[c]:6s} {len(per):5d} patients in the pool, {int(per.sum()):6d} windows usable -> {fills[c]} chunks")
        R["chunks_the_pool_fills"][rule] = fills
        if rule == setting:
            thin = [c for c in MAPPED if fills[c] < 1]; t_min = {c: int((y[test] == ALL_CLASSES.index(c)).sum()) for c in MAPPED}
            verdict("ok" if not thin else "CHECK", "classes whose pool cannot fill one chunk without drawing a patient twice: " + (", ".join(SHORT[c] for c in thin) + ": the stream then repeats windows inside the chunk (reported as chunks with repeated windows when the cache is built). Options to weigh before training: another rule (tables above), or shorter chunks for hospital 2; either is stated in the Methods" if thin else "none"))
            verdict("ok" if min(t_min.values()) >= 20 else "CHECK", "test windows of hospital 2 per class: " + ", ".join(f"{SHORT[c]} {t_min[c]}" for c in MAPPED) + ("" if min(t_min.values()) >= 20 else ": a class with fewer than 20 test windows gives a recall with a wide interval"))

    # ------------------------------------------------------------------ 6. readers compared, and the reader itself
    if a.compare_readers:
        say(f"\n6a. {a.compare_readers} recordings read with every EDF reader that is installed"); pick = [listed[i][0] for i in np.linspace(0, len(listed) - 1, min(a.compare_readers, len(listed))).astype(int)]; worst = 0.0; n_cmp = 0; refused = 0
        for f in pick:
            got = {}
            try: got["plain"] = data._plain_edf(f)[:3]
            except Exception as e: say(f"       plain reader: {os.path.relpath(f, root)}: {type(e).__name__}: {str(e)[:80]}")
            try:
                import pyedflib
                with pyedflib.EdfReader(f) as r:
                    names = r.getSignalLabels(); keep, top = data._edf_pick(names, [float(v) for v in r.getSampleFrequencies()]); got["pyedflib"] = (np.stack([r.readSignal(i) * data._TO_UV.get(r.getPhysicalDimension(i).strip().lower(), 1.0) for i in keep]), [names[i] for i in keep], top)
            except ImportError: pass
            except Exception as e: refused += 1; say(f"       pyedflib refuses {os.path.relpath(f, root)}: {' '.join(str(e).split())[-90:]}")
            if len(got) == 2 and got["plain"][0].shape == got["pyedflib"][0].shape: worst = max(worst, float(np.abs(got["plain"][0] - got["pyedflib"][0]).max())); n_cmp += 1
            elif len(got) == 2: say(f"       shapes differ for {os.path.relpath(f, root)}: plain {got['plain'][0].shape}, pyedflib {got['pyedflib'][0].shape}")
        verdict("ok" if n_cmp and worst < 1e-3 else "CHECK", f"plain reader against pyedflib on {n_cmp} recordings: largest difference {worst:.2e} microvolts; refused by pyedflib: {refused} (those are read by the next reader in line)"); R["readers_compared"] = dict(n=n_cmp, largest_difference_uv=worst, refused=refused)
    if a.windows:
        say(f"\n6. The reader itself on every recording ({workers} processes)"); info = {}
        try: Dw = data.load_tuev(root, cfg, workers, info)
        except Exception as e: verdict("STOP", f"the reader failed: {type(e).__name__}: {e}"); return finish(out, R, t0)
        cen = data.census(dict(Dw, site=Dw["site"]), ALL_CLASSES); got = {c: cen["per_class"].get(c, {}).get("windows", 0) for c in MAPPED}; R["reader"] = {k: v for k, v in info.items()}; R["reader"]["census"] = cen
        say(f"   {info['recordings']} recordings in {info['patients']} patient folders; {info['windows']} windows from {info['recordings_with_windows']} recordings of {info['patients_with_windows']} patients")
        say(f"   read by: " + ", ".join(f"{k}: {v}" for k, v in info["readers"].items()) + f"; could not be read: {info['recordings_failed']}; without a .rec: {info['recordings_without_rec']}; without events: {info['recordings_without_events']}")
        for line in info["failures"][:8]: say("       " + line)
        for line in info["refused_by_a_reader"][:5]: say("       read by a later reader: " + line)
        say("       class     windows  patients     (planned in section 4)")
        for c in MAPPED: say(f"       {SHORT[c]:6s} {got[c]:9d} {cen['per_class'].get(c, {}).get('patients', 0):9d}     {n_cls[c]}")
        verdict("ok" if info["recordings_failed"] == 0 else ("STOP" if info["recordings_failed"] > 0.02 * info["recordings"] else "CHECK"), f"recordings the reader could not read: {info['recordings_failed']} of {info['recordings']}")
        same = all(abs(got[c] - n_cls[c]) <= max(2, 0.005 * n_cls[c]) for c in MAPPED)
        verdict("ok" if same else "CHECK", "windows read against windows planned from the headers: " + ", ".join(f"{SHORT[c]} {got[c]}/{n_cls[c]}" for c in MAPPED) + ("" if same else " (a difference means recordings whose samples could not be read, or a length that differs from the header)"))
        sp = info.get("window_spread_uv"); ref = None
        if a.cache and os.path.exists(os.path.join(os.path.expanduser(a.cache), "A_meta.json")): ref = json.load(open(os.path.join(os.path.expanduser(a.cache), "A_meta.json"))).get("scale")
        if sp:
            ratio = sp["median"] / ref if ref else None
            verdict("ok" if (ratio is None and 1 < sp["median"] < 200) or (ratio is not None and 0.2 < ratio < 5) else "CHECK",
                    f"spread of the windows (1.4826 x median absolute deviation, per recording): median {sp['median']:.1f} microvolts, 5th to 95th percentile {sp['low']:.1f} to {sp['high']:.1f}"
                    + (f"; hospital 1: {ref:.1f} (ratio {ratio:.2f}). The encoder threshold of both hospitals is set on hospital 1" if ref else "; give --cache to compare with hospital 1"))
        json.dump(cen, open(os.path.join(out, "tuev_census.json"), "w"), indent=1)
    return finish(out, R, t0)


def finish(out, R, t0):
    n = collections.Counter(l for l, _ in NOTES); R["verdicts"] = [dict(level=l, text=t) for l, t in NOTES]
    say(f"\n==== {n['ok']} ok, {n['CHECK']} to look at, {n['STOP']} that stop the run; {time.time() - t0:.0f} s; report in {os.path.join(out, 'tuev_dryrun.txt')}")
    for l, t in NOTES:
        if l != "ok": say(f"  [{l}] {t[:200]}")
    json.dump(R, open(os.path.join(out, "tuev_dryrun.json"), "w"), indent=1, default=str); return 2 if n["STOP"] else 0


if __name__ == "__main__": sys.exit(main())
