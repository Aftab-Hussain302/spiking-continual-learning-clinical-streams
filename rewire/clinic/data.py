"""Readers of the three public datasets and the cache format every later step uses.

A cache is one .npz with, for N samples:
  X        EEG: (N, 16, 2000) float16, bipolar montage, 200 Hz, filtered, 10-s windows (microvolts); spectra: (N, 6000) float32
  votes    (N, K) float32 label vectors: expert vote shares (hospital 1) or one-hot (elsewhere), over the class list `classes`
  n_votes  (N,) number of experts who voted (1 where the label is a single annotation)
  patient  (N,) integer patient (or case) identifier, unique across sites and the same in every run
  site     (N,) 1 = hospital 1 / laboratory A, 2 = hospital 2 / laboratory B, ...
  time     (N,) month index of acquisition, counted from January 2015 (spectra), or 0
  spectra only: year (folder of the release), day (days since 1970-01-01, -1 without a usable date), dated (the month is a real one)
The readers skip what they cannot read and count it: every reader fills an `info` dictionary that
scripts/prepare_clinic_data.py prints and saves beside the cache. Compare the census with the dataset papers before any run."""
import glob, hashlib, os, re, time
import numpy as np
from .config import EEG_CLASSES, ALL_CLASSES, TUEV_CODE, ELECTRODES, BIPOLAR, DRIAMS_PANEL

BASE_KEYS = ["X", "votes", "n_votes", "patient", "site", "time"]


def stable_id(*parts):
    """An identifier below 2**62 that is the same in every Python process (the built-in hash() of a string changes from run to run)."""
    return int.from_bytes(hashlib.blake2b("|".join(str(p) for p in parts).encode(), digest_size=8).digest(), "big") >> 2


def _unit(*parts):
    """A number in [0, 1) fixed by the arguments: a reproducible draw that needs no random state."""
    return (stable_id("u", *parts) % (1 << 53)) / float(1 << 53)


_ALIAS = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


def _norm(name):
    """'EEG FP1-REF', 'EEG T7-LE', 'Fp1' -> 'Fp1' (old 10-20 names)."""
    n = re.sub(r"^EEG\s*", "", name.strip(), flags=re.I); n = re.sub(r"-(REF|LE|AR|AVG)$", "", n, flags=re.I).strip().upper()
    n = _ALIAS.get(n, n); return {"FP1": "Fp1", "FP2": "Fp2", "FZ": "Fz", "CZ": "Cz", "PZ": "Pz"}.get(n, n)


def bipolar(sig, names):
    """Referential signals (channels, samples) -> the 16 derivations of the longitudinal bipolar montage."""
    idx = {_norm(n): i for i, n in enumerate(names)}; miss = [e for pair in BIPOLAR for e in pair if e not in idx]
    if miss: raise KeyError(f"electrodes missing for the bipolar montage: {sorted(set(miss))}")
    return np.stack([sig[idx[a]] - sig[idx[b]] for a, b in BIPOLAR])


def clean(x, fs_in, cfg):
    """Band-pass (zero-phase fourth-order Butterworth), notch, resample to cfg['fs']. x: (channels, samples)."""
    from scipy import signal
    x = np.nan_to_num(np.asarray(x, np.float64)); lo, hi = cfg["band"]
    sos = signal.butter(4, [lo, min(hi, 0.45 * fs_in)], btype="band", fs=fs_in, output="sos"); x = signal.sosfiltfilt(sos, x, axis=-1)
    if cfg.get("notch") and cfg["notch"] < 0.5 * fs_in:
        b, a = signal.iirnotch(cfg["notch"], 30.0, fs_in); x = signal.filtfilt(b, a, x, axis=-1)
    if int(fs_in) != int(cfg["fs"]): x = signal.resample_poly(x, int(cfg["fs"]), int(round(fs_in)), axis=-1)
    return x


# ------------------------------------------------------------------------------------------------ hospital 1 (HMS, Kaggle layout)
def _hms_recording(args):
    """One recording -> (windows, note). A window is dropped when the recording ends before it does (short) or when the
    recording has missing samples inside it (gap); a recording that cannot be read is skipped and named in the note."""
    path, rows, cfg = args; name = os.path.basename(path)
    if not os.path.exists(path): return [], ("missing", name, len(rows))
    try:
        import pandas as pd
        raw = pd.read_parquet(path, columns=ELECTRODES).to_numpy(np.float32).T; gap = ~np.isfinite(raw).all(0)
        sig = clean(bipolar(raw, ELECTRODES), 200, cfg)
    except Exception as e: return [], ("failed", name, (type(e).__name__ + ": " + " ".join(str(e).split()))[:160])
    L = cfg["fs"] * cfg["window_s"]; out, short, gaps = [], 0, 0
    for off, votes, pid in rows:                                           # a 50-s segment starts at `off`; experts scored its central 10 s
        a = int(round((off + 20.0) * cfg["fs"]))
        if a + L > sig.shape[1]: short += 1; continue
        if gap[a:a + L].mean() > cfg.get("max_gap", 0.0): gaps += 1; continue
        out.append((sig[:, a:a + L].astype(np.float16), votes, pid))
    return out, ("ok", short, gaps)


def hms_jobs(root, cfg):
    """One job per recording: its file, and its annotated segments thinned to non-overlapping central windows."""
    import pandas as pd
    t = pd.read_csv(os.path.join(root, "train.csv")); vc = [f"{c}_vote" for c in EEG_CLASSES]; jobs = []
    for eid, g in t.sort_values(["eeg_id", "eeg_label_offset_seconds"], kind="stable").groupby("eeg_id", sort=True):
        off = g["eeg_label_offset_seconds"].to_numpy(float); V = g[vc].to_numpy(np.float32); pid = g["patient_id"].to_numpy(np.int64); keep, last = [], -1e9
        for i in range(len(off)):
            if off[i] - last >= cfg["window_s"]: keep.append((float(off[i]), V[i], int(pid[i]))); last = off[i]
        jobs.append((os.path.join(root, "train_eegs", f"{eid}.parquet"), keep, cfg))
    return jobs, int(len(t))


def load_hms(root, cfg, workers=1, info=None):
    jobs, n_rows = hms_jobs(root, cfg); res = _run_plain(_hms_recording, jobs, workers, "HMS recordings"); out = [o for part, _ in res for o in part]
    rep = dict(rows_in_train_csv=n_rows, recordings=len(jobs), segments_after_thinning=sum(len(j[1]) for j in jobs), windows=len(out), recordings_missing=0, recordings_failed=0,
               windows_past_the_end=0, windows_with_missing_samples=0, failures=[])
    for _, note in res:
        if note[0] == "ok": rep["windows_past_the_end"] += note[1]; rep["windows_with_missing_samples"] += note[2]
        else:
            rep["recordings_" + note[0]] += 1
            if len(rep["failures"]) < 20: rep["failures"].append(f"{note[1]}: {note[2]}")
    if info is not None: info.update(rep)
    if not out: raise RuntimeError(f"no window could be read from {root}: {rep}")
    X = np.stack([o[0] for o in out]); V = np.stack([o[1] for o in out]); n = V.sum(1)
    K = len(ALL_CLASSES); votes = np.zeros((len(V), K), np.float32); votes[:, :V.shape[1]] = V / np.maximum(n[:, None], 1)
    return dict(X=X, votes=votes, n_votes=n.astype(np.int32), patient=np.array([o[2] for o in out], np.int64), site=np.ones(len(X), np.int8), time=np.zeros(len(X), np.int32))


# ------------------------------------------------------------------------------------------------ hospital 2 (TUH EEG Events)
TUEV_NAMES = {1: "spsw", 2: "gped", 3: "pled", 4: "eyem", 5: "artf", 6: "bckg"}             # the label codes of the release
_TO_UV = {"uv": 1.0, "µv": 1.0, "μv": 1.0, "mv": 1e3, "v": 1e6, "nv": 1e-3}       # physical dimension of an EDF signal -> microvolts
TUEV_LABEL = "centre"                                                       # how a window of hospital 2 gets its class (see tuev_plan); a setting of the reader, recorded in B_reader.json, not of the learners
TUEV_RULES = ("centre", "window", "pattern")


def edf_header(path):
    """The header of a plain EDF file, read with numpy only: per signal its label, physical dimension, scaling and samples per
    record; the number and duration of the data records. Raises on a discontinuous EDF+ file (EDF+D)."""
    with open(path, "rb") as f:
        h = f.read(256)
        if len(h) < 256: raise ValueError("shorter than an EDF header")
        t = lambda a, b: h[a:b].decode("latin-1").strip(); ns = int(t(252, 256)); n_rec = int(t(236, 244)); dur = float(t(244, 252)); hb = int(t(184, 192)); kind = t(192, 236); sh = f.read(256 * ns)
    if len(sh) < 256 * ns: raise ValueError("signal headers are cut short")
    if kind.startswith("EDF+D"): raise ValueError("discontinuous EDF+ file")
    col = lambda off, w: [sh[off * ns + i * w: off * ns + (i + 1) * w].decode("latin-1").strip() for i in range(ns)]
    num = lambda off: np.array([float(v) for v in col(off, 8)])
    H = dict(labels=col(0, 16), dimension=col(96, 8), pmin=num(104), pmax=num(112), dmin=num(120), dmax=num(128), n=np.array([int(float(v)) for v in col(216, 8)]), record_s=dur, header_bytes=hb, kind=kind or "EDF")
    per = int(H["n"].sum())
    if n_rec < 0 and per: n_rec = (os.path.getsize(path) - hb) // (2 * per)      # the count was never written: take it from the file size
    H["records"] = int(n_rec); H["fs"] = H["n"] / dur if dur > 0 else H["n"].astype(float); return H


def _edf_pick(labels, fs):
    """The EEG channels of a recording: the electrodes of the montage, at the highest sampling rate found among them."""
    eeg = [i for i, n in enumerate(labels) if _norm(n) in ELECTRODES]; top = max([fs[i] for i in eeg], default=0); return [i for i in eeg if fs[i] == top], float(top)


def _plain_edf(path):
    """A plain EDF file read with numpy only (16-bit samples, continuous records): the fallback for files that a stricter
    library refuses. Returns (signals in microvolts, names, sampling rate, dimensions as written)."""
    H = edf_header(path); keep, fs = _edf_pick(H["labels"], list(H["fs"]))
    if not keep: raise KeyError("no electrode of the montage among the signals: " + ", ".join(H["labels"][:8]))
    per = int(H["n"].sum()); raw = np.fromfile(path, dtype="<i2", offset=H["header_bytes"], count=H["records"] * per); n_rec = len(raw) // per; raw = raw[:n_rec * per].reshape(n_rec, per)
    start = np.r_[0, np.cumsum(H["n"])]; out = []
    for i in keep:
        d = raw[:, start[i]:start[i + 1]].reshape(-1).astype(np.float64); span = H["dmax"][i] - H["dmin"][i]
        if span == 0: raise ValueError(f"signal {H['labels'][i]}: digital minimum equals digital maximum")
        out.append(((d - H["dmin"][i]) * (H["pmax"][i] - H["pmin"][i]) / span + H["pmin"][i]) * _TO_UV.get(H["dimension"][i].lower(), 1.0))
    return np.stack(out), [H["labels"][i] for i in keep], fs, sorted({H["dimension"][i] for i in keep})


def read_edf(path, note=None):
    """(signals (channels, samples) in microvolts, channel names, sampling rate) of one EDF file; EEG channels only.
    Three readers are tried in turn: pyedflib, MNE, and a plain reader in numpy for files that the libraries refuse (headers
    of clinical exports are not always strictly conformant). `note`, a dictionary, receives the reader used and the physical
    dimensions as the file writes them."""
    tried = []
    try:
        import pyedflib
        with pyedflib.EdfReader(path) as f:
            names = f.getSignalLabels(); fs = [float(v) for v in f.getSampleFrequencies()]; keep, top = _edf_pick(names, fs)
            if not keep: raise KeyError("no electrode of the montage among the signals: " + ", ".join(names[:8]))
            dim = [f.getPhysicalDimension(i).strip() for i in keep]; sig = np.stack([f.readSignal(i) * _TO_UV.get(d.lower(), 1.0) for i, d in zip(keep, dim)])
        if note is not None: note.update(reader="pyedflib", dimension=sorted(set(dim)))
        return sig, [names[i] for i in keep], top
    except ImportError: tried.append("pyedflib: not installed")
    except KeyError: raise
    except Exception as e: tried.append("pyedflib: " + (type(e).__name__ + ": " + " ".join(str(e).split()))[:120])
    try:
        import mne
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR"); keep = [n for n in raw.ch_names if _norm(n) in ELECTRODES]
        if not keep: raise KeyError("no electrode of the montage among the signals: " + ", ".join(raw.ch_names[:8]))
        if note is not None: note.update(reader="mne", dimension=["V (converted)"], refused_by=tried)
        return raw.get_data(picks=keep) * 1e6, keep, float(raw.info["sfreq"])
    except ImportError: tried.append("mne: not installed")
    except KeyError: raise
    except Exception as e: tried.append("mne: " + (type(e).__name__ + ": " + " ".join(str(e).split()))[:120])
    try: sig, names, fs, dim = _plain_edf(path)
    except KeyError: raise
    except Exception as e: raise OSError("; ".join(tried + ["plain reader: " + type(e).__name__ + ": " + " ".join(str(e).split())[:120]]))
    if note is not None: note.update(reader="plain", dimension=dim, refused_by=tried)
    return sig, names, fs


def tuev_events(rec):
    """The annotations of one recording, from its .rec file: rows (channel, start in s, stop in s, label code 1 to 6), and
    the number of lines that could not be read as such a row (a label may be written as its code or as its name)."""
    ev, bad = [], 0; code_of = {v: k for k, v in TUEV_NAMES.items()}
    with open(rec, encoding="latin-1") as f:
        for line in f:
            p = [q for q in re.split(r"[,\s]+", line.strip()) if q]
            if not p or p[0][:1] in "#%": continue
            try:
                lab = p[3].lower(); code = code_of[lab] if lab in code_of else int(float(lab)); a, b = float(p[1]), float(p[2])
                if not (np.isfinite(a) and np.isfinite(b)): raise ValueError
                ev.append((int(float(p[0])), a, b, code))
            except (IndexError, ValueError): bad += 1
    return ev, bad


def _seconds_of(a, b):
    """The whole seconds an annotation stands for: the second that holds its midpoint (annotations are one second long);
    a longer annotation stands for every second whose midpoint it covers."""
    if b - a <= 1.5: return [int((a + b) / 2)]
    return list(range(int(np.ceil(a - 0.5)), int(np.ceil(b - 0.5))))


def tuev_plan(ev, n_out, cfg):
    """The windows one recording gives, decided from its annotations and its length alone (n_out samples at cfg['fs']).
    Returns (windows, lost, seconds): windows = [(central second, class)]; lost[reason][class] = annotated seconds that did
    not become the centre of a window; seconds[raw class] = annotated seconds per class of the release, channels merged.

    A window is centred on an annotated second, and windows of one recording do not overlap. cfg['tuev_label'] (when the
    key is absent: TUEV_LABEL of this file) says how it gets its class:
      'centre' (default)  the class of the central second (a pattern, if any channel carries one there, otherwise 'other');
                          left out when two different patterns are annotated within one second either side of the centre;
      'window'            the pattern annotated anywhere in the seconds that lie fully inside the window, otherwise 'other';
                          left out when two different patterns fall into the window, or a pattern touches only its first or
                          last half second;
      'pattern'           windows are centred on the seconds that carry a pattern first (in order of time), then on the
                          other annotated seconds whose window holds no pattern at all: a pattern window has its pattern
                          at the centre, an 'other' window is free of annotated patterns. Left out: a pattern second whose
                          window holds a second, different pattern.
    Under 'centre' and 'window' the seconds are taken in order of time whatever they carry, so a rare pattern (an isolated
    spike between seconds of background) often falls between two windows; 'pattern' gives it its own window."""
    W = int(cfg["window_s"]); L = int(cfg["fs"]) * W; rule = cfg.get("tuev_label", TUEV_LABEL); by_sec, raw = {}, {}
    if rule not in TUEV_RULES: raise ValueError(f"tuev_label must be one of {TUEV_RULES}, not {rule!r}")
    lost = {k: {} for k in ("unknown_code", "two_patterns", "pattern_at_the_rim", "pattern_in_the_window", "closer_than_a_window", "window_past_the_recording")}
    count = lambda reason, c: lost[reason].__setitem__(c, lost[reason].get(c, 0) + 1)
    for _, a, b, code in ev:
        if int(code) not in TUEV_CODE: count("unknown_code", str(code)); continue
        for s in _seconds_of(a, b): by_sec.setdefault(s, set()).add(TUEV_CODE[int(code)]); raw.setdefault(s, set()).add(TUEV_NAMES[int(code)])
    seconds = {}
    for names in raw.values():
        for n in names: seconds[n] = seconds.get(n, 0) + 1
    pat = lambda secs: set().union(*[by_sec.get(s, set()) for s in secs]) - {"other"}
    if rule == "pattern":
        out = []; fits = lambda sec: 0 <= int((sec + 0.5 - W / 2) * cfg["fs"]) and int((sec + 0.5 - W / 2) * cfg["fs"]) + L <= n_out; free = lambda sec: all(abs(sec - s0) >= W for s0, _ in out)
        inside = lambda sec: pat(range(sec - W // 2, sec + W // 2 + 1))            # every pattern annotated in a second the window touches
        for sec in sorted(by_sec):                                                 # first the seconds that carry a pattern
            own = by_sec[sec] - {"other"}
            if not own: continue
            name = next(iter(own)) if len(own) == 1 else "two patterns"
            if len(inside(sec)) > 1: count("two_patterns", name); continue
            if not free(sec): count("closer_than_a_window", name); continue
            if not fits(sec): count("window_past_the_recording", name); continue
            out.append((sec, name))
        for sec in sorted(by_sec):                                                 # then the seconds without one, where no pattern lies in the window
            if by_sec[sec] - {"other"}: continue
            if inside(sec): count("pattern_in_the_window", "other"); continue
            if not free(sec): count("closer_than_a_window", "other"); continue
            if not fits(sec): count("window_past_the_recording", "other"); continue
            out.append((sec, "other"))
        return sorted(out), {k: v for k, v in lost.items() if v}, seconds
    out, used = [], -1e9
    for sec in sorted(by_sec):
        own = by_sec[sec] - {"other"} or {"other"}; name = next(iter(own)) if len(own) == 1 else "two patterns"
        if rule == "centre":
            if len(pat((sec - 1, sec, sec + 1))) > 1 or len(own) > 1: count("two_patterns", name); continue
            label = name
        else:
            full = pat(range(sec - W // 2 + 1, sec + W // 2)); rim = pat((sec - W // 2, sec + W // 2))
            if len(full | rim) > 1: count("two_patterns", name); continue
            if rim and not full: count("pattern_at_the_rim", name); continue
            label = next(iter(full)) if full else "other"
        if sec - used < W: count("closer_than_a_window", name); continue
        a = int((sec + 0.5 - W / 2) * cfg["fs"])
        if a < 0 or a + L > n_out: count("window_past_the_recording", name); continue
        out.append((sec, label)); used = sec
    return out, {k: v for k, v in lost.items() if v}, seconds


def _tuev_file(args):
    try: return _tuev_windows(args)
    except Exception as e: return [], ("failed", args[0], (type(e).__name__ + ": " + " ".join(str(e).split()))[:200])


def _tuev_windows(args):
    path, pid, cfg = args; rec = path[:-4] + ".rec"
    if not os.path.exists(rec): return [], ("no_rec", path, "no .rec file beside the recording")
    ev, bad = tuev_events(rec)                                             # channel, start (s), stop (s), label code
    if not ev: return [], ("no_events", path, f"no annotation could be read from the .rec file ({bad} lines)")
    note = {}; sig, names, fs = read_edf(path, note); x = clean(bipolar(sig, names), fs, cfg); L = cfg["fs"] * cfg["window_s"]
    plan, lost, seconds = tuev_plan(ev, x.shape[1], cfg); out = []
    for sec, c in plan:
        a = int((sec + 0.5 - cfg["window_s"] / 2) * cfg["fs"]); v = np.zeros(len(ALL_CLASSES), np.float32); v[ALL_CLASSES.index(c)] = 1; out.append((x[:, a:a + L].astype(np.float16), v, pid))
    w = np.concatenate([o[0].astype(np.float32).ravel()[::7] for o in out]) if out else np.zeros(0, np.float32)
    note.update(fs=float(fs), seconds=seconds, lost=lost, bad_lines=bad, events=len(ev), duration_s=round(x.shape[1] / cfg["fs"], 1), windows=[c for _, c in plan],
                spread_uv=float(1.4826 * np.median(np.abs(w - np.median(w)))) if len(w) else None)
    return out, ("ok", note)


def tuev_files(root):
    """The recordings of the release under <root>/edf, sorted, each with its patient key: a patient is a folder
    (edf/train/<patient code>/..., edf/eval/<index>/...)."""
    files = sorted(glob.glob(os.path.join(root, "edf", "**", "*.edf"), recursive=True)); return [(f, os.path.relpath(os.path.dirname(f), root)) for f in files]


def _add(total, part):
    for k, v in part.items():
        if isinstance(v, dict): _add(total.setdefault(k, {}), v)
        else: total[k] = total.get(k, 0) + v


def load_tuev(root, cfg, workers=1, info=None):
    listed = tuev_files(root); ids = {}
    jobs = [(f, ids.setdefault(key, 10_000_000 + len(ids)), cfg) for f, key in listed]     # a patient is a folder
    res = _run_plain(_tuev_file, jobs, workers, "TUEV recordings"); out = [o for part, _ in res for o in part]; bad = [n for _, n in res if n[0] != "ok"]; ok = [n[1] for _, n in res if n[0] == "ok"]
    part_of = lambda key: (key.replace(os.sep, "/").split("/") + ["edf"])[1] if len(key.replace(os.sep, "/").split("/")) >= 3 else "edf"
    rep = dict(recordings=len(listed), patients=len(ids), windows=len(out), recordings_failed=sum(n[0] == "failed" for n in bad), recordings_without_rec=sum(n[0] == "no_rec" for n in bad),
               recordings_without_events=sum(n[0] == "no_events" for n in bad), failures=[], label_rule=cfg.get("tuev_label", TUEV_LABEL),
               recordings_by_partition={}, patients_by_partition={}, recordings_with_windows=sum(bool(part) for part, _ in res), patients_with_windows=len({o[2] for o in out}),
               events=int(sum(n["events"] for n in ok)), unreadable_lines=int(sum(n["bad_lines"] for n in ok)), annotated_seconds={}, seconds_left_out={}, readers={}, sampling_rates={}, dimensions={}, windows_by_class={})
    for f, key in listed: rep["recordings_by_partition"][part_of(key)] = rep["recordings_by_partition"].get(part_of(key), 0) + 1
    for key in ids: rep["patients_by_partition"][part_of(key)] = rep["patients_by_partition"].get(part_of(key), 0) + 1
    for n in ok:
        _add(rep["annotated_seconds"], n["seconds"]); _add(rep["seconds_left_out"], n["lost"]); _add(rep["readers"], {n["reader"]: 1}); _add(rep["sampling_rates"], {f"{n['fs']:g}": 1})
        _add(rep["dimensions"], {", ".join(n["dimension"]) or "none written": 1}); _add(rep["windows_by_class"], {c: n["windows"].count(c) for c in set(n["windows"])})
    sp = [n["spread_uv"] for n in ok if n["spread_uv"]]; rep["window_spread_uv"] = dict(median=float(np.median(sp)), low=float(np.percentile(sp, 5)), high=float(np.percentile(sp, 95))) if sp else None
    rel = lambda p: os.path.relpath(p, root) if os.path.isabs(p) or not p.startswith("..") else os.path.relpath(os.path.abspath(p), root)
    rep["failures"] = [f"{rel(n[1])}: {n[2]}" for n in bad[:20]]
    rep["refused_by_a_reader"] = [f"{rel(j[0])}: {'; '.join(n['refused_by'])}" for j, (_, t) in zip(jobs, res) if t[0] == "ok" for n in [t[1]] if n.get("refused_by")][:20]
    if info is not None: info.update(rep)
    if not out: raise RuntimeError(f"no window could be read from {root} ({len(listed)} EDF files found under edf/, {len(bad)} without windows" + (f", first: {rep['failures'][0]}" if bad else "") + ")")
    return dict(X=np.stack([o[0] for o in out]), votes=np.stack([o[1] for o in out]), n_votes=np.ones(len(out), np.int32), patient=np.array([o[2] for o in out], np.int64),
                site=np.full(len(out), 2, np.int8), time=np.zeros(len(out), np.int32))


# ------------------------------------------------------------------------------------------------ calendar time (DRIAMS)
_DATE_FORMATS = ("ISO8601", "%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%d.%m.%Y", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y", "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M", "%d-%m-%Y",
                 "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y", "%Y%m%d", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d", "%Y.%m.%d", "%d.%m.%y %H:%M:%S", "%d.%m.%y %H:%M", "%d.%m.%y",
                 "%d/%m/%y", "%d-%b-%Y", "%d %b %Y", "%b %d %Y", "%b %d, %Y")
_DATE_LAST_RESORT = ("mixed, day first", "mixed, month first")           # pandas reads value by value; used only for what no fixed format reads
_EPOCH_2015 = (2015 - 1970) * 12


def written_like(col, k=3, sample=5000):
    """How the values of a column are written: every digit becomes 9 and every letter a, and the most frequent shapes are returned."""
    import collections
    c = collections.Counter(re.sub(r"[A-Za-z]", "a", re.sub(r"\d", "9", str(v))) for v in col.dropna().head(sample)); return ", ".join(f"{p} ({n})" for p, n in c.most_common(k))


def _dates(s, fmt):
    import pandas as pd, warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if fmt.startswith("mixed"): d = pd.to_datetime(s, format="mixed", dayfirst=fmt.endswith("day first"), errors="coerce", utc=True)
            else: d = pd.to_datetime(s, format=fmt, errors="coerce", utc=True)
        return d.dt.tz_localize(None)
    except Exception: return None


def parse_days(col, year):
    """Acquisition dates as a release writes them -> (days since 1970-01-01, -1 where there is no usable date; the formats that fitted).
    Every fixed format is tried on the whole column and the one that reads most values into the folder's year (one year either
    side allowed) is taken; among equals the earlier in the list. A day-first date read month-first fails on every day after
    the 12th, so the right order has the higher count. Values it could not read go through the same choice again, so a column
    written in two ways is read in both. What no fixed format reads is left to pandas value by value, as a last resort."""
    s = col.astype("string").str.strip(); year = int(year); days = np.full(len(s), -1, np.int64); used = []
    left = (s.notna() & (s != "")).to_numpy(dtype=bool, na_value=False)
    for formats in (_DATE_FORMATS, _DATE_LAST_RESORT):
        while left.any() and len(used) < 4:
            best = (0, None, None, None); sub = s[left]
            for fmt in formats:
                d = _dates(sub, fmt)
                if d is None: continue
                ok = ((d.dt.year >= year - 1) & (d.dt.year <= year + 1)).to_numpy(dtype=bool, na_value=False); n = int(ok.sum())
                if n > best[0]: best = (n, fmt, d, ok)
            n, fmt, d, ok = best
            if fmt is None: break
            idx = np.where(left)[0][ok]; days[idx] = d.to_numpy().astype("datetime64[D]").astype(np.int64)[ok]; left[idx] = False; used.append(fmt)
    return days, (" + ".join(used) if used else None)


def calendar_time(site, year, day, key):
    """Month index (months since January 2015) of every spectrum, and whether it comes from a date.
    Dated spectra: the month of the date. Spectra without a date keep the order of the years, which the folders give, and get
    a month inside their year by a fixed draw from the spectrum's code: among the months of the dated spectra of the same
    laboratory and year, in proportion to their numbers, or among twelve equal blocks where the year has no date at all."""
    site, year, day = np.asarray(site), np.asarray(year, np.int64), np.asarray(day, np.int64); dated = day >= 0
    month = np.where(dated, day.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64) - _EPOCH_2015, 0)
    for s in np.unique(site):
        for y in np.unique(year[site == s]):
            g = np.where((site == s) & (year == y))[0]; un = g[~dated[g]]
            if not len(un): continue
            u = np.array([_unit(key[i]) for i in un]); have = month[g[dated[g]]]
            if len(have):
                ms, cnt = np.unique(have, return_counts=True); month[un] = ms[np.minimum(np.searchsorted(np.cumsum(cnt) / cnt.sum(), u, side="right"), len(ms) - 1)]
            else: month[un] = (y - 2015) * 12 + np.minimum((u * 12).astype(np.int64), 11)
    return month.astype(np.int32), dated


def driams_index(root, panel=DRIAMS_PANEL, sites="ABCD"):
    """The tables of the release -> one entry per panel spectrum (path, class, case, laboratory, year, day, code) and a
    report per laboratory and year. A spectrum listed twice counts once; one listed with two different labels is left out.
    Classes are species x phenotype pairs of the panel: 2j = resistant or intermediate, 2j + 1 = susceptible."""
    import pandas as pd
    rows, rep = [], {}; col = lambda t, c: t[c].to_numpy(dtype=object, na_value=None)
    for si, name in enumerate(sites, 1):
        for csv in sorted(glob.glob(os.path.join(root, f"DRIAMS-{name}", "id", "*", "*_clean.csv"))):
            year = os.path.basename(os.path.dirname(csv)); t = pd.read_csv(csv, low_memory=False, dtype=str); r = dict(rows=int(len(t)), case_id="case_no" if "case_no" in t else "code (one case per spectrum)")
            if "code" not in t or "species" not in t: r["skipped"] = "no code or species column"; rep[f"{name} {year}"] = r; continue
            day, fmt = parse_days(t["acquisition_date"], year) if "acquisition_date" in t else (np.full(len(t), -1, np.int64), None); r["date_format"] = fmt or ("none fits" if "acquisition_date" in t else "no acquisition_date column")
            r["descriptive_columns"] = [c for c in t.columns if c[:1].islower()][:25]; r["dates_filled"] = int(t["acquisition_date"].notna().sum()) if "acquisition_date" in t else 0
            r["dates_written_like"] = written_like(t["acquisition_date"]) if "acquisition_date" in t else ""; r["dates_read_in_table"] = int((day >= 0).sum())
            code, species = col(t, "code"), col(t, "species"); case = col(t, "case_no") if "case_no" in t else code; taken, clash, other = {}, set(), {}; r.update(duplicate_rows=0, absent_columns=[], per_pair={})
            for j, (sp, drug) in enumerate(panel):
                if drug not in t: r["absent_columns"].append(drug); continue
                val = col(t, drug); n_s = n_r = 0
                for i in np.where(species == sp)[0]:
                    v = (val[i] or "").strip(); c = code[i]
                    if c is None or v in ("", "-"): continue
                    if v not in ("R", "I", "S"): other[v] = other.get(v, 0) + 1; continue
                    k = 2 * j + (v == "S")
                    if c in taken:
                        if taken[c][0] != k: clash.add(c)
                        else: r["duplicate_rows"] += 1
                        continue
                    taken[c] = (k, i); n_s += v == "S"; n_r += v != "S"
                r["per_pair"][f"{sp} | {drug}"] = dict(susceptible=int(n_s), resistant_or_intermediate=int(n_r))
            keep = [(c, k, i) for c, (k, i) in taken.items() if c not in clash]; r.update(conflicting_labels=len(clash), other_label_values=other, panel_spectra=len(keep), dated=int(sum(day[i] >= 0 for _, _, i in keep)))
            for c, k, i in keep:
                rows.append(dict(path=os.path.join(root, f"DRIAMS-{name}", "binned_6000", year, c + ".txt"), cls=k, patient=stable_id(name, case[i] if case[i] is not None else c), site=si, year=int(year), day=int(day[i]), key=f"{name}/{year}/{c}"))
            rep[f"{name} {year}"] = r
    return rows, rep


def _driams_spectrum(path):
    try:
        v = np.loadtxt(path, skiprows=1, usecols=1, dtype=np.float32); return v if v.shape == (6000,) and np.isfinite(v).all() and v.sum() > 0 else None
    except Exception: return None


def load_driams(root, cfg, workers=1, info=None):
    """Binned spectra of the panel, each scaled to unit total intensity; classes are the species x phenotype pairs of DRIAMS_PANEL."""
    rows, rep = driams_index(root); classes = [f"{s} | {d} | {r}" for s, d in DRIAMS_PANEL for r in ("R", "S")]
    if not rows: raise RuntimeError(f"no panel spectrum is listed under {root}: expected DRIAMS-A ... DRIAMS-D, each with id/<year>/<year>_clean.csv; found {rep}")
    spec = _run_plain(_driams_spectrum, [r["path"] for r in rows], workers, "DRIAMS spectra"); ok = [i for i, s in enumerate(spec) if s is not None]; bad = [rows[i]["path"] for i, s in enumerate(spec) if s is None]
    if info is not None: info.update(tables=rep, spectra_listed=len(rows), spectra_read=len(ok), spectra_unreadable=len(bad), unreadable_examples=bad[:10])
    if not ok: raise RuntimeError(f"none of the {len(rows)} listed spectra could be read; first path tried: {rows[0]['path']}")
    R = [rows[i] for i in ok]; X = np.stack([spec[i] for i in ok]); X = X / X.sum(1, keepdims=True); site = np.array([r["site"] for r in R], np.int8); year = np.array([r["year"] for r in R], np.int16)
    day = np.array([r["day"] for r in R], np.int32); month, dated = calendar_time(site, year, day, [r["key"] for r in R])
    return dict(X=X.astype(np.float32), votes=np.eye(len(classes), dtype=np.float32)[np.array([r["cls"] for r in R])], n_votes=np.ones(len(R), np.int32), patient=np.array([r["patient"] for r in R], np.int64),
                site=site, time=month, classes=np.array(classes), year=year, day=day, dated=dated)


def calendar_table(D):
    """Spectra per laboratory and month, with the number that carry a date: the order stream C is built from."""
    out = {}
    for s in np.unique(D["site"]):
        m = D["site"] == s; months = {}
        for t in np.unique(D["time"][m]):
            g = m & (D["time"] == t); months[f"{2015 + int(t) // 12}-{int(t) % 12 + 1:02d}"] = [int(g.sum()), int(D["dated"][g].sum()) if "dated" in D else int(g.sum())]
        out["ABCD"[int(s) - 1] if 1 <= int(s) <= 4 else str(int(s))] = dict(spectra=int(m.sum()), dated=int(D["dated"][m].sum()) if "dated" in D else int(m.sum()), cases=int(len(np.unique(D["patient"][m]))), months=months)
    return out


def _run_plain(fn, jobs, workers, label=None):
    """fn over jobs, in order, on `workers` processes; with a label it reports progress about once every ten seconds."""
    n = len(jobs); t0 = last = time.time(); out = []
    def tell(i, force=False):
        nonlocal last
        if label and (force or time.time() - last >= 10): last = time.time(); el = last - t0; print(f"  {label}: {i} of {n} in {el:.0f} s" + (f", about {el / i * (n - i):.0f} s left" if 0 < i < n else ""), flush=True)
    if workers <= 1:
        for i, j in enumerate(jobs): out.append(fn(j)); tell(i + 1)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            for i, o in enumerate(ex.map(fn, jobs, chunksize=max(1, min(16, n // (8 * workers) or 1)))): out.append(o); tell(i + 1)
    tell(n, True); return out


# ------------------------------------------------------------------------------------------------ cache
def concat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in BASE_KEYS}


def save_cache(path, D):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); tmp = path + ".tmp.npz"; np.savez(tmp, **D); os.replace(tmp, path)


def load_cache(path, skip=()):
    """The cache as a dictionary with the majority label `y` and the no-majority mask `tie` added. `skip` names arrays that are
    not read from the file: a worker that takes its inputs from the events file passes skip=("X",) and saves the time."""
    z = np.load(path, allow_pickle=False); D = {k: z[k] for k in z.files if k not in skip}; D["y"] = D["votes"].argmax(1).astype(np.int64)
    D["tie"] = (D["votes"] == D["votes"].max(1, keepdims=True)).sum(1) > 1    # no majority: excluded from hard-label runs
    return D


def census(D, classes):
    """Patients and windows per class and the distribution of expert votes: compare with the dataset papers before any run."""
    y = D["votes"].argmax(1); tie = (D["votes"] == D["votes"].max(1, keepdims=True)).sum(1) > 1
    out = {"windows": int(len(y)), "patients": int(len(np.unique(D["patient"]))), "windows_without_majority": int(tie.sum()), "per_class": {}}
    for k, c in enumerate(classes):
        m = y == k
        if m.any(): out["per_class"][c] = dict(windows=int(m.sum()), patients=int(len(np.unique(D["patient"][m]))), windows_10_votes=int((m & (D["n_votes"] >= 10)).sum()),
                                               by_site={int(s): int((m & (D["site"] == s)).sum()) for s in np.unique(D["site"][m])})
    out["by_site"] = {int(s): int((D["site"] == s).sum()) for s in np.unique(D["site"])}; out["patients_by_site"] = {int(s): int(len(np.unique(D["patient"][D["site"] == s]))) for s in np.unique(D["site"])}
    edges = [(1, 2), (3, 4), (5, 7), (8, 9), (10, 14), (15, 19), (20, 28)]
    out["votes"] = {f"{a}-{b}": round(100 * float(((D["n_votes"] >= a) & (D["n_votes"] <= b)).mean()), 1) for a, b in edges}
    return out


# ------------------------------------------------------------------------------------------------ synthetic stand-in (tests, smoke runs)
def synthetic_eeg(n_patients=60, per_patient=14, site=1, seed=0, classes=EEG_CLASSES, pid0=0, fs=200, secs=10):
    """Schematic 16-channel windows with class-dependent rhythms and noisy expert votes. A pipeline test, never a result."""
    rng = np.random.default_rng(seed); t = np.arange(fs * secs) / fs; X, V, NV, P = [], [], [], []
    for p in range(n_patients):
        fav = rng.choice(len(classes), 3, replace=False); gain = rng.uniform(0.7, 1.3)
        for _ in range(per_patient):
            c = classes[int(rng.choice(fav))]; k = ALL_CLASSES.index(c); x = rng.standard_normal((16, len(t) + 15)); x = 1.2 * np.cumsum(x, 1)[:, 15:] - 1.2 * np.cumsum(x, 1)[:, :-15]; x = x / 4.0   # band-limited noise
            lat = np.r_[np.ones(4), 0.15 * np.ones(4), np.ones(4), 0.15 * np.ones(4)][:, None]
            pulses = lambda r: sum(np.exp(-((t - t0) / 0.04) ** 2) for t0 in np.arange(rng.uniform(0, 0.5), secs, 1 / r))
            if c == "seizure": x += gain * 1.4 * np.sin(2 * np.pi * (3 * t + 0.25 * t ** 2))
            elif c == "lpd": x += gain * 2.4 * lat * pulses(1.0)
            elif c == "gpd": x += gain * 2.4 * pulses(1.4)
            elif c == "lrda": x += gain * 1.5 * lat * np.sin(2 * np.pi * 2.0 * t)
            elif c == "grda": x += gain * 1.5 * np.sin(2 * np.pi * 1.7 * t)
            elif c == "spsw": x += gain * 3.0 * np.exp(-((t - rng.uniform(3, 7)) / 0.03) ** 2) * lat
            nv = int(rng.choice([1, 2, 3, 4, 12, 16, 22])) if site == 1 else 1; v = np.zeros(len(ALL_CLASSES), np.float32)
            wrong = [j for j in range(len(classes)) if classes[j] != c]; draws = [k if rng.random() < 0.8 else ALL_CLASSES.index(classes[int(rng.choice(wrong))]) for _ in range(nv)]
            for d in draws: v[d] += 1
            X.append(x.astype(np.float16)); V.append(v / nv); NV.append(nv); P.append(pid0 + p)
    n = len(X); return dict(X=np.stack(X), votes=np.stack(V), n_votes=np.array(NV, np.int32), patient=np.array(P, np.int64), site=np.full(n, site, np.int8), time=np.zeros(n, np.int32))


def synthetic_spectra(n=2400, n_classes=6, months=30, seed=0, d=6000):
    rng = np.random.default_rng(seed); proto = rng.gamma(0.3, 1.0, (n_classes, d)); drift = rng.normal(0, 0.02, (months, d)).cumsum(0)
    y = rng.integers(0, n_classes, n); time = np.sort(rng.integers(0, months, n)); site = np.where(time < months - 9, 1, 2 + (time - (months - 9)) // 3).astype(np.int8)
    X = np.abs(proto[y] * np.exp(drift[time]) + rng.gamma(0.3, 0.6, (n, d))); X = X / X.sum(1, keepdims=True)
    return dict(X=X.astype(np.float32), votes=np.eye(n_classes, dtype=np.float32)[y], n_votes=np.ones(n, np.int32), patient=np.arange(n, dtype=np.int64) // 2 + 5_000_000, site=site, time=time.astype(np.int32),
                classes=np.array([f"class {i}" for i in range(n_classes)]))
