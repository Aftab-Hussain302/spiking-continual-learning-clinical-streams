"""Clinical streams: class-incremental learning with repetition in which every return comes from new patients.

A stream is a list of chunks with the anatomy of the benchmark study (80 target windows of the arriving class, the
first 16 held out by the write-only learners, and 40 context windows of the two classes seen most recently). What is
new: recurrences draw from patients who have not contributed to any earlier chunk; a second hospital continues the
stream (B); spectra arrive in calendar order (C). The schedule depends on the seed only and is identical for every learner."""
import numpy as np
from .config import ALL_CLASSES, EEG_CLASSES, ONLY_HOSPITAL_1


def patient_split(D, site, cfg, seed=0):
    """Development cohort, stream pool and test cohort of one site as sample indices; by patient, stratified by the patient's
    most frequent class. With patient_split=False (the leakage ablation) pool and test are split by window instead."""
    rng = np.random.RandomState(4200 + seed); idx = np.where(D["site"] == site)[0]; pats = np.unique(D["patient"][idx]); maj = {}
    for p in pats:
        yy = D["y"][idx[D["patient"][idx] == p]]; maj[p] = int(np.bincount(yy).argmax())
    dev, pool, test = [], [], []; fd, fp, _ = cfg["split"]
    for c in sorted(set(maj.values())):
        ps = np.array([p for p in pats if maj[p] == c]); rng.shuffle(ps); a = int(round(fd * len(ps))); b = a + int(round(fp * len(ps)))
        dev += list(ps[:a]); pool += list(ps[a:b]); test += list(ps[b:])
    of = lambda group: idx[np.isin(D["patient"][idx], group)]
    d, p, t = of(dev), of(pool), of(test)
    if not cfg.get("patient_split", True):
        both = np.concatenate([p, t]); rng.shuffle(both); k = int(round(len(both) * fp / (1 - fd))); p, t = np.sort(both[:k]), np.sort(both[k:])
    return d, p, t


class _Pool:
    """Windows of one site's stream pool, by class and patient; hands out windows from new or from seen patients."""

    def __init__(self, D, idx, cfg, rng):
        ok = idx[(D["n_votes"][idx] >= cfg["min_votes"]) & ~D["tie"][idx]]; self.cfg, self.rng, self.by, self.used, self.reused = cfg, rng, {}, {}, 0
        for i in ok: self.by.setdefault(int(D["y"][i]), {}).setdefault(int(D["patient"][i]), []).append(int(i))
        self.seen_patients = set(); self.freq = {c: sum(len(v) for v in d.values()) for c, d in self.by.items()}

    def draw(self, c, n, fresh):
        pats = list(self.by.get(c, {})); self.rng.shuffle(pats); cap = self.cfg["max_per_patient"]
        new = [p for p in pats if p not in self.seen_patients]; old = [p for p in pats if p in self.seen_patients]
        order = (new + old) if fresh else (old + new); out = []; taken = []
        for p in order:
            if len(out) >= n: break
            w = self.by[c][p]; pick = list(self.rng.choice(w, min(cap, len(w), n - len(out)), replace=False)); out += pick; taken.append(p)
        if fresh: self.reused += sum(p in self.seen_patients for p in taken)
        self.seen_patients.update(taken)
        if len(out) < n and out: out += list(self.rng.choice(out, n - len(out), replace=True))   # a rare class with few patients: repeat windows
        return np.array(out, int)


def _schedule(S, n_recur, cfg, rng, freq, start_seq=None, intro=None):
    """Admissions, then recurrences: a class recurs only after recur_gap_min other chunks; recurrence classes are drawn at the
    natural class mix (natural_prevalence) or in proportion to their absence (the benchmark rule)."""
    order = list(rng.permutation(S)); seq = list(start_seq) if start_seq is not None else [((order[0], order[1]), "intro")] + [(c, "intro") for c in order[2:]]
    flat = lambda c: list(c) if isinstance(c, tuple) else [c]; last = {c: 0 for c in S}
    for t in range(len(seq), len(seq) + n_recur):
        recent = [c2 for c, _ in seq[-cfg["recur_gap_min"]:] for c2 in flat(c)]; cand = [c for c in S if c not in recent] or list(S)
        w = np.array([freq.get(c, 1) for c in cand], float) if cfg["natural_prevalence"] else np.array([t - last[c] for c in cand], float)
        c = int(rng.choice(cand, p=w / w.sum())); seq.append((c, "recur")); last[c] = t
    return seq


def make_clinic_stream(D, seed, cfg):
    if cfg["stream"] == "C": return _calendar_stream(D, seed, cfg)
    rng = np.random.RandomState(1000 + seed); K1 = [ALL_CLASSES.index(c) for c in EEG_CLASSES]
    dev, pool_idx, test1 = patient_split(D, 1, cfg); pool = _Pool(D, pool_idx, cfg, rng)
    cand = [ALL_CLASSES.index(c) for c in (ONLY_HOSPITAL_1 if cfg["stream"] == "B" else EEG_CLASSES)]; hold = [cand[seed % len(cand)]]   # the withheld class rotates
    S = [k for k in K1 if k not in hold and k in pool.by]
    seq = [(c, k, 1, False) for c, k in _schedule(S, cfg["n_recur"], cfg, rng, pool.freq)]; tests = {1: test1}; pools = {1: pool}
    if cfg["stream"] == "B":
        dev2, pool2_idx, test2 = patient_split(D, 2, cfg); pool2 = _Pool(D, pool2_idx, cfg, rng); pools[2] = pool2; tests[2] = test2
        ret = [k for k in S if k in pool2.by]; new = [k for k in pool2.by if k not in K1]; first = [(c, "recur") for c in rng.permutation(ret)]
        for c in new: first.insert(int(rng.randint(1, len(first) + 1)), (c, "intro"))
        S2 = ret + new; more = _schedule(S2, max(0, cfg["hosp2_chunks"] - len(first)), cfg, rng, pool2.freq, start_seq=first)
        seq += [(c, k, 2, i < len(first) and k == "recur") for i, (c, k) in enumerate(more)]; S = S + new
    chunks, history = [], []
    if not cfg.get("boundaries", True): chunks = _mixed_chunks(D, pool_idx, S, len(seq), cfg, rng)
    else:
        for t, (c, kind, site, first_site) in enumerate(seq):
            P = pools[site]; cs = list(c) if isinstance(c, tuple) else [c]; others = []
            for h in reversed(history):
                if h not in cs and h not in others: others.append(h)
                if len(others) == 2: break
            fresh = kind == "intro" or cfg["new_patients"]
            if len(cs) == 2:
                parts = [P.draw(k, cfg["chunk_target"] // 2, True) for k in cs]; tgt = np.stack(parts, 1).reshape(-1); ctx = np.zeros(0, int)   # interleaved
            else:
                tgt = P.draw(cs[0], cfg["chunk_target"], fresh); src = [(pools[site] if o in pools[site].by and (o in pools[site].freq) else pools[1]) for o in others]
                ctx = np.concatenate([s.draw(o, cfg["chunk_context"] // max(1, len(others)), False) for s, o in zip(src, others)]) if others else np.zeros(0, int)
            chunks.append(dict(t=t, cls=cs if len(cs) > 1 else cs[0], kind=kind, site=site, first_site=bool(first_site), target=tgt, context=ctx, context_classes=others, shifted=False))
            history += cs
    calib = rng.choice(dev, min(cfg["calib_n"], len(dev)), replace=False)
    return dict(stream_classes=S, holdout=hold, chunks=chunks, test=tests, dev=dev, calib=calib, reused=sum(p.reused for p in pools.values()), classes=list(ALL_CLASSES),
                prior={s: dict(p.freq) for s, p in pools.items()})


def _mixed_chunks(D, pool_idx, S, n_chunks, cfg, rng):
    """No scheduled boundaries: patients in arbitrary order, each chunk the windows of consecutive patients (mixed classes)."""
    ok = pool_idx[np.isin(D["y"][pool_idx], S) & ~D["tie"][pool_idx] & (D["n_votes"][pool_idx] >= cfg["min_votes"])]; pats = np.unique(D["patient"][ok]); rng.shuffle(pats)
    size = cfg["chunk_target"] + cfg["chunk_context"]; chunks, cur, seen = [], [], set()
    for p in pats:
        w = ok[D["patient"][ok] == p]; cur += list(rng.choice(w, min(len(w), cfg["max_per_patient"]), replace=False))
        if len(cur) >= size and len(chunks) < n_chunks:
            tgt = np.array(cur[:size]); cs = sorted(set(int(c) for c in D["y"][tgt])); kind = "recur" if set(cs) <= seen else "intro"; seen |= set(cs)
            chunks.append(dict(t=len(chunks), cls=cs if len(cs) > 1 else cs[0], kind=kind, site=1, first_site=False, target=tgt, context=np.zeros(0, int), context_classes=[], shifted=False)); cur = []
    return chunks


def dev_steps(D, cfg):
    """Stream C: the time steps of laboratory A that form the development data, and the steps of the stream. The development
    data are the first dev_months steps, and as many more as it takes to hold dev_min spectra; at least four steps stay for the stream."""
    t = D["time"][D["site"] == 1]; months = sorted(np.unique(t)); n = min(int(cfg.get("dev_months", 3)), max(1, len(months) - 1)); need = int(cfg.get("dev_min", 0))
    while need and n < len(months) - 4 and int(np.isin(t, months[:n]).sum()) < need: n += 1
    return months[:n], months[n:]


def _calendar_stream(D, seed, cfg):
    """Spectra in the order the laboratories produced them: laboratory 1 month by month, then one chunk per later laboratory.
    The first months are the development data (dev_steps); a share of the cases of every chunk is held out as its test set."""
    rng = np.random.RandomState(1000 + seed); K = D["votes"].shape[1]; hold = [seed % K] if cfg.get("n_holdout", 1) else []; S = [k for k in range(K) if k not in hold]
    dev_m, run_m = dev_steps(D, cfg); dev = np.where((D["site"] == 1) & np.isin(D["time"], dev_m))[0]
    groups = [np.where((D["site"] == 1) & (D["time"] == mth))[0] for mth in run_m] + [np.where(D["site"] == s)[0] for s in sorted(np.unique(D["site"])) if s != 1]
    sites = [1] * len(run_m) + [int(s) for s in sorted(np.unique(D["site"])) if s != 1]; chunks, tests, seen, seen_site = [], {}, set(), set()
    for t, (g, site) in enumerate(zip(groups, sites)):
        pats = np.unique(D["patient"][g]); rng.shuffle(pats); te_p = pats[: max(1, int(round(cfg["month_test"] * len(pats))))]; te = g[np.isin(D["patient"][g], te_p)]; tr = g[~np.isin(D["patient"][g], te_p)]
        tests.setdefault(site, []).append(te); tr = tr[np.isin(D["y"][tr], S)]
        if len(tr) == 0: continue
        tr = rng.choice(tr, min(len(tr), cfg["month_cap"]), replace=False); cs = sorted(set(int(c) for c in D["y"][tr])); kind = "recur" if set(cs) <= seen else "intro"; seen |= set(cs)
        chunks.append(dict(t=len(chunks), cls=cs if len(cs) > 1 else cs[0], kind=kind, site=site, first_site=site not in seen_site and site != 1, target=tr, context=np.zeros(0, int), context_classes=[], shifted=False,
                           month=int(D["time"][g].min()))); seen_site.add(site)
    return dict(stream_classes=S, holdout=hold, chunks=chunks, test={s: np.concatenate(v) for s, v in tests.items()}, dev=dev, calib=rng.choice(dev, min(cfg["calib_n"], len(dev)), replace=False), reused=0,
                classes=[str(c) for c in D.get("classes", range(K))])
