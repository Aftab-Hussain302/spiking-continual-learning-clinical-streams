#!/usr/bin/env python3
"""Writes rewire/clinic/placeholder_summary.json, the stand-in summary behind `plotting.py --placeholder`.

Every clinical value in it is synthetic and no experiment stands behind it. It exists for two things: the manuscript and
its figures can be laid out before a campaign has run, with the learners, the streams and the records that a real summary
holds (report.build_summary); and a real summary keeps a marked stand-in from it for a part that has no records yet.

Two groups of numbers are not synthetic, because they are records of the benchmark campaign in this repository
(records/results_2026-10-29_1457) and a real summary reads them from the same place: the mean accuracy of each learner on
the six benchmarks (BENCH) and the native-protocol results of elastic weight consolidation and Hebbian orthogonal
projection (FIDELITY_RECORDS).

    python3 scripts/make_placeholder_summary.py            rewrites the file (the same file every time: fixed random seed)
"""
import json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from rewire.clinic.config import ARMS, FAMILY, LABELS                        # noqa: E402
from rewire.clinic import paperkit as pk                                    # noqa: E402
from rewire.metrics.stats import wilcoxon_exact, boot_ci, holm              # noqa: E402

rng = np.random.default_rng(20261123)
STREAMS = "ABC"
# ---- stand-in level of each learner on stream A: balanced accuracy, backward transfer, retention at a return, lifetime energy (mJ)
SPEC = dict(rewire=(61.3, -0.5, 60.2, 1.85), rewire_vote=(62.8, -0.3, 61.7, 1.91), rewire_gated=(57.6, -0.8, 59.3, 1.20), rewire_gated_maha=(57.9, -0.7, 59.5, 1.31),
            rewire_vote_gated=(60.4, -0.6, 60.8, 1.25), abl_dualview_ridge=(59.6, -1.6, 55.4, 1.83), ctrl_slda_input=(57.0, -0.4, 56.3, 1.12), ridge_input=(58.3, -1.9, 53.0, 1.10),
            ranpac=(60.0, -2.2, 54.3, 1.60), hd_memory=(53.1, -1.1, 47.5, 0.89), ewc=(44.1, -14.2, 35.0, 9.35), si=(46.4, -12.8, 37.1, 8.92), lwf=(48.6, -10.3, 41.0, 8.29),
            replay=(51.9, -6.7, 49.1, 6.41), replay_iso=(55.8, -3.8, 55.0, 7.83), derpp=(56.6, -4.9, 53.2, 8.71), hlop=(52.4, -5.1, 49.0, 7.14), naive=(38.9, -22.0, 26.8, 5.55))
SHIFT = dict(A=(0.0, 0.0, 1.0), B=(-4.6, -6.0, 1.38), C=(10.2, 4.0, 0.83))   # balanced accuracy, retention, energy factor of streams B and C against A
NOT_ADMITTED = ("ewc",)                                                      # missed a bar of the fidelity gate in the benchmark records
# ---- records of the benchmark campaign (not synthetic): mean final accuracy over the six benchmarks, five seeds each
BENCH = dict(rewire=76.99, rewire_gated=74.73, rewire_gated_maha=74.75, abl_dualview_ridge=72.24, ctrl_slda_input=74.31, ridge_input=67.99, ranpac=69.06, hd_memory=64.54,
             ewc=39.43, hlop=69.85, replay=73.06, replay_iso=76.04, naive=39.28)
# ---- records of the benchmark campaign (not synthetic): native protocols, mean of five seeds (accuracy %, backward transfer in points)
FIDELITY_RECORDS = dict(ewc=dict(code="this work", split=[98.2, -0.3], pmnist=[81.3, -10.4]), hlop=dict(code="authors' module", split=[97.6, -0.1], pmnist=[83.7, -8.4]))
FIDELITY_STAND_IN = dict(si=dict(code="this work", split=[96.9, -1.4], pmnist=[82.4, -7.9]), lwf=dict(code="this work", split=[97.1, -1.9], pmnist=[81.6, -8.8]),
                         replay=dict(code="this work", split=[97.8, -0.9], pmnist=[86.2, -4.6]), replay_iso=dict(code="this work", split=[98.3, -0.5], pmnist=[88.9, -2.7]),
                         derpp=dict(code="this work", split=[98.0, -0.8], pmnist=[87.5, -3.9]))
BARS = dict(split=(90.0, -5.0), pmnist=(80.0, -10.0))                        # accuracy at least, backward transfer at least
EEG = ["SZ", "LPD", "GPD", "LRDA", "GRDA", "Other"]
SPECTRA = ["E. coli R", "E. coli S", "K. pneumoniae R", "K. pneumoniae S", "S. aureus R", "S. aureus S"]
GRAD = ("regular", "rehearsal", "structure")
r1 = lambda v: [round(float(x), 2) for x in v]


def learners():
    L = {}
    for a in ARMS:
        if a == "joint": continue
        ba, bwt, ret, en = SPEC[a]; own = rng.normal(0, 0.5, 3); src = "rewire" if a.startswith("rewire_vote") else a; st = {}
        for i, s in enumerate(STREAMS):
            d_ba, d_ret, f = SHIFT[s]; grad = FAMILY[a] in GRAD or a == "naive"
            st[s] = dict(ba=r1(ba + d_ba + (own[i] if s != "A" else 0) + rng.normal(0, 0.7, 5)), bwt=r1(bwt * (1.08 if s == "B" else 1.0) + rng.normal(0, 0.35, 5)),
                         ret=r1(ret + d_ret + (-3.5 if (s == "B" and grad) else 0) + rng.normal(0, 0.8, 5)), energy=[round(float(x), 3) for x in en * f * (1 + rng.normal(0, 0.02, 5))])
        L[a] = dict(label=LABELS[a], family=FAMILY[a], admitted=a not in NOT_ADMITTED, bench_acc=BENCH.get(src), streams=st)
    return L


def transfer(S):
    """Kendall's tau between the benchmark ranking and the clinical ranking, as report.build_summary computes it."""
    L = S["learners"]; A = [a for a in pk.admitted(S) if L[a]["bench_acc"] is not None]; b = np.array([L[a]["bench_acc"] for a in A]); g = np.random.default_rng(0); tau = {}
    for s in list(STREAMS) + ["all"]:
        c = np.array([np.mean([pk.m(S, a, x, "ba") for x in (STREAMS if s == "all" else s)]) for a in A]); boot = []
        for _ in range(10000):
            i = g.integers(0, len(A), len(A)); t = pk.kendall_tau(b[i], c[i])
            if t == t: boot.append(t)
        tau[s] = (float(pk.kendall_tau(b, c)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    rb, rc = pk.ranks(b), pk.ranks([np.mean([pk.m(S, a, x, "ba") for x in STREAMS]) for a in A]); sh = lambda f: float(np.mean([rc[i] - rb[i] for i, a in enumerate(A) if L[a]["family"] == f]))
    return tau, dict(rehearsal=sh("rehearsal"), analytic=-sh("analytic"))


def paired(S):
    L = S["learners"]; pairs = {a: [x - y for s in STREAMS for x, y in zip(L["rewire"]["streams"][s]["ba"], L[a]["streams"][s]["ba"])] for a in L if a != "rewire"}
    pv = holm([wilcoxon_exact(d)[0] for d in pairs.values()]); out = {a: (float(np.mean(d)), *[float(x) for x in boot_ci(d)], float(p)) for (a, d), p in zip(pairs.items(), pv)}
    return out, dict(pairs=len(next(iter(pairs.values()))), differ=int(sum(p < 0.05 for p in pv)), compared=len(pairs))


def fidelity():
    out = {}
    for a, v in {**FIDELITY_RECORDS, **FIDELITY_STAND_IN}.items():
        ok = all(v[p][0] >= BARS[p][0] and v[p][1] >= BARS[p][1] for p in BARS); out[a] = dict(v, **{"pass": bool(ok)})
    order = ["ewc", "si", "lwf", "replay", "replay_iso", "derpp", "hlop"]; return {a: out[a] for a in order}


def schedules():
    def eeg(seed, second):
        g = np.random.default_rng(seed); cls = [c for c in EEG if c != EEG[seed % 6]]; g.shuffle(cls); seq = [("m0", "intro", 1)] + [(c, "intro", 1) for c in cls[2:]]; last = {c: 0 for c in cls}
        for t in range(len(seq), len(seq) + 24):
            recent = ([cls[0], cls[1]] if len(seq) < 2 else []) + [c for c, _, _ in seq[-2:]]; cand = [c for c in cls if c not in recent] or cls
            w = np.array([3.0 if c == "Other" else 1.0 for c in cand]); c = str(g.choice(cand, p=w / w.sum())); seq.append((c, "recur", 1)); last[c] = t
        if second:
            ret = [c for c in ("LPD", "GPD", "Other") if c in cls]; first = [(c, "recur", 2) for c in ret]; first.insert(2, ("SPSW", "intro", 2)); more = ret + ["SPSW"]
            while len(first) < 14: first.append((str(g.choice([c for c in more if c != first[-1][0]])), "recur", 2))
            seq += first
        return [list(e) for e in seq]
    cal = [["m%d" % t, "intro" if t == 0 else "recur", 1] for t in range(31)] + [["m%d" % (31 + i), "recur", 2] for i in range(3)]
    return dict(A=eeg(1, False), B=eeg(1, True), C=cal)


def retention_curves(S, sched_b):
    """Recall of each class on the pooled test cohorts after every chunk of stream B, for REWIRE and the best gradient baseline."""
    n = len(sched_b); b = sum(1 for _, _, site in sched_b if site == 1); best = max(pk.grads(S), key=lambda k: pk.m(S, k, "B", "ba")); out = {}
    first = {}
    for t, (c, kind, site) in enumerate(sched_b):
        if c != "m0" and c not in first: first[c] = t
    pair = [c for c in dict.fromkeys(c for c, _, _ in sched_b[1:]) if next(k for q, k, _ in sched_b[1:] if q == c) == "recur" and c != "SPSW"]
    for c in pair: first[c] = 0
    for k in ("rewire", best):
        base = pk.m(S, k, "B", "ba"); grad = k != "rewire"; out[k] = {}
        for c, t0 in first.items():
            off = dict(SZ=5, LPD=-2, GPD=2, LRDA=-9, GRDA=-5, Other=10, SPSW=-12)[c]; y = [float("nan")] * n; level = base + off + 6
            for t in range(t0, n):
                seen = sched_b[t][0] == c or (t == 0 and c in pair); drift = (-0.9 if grad else -0.12) * (0 if seen else 1)
                level = min(96.0, max(8.0, level + drift + ((7.0 if grad else 1.2) if seen and t > t0 else 0) + rng.normal(0, 1.6 if grad else 0.9)))
                if t == b and c in ("SZ", "LRDA", "GRDA"): level -= 1.5 if not grad else 4.0                 # classes the second hospital does not annotate
                if t == b and c in ("LPD", "GPD", "Other"): level -= 5.0 if not grad else 8.0                # their first look at the second hospital
                y[t] = round(level, 2)
            out[k][c] = y
    return dict(learners=["rewire", best], n_chunks=n, boundary=b, curves=out, stream="B")


def extras(S):
    """The records behind the added panels of Figs. 3 to 5, in the form report.build_extras gives them."""
    L = S["learners"]; arms = list(L) + ["joint"]; base = lambda a, s: S["refs"]["joint"][s] if a == "joint" else pk.m(S, a, s, "ba"); grad = lambda a: a != "joint" and (L[a]["family"] in GRAD or a == "naive")
    X = {k: {s: {} for s in "AC"} for k in ("per_class", "course", "confusion", "agreement", "familiarity", "returns", "sites", "months", "explain", "minutes")}
    X["classes"] = dict(A=EEG + ["SPSW"], C=list(SPECTRA)); X["seeds"] = dict(A=[0, 1, 2, 3, 4], C=[0, 1, 2, 3, 4])
    offs = dict(A=dict(zip(EEG, (6, -2, 2, -12, -6, 12))), C=dict(zip(SPECTRA, (-8, 14, -16, 8, -10, 12))))
    near = dict(A={"SZ": ["LPD", "Other"], "LPD": ["GPD", "LRDA"], "GPD": ["LPD", "GRDA"], "LRDA": ["GRDA", "LPD"], "GRDA": ["LRDA", "GPD"], "Other": ["GRDA", "SZ"]},
                C={c: [SPECTRA[i ^ 1]] for i, c in enumerate(SPECTRA)})                                        # spectra: the other phenotype of the same species
    n_chunks = dict(A=28, C=34); months = ["%d-%02d" % (2015 + m // 12, m % 12 + 1) for m in range(13, 44)] + ["lab B", "lab C", "lab D"]
    for s in "AC":
        names = EEG if s == "A" else SPECTRA
        for a in arms:
            b = base(a, s); spread = 1.5 if grad(a) else 0.85; pc = {c: float(np.clip(b + spread * offs[s][c] + rng.normal(0, 1.5), 3, 98)) for c in names}; X["per_class"][s][a] = {c: round(v, 2) for c, v in pc.items()}
            t = np.arange(n_chunks[s])
            if s == "A": y = b + (86 - b) * np.exp(-t / (3.0 if grad(a) else 4.5)) + (rng.normal(0, 2.2, len(t)) if grad(a) else rng.normal(0, 0.6, len(t)))
            else: y = b - (11 if not grad(a) else 6) * np.exp(-t / 7.0) + rng.normal(0, 1.4 if grad(a) else 0.7, len(t)); y[-3:] -= np.array([5.5, 3.5, 6.5]) * (1.3 if grad(a) else 1.0)
            X["course"][s][a] = [r1(np.clip(y, 2, 99)), r1(np.abs(rng.normal(1.6, 0.4, len(t))))]
            M = []
            for c in names:
                row = {q: 0.0 for q in names}; row[c] = pc[c]; rest = 100 - pc[c]; close = near[s][c]; share = 0.78 if s == "C" else 0.6
                for q in close: row[q] += rest * share / len(close)
                others = [q for q in names if q != c and q not in close]; w = rng.dirichlet(np.ones(len(others)) * 2)
                for q, v in zip(others, w): row[q] += rest * (1 - share) * float(v)
                M.append([round(row[q], 2) for q in names])
            X["confusion"][s][a] = dict(labels=list(names), share=M, n=[int(v) for v in rng.integers(350, 1400, len(names))])
            X["minutes"][s][a] = round(float((2.2 if not grad(a) else 5.4) * (1.0 if s == "A" else 0.6) * (1 + rng.normal(0, 0.05))), 2)
            if a == "joint": continue
            ret = pk.m(S, a, s, "ret"); i = np.arange(24 if s == "A" else 33)
            X["returns"][s][a] = dict(retention=r1(np.clip(ret - 4.5 + 7.5 * (1 - np.exp(-i / 6.0)) + rng.normal(0, 1.3 if grad(a) else 0.6, len(i)), 2, 99)), sd=r1(np.abs(rng.normal(2.0, 0.5, len(i)))),
                                     written=r1(100 * np.clip(0.12 + 0.75 * np.exp(-i / 5.0) + rng.normal(0, 0.03, len(i)), 0, 1)) if a.endswith("gated") or "gated_" in a else [100.0] * len(i))
            cosine = a != "rewire_gated_maha"; X["familiarity"][s][a] = dict(returning=r1(np.clip(rng.normal(0.93 if cosine else 0.88, 0.028, 120), 0, 0.999)), new=r1(np.clip(rng.normal(0.845 if cosine else 0.70, 0.045, 15), 0, 0.999)))
        for a in arms:
            b = base(a, "C") if s == "C" else None
            if s == "C":
                X["sites"]["C"][a] = {str(k + 1): [round(float(b + d + rng.normal(0, 0.6)), 2), round(float(abs(rng.normal(1.2, 0.3))), 2)] for k, d in enumerate((2.5, -6.0 * (1.3 if grad(a) else 1), -3.5, -8.0 * (1.2 if grad(a) else 1)))}
                X["months"]["C"][a] = dict(label=months, site=[1] * 31 + [2, 3, 4], value=X["course"]["C"][a][0])
    # ---- stream A: accuracy by expert agreement and by the number of experts (bins of the engine); one bin of the dataset is empty
    vote_bins = ["1-2", "3-4", "5-7", "8-9", "10-14", "15-19", "20-28"]; vote_n = [2100, 2750, 830, 0, 1400, 1180, 480]; vote_off = [-6.5, -4.0, -1.0, None, 5.0, 7.0, 8.5]
    agree_bins = ["0.00-0.50", "0.50-0.67", "0.67-0.84", "0.84-1.00", "1.00-1.00"]; agree_n = [620, 1480, 1310, 960, 2270]; agree_off = [-19.0, -9.5, -2.0, 5.5, 11.0]
    for a in arms:
        b = base(a, "A"); soft = 0.7 if a.startswith("rewire_vote") else 1.0
        X["agreement"]["A"][a] = dict(votes=[[l, n, None if o is None else round(float(np.clip(b + soft * o + rng.normal(0, 0.8), 2, 99)), 2)] for l, n, o in zip(vote_bins, vote_n, vote_off)],
                                      agree=[[l, n, round(float(np.clip(b + soft * o + rng.normal(0, 0.8), 2, 99)), 2)] for l, n, o in zip(agree_bins, agree_n, agree_off)])
    # ---- occlusion: fall of the probability of the true class (0 to 1) when one part of the input is switched off
    lat = np.r_[np.ones(4), np.zeros(4), np.ones(4), np.zeros(4)]; temporal = np.r_[np.ones(8), np.zeros(8)]
    shape = dict(SZ=0.10 + 0.05 * temporal, LPD=0.04 + 0.16 * lat * (0.6 + 0.4 * temporal), GPD=0.09 + 0.02 * (1 - temporal), LRDA=0.03 + 0.13 * (1 - lat) * (0.5 + 0.5 * temporal), GRDA=0.07 + 0.03 * (1 - temporal), Other=0.02 + 0 * lat)
    band = dict(SZ=(0.10, 0.16, 0.12, 0.09), LPD=(0.17, 0.11, 0.05, 0.03), GPD=(0.19, 0.10, 0.04, 0.03), LRDA=(0.24, 0.07, 0.03, 0.02), GRDA=(0.26, 0.06, 0.03, 0.02), Other=(0.04, 0.05, 0.07, 0.06))
    mz = (np.arange(60) + 0.5) * 0.3 + 2.0; peaks = {"E. coli": (4.4, 6.3, 9.1), "K. pneumoniae": (5.4, 7.7, 10.3), "S. aureus": (3.0, 5.0, 6.9)}
    for a in arms:
        k = 1.25 if grad(a) else 1.0
        X["explain"]["A"][a] = dict(labels=list(EEG), imp_deriv=[r4(np.clip(k * shape[c] * (1 + rng.normal(0, 0.18, 16)), -0.02, 0.6)) for c in EEG], imp_band=[r4(np.clip(k * np.array(band[c]) * (1 + rng.normal(0, 0.1, 4)), 0, 0.7)) for c in EEG],
                                    imp_time=[r4(np.clip(k * 0.04 * (1 + rng.normal(0, 0.25, 10)), 0, 0.3)) for c in EEG], sig_deriv=[r4(np.abs(rng.normal(0.08, 0.01, 16))) for c in EEG],
                                    sig_band=[r4(np.abs(rng.normal(0.08, 0.01, 4))) for c in EEG], sig_time=[r4(np.abs(rng.normal(0.08, 0.01, 10))) for c in EEG])
        rows = []
        for c in SPECTRA:
            y = rng.normal(0, 0.004, 60)
            for j, p in enumerate(peaks[c[:-2]]): y += (0.11 if c.endswith("R") else 0.07) * (0.6 + 0.4 * j) / 1.4 * np.exp(-0.5 * ((mz - p - (0.25 if c.endswith("R") else 0)) / 0.32) ** 2)
            rows.append(r4(k * y))
        X["explain"]["C"][a] = dict(labels=list(SPECTRA), imp_mz=rows, sig_mz=[r4(np.abs(rng.normal(0, 0.3, 60))) for c in SPECTRA])
    return X


def r4(v): return [round(float(x), 4) for x in v]


def hypotheses(S):
    """The six hypotheses fixed in advance, evaluated on the stand-in values the way report.build_summary evaluates them on records."""
    H = [("H1", "Benchmark rankings do not transfer", "Kendall's $\\tau<0.5$ between benchmark and clinical rankings"),
         ("H2", "Retention is free in new patients", "REWIRE's retention at re-admission at least the best gradient baseline's on two of three streams"),
         ("H3", "Accuracy at lower energy", "within 2 points of the best gradient baseline at $\\leq50\\%$ of the cheapest one's lifetime energy, on both EEG streams"),
         ("H4", "Returns are recognized and changes are written", "stream recognition AUROC $\\geq0.90$ within one hospital; $\\geq80\\%$ of first returns from the other hospital written"),
         ("H5", "No prior, no bias", "under natural prevalence, worst-class sensitivity of the count-free readout above that of the ridge readout"),
         ("H6", "Votes beat gradients under disagreement", "low-agreement windows lower REWIRE's balanced accuracy less than they lower that of EWC and HLOP")]      # the wording fixed before the campaign: do not edit
    from rewire.clinic.report import evaluate_hypotheses
    S.setdefault("streams", list(STREAMS)); return evaluate_hypotheses(S, [dict(id=i, statement=st, criterion=cr) for i, st, cr in H])


def build():
    S = dict(placeholder=True, names=dict(abl_dualview_ridge="Ridge readout, same features", best_gradient="Best gradient baseline"), learners=learners())
    S["refs"] = dict(joint=dict(A=66.8, B=62.9, C=76.2), offline=dict(A=78.4)); S["paired"], S["stats"] = paired(S); S["tau"], S["rank_shift"] = transfer(S); S["fidelity"] = fidelity()
    m = lambda a, s="A", q="ba": pk.m(S, a, s, q); cur = lambda top, drop: [[v, round(top - drop * f, 1)] for v, f in zip((10, 7, 5, 3, 1), (0.0, 0.1, 0.22, 0.42, 1.0))]
    S["stressors"] = dict(
        matrix=dict(write=dict(disagree=-1.8, novelty=-2.1, prevalence=-0.9, leakage=-1.6, boundary=-0.4), rehearsal=dict(disagree=-4.2, novelty=-8.9, prevalence=-3.8, leakage=-9.6, boundary=-2.2),
                    regular=dict(disagree=-9.4, novelty=-3.3, prevalence=-5.9, leakage=-3.9, boundary=-7.8), structure=dict(disagree=-7.1, novelty=-3.0, prevalence=-5.1, leakage=-3.5, boundary=-9.1),
                    analytic=dict(disagree=-2.6, novelty=-2.4, prevalence=-4.4, leakage=-2.0, boundary=-0.6)),
        vote_gain=round(m("rewire_vote") - m("rewire"), 2), kl=dict(hard=0.71, vote=0.52), novelty_gain=4.6, boundary_drop=8.4, boundary_rw=0.4, disagree_learner=dict(rewire=-1.8, ewc=-10.3, hlop=-7.1),
        disagree_curve=dict(write=cur(63.4, 1.8), rehearsal=cur(58.9, 4.2), regular=cur(56.9, 9.4), structure=cur(59.5, 7.1)),
        leak={a: [round(m(a), 1), round(m(a) + d, 1)] for a, d in (("rewire", 1.6), ("rewire_vote", 1.5), ("replay", 9.6), ("derpp", 10.4), ("ewc", 4.1), ("si", 3.8), ("lwf", 3.9), ("hlop", 3.5),
                                                                  ("abl_dualview_ridge", 2.2), ("ctrl_slda_input", 2.0), ("ranpac", 2.4), ("naive", 4.4))},
        prev=dict(rewire=[48.9, 44.6], abl_dualview_ridge=[47.2, 27.5], ctrl_slda_input=[44.0, 39.8], best_gradient=[45.5, 30.9], hlop=[40.1, 24.7], lwf=[35.3, 19.6]))
    shown = ["rewire", "rewire_gated", "ctrl_slda_input", "replay_iso", "derpp", "hlop", "lwf"]; bg_ret = max(pk.grads(S), key=lambda k: m(k, "A", "ret"))
    ci = lambda v, h: [round(v, 1), round(v - h, 1), round(v + h, 1)]
    S["returns"] = dict(shown=shown, best_gradient=bg_ret, hosp_recover=55.9,
                        retention={a: dict(new=ci(m(a, "A", "ret"), 2.6), hosp=ci(m(a, "B", "ret") - 7.5, 3.4), year=ci(m(a, "C", "ret"), 3.0)) for a in shown},
                        savings=dict(rewire=[1.2, 6.4, 0.81], rewire_gated=[1.4, 6.5, 0.78], ctrl_slda_input=[1.9, 6.0, 0.68], replay_iso=[6.8, 12.9, 0.47], derpp=[7.4, 13.3, 0.44], hlop=[10.9, 14.2, 0.23], lwf=[12.6, 14.8, 0.15]))
    gc = lambda e, a: [[0.75, e, a], [0.85, round(e * 0.8, 1), round(a * 0.55, 2)], [0.95, round(e * 0.5, 1), round(a * 0.2, 2)]]
    S["gate"] = dict(auroc_cos=0.88, auroc_maha=0.94, auroc_test=0.63, auroc_test_best=0.71, auroc_ci=[[0.83, 0.92], [0.90, 0.97], [0.55, 0.70]], share_within=31, share_first=92, share_later=38,
                     energy_saved=round(100 * (1 - m("rewire_gated", "A", "energy") / m("rewire", "A", "energy")), 1), acc_cost=round(m("rewire") - m("rewire_gated"), 2),
                     curves=dict(A=dict(cos=gc(46, -5.6), maha=gc(41, -4.9)), B=dict(cos=gc(34, -6.2), maha=gc(30, -5.2)), C=dict(cos=gc(52, -4.4), maha=gc(47, -3.6))))
    S["costs"] = dict(shown=["rewire", "rewire_gated", "replay_iso", "derpp", "hlop", "lwf", "naive"], probe_rw=4.8, cheapest_gradient="naive", rewire=[61.0, 0.0, 58.2], rewire_gated=[61.0, 0.0, 22.5],
                      replay_iso=[212.0, 98.0, 305.0], derpp=[212.0, 141.0, 348.0], hlop=[212.0, 77.0, 281.0], lwf=[212.0, 106.0, 312.0], naive=[212.0, 0.0, 206.0]); S["standing_kb"] = 4180
    table = [dict(op="Order of writing", against="the same samples in stream order", trials=20, diff=3.4e-12, identical=100.0), dict(op="Site addition", against="one memory written with both hospitals", trials=5, diff=2.1e-12, identical=100.0),
             dict(op="Patient deletion", against="a memory refitted without the patient", trials=100, diff=5.7e-12, identical=100.0), dict(op="Patient deletion, integer sums", against="a memory refitted without the patient", trials=100, diff=0.0, identical=100.0),
             dict(op="Vote-weighted write", against="a discriminant fitted with fractional class membership", trials=5, diff=1.8e-12, identical=100.0)]
    S["ops"] = dict(n_perm=20, n_del=100, order=3.4e-12, site=2.1e-12, delete=5.7e-12, identical=100.0, ece_before=0.12, ece_after=0.07, table=table, stream="B", parts_added="hospital 1 and hospital 2")
    S["census"] = dict(patients=dict(SZ=410, LPD=365, GPD=298, LRDA=256, GRDA=301, Other=1420), windows=dict(SZ=6900, LPD=6150, GPD=5300, LRDA=4250, GRDA=5750, Other=13000),
                       votes={"1-2": 24.0, "3-4": 31.5, "5-7": 9.5, "8-9": 0.0, "10-14": 16.0, "15-19": 13.5, "20-28": 5.5})
    S["schedules"] = schedules(); months = ["%d-%02d" % (2015 + t // 12, t % 12 + 1) for t in range(36)]
    S["counts"] = dict(patients_A=1840, windows_A=41350, spectra_C=18500, recur_A=24, chunks_B=14, reused_A=[0, 2, 0, 5, 1],
                       calendar_C=dict(A=dict(spectra=11600, dated=0, cases=11600, months={mth: [60 if t < 5 else 330, 0] for t, mth in enumerate(months)})))
    S["calibration"] = dict(reliability=dict(rewire_vote=[[0.1, 0.12], [0.3, 0.31], [0.5, 0.5], [0.7, 0.69], [0.9, 0.88]], rewire=[[0.1, 0.13], [0.3, 0.3], [0.5, 0.47], [0.7, 0.64], [0.9, 0.81]],
                                             replay_iso=[[0.1, 0.13], [0.3, 0.27], [0.5, 0.41], [0.7, 0.55], [0.9, 0.69]]),
                            ece=dict(rewire_vote=0.05, rewire=0.09, ctrl_slda_input=0.10, replay_iso=0.16, hlop=0.19, lwf=0.22), kl=dict(rewire_vote=0.52, rewire=0.71, ctrl_slda_input=0.74, replay_iso=0.93, hlop=1.02, lwf=1.10))
    S["retention_curves"] = retention_curves(S, S["schedules"]["B"])
    S["encoder"] = dict(theta=[0.5, 1.0, 2.0], T=[50, 100, 200], nrmse=dict(delta=[0.11, 0.21, 0.42], band=[0.19, 0.3, 0.49]), rate=dict(delta=[41.0, 19.5, 8.2], band=[26.0, 12.4, 5.3]), probe=dict(delta=[54.8, 59.6, 60.9], band=[57.9, 62.3, 62.8]),
                        selected=dict(encoder="delta", theta=1.0, T=100, score=59.6, nrmse=0.21, rate=19.5, fit_windows=2700, test_windows=2400))
    S["hardware"] = dict(ms=3.1, uJ=84.0, ratio=52, model_uJ=1.6, acc_float=round(m("rewire"), 1), acc_4bit=round(m("rewire") - 2.6, 1), idle_W=0.9, active_W=0.93)
    S["hypotheses"] = hypotheses(S); S["extras"] = extras(S)
    return S


if __name__ == "__main__":
    S = build(); path = ROOT / "rewire" / "clinic" / "placeholder_summary.json"
    json.dump(S, open(path, "w"), indent=1, default=float, allow_nan=True)
    M = pk.macros(S); print("written: %s (%d kB); %d learners, %d admitted" % (path, os.path.getsize(path) // 1024, len(S["learners"]), len(pk.admitted(S))))
    print("tau: all %.2f (%.2f to %.2f), A %.2f, B %.2f, C %.2f;  rank shift: rehearsal %+.1f, analytic %+.1f" % (*S["tau"]["all"], S["tau"]["A"][0], S["tau"]["B"][0], S["tau"]["C"][0], -S["rank_shift"]["rehearsal"], S["rank_shift"]["analytic"]))
    print("hypotheses: " + ", ".join("%s %s" % (h["id"], h["outcome"]) for h in S["hypotheses"]))
    print("values: " + ", ".join("%s=%s" % (k, M[k]) for k in ("vNrun", "vNcompared", "vNdiffer", "vNpairs", "vAccRwA", "vAccBgA", "vEratioLo", "vEratioHi", "vRankMoveMax", "vGateEnergyA", "vGateAccA", "vVoteGain")))
