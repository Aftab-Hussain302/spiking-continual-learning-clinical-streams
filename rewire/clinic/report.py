"""From the records of a campaign to the summary that paperkit turns into numbers, tables and figures.

Every part of the summary is computed from the run records. A part without records (learners that still need an adapter,
the hardware measurement, an ablation that was not run) is filled from the placeholder summary and listed in S['pending'],
so the manuscript keeps those values marked. Nothing is invented here: a value is either computed or flagged."""
import glob, json, os
import numpy as np
from ..metrics.stats import wilcoxon_exact, boot_ci, holm
from . import paperkit as pk
from .config import FAMILY, LABELS, SHORT, ALL_CLASSES

HERE = os.path.dirname(os.path.abspath(__file__))
GRAD = ("regular", "rehearsal", "structure")


def load_rows(run):
    rows = []
    for f in glob.glob(os.path.join(run, "parts", "*", "*", "s*", "*", "rows.json")):
        stage = f.split(os.sep)[-4]
        for r in json.load(open(f)): r["stage"] = stage; rows.append(r)
    return rows


def _nan(v): return v is None or (isinstance(v, float) and v != v)
def _mean(v): v = [x for x in v if not _nan(x)]; return float(np.mean(v)) if v else float("nan")


def _need(v):
    if _nan(v): raise KeyError("a required measure has no records")
    return v


class Q:
    """Query helper over the rows: Q(rows)(stream, stage, arm, key) -> values over seeds."""

    def __init__(self, rows): self.rows = rows

    def __call__(self, s, st, a, k, scale=1.0):
        return [r[k] * scale for r in sorted(self.rows, key=lambda r: r["seed"]) if r["stream"] == s and r["stage"] == st and r["arm"] == a and not _nan(r.get(k))]

    def arms(self, s, st): return sorted({r["arm"] for r in self.rows if r["stream"] == s and r["stage"] == st})
    def m(self, s, st, a, k, scale=1.0): return _mean(self(s, st, a, k, scale))


def _ci(v):
    v = [x for x in v if not _nan(x)]
    if not v: return (float("nan"),) * 3
    mu = float(np.mean(v)); h = 1.96 * float(np.std(v, ddof=1)) / np.sqrt(len(v)) if len(v) > 1 else 0.0; return (mu, mu - h, mu + h)


def class_names(cache, stream):
    """Short class labels in index order: the EEG pattern names, or species and phenotype for the spectra."""
    if stream != "C": return [SHORT[c] for c in ALL_CLASSES]
    try:
        cen = json.load(open(os.path.join(cache, "C_census.json"))); names = cen["classes"] if "classes" in cen else [str(c) for c in np.load(os.path.join(cache, "C.npz"), allow_pickle=False)["classes"]]
    except Exception: return [f"class {i}" for i in range(12)]
    cut = lambda n: " ".join([n.split(" | ")[0].replace("Escherichia coli", "E. coli").replace("Klebsiella pneumoniae", "K. pneumoniae").replace("Staphylococcus aureus", "S. aureus"), n.split(" | ")[-1]]) if " | " in n else n
    return [cut(n) for n in names]


def build_extras(run, cache, rows, ST):
    """Material for the composite figures, straight from the records of the main grid: recall per class, the accuracy over
    the stream, confusion matrices, accuracy by expert agreement, familiarity before each visit, retention at successive
    returns, laboratories and months of stream C, and the occlusion maps. Every entry is a mean over the seeds that finished."""
    X = dict(classes={}, per_class={}, course={}, confusion={}, agreement={}, familiarity={}, returns={}, sites={}, months={}, explain={}, minutes={}, seeds={})
    main = [r for r in rows if r["stage"] == "main"]; mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
    for s in ST:
        R = [r for r in main if r["stream"] == s]; arms = sorted({r["arm"] for r in R}); names = class_names(cache, s); X["classes"][s] = names; K = len(names)
        X["seeds"][s] = sorted({r["seed"] for r in R})
        for k in ("per_class", "course", "confusion", "agreement", "familiarity", "returns", "sites", "months", "explain", "minutes"): X[k][s] = {}
        for a in arms:
            Ra = sorted([r for r in R if r["arm"] == a], key=lambda r: r["seed"]); X["minutes"][s][a] = mean([r.get("train_time_s", float("nan")) / 60 for r in Ra])
            pc = {}
            for r in Ra:
                for c, v in r.get("per_class", {}).items():
                    if v == v: pc.setdefault(int(c), []).append(100 * v)
            X["per_class"][s][a] = {names[c]: mean(v) for c, v in sorted(pc.items()) if c < K}
            cur = []
            for r in Ra:
                M = np.array([[np.nan if v is None else v for v in c] for c in r["curve"].values()], float)
                if M.size:
                    with np.errstate(all="ignore"): cur.append(100 * np.nanmean(np.where(np.isfinite(M), M, np.nan), 0))
            if cur:
                n = min(len(c) for c in cur); C = np.array([c[:n] for c in cur]); X["course"][s][a] = [[float(v) for v in np.nanmean(C, 0)], [float(v) for v in np.nanstd(C, 0)]]
            M = np.zeros((K, K))
            for r in Ra:
                cf = r.get("confusion")
                if cf:
                    ids = cf["classes"]
                    for i, ci in enumerate(ids):
                        for j, cj in enumerate(ids):
                            if ci < K and cj < K: M[ci, cj] += cf["counts"][i][j]
            if M.sum(): keep = [i for i in range(K) if M[i].sum() > 0]; X["confusion"][s][a] = dict(labels=[names[i] for i in keep], share=[[float(100 * M[i, j] / M[i].sum()) for j in keep] for i in keep], n=[int(M[i].sum()) for i in keep])
            ag = {}
            for r in Ra:
                for kind, rowsb in (r.get("by_agreement") or {}).items():
                    for lab, n, acc in rowsb:
                        d = ag.setdefault(kind, {}).setdefault(lab, [0, 0.0])
                        if n and acc == acc: d[0] += n; d[1] += n * acc
            if ag: X["agreement"][s][a] = {kind: [[lab, int(n), float(100 * t / n) if n else None] for lab, (n, t) in d.items()] for kind, d in ag.items()}
            V = [v for r in Ra for v in r["visits"]]; rec = [v["pre_fam"] for v in V if v["kind"] == "recur" and v["pre_fam"] == v["pre_fam"]]; new = [v["pre_fam"] for v in V if v["kind"] == "intro" and v["t"] != 0 and v["pre_fam"] == v["pre_fam"]]
            X["familiarity"][s][a] = dict(returning=[float(v) for v in rec], new=[float(v) for v in new])
            seq = [[100 * v["pre_comp"] for v in r["visits"] if v["kind"] == "recur" and v["pre_comp"] == v["pre_comp"]] for r in Ra]; seq = [q_ for q_ in seq if q_]
            if seq:
                n = min(len(q_) for q_ in seq); Q_ = np.array([q_[:n] for q_ in seq]); wr = [[float(v["wrote"]) for v in r["visits"] if v["kind"] == "recur"] for r in Ra]; nw = min(len(w) for w in wr) if wr else 0
                X["returns"][s][a] = dict(retention=[float(v) for v in Q_.mean(0)], sd=[float(v) for v in Q_.std(0)], written=[float(100 * np.mean([w[i] for w in wr])) for i in range(nw)])
            st = {}
            for r in Ra:
                for k, v in r.items():
                    if k.startswith("ba_site") and v == v: st.setdefault(k[7:], []).append(100 * v)
            if st: X["sites"][s][a] = {k: [mean(v), float(np.std(v))] for k, v in sorted(st.items())}
            if s == "C":
                mo = {}
                for r in Ra:
                    for v in r["visits"]:
                        if v["pre_comp"] == v["pre_comp"]: mo.setdefault((v["site"], v.get("month", -1)), []).append(100 * v["pre_comp"])
                keys = sorted(mo, key=lambda k: (k[0] != 1, k[0], k[1])); X["months"][s][a] = dict(label=[f"{2015 + k[1] // 12}-{k[1] % 12 + 1:02d}" if k[0] == 1 else "lab " + "ABCD"[k[0] - 1] for k in keys], site=[int(k[0]) for k in keys], value=[mean(mo[k]) for k in keys])
            acc, cnt, meta = {}, {}, {}
            for f in glob.glob(os.path.join(run, "parts", s, "main", "s*", "*", f"explain_{a}_s*.npz")):
                try: z = np.load(f, allow_pickle=False)
                except Exception: continue
                for key in z.files:
                    if not key.startswith(("imp_", "sig_")): continue
                    A_ = acc.setdefault(key, np.zeros((K, z[key].shape[1]))); N_ = cnt.setdefault(key, np.zeros(K))
                    for i, c in enumerate(z["classes"]):
                        if int(c) < K: A_[int(c)] += z[key][i]; N_[int(c)] += 1
            if acc:
                keep = [i for i in range(K) if any(cnt[k][i] > 0 for k in cnt)]
                X["explain"][s][a] = dict(labels=[names[i] for i in keep], **{k: [[float(v) for v in acc[k][i] / max(cnt[k][i], 1)] for i in keep] for k in acc})
    return X


BARS = dict(split=(90.0, -5.0), pmnist=(80.0, -10.0))      # fidelity gate of the benchmark study: accuracy at least (%), backward transfer at least (points)


def native_fidelity(bench):
    """The fidelity gate from the native-protocol records of the benchmark campaign (<bench>/native/native_summary.csv):
    {learner: code, split [accuracy %, backward transfer in points], pmnist [...], pass}. Empty when there are no such records."""
    import csv
    f = os.path.join(bench or "", "native", "native_summary.csv"); out = {}
    if not os.path.exists(f): return out
    for r in csv.DictReader(open(f)):
        if r["protocol"] in BARS: out.setdefault(r["arm"], {})[r["protocol"]] = [100 * float(r["acc"]), 100 * float(r["bwt"])]; out[r["arm"]]["seeds"] = int(float(r.get("n", 0) or 0))
    return {a: dict(code="authors' module" if a.startswith("hlop") else "this work", split=v["split"], pmnist=v["pmnist"], seeds=v["seeds"], **{"pass": all(v[p][0] >= BARS[p][0] and v[p][1] >= BARS[p][1] for p in BARS)})
            for a, v in out.items() if all(p in v for p in BARS)}


def rank_transfer(S, PH):
    """Kendall's tau between the benchmark ranking and the clinical ranking (per stream and pooled over the streams with records;
    95 % percentile interval of 10,000 bootstrap resamples of the learners) and the mean change of rank by family, over the
    admitted learners that have benchmark results (S['learners'][a]['bench_acc'])."""
    L = S["learners"]; ST = list(S["streams"]); MISS = list(S.get("pending_streams", []))
    A = [a for a in pk.admitted(S) if L[a].get("bench_acc") is not None]
    if len(A) < 5: raise ValueError("fewer than five learners have both benchmark and clinical results")
    b = np.array([L[a]["bench_acc"] for a in A]); rng = np.random.default_rng(0); tau = {}
    for s in MISS: tau[s] = PH["tau"][s]
    for s in ST + ["all"]:
        c = np.array([np.mean([pk.m(S, a, x, "ba") for x in (ST if s == "all" else s)]) for a in A]); boot = []
        for _ in range(10000):
            i = rng.integers(0, len(A), len(A)); t = pk.kendall_tau(b[i], c[i])
            if t == t: boot.append(t)
        tau[s] = (float(pk.kendall_tau(b, c)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    rb, rc = pk.ranks(b), pk.ranks([np.mean([pk.m(S, a, x, "ba") for x in ST]) for a in A]); sh = lambda f: _mean([rc[i] - rb[i] for i, a in enumerate(A) if L[a]["family"] == f])
    return dict(tau=tau, rank_shift=dict(rehearsal=sh("rehearsal"), analytic=-sh("analytic")))


def evaluate_hypotheses(S, H):
    """The six hypotheses fixed in advance (H: their id, statement and criterion, wording untouched), evaluated on the summary.

    Each entry gets `observed` (LaTeX), `outcome` and `pending`. Outcomes: 'pass', 'fail'; 'open' when the criterion names a
    reported stream that has no records yet and the other streams do not decide it (the row stays marked); 'undecided' when it
    names a stream that the manuscript leaves out (S['report_streams']) and the other streams do not decide it. `pending` also
    marks hypothesis six while it rests on family means. H6 names EWC and HLOP: the change of each learner's own balanced
    accuracy when the windows with fewer than ten votes enter the stream (main grid minus the ten-vote stage); the criterion is
    met when REWIRE is lowered less than both, signs kept (a gain counts as a negative lowering)."""
    ST = list(S["streams"]); MISS = list(S.get("pending_streams", [])); EXC = [x for x in "ABC" if x not in pk.reported(S)]; x = S["stressors"]; g = S["gate"]; out = []
    add = lambda o, r, pend=False: out.append((o, r, bool(pend)))
    later = lambda a_: "open" if a_ else "undecided"                       # not decided by the streams that ran: waiting for records, or left out
    on = "" if not MISS else " on " + " and ".join(pk.sname(S, s) for s in ST)
    t = S["tau"]["all"][0]; add(f"$\\tau={t:.2f}$" + on, "pass" if t < 0.5 else "fail", MISS)
    grads = pk.grads(S); ok = sum(pk.m(S, "rewire", s, "ret") >= max(pk.m(S, a, s, "ret") for a in grads) for s in ST); gone = len(MISS) + len(EXC)
    add(f"{ok} of {len(ST)} streams" + (" so far" if MISS else ("; the third stream was not run" if EXC else "")), "pass" if ok >= 2 else ("fail" if ok + gone < 2 else later(MISS)), MISS)
    eeg = [s for s in "AB" if s in ST]; h3 = [(pk.m(S, "rewire", s, "ba") - pk.m(S, pk.best_grad(S, s), s, "ba"), pk.m(S, "rewire", s, "energy") / min(pk.m(S, a, s, "energy") for a in grads)) for s in eeg]
    met = all(d >= -2 and e <= 0.5 for d, e in h3); wait = [s for s in "AB" if s in MISS]; left = [s for s in "AB" if s in EXC]
    add("; ".join(f"${d:+.1f}$ points, {e:.2f}\\x" for d, e in h3) + (f" ({', '.join(pk.sname(S, s) for s in eeg)})" if wait or left else "") + ("; the second EEG stream was not run" if left and not wait else ""),
        "fail" if not met else (later(wait) if wait or left else "pass"), wait)
    rec = max(g["auroc_cos"], g["auroc_maha"]) >= 0.90; first = f"{g['auroc_cos']:.2f} (cosine), {g['auroc_maha']:.2f} (Mahalanobis)"
    if "B" in MISS: add(first + "; other hospital: no records", "fail" if not rec else "open", rec)      # the first clause alone can decide a failure
    elif "B" in EXC: add(first + "; the second hospital was not run", "fail" if not rec else "undecided")
    else: add(first + f"; {g['share_first']:.0f}\\%", "pass" if rec and g["share_first"] >= 80 else "fail")
    add(f"{x['prev']['rewire'][1]:.1f}\\% against {x['prev']['abl_dualview_ridge'][1]:.1f}\\%", "pass" if x["prev"]["rewire"][1] > x["prev"]["abl_dualview_ridge"][1] else "fail")
    own = x.get("disagree_learner"); fam_only = not own
    if fam_only: own = dict(rewire=x["matrix"]["write"]["disagree"], ewc=x["matrix"]["regular"]["disagree"], hlop=x["matrix"]["structure"]["disagree"])
    add(f"${own['rewire']:+.1f}$ against ${own['ewc']:+.1f}$ and ${own['hlop']:+.1f}$ points" + (" (family means)" if fam_only else ""), "pass" if -own["rewire"] < min(-own["ewc"], -own["hlop"]) else "fail", fam_only)
    return [dict(id=h["id"], statement=h["statement"], criterion=h["criterion"], observed=o, outcome=r, pending=p, **{"pass": r == "pass"}) for h, (o, r, p) in zip(H, out)]


def upgrade_summary(S, bench=None, reports=None, PH=None):
    """Bring a summary written by an earlier copy of this package to the present form, without the run records: the fidelity
    gate is read from the benchmark records, and what follows from it (the admitted learners, the rank comparison, the
    hypotheses) is computed again from the values in the summary. Facts of the data preparation that the earlier summary did
    not carry (patients drawn a second time, the encoder setting chosen) are read from the reports of the run when their
    folder is given. What cannot be computed without the records keeps a mark: hypothesis six, which needs the ten-vote
    stage of REWIRE, EWC and HLOP themselves. Returns the summary; S['upgraded'] lists what was done."""
    from . import OVERLAY
    if S.get("placeholder") or S.get("built_by"): return S
    PH = PH or json.load(open(os.path.join(HERE, "placeholder_summary.json"))); L = S["learners"]; done = []
    for a in [a for a, v in L.items() if v.get("ghost")]: del L[a]                               # stand-in learners of the older fidelity table
    for st_ in S.get("pending_streams", []):                                                     # a stream without records: the stand-in values of this copy, for every learner
        for a in L: L[a]["streams"][st_] = PH["learners"].get(a, PH["learners"]["naive"])["streams"][st_]
        S["refs"]["joint"][st_] = PH["refs"]["joint"][st_]
    fid = {a: v for a, v in native_fidelity(bench).items() if a in L and L[a]["family"] in GRAD} if bench else {}
    if fid:
        for a in L: L[a]["admitted"] = True
        for a, v in fid.items(): L[a]["admitted"] = bool(v["pass"])
        S["fidelity"] = fid; S["pending"] = [p for p in S.get("pending", []) if p != "fidelity"]; done.append("fidelity gate from the benchmark records")
        if "transfer" not in S.get("pending", []) and "main" not in S.get("pending", []):
            S.update(rank_transfer(S, PH)); done.append("rank comparison over the admitted learners")
    else:
        for a in list(S.get("fidelity", {})):
            if a not in L: del S["fidelity"][a]
    if reports and os.path.isdir(reports):
        f = os.path.join(reports, "prepare_report.txt")
        if os.path.exists(f) and "reused_A" not in S.get("counts", {}):
            import re
            txt = open(f).read().split("==== prepare_clinic_data.py"); blk = next((b for b in reversed(txt) if "[A] the streams of the campaign" in b), "")
            got = {int(m.group(1)): int(m.group(2)) for m in re.finditer(r"seed (\d+): .*?returns that had to reuse a patient: (\d+)", blk)}
            if got: S["counts"]["reused_A"] = [got[k] for k in sorted(got)]; done.append("patients drawn a second time, from the preparation report")
        f = os.path.join(reports, "encoder_grid.json")
        if os.path.exists(f) and "selected" not in S.get("encoder", {}):
            S["encoder"]["selected"] = _selected(json.load(open(f))); done.append("encoder setting, from the encoder grid")
    g = S.get("gate", {}); n_gate = 3                                       # run_clinic.py runs the thresholds 0.75 and 0.95 on the first three seeds
    if "gate" not in S.get("pending", []) and "curve_seeds" not in g and "rewire" in L:
        g["curve_seeds"] = {}
        for st_ in S["streams"]:
            E, B = L["rewire"]["streams"][st_]["energy"], L["rewire"]["streams"][st_]["ba"]
            if len(E) <= n_gate or st_ not in g.get("curves", {}): continue
            e5, b5, e3, b3 = float(np.mean(E)), float(np.mean(B)), float(np.mean(E[:n_gate])), float(np.mean(B[:n_gate])); g["curve_seeds"][st_] = {"0.75": n_gate, "0.85": len(E), "0.95": n_gate}
            for tag, pts in g["curves"][st_].items():                       # the earlier copy compared three seeds of the gate with five of the ungated learner
                g["curves"][st_][tag] = [(th, es, da) if abs(th - 0.85) < 1e-9 else (th, 100 * (1 - e5 * (1 - es / 100) / e3), b5 + da - b3) for th, es, da in pts]
        done.append("operating curve of the gate compared with the ungated learner on the same three seeds")
    if not ({"main", "transfer", "returns", "gate", "stressors"} & set(S.get("pending", []))):
        S["hypotheses"] = evaluate_hypotheses(S, PH["hypotheses"]); S["pending"] = [p for p in S["pending"] if p != "hypotheses"]; done.append("hypotheses evaluated again")
    S["built_by"] = OVERLAY + " (upgraded from a summary of an earlier copy)"; S["upgraded"] = done; return S


def _selected(grid):
    """The encoder setting chosen on the development cohort, from encoder_grid.json."""
    b = grid["selected"]; return dict(encoder=b["encoder"], theta=float(b["enc_theta"]), T=int(b["enc_T"]), score=100 * float(b["balanced_acc"]), nrmse=float(b["nrmse"]), rate=float(b["events_per_channel_s"]),
                                      fit_windows=int(grid.get("fit_windows", 0)), test_windows=int(grid.get("test_windows", 0)))


def build_summary(run, cache, bench=None):
    rows = load_rows(run); q = Q(rows); PH = json.load(open(os.path.join(HERE, "placeholder_summary.json"))); S = dict(placeholder=False, pending=[], names=PH["names"])
    if not rows: raise SystemExit(f"no run records under {run}/parts")
    ST = [s for s in "ABC" if q.arms(s, "main")]; MISS = [s for s in "ABC" if s not in ST]; S["streams"] = ST; S["pending_streams"] = MISS   # a stream without records keeps its stand-in values, marked
    if not ST: raise SystemExit(f"no finished unit of the main grid under {run}/parts")
    ph_streams = lambda a, s: PH["learners"].get(a, PH["learners"]["naive"])["streams"][s]

    def block(name, fn, keys):
        """Compute one part; on missing records keep the placeholder part and flag it."""
        try:
            out = fn()
            if out is None: raise KeyError(name)
            S.update(out)
        except (KeyError, IndexError, ValueError, ZeroDivisionError, FileNotFoundError) as e:
            S["pending"].append(name); S.update({k: PH[k] for k in keys if k in PH}); print(f"[report] {name}: no records yet ({type(e).__name__}: {e}); placeholder kept")

    # ---- main: every learner that finished the three streams
    def main():
        L = {}
        for a in q.arms(ST[0], "main"):
            if a == "joint" or not all(q(s, "main", a, "final_ba") for s in ST): continue
            L[a] = dict(label=LABELS.get(a, a), family=FAMILY.get(a, "reference"), admitted=True, bench_acc=None,
                        streams={s: dict(ba=q(s, "main", a, "final_ba", 100), bwt=q(s, "main", a, "bwt", 100), ret=q(s, "main", a, "retention_mean", 100), energy=q(s, "main", a, "lifetime_energy_uJ", 1e-3)) for s in ST})
            for s in MISS: L[a]["streams"][s] = ph_streams(a, s)
        if "rewire" not in L or not any(v["family"] in GRAD for v in L.values()): raise KeyError("the main grid needs REWIRE and at least one gradient baseline on every stream that was run")
        joint = {s: q.m(s, "main", "joint", "final_ba", 100) for s in ST}
        if any(_nan(v) for v in joint.values()): raise KeyError("joint training has not run on all streams")
        for s in MISS: joint[s] = PH["refs"]["joint"][s]
        pairs = {a: [x - y for s in ST for x, y in zip(L["rewire"]["streams"][s]["ba"], L[a]["streams"][s]["ba"])] for a in L if a != "rewire"}
        pv = holm([wilcoxon_exact(d)[0] for d in pairs.values()]); paired = {a: (float(np.mean(d)), *[float(x) for x in boot_ci(d)], float(p)) for (a, d), p in zip(pairs.items(), pv)}
        return dict(learners=L, refs=dict(joint=joint, offline=PH["refs"]["offline"]), paired=paired, stats=dict(pairs=len(next(iter(pairs.values()))), differ=int(sum(p < 0.05 for p in pv)), compared=len(pairs)))
    block("main", main, ["learners", "refs", "paired", "stats"]); real = "main" not in S["pending"]; L = S["learners"]
    off = {}
    for f in glob.glob(os.path.join(run, "parts", "*", "offline", "s*", "offline", "offline.json")):
        r = json.load(open(f)); off.setdefault(r["stream"], []).append(100 * r["final_ba"])
    if "A" in off: S["refs"]["offline"] = {s: float(np.mean(v)) for s, v in off.items()}; S["offline"] = {s: dict(seeds=len(v), mean=float(np.mean(v)), sd=float(np.std(v))) for s, v in off.items()}   # the compact convolutional network trained offline
    elif os.path.exists(os.path.join(run, "offline.json")): S["refs"]["offline"] = json.load(open(os.path.join(run, "offline.json")))
    else: S["pending"].append("offline")

    def need(*arms):
        for a in arms:
            if a not in L: L[a] = dict(PH["learners"][a], ghost=True, admitted=False) if a in PH["learners"] else dict(label=LABELS.get(a, a), family=FAMILY.get(a, "reference"), ghost=True, admitted=False, bench_acc=None, streams=PH["learners"]["naive"]["streams"])

    # ---- fidelity gate: <run>/fidelity.json if it is there, otherwise the native-protocol records of the benchmark campaign.
    #      Only protected gradient baselines stand under the gate; one without a record stays admitted and is not in the table.
    def fidelity():
        f = os.path.join(run, "fidelity.json"); fid = json.load(open(f)) if os.path.exists(f) else native_fidelity(bench)
        fid = {a: v for a, v in fid.items() if a in L and L[a]["family"] in GRAD}
        if not fid: raise FileNotFoundError("fidelity.json, or native-protocol records under the benchmark results folder")
        for a, v in fid.items(): L[a]["admitted"] = bool(v["pass"])
        return dict(fidelity=fid)
    block("fidelity", fidelity, ["fidelity"]); need(*S["fidelity"])

    # ---- rank transfer (needs the benchmark campaign's results folder)
    def transfer():
        if not bench or not real: raise FileNotFoundError("benchmark results folder (--bench)")
        acc = {}
        for f in glob.glob(os.path.join(bench, "*", "shift_none", "rows.json")):
            for r in json.load(open(f)): acc.setdefault(r["arm"], {}).setdefault(r["dataset"], []).append(100 * r["final_acc"])
        for a in L:
            src = "rewire" if a.startswith("rewire_vote") else a
            if src in acc: L[a]["bench_acc"] = float(np.mean([np.mean(v) for v in acc[src].values()]))
        return rank_transfer(S, PH)
    block("transfer", transfer, ["tau", "rank_shift"])
    if "transfer" in S["pending"]:
        for a in L: L[a]["bench_acc"] = PH["learners"].get(a, {}).get("bench_acc")

    grads = [a for a in pk.admitted(S) if L[a]["family"] in GRAD] if real else []
    bestg = lambda s, k: max(grads, key=lambda a: q.m(s, "main", a, k))

    # ---- stressors (ablation stages on stream A)
    def stressors():
        if not real: raise KeyError("main grid")
        fam = lambda f, st, k="final_ba": [100 * (q.m("A", "main", a, k) - q.m("A", st, a, k)) for a in q.arms("A", st) if FAMILY.get(a) == f and not _nan(q.m("A", st, a, k))]
        mat = {f: dict(disagree=_mean(fam(f, "votes10")), novelty=_mean(fam(f, "redraw")), prevalence=_mean(fam(f, "balanced")), leakage=_mean(fam(f, "leak")), boundary=-_mean(fam(f, "mixed"))) for f in ("write", "rehearsal", "regular", "structure", "analytic")}
        if any(_nan(v) for d in mat.values() for v in d.values()): raise KeyError("an ablation stage has no records for some family")
        curve = {f: [(v, _mean([100 * q.m("A", "main" if v == 1 else f"votes{v}", a, "final_ba") for a in q.arms("A", "votes10") if FAMILY.get(a) == f])) for v in (10, 7, 5, 3, 1)] for f in ("write", "rehearsal", "regular", "structure")}
        ar = [a for a in q.arms("A", "redraw")]; nov = _mean([100 * (q.m("A", "redraw", a, "retention_mean") - q.m("A", "main", a, "retention_mean")) for a in ar])
        leak = {a: (100 * q.m("A", "main", a, "final_ba"), 100 * q.m("A", "leak", a, "final_ba")) for a in q.arms("A", "leak") if a in L}
        ran = [a for a in grads if a in q.arms("A", "balanced") and not _nan(q.m("A", "balanced", a, "worst_class"))]      # not every learner ran the ablations
        bg = max(ran, key=lambda a: q.m("A", "main", a, "final_ba")) if ran else bestg("A", "final_ba"); pv = lambda a: (100 * q.m("A", "balanced", a, "worst_class"), 100 * q.m("A", "main", a, "worst_class"))
        prev = {"rewire": pv("rewire"), "abl_dualview_ridge": pv("abl_dualview_ridge"), "ctrl_slda_input": pv("ctrl_slda_input"), "best_gradient": pv(bg)}
        prev.update({a: pv(a) for a in ("hlop", "lwf") if a in q.arms("A", "balanced") and a != bg})
        own = {a: 100 * (q.m("A", "main", a, "final_ba") - q.m("A", "votes10", a, "final_ba")) for a in ("rewire", "ewc", "hlop") if a in q.arms("A", "votes10") and not _nan(q.m("A", "votes10", a, "final_ba"))}
        return dict(stressors=dict(matrix=mat, disagree_curve=curve, novelty_gain=nov, leak=leak, prev=prev, prev_best_gradient=bg, **(dict(disagree_learner=own) if len(own) == 3 else {}), vote_gain=100 * (q.m("A", "main", "rewire_vote", "final_ba") - q.m("A", "main", "rewire", "final_ba")),
                                   kl=dict(hard=q.m("A", "main", "rewire", "kl_votes"), vote=q.m("A", "main", "rewire_vote", "kl_votes")), boundary_drop=_mean([abs(mat[f]["boundary"]) for f in ("regular", "structure")]), boundary_rw=abs(mat["write"]["boundary"])))
    block("stressors", stressors, ["stressors"])

    # ---- returns, gate, costs
    def returns():
        if not real: raise KeyError("main grid")
        bg = bestg("A", "retention_mean"); shown = [a for a in ("rewire", "rewire_gated", "ctrl_slda_input", "replay_iso", "derpp", "hlop", "lwf") if a in L]; shown += [bg] if bg not in shown else []
        phr = PH["returns"]["retention"]; other = lambda s, a, key, k: _ci(q(s, "main", a, k, 100)) if s in ST else tuple(phr.get(a, phr["rewire"])[key])
        ret = {a: dict(new=_ci(q("A", "main", a, "retention_new", 100)), hosp=other("B", a, "hosp", "retention_first_site"), year=other("C", a, "year", "retention_mean")) for a in shown}
        sav = {a: (q.m("A", "main", a, "steps_relearn"), q.m("A", "main", a, "steps_novel"), q.m("A", "main", a, "savings")) for a in shown}
        if any(_nan(x) for v in ret.values() for d in v.values() for x in d[:1]): raise KeyError("retention is missing for a stream")
        return dict(returns=dict(shown=shown, best_gradient=bg, retention=ret, savings={a: tuple(0.0 if _nan(x) else x for x in v) for a, v in sav.items()}, hosp_recover=q.m("B", "main", "rewire", "retention_later_site", 100) if "B" in ST else PH["returns"]["hosp_recover"]))
    block("returns", returns, ["returns"])

    def gate():
        if not real or "rewire_gated" not in L: raise KeyError("gated learner")
        g = dict(auroc_cos=q.m("A", "main", "rewire_gated", "recog_auroc"), auroc_maha=q.m("A", "main", "rewire_gated_maha", "recog_auroc"), auroc_test=q.m("A", "main", "rewire", "recog_auroc_test"),
                 auroc_test_best=max(q.m("A", "main", a, "recog_auroc_test") for a in L if not _nan(q.m("A", "main", a, "recog_auroc_test"))),
                 auroc_ci=[_ci(q("A", "main", "rewire_gated", "recog_auroc"))[1:], _ci(q("A", "main", "rewire_gated_maha", "recog_auroc"))[1:], _ci(q("A", "main", "rewire", "recog_auroc_test"))[1:]],
                 share_within=100 * q.m("A", "main", "rewire_gated", "written_within"), share_first=100 * q.m("B", "main", "rewire_gated", "written_first_site") if "B" in ST else PH["gate"]["share_first"], share_later=100 * q.m("B", "main", "rewire_gated", "written_later_site") if "B" in ST else PH["gate"]["share_later"],
                 energy_saved=100 * (1 - q.m("A", "main", "rewire_gated", "lifetime_energy_uJ") / q.m("A", "main", "rewire", "lifetime_energy_uJ")), acc_cost=100 * (q.m("A", "main", "rewire", "final_ba") - q.m("A", "main", "rewire_gated", "final_ba")), curves={})
        for s in MISS: g["curves"][s] = PH["gate"]["curves"][s]
        g["curve_seeds"] = {}
        for s in ST:
            g["curves"][s] = {}; g["curve_seeds"][s] = {}
            for tag, arm in (("cos", "rewire_gated"), ("maha", "rewire_gated_maha")):
                pts = []
                for th, st in ((0.75, "gate075"), (0.85, "main"), (0.95, "gate095")):                 # the other thresholds ran on fewer seeds: the ungated learner is taken on the same seeds
                    sd_ = sorted({r["seed"] for r in rows if r["stream"] == s and r["stage"] == st and r["arm"] == arm}); g["curve_seeds"][s]["%.2f" % th] = len(sd_)
                    base = lambda k: _mean([r[k] for r in rows if r["stream"] == s and r["stage"] == "main" and r["arm"] == "rewire" and r["seed"] in sd_])
                    pts.append((th, 100 * (1 - q.m(s, st, arm, "lifetime_energy_uJ") / base("lifetime_energy_uJ")), 100 * (q.m(s, st, arm, "final_ba") - base("final_ba"))))
                g["curves"][s][tag] = pts
        if any(_nan(x) for v in g.values() if isinstance(v, float) for x in [v]) or any(_nan(x) for s in g["curves"].values() for c in s.values() for p in c for x in p): raise KeyError("gate records incomplete")
        return dict(gate=g)
    block("gate", gate, ["gate"])

    def costs():
        if not real: raise KeyError("main grid")
        shown = [a for a in ("rewire", "rewire_gated", "replay_iso", "derpp", "hlop", "lwf", "naive") if a in L]; base = q.m("A", "main", "naive", "energy_admission_uJ")
        c = {a: (q.m("A", "main", a, "energy_admission_uJ"), 0.0 if L[a]["family"] in ("write", "analytic") or a == "naive" else max(0.0, q.m("A", "main", a, "energy_admission_uJ") - base), q.m("A", "main", a, "energy_recurrence_uJ")) for a in shown}
        cheapest = min(grads + ["naive"], key=lambda a: q.m("A", "main", a, "energy_recurrence_uJ")); c[cheapest] = c.get(cheapest, (q.m("A", "main", cheapest, "energy_admission_uJ"), 0.0, q.m("A", "main", cheapest, "energy_recurrence_uJ")))
        probe = q.m("A", "main", "rewire_gated", "energy_probe_uJ")
        return dict(costs=dict(shown=shown, cheapest_gradient=cheapest, probe_rw=0.0 if _nan(probe) else probe, **c), standing_kb=q.m("A", "main", "rewire", "standing_bytes") / 1024)
    block("costs", costs, ["costs", "standing_kb"])

    # ---- operations on the sums (stage ops on stream B)
    def ops():
        files = glob.glob(os.path.join(run, "parts", "B", "ops", "s*", "ops", "ops.json")) or glob.glob(os.path.join(run, "parts", "*", "ops", "s*", "ops", "ops.json")); R = [json.load(open(f)) for f in files]
        if not R: raise FileNotFoundError("ops.json")
        on = R[0].get("stream", "B"); parts = R[0].get("parts_added", "hospital 1 and hospital 2"); both = "one memory written with both hospitals" if on == "B" else "one memory written with both halves of the patients"
        mx = lambda k, f: max(r[k][f] for r in R if k in r); mn = lambda k: min(r[k]["identical"] for r in R if k in r); tr = lambda k: int(sum(r[k]["trials"] for r in R if k in r))
        table = [dict(op=op, against=against, trials=tr(key), diff=mx(key, "diff"), identical=mn(key)) for key, op, against in
                 (("order", "Order of writing", "the same samples in stream order"), ("site", "Site addition", both), ("delete", "Patient deletion", "a memory refitted without the patient"))]
        table += [dict(op="Patient deletion, integer sums", against="a memory refitted without the patient", trials=tr("delete_integer"), diff=0.0 if all(r["delete_integer"]["bit_identical"] for r in R) else float("nan"), identical=100.0),
                  dict(op="Vote-weighted write", against="a discriminant fitted with fractional class membership", trials=tr("vote"), diff=mx("vote", "diff"), identical=100.0)]
        return dict(ops=dict(n_perm=R[0]["order"]["trials"], n_del=tr("delete"), order=mx("order", "diff"), site=mx("site", "diff"), delete=mx("delete", "diff"), identical=mn("delete"), table=table,
                             stream=on, parts_added=parts, ece_before=_need(q.m("B", "main", "rewire", "ece_site2")) if "B" in ST else PH["ops"]["ece_before"], ece_after=_need(q.m("B", "main", "rewire", "ece_site2_prior")) if "B" in ST else PH["ops"]["ece_after"]))
    block("ops", ops, ["ops"])

    # ---- census, schedules, calibration, retention curves, encoder, hardware
    def census():
        c = json.load(open(os.path.join(cache, "A_census.json"))); cc = json.load(open(os.path.join(cache, "C_census.json"))) if os.path.exists(os.path.join(cache, "C_census.json")) else dict(windows=PH["counts"]["spectra_C"]); n = {SHORT.get(k, k): v for k, v in c["per_class"].items() if k != "spsw"}
        sched = {s: PH["schedules"][s] for s in MISS}
        for s in ST:
            r = next(r for r in rows if r["stream"] == s and r["stage"] == "main"); names = SHORT if s != "C" else {}
            sched[s] = [(SHORT.get(ALL_CLASSES[c], str(c)) if s != "C" and c >= 0 else f"m{t}", k, 1 if site == 1 else 2) for t, (c, k, site) in enumerate(r["schedule"])]
        rA = next(r for r in rows if r["stream"] == "A" and r["stage"] == "main"); rB = next((r for r in rows if r["stream"] == "B" and r["stage"] == "main"), None)
        return dict(census=dict(patients={k: v["patients"] for k, v in n.items()}, windows={k: v["windows"] for k, v in n.items()}, votes=c["votes"]), schedules=sched,
                    counts=dict(patients_A=c["patients"], windows_A=c["windows"], spectra_C=cc["windows"], recur_A=int(rA["config"]["n_recur"]), chunks_B=int(rB["n_chunks"] - rA["n_chunks"]) if rB else PH["counts"]["chunks_B"],
                                cases_C=cc.get("patients"), calendar_C=cc.get("calendar"),
                                reused_A=[int(next(r for r in rows if r["stream"] == "A" and r["stage"] == "main" and r["seed"] == sd)["reused_patients"]) for sd in sorted({r["seed"] for r in rows if r["stream"] == "A" and r["stage"] == "main"})]))
    block("census", census, ["census", "schedules", "counts"])

    def calibration():
        if not real: raise KeyError("main grid")
        ks = [a for a in ("rewire_vote", "rewire", "ctrl_slda_input", "replay_iso", "hlop", "lwf") if a in L]; rel = {}
        for a in [k for k in ("rewire_vote", "rewire", "replay_iso") if k in L]:
            conf, hit = [], []
            for f in glob.glob(os.path.join(run, "parts", "A", "main", "s*", "*", f"pred_{a}_s*.npz")):
                z = np.load(f); conf.append(z["conf"]); hit.append(z["pred"] == z["y"])
            conf, hit = np.concatenate(conf), np.concatenate(hit); edges = np.linspace(0, 1, 6)
            rel[a] = [(float(conf[m].mean()), float(hit[m].mean())) for m in [(conf > lo) & (conf <= hi) for lo, hi in zip(edges[:-1], edges[1:])] if m.any()]
        return dict(calibration=dict(reliability=rel, ece={a: q.m("A", "main", a, "ece") for a in ks}, kl={a: q.m("A", "main", a, "kl_votes") for a in ks}))
    block("calibration", calibration, ["calibration"])

    def retention_curves():
        sx = "B" if "B" in ST else ST[0]; out = {}; ks = [a for a in ("rewire", bestg(sx, "final_ba")) if a in L]
        for a in ks:
            r = next(r for r in rows if r["stream"] == sx and r["stage"] == "main" and r["arm"] == a); n = r["n_chunks"]; b = sum(1 for v in r["visits"] if v["site"] == 1)
            out[a] = {SHORT[ALL_CLASSES[int(c)]]: [100 * v if v == v else float("nan") for v in cur] for c, cur in r["curve"].items() if any(v == v for v in cur)}
        return dict(retention_curves=dict(learners=ks, n_chunks=n, boundary=b, curves=out, stream=sx))
    block("retention_curves", retention_curves, ["retention_curves"])

    def encoder():
        G_ = json.load(open(os.path.join(cache, "encoder_grid.json"))); g = G_["grid"]; th, T = sorted({r["enc_theta"] for r in g}), sorted({r["enc_T"] for r in g}); sel = lambda e, k, **kw: _mean([r[k] for r in g if r["encoder"] == e and all(r[a] == b for a, b in kw.items())])
        return dict(encoder=dict(theta=th, T=T, nrmse={e: [sel(e, "nrmse", enc_theta=t) for t in th] for e in ("delta", "band")}, rate={e: [sel(e, "events_per_channel_s", enc_theta=t) for t in th] for e in ("delta", "band")},
                                 probe={e: [100 * sel(e, "balanced_acc", enc_T=t) for t in T] for e in ("delta", "band")}, **(dict(selected=_selected(G_)) if "selected" in G_ else {})))
    block("encoder", encoder, ["encoder"])
    def stability():
        """Per stream, learner and seed: the mean absolute change of the recall of a class from one chunk to the next (points), on the
        test cohort, over the classes admitted so far. Low values: predictions that stay put between updates."""
        out = {}
        for r in rows:
            if r.get("stage") != "main" or not r.get("curve"): continue
            d = []
            for cur in r["curve"].values():
                a = 100 * np.array([np.nan if (v is None or v != v) else v for v in cur], float); dd = np.abs(np.diff(a)); d += list(dd[~np.isnan(dd)])
            if d: out.setdefault(r["stream"], {}).setdefault(r["arm"], []).append(float(np.mean(d)))
        if not out: raise KeyError("no recall curves in the records of the main grid")
        return dict(stability=out)
    block("stability", stability, ["stability"])
    block("hardware", lambda: dict(hardware=json.load(open(os.path.join(run, "hardware.json")))), ["hardware"])
    need(*[k for k in list(S["returns"]["shown"]) + list(S["costs"]["shown"]) + list(S["stressors"]["leak"]) + [k for k in S["stressors"]["prev"] if k not in S["names"]] + list(S["calibration"]["ece"]) + list(S["retention_curves"]["learners"])])

    # ---- the hypotheses fixed in advance, evaluated on the computed parts
    def hypotheses():
        if set(S["pending"]) & {"main", "transfer", "returns", "gate", "stressors"}: raise KeyError("a part the hypotheses rest on is pending")
        return dict(hypotheses=evaluate_hypotheses(S, PH["hypotheses"]))
    block("hypotheses", hypotheses, ["hypotheses"])
    try: S["extras"] = build_extras(run, cache, rows, ST)
    except Exception as e:
        import traceback; traceback.print_exc(); print(f"[report] the material for the composite figures could not be built ({type(e).__name__}: {e}); the figures fall back to their short form")
    S["run"] = dict(folder=os.path.basename(os.path.normpath(run)), units=len(glob.glob(os.path.join(run, "parts", "*", "*", "s*", "*", "DONE"))), rows=len(rows), streams=ST,
                    seeds={s: sorted({r["seed"] for r in rows if r["stream"] == s and r["stage"] == "main"}) for s in ST}, stages=sorted({r["stage"] for r in rows}))
    from . import OVERLAY
    S["pending"] = [p for p in S["pending"] if p]; S["built_by"] = OVERLAY; return S
