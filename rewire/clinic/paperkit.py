"""paperkit: one results summary -> every number and table of the paper (the figures are drawn by figkit).

The same module serves two callers:
  * the experiment pipeline (rewire/clinic/report.py builds the summary from the run records), and
  * plotting.py --placeholder (a synthetic summary, so that the paper can be laid out before any run).
With placeholder=True every value is wrapped in \\ph{...} and every figure carries a stamp, which keeps the
notice of the LaTeX class on each page until real results replace them.
"""
import json, math, os, re
import numpy as np

FAMILIES = {  # key: (label, colour, marker)   -- fixed order, never cycled; all pairs checked for colour-vision deficiencies
    "write": ("Write-only (this work)", "#2166ac", "o"),
    "rehearsal": ("Rehearsal", "#b2182b", "s"),
    "regular": ("Regularization", "#bfa01f", "^"),
    "structure": ("Structure and projection", "#4a9cc7", "D"),
    "analytic": ("Analytic and prototype", "#e3708a", "v"),
    "reference": ("Reference", "#8a8a8a", "X"),
}
STREAMS = {"A": "Stream A: hospital 1", "B": "Stream B: hospital 1 then 2", "C": "Stream C: mass spectra"}
STRESSORS = [("disagree", "Expert disagreement"), ("novelty", "Patient novelty"), ("prevalence", "Natural prevalence"),
             ("leakage", "Patient-wise split"), ("boundary", "No task boundaries")]
GRADIENT = ("rehearsal", "regular", "structure")


# ---------------------------------------------------------------------------------------------------- streams of a manuscript
# A manuscript may report fewer streams than the study planned: the line "% paperkit streams: A C" in main.tex names those it
# reports. A stream that is not named is left out of the numbers, the tables and the figures: no stand-in values and no empty
# panels. Without the line every stream is reported, and a stream without records keeps marked stand-ins. When the second
# hospital (B) is left out, the streams are named by their content, so that no gap in the letters shows.
CONTENT = {"A": ("EEG stream", "EEG", "one hospital"), "B": ("second-hospital stream", "Hospital 2", "hospital 1 then 2"), "C": ("spectra stream", "Spectra", "four laboratories")}


def manuscript_streams(text):
    """The streams a manuscript reports, from its line "% paperkit streams: A C"; None when the line is missing."""
    m = re.search(r"^%\s*paperkit streams:\s*([ABC](?:[\s,]+[ABC])*)\s*$", text or "", flags=re.M)
    return [x for x in "ABC" if x in m.group(1)] if m else None


def reported(S): return [x for x in "ABC" if x in (S.get("report_streams") or "ABC")]
def by_content(S): return "B" not in reported(S)
def missing(S): return [x for x in S.get("pending_streams", []) if x in reported(S)]      # reported streams without records: their values stay marked


def sname(S, s, cap=False):
    """'EEG stream' / 'spectra stream' when the streams are named by content, otherwise 'stream A'."""
    n = CONTENT[s][0] if by_content(S) else "stream " + s; return n[0].upper() + n[1:] if cap else n


def sref(S, s): return ("the " if by_content(S) else "") + sname(S, s)                    # in running text: 'the EEG stream', 'stream A'
def stitle(S, s): return (sname(S, s, True) + ": " + CONTENT[s][2]) if by_content(S) else STREAMS[s]
def sshort(S, s): return CONTENT[s][1] if by_content(S) else "Stream " + s


def restrict(S, rs):
    """The summary as a manuscript that reports only the streams rs sees it. Values pooled over the streams are kept as they
    are, so leaving out a stream that has records is refused; a stream without records simply disappears."""
    rs = [x for x in "ABC" if x in rs]; gone = [x for x in (S.get("streams") or []) if x not in rs]
    if gone: raise SystemExit(f"the manuscript leaves out stream {', '.join(gone)}, which has records; the values pooled over the streams include it. Rebuild the summary without that stream first.")
    S = dict(S); S["report_streams"] = rs; S["streams"] = [x for x in (S.get("streams") or list("ABC")) if x in rs]; S["pending_streams"] = [x for x in S.get("pending_streams", []) if x in rs]
    if not S.get("placeholder") and S.get("hypotheses") and not ({"main", "transfer", "returns", "gate", "stressors"} & set(S.get("pending", []))):
        try: from .report import evaluate_hypotheses
        except ImportError: from report import evaluate_hypotheses
        S["hypotheses"] = evaluate_hypotheses(S, [dict(id=h["id"], statement=h["statement"], criterion=h["criterion"]) for h in S["hypotheses"]])
    return S


def fam(S, k): return S["learners"][k]["family"]
def col(S, k): return FAMILIES[fam(S, k)][1]
def mk(S, k): return FAMILIES[fam(S, k)][2]
def lab(S, k): return S["learners"][k]["label"]
def admitted(S): return [k for k, v in S["learners"].items() if v["admitted"] and not v.get("ghost")]
def m(S, k, s, q): return float(np.mean(S["learners"][k]["streams"][s][q]))
def sd(S, k, s, q):
    v = S["learners"][k]["streams"][s][q]; return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
def grads(S): return [k for k in admitted(S) if fam(S, k) in GRADIENT]
def best_grad(S, s, q="ba"): return max(grads(S), key=lambda k: m(S, k, s, q))


def kendall_tau(a, b):
    """Kendall's tau-b (ties handled), small n."""
    a, b = np.asarray(a, float), np.asarray(b, float); n = len(a); c = d = ta = tb = 0
    for i in range(n):
        for j in range(i + 1, n):
            x, y = np.sign(a[i] - a[j]), np.sign(b[i] - b[j])
            if x == 0 and y == 0: continue
            if x == 0: ta += 1
            elif y == 0: tb += 1
            elif x == y: c += 1
            else: d += 1
    den = math.sqrt((c + d + ta) * (c + d + tb)); return (c - d) / den if den else float("nan")


def ranks(values):
    """Rank 1 = best (largest); ties share the mean rank."""
    v = np.asarray(values, float); order = (-v).argsort(); r = np.empty(len(v)); r[order] = np.arange(1, len(v) + 1)
    for x in np.unique(v): r[v == x] = r[v == x].mean()
    return r


# ---------------------------------------------------------------------------------------------------- numbers
def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def sci(x):
    e = int(math.floor(math.log10(abs(x)))) if x else 0; return f"${x / 10 ** e:.1f}\\times10^{{{e}}}$"
def thousands(n): return f"{int(n):,}".replace(",", "{,}")


def sg(x, d=1):
    """A signed number for the text, in math mode: $+2.0$, $-0.1$, $0.0$."""
    t = f"{x:+.{d}f}"; return "$" + (t[1:] if float(t) == 0 else t) + "$"


def rank_moves(S):
    """Mean change of rank from the benchmarks to the clinic by family (positive: ranks higher in the clinic), over the admitted
    learners that took part in both campaigns; with the two rankings themselves."""
    L = S["learners"]; ST = S.get("streams") or list("ABC"); A = [k for k in admitted(S) if isinstance(L[k].get("bench_acc"), (int, float))]
    bench = ranks([L[k]["bench_acc"] for k in A]); clin = ranks([np.mean([m(S, k, s, "ba") for s in ST]) for k in A])
    fams = [f for f in FAMILIES if any(fam(S, k) == f for k in A)]
    return {f: float(np.mean([bench[i] - clin[i] for i, k in enumerate(A) if fam(S, k) == f])) for f in fams}, A, bench, clin


def top(S, s, q="ba"):
    """The most accurate admitted learner of a stream."""
    return max(admitted(S), key=lambda k: m(S, k, s, q))


DERIVATIONS = ["Fp1--F7", "F7--T3", "T3--T5", "T5--O1", "Fp2--F8", "F8--T4", "T4--T6", "T6--O2", "Fp1--F3", "F3--C3", "C3--P3", "P3--O1", "Fp2--F4", "F4--C4", "C4--P4", "P4--O2"]


def _species(label):
    """'S. aureus R' -> 'resistant \\textit{S. aureus}' (class names of the spectra, for the text)."""
    sp, ph = label.rsplit(" ", 1); return ("resistant" if ph == "R" else "susceptible") + " \\textit{" + sp + "}"


def stability(S, s_, ks):
    """Mean over the seeds of the chunk-to-chunk change of per-class recall (points), for the learners ks of stream s_ that have a value."""
    st = (S.get("stability") or {}).get(s_, {}); return {k: float(np.mean(st[k])) for k in ks if k in st and len(st[k])}


def gradient_trained(S): return [k for k, v in S["learners"].items() if not v.get("ghost") and (v["family"] in GRADIENT or k == "naive")]   # every learner trained with gradients, the unranked one and fine-tuning included


def _three_stream_values(S, rs, ran):
    """Values that the text with three streams quotes beyond those of the two-stream text. A value the summary cannot give is None."""
    M = {k: None for k in ("vAccJointB", "vRetRwB", "vRetBgB", "vVolRwA", "vVolRwB", "vVolJointA", "vVolJointB", "vVolGradLo", "vVolGradHi", "vHtwoRw", "vHtwoJoint", "vHtwoGradLo", "vHtwoGradHi", "vPairGradLo", "vPairGradHi", "vPairGradP", "vEftA", "vEftB")}
    for s_ in rs:
        try: M["vEratio" + s_] = f2(m(S, "rewire", s_, "energy") / min(m(S, k, s_, "energy") for k in grads(S)))
        except (KeyError, ValueError, ZeroDivisionError): M["vEratio" + s_] = None
    try:
        if "B" in rs:
            M["vAccJointB"] = f1(S["refs"]["joint"]["B"]); M["vRetRwB"] = f1(m(S, "rewire", "B", "ret")); M["vRetBgB"] = f1(max(m(S, k, "B", "ret") for k in grads(S)))
    except (KeyError, TypeError): pass
    try:                                                                  # stability of per-class recall on the two EEG streams
        g = []
        for s_ in "AB":
            if s_ not in rs: continue
            v = stability(S, s_, ["rewire", "joint"] + [k for k in gradient_trained(S)]); M["vVolRw" + s_], M["vVolJoint" + s_] = f1(v["rewire"]), f1(v["joint"]); g += [v[k] for k in gradient_trained(S) if k in v]
        if g: M["vVolGradLo"], M["vVolGradHi"] = f1(min(g)), f1(max(g))
    except (KeyError, TypeError): pass
    try:
        st = S["extras"]["sites"]["B"]; g = [st[k]["2"][0] for k in gradient_trained(S) if k in st and "2" in st[k]]
        M["vHtwoRw"], M["vHtwoJoint"], M["vHtwoGradLo"], M["vHtwoGradHi"] = f1(st["rewire"]["2"][0]), f1(st["joint"]["2"][0]), f1(min(g)), f1(max(g))
    except (KeyError, TypeError, ValueError): pass
    for s_ in "AB":                                                        # lifetime energy of REWIRE in per cent of that of fine-tuning, the unprotected reference (it is not one of the baselines)
        try:
            if s_ in ran: M["vEft" + s_] = f1(100 * m(S, "rewire", s_, "energy") / m(S, "naive", s_, "energy"))
        except (KeyError, TypeError, ZeroDivisionError): pass
    try:
        P = [S["paired"][k] for k in gradient_trained(S) if k in S["paired"]]
        if P: M["vPairGradLo"], M["vPairGradHi"], M["vPairGradP"] = f1(min(q[0] for q in P)), f1(max(q[0] for q in P)), f"{max(q[3] for q in P):.3f}"
    except (KeyError, TypeError): pass
    return M


def macros(S, hardware=True):
    """Every number quoted in the text, by macro name (without the backslash). A value that the summary does not hold is None;
    it is written as a marked gap. `hardware`: also the values of the chip measurement (left out when the manuscript does not use them)."""
    A = admitted(S); L = S["learners"]; M = {}; rs = reported(S)
    real = [k for k in L if not L[k].get("ghost")]; M["vNrun"] = str(len(real))
    M["vNtransfer"] = str(sum(isinstance(L[k].get("bench_acc"), (int, float)) for k in A))      # admitted learners that also have benchmark results: the ones in the rank comparison
    c = S["counts"]
    M["vNpatA"], M["vNsegA"], M["vNspecC"] = thousands(c["patients_A"]), thousands(c["windows_A"]), thousands(c["spectra_C"])
    M["vNrecurA"], M["vNchunksB"] = str(c["recur_A"]), str(c["chunks_B"])
    ru = c.get("reused_A"); M["vReuseTotal"] = None if ru is None else str(int(sum(ru))); M["vReuseSeeds"] = None if ru is None else str(sum(1 for v in ru if v))
    cal = (c.get("calendar_C") or {}).get("A", {}).get("months"); sch = S.get("schedules", {}).get("C")
    if cal and sch:                                                       # stream C: the chunks of laboratory A that are development data, and those in the stream
        n_a = sum(1 for _, _, site in sch if site == 1); n_dev = len(cal) - n_a
        M["vNchunksLabA"], M["vNdevChunksC"], M["vNdevC"] = str(n_a), str(n_dev), thousands(sum(v[0] for v in list(cal.values())[:n_dev]))
    else: M["vNchunksLabA"] = M["vNdevChunksC"] = M["vNdevC"] = None
    t = S["tau"]; M["vTauAll"], M["vTauAllLo"], M["vTauAllHi"] = f2(t["all"][0]), f2(t["all"][1]), f2(t["all"][2])
    for s in rs: M["vTau" + s] = f2(t[s][0])
    try: M["vRankMoveMax"] = f1(max(abs(v) for v in rank_moves(S)[0].values()))
    except (ValueError, KeyError, TypeError): M["vRankMoveMax"] = None
    rs = reported(S); er = []; ran = [x for x in (S.get("streams") or list("ABC")) if x in rs]
    for s in rs:
        bg = best_grad(S, s); M["vAccRw" + s] = f1(m(S, "rewire", s, "ba")); M["vAccBg" + s] = f1(m(S, bg, s, "ba"))
        cheapest = min(m(S, k, s, "energy") for k in grads(S))
        if s in ran: er.append(m(S, "rewire", s, "energy") / cheapest)
    M["vEratioLo"], M["vEratioHi"] = f2(min(er)), f2(max(er))
    M["vAccJointA"], M["vAccJointC"], M["vAccOfflineA"] = f1(S["refs"]["joint"]["A"]), f1(S["refs"]["joint"]["C"]), f1(S["refs"]["offline"]["A"])
    tc = top(S, "C"); M["vAccTopC"] = f1(m(S, tc, "C", "ba")); M["vEtopC"] = f"{m(S, tc, 'C', 'energy') / m(S, 'rewire', 'C', 'energy'):.0f}"
    st = S["stats"]; M["vNpairs"], M["vNdiffer"], M["vNcompared"] = str(st["pairs"]), str(st["differ"]), str(st["compared"])
    pb = S["paired"].get(best_grad(S, "A"))                                # REWIRE against the best gradient baseline of stream A, over the stream-seed pairs
    M["vPairBgLo"], M["vPairBgHi"] = (f1(pb[1]), f1(pb[2])) if pb else (None,) * 2   # its 95 % interval; the difference itself is vPairGradLo when it is the smallest (a statement in claims)
    x = S["stressors"]; mx = x["matrix"]
    M["vDisWrite"], M["vDisReg"], M["vDisStruct"] = sg(mx["write"]["disagree"]), sg(mx["regular"]["disagree"]), sg(mx["structure"]["disagree"])
    M["vVoteGain"] = sg(x["vote_gain"]); M["vVoteKL"], M["vHardKL"] = f2(x["kl"]["vote"]), f2(x["kl"]["hard"])
    ece = S.get("calibration", {}).get("ece", {}); M["vEceVote"], M["vEceHard"] = (f2(ece["rewire_vote"]), f2(ece["rewire"])) if "rewire_vote" in ece and "rewire" in ece else (None, None)
    M["vNoveltyGain"] = f1(x["novelty_gain"]); M["vNovWrite"] = f1(mx["write"]["novelty"])
    lk = {k: b - a for k, (a, b) in x["leak"].items()}; M["vLeakLo"], M["vLeakHi"] = sg(min(v for k, v in lk.items() if k != "rewire")), sg(max(v for k, v in lk.items() if k != "rewire")); M["vLeakRw"] = f1(lk["rewire"])
    M["vPrevWorstRw"], M["vPrevWorstRidge"], M["vPrevWorstGrad"] = (f1(x["prev"][k][1]) for k in ("rewire", "abl_dualview_ridge", "best_gradient"))
    for tag, f in (("Write", "write"), ("Reh", "rehearsal"), ("Reg", "regular"), ("Struct", "structure"), ("Ana", "analytic")): M["vBnd" + tag] = sg(mx[f]["boundary"])
    r = S["returns"]
    for tag, key, s in (("New", "new", "A"), ("Hosp", "hosp", "B"), ("Year", "year", "C")):
        if s not in rs: continue
        M["vRetRw" + tag] = f1(r["retention"]["rewire"][key][0])
        M["vRetBg" + tag] = f1(max(m(S, k, s, "ret") for k in grads(S))) if s in ran and s == "C" else f1(r["retention"][r["best_gradient"]][key][0])   # stream C: the best gradient baseline of that stream; EEG: the best one of stream A, at that kind of return
    if "B" in rs: M["vHospRecover"] = f1(r["hosp_recover"])
    sv = r["savings"]; bgr = r["best_gradient"]; M["vSavRw"], M["vSavBg"] = sg(sv["rewire"][2], 2), sg(sv[bgr][2], 2)
    M["vSavStepsRwOld"], M["vSavStepsRwNew"], M["vSavStepsBgOld"], M["vSavStepsBgNew"] = f1(sv["rewire"][0]), f1(sv["rewire"][1]), f1(sv[bgr][0]), f1(sv[bgr][1])
    M["vBwtRwA"] = sg(m(S, "rewire", "A", "bwt")); reh = [m(S, k, "A", "bwt") for k in A if fam(S, k) == "rehearsal"]; oth = [m(S, k, "A", "bwt") for k in A if fam(S, k) in ("regular", "structure") or k == "naive"]
    M["vBwtRehLo"], M["vBwtRehHi"], M["vBwtGradLo"], M["vBwtGradHi"] = sg(min(reh)), sg(max(reh)), sg(min(oth)), sg(max(oth))
    g = S["gate"]; M["vAurocCosA"], M["vAurocMahaA"], M["vAurocTest"], M["vAurocTestBest"] = (f2(g[k]) for k in ("auroc_cos", "auroc_maha", "auroc_test", "auroc_test_best"))
    ci = g.get("auroc_ci"); M["vAurocCosLo"], M["vAurocCosHi"], M["vAurocMahaLo"], M["vAurocMahaHi"] = (f2(ci[0][0]), f2(ci[0][1]), f2(ci[1][0]), f2(min(ci[1][1], 1.0))) if ci else (None,) * 4
    M["vWriteShareA"], M["vShareFirst"], M["vShareLater"] = (f"{g[k]:.0f}" for k in ("share_within", "share_first", "share_later"))
    wr = S.get("extras", {}).get("returns", {}).get("C", {}).get("rewire_gated", {}).get("written"); M["vWriteShareC"] = f"{np.mean(wr):.0f}" if wr else None
    for s in "AC":                                                         # the gate at its default threshold against the ungated learner: energy (per cent more) and balanced accuracy (points)
        pt = next((q for q in g["curves"].get(s, {}).get("cos", []) if abs(q[0] - 0.85) < 1e-9), None)
        M["vGateEnergy" + s], M["vGateAcc" + s] = (f"{-pt[1]:.0f}", sg(pt[2])) if pt else (None, None)
    cst = S["costs"]; M["vReadmRw"], M["vProbeRw"], M["vReadmBg"] = thousands(round(cst["rewire"][2])), thousands(round(cst["probe_rw"])), thousands(round(cst[cst["cheapest_gradient"]][2]))
    M["vStandKB"] = thousands(S["standing_kb"])
    o = S["ops"]; M["vOpsNperm"], M["vOpsNdel"] = str(o["n_perm"]), str(o["n_del"])
    M["vOpsOrder"], M["vOpsSite"], M["vOpsDelete"] = sci(o["order"]), sci(o["site"]), sci(o["delete"])
    M["vOpsIdentical"] = f1(o["identical"]); M["vOpsOrderIdentical"] = f1(next((r_["identical"] for r_ in o.get("table", []) if r_["op"] == "Order of writing"), float("nan")))
    M["vEceBefore"], M["vEceAfter"] = f2(o["ece_before"]), f2(o["ece_after"])
    ex = S.get("extras", {}).get("explain", {}); ea = ex.get("A", {}).get("rewire"); ec = ex.get("C", {}).get("rewire")
    for k in ("vOccDerivMax", "vOccDerivTop", "vOccDerivShare", "vOccSecMax", "vOccMzMax", "vOccMzTop", "vOccMzShare"): M[k] = None
    if ea and "imp_deriv" in ea:                                           # occlusion on stream A: fall of the probability of the true class, in points
        D_ = 100 * np.array(ea["imp_deriv"], float); i, j = np.unravel_index(np.nanargmax(D_), D_.shape)
        M["vOccDerivMax"], M["vOccDerivShare"] = f"{D_[i, j]:.0f}", f"{100 * np.mean(D_ > 5):.0f}"; M["vOccDerivTop"] = f"{ea['labels'][i]} at {DERIVATIONS[j] if D_.shape[1] == len(DERIVATIONS) else 'derivation %d' % (j + 1)}"
        if "imp_time" in ea: M["vOccSecMax"] = f1(float(np.nanmax(np.abs(100 * np.array(ea["imp_time"], float)))))
    if ec and "imp_mz" in ec:
        Z = 100 * np.array(ec["imp_mz"], float); i, j = np.unravel_index(np.nanargmax(Z), Z.shape); lo = 2.0 + 0.3 * j
        M["vOccMzMax"], M["vOccMzShare"] = f1(Z[i, j]), f"{100 * np.mean(np.abs(Z) < 2):.0f}"; M["vOccMzTop"] = f"{_species(ec['labels'][i])} at {lo:.1f}--{lo + 0.3:.1f}\\,kDa"
    sel = S.get("encoder", {}).get("selected"); M["vEncTheta"], M["vEncT"] = (f"{sel['theta']:g}", str(sel["T"])) if sel else (None, None)
    if hardware: hw = S["hardware"]; M["vHwMs"], M["vHwUJ"], M["vHwRatio"] = f1(hw["ms"]), f1(hw["uJ"]), f"{hw['ratio']:.0f}"; M["vHwAccSim"], M["vHwAccChip"], M["vHwIdleW"], M["vHwActiveW"] = f1(hw["acc_float"]), f1(hw["acc_4bit"]), f2(hw["idle_W"]), f2(hw["active_W"])
    M.update(_three_stream_values(S, rs, ran))
    for k in list(M):                                                     # a stream the manuscript leaves out has no values in it
        if (k in ONLY_B and "B" not in rs) or (k in ONLY_C and "C" not in rs): del M[k]
    return M


def claims(S):
    """Statements of direction that the text of the manuscript makes in words. Each is checked against the summary when the
    manuscript is filled, so that a sentence cannot stay when the records no longer bear it out. Returns (statement, holds)."""
    L = S["learners"]; A = admitted(S); g = S["gate"]; x = S["stressors"]; mx = x["matrix"]; out = []; add = lambda t, ok: out.append((t, bool(ok)))
    ran = [q for q in (S.get("streams") or "ABC")]; joint = S["refs"]["joint"]; r = S["returns"]
    add("exactly one learner missed the fidelity gate, elastic weight consolidation", [k for k, v in L.items() if not v["admitted"] and not v.get("ghost")] == ["ewc"])
    add("the benchmark ranking carried over: Kendall's tau pooled over the streams is at least 0.5", S["tau"]["all"][0] >= 0.5)
    add("REWIRE is more accurate than the best gradient baseline on every stream with records", all(m(S, "rewire", s_, "ba") > m(S, best_grad(S, s_), s_, "ba") for s_ in ran))
    add("REWIRE is below joint training on streams A and C, by at most one point", all(0 < joint[s_] - m(S, "rewire", s_, "ba") <= 1.0 for s_ in ran if s_ in "AC"))
    add("REWIRE is more accurate than every gradient-trained learner (fine-tuning and the unranked baseline included) on every stream with records", all(m(S, "rewire", s_, "ba") > max(m(S, k, s_, "ba") for k in gradient_trained(S)) for s_ in ran))
    if "B" in ran:
        add("REWIRE is above joint training on stream B", m(S, "rewire", "B", "ba") > joint["B"])
        st = S.get("extras", {}).get("sites", {}).get("B", {})
        if st: add("on the test cohort of hospital 2 REWIRE is above joint training and above every gradient-trained learner", st["rewire"]["2"][0] > max([st["joint"]["2"][0]] + [st[k]["2"][0] for k in gradient_trained(S) if k in st]))
        add("the first return from hospital 2 is retained within two points of a return within hospital 1, and within three points of the best gradient baseline", abs(r["retention"]["rewire"]["hosp"][0] - r["retention"]["rewire"]["new"][0]) < 2 and abs(r["retention"]["rewire"]["hosp"][0] - r["retention"][r["best_gradient"]]["hosp"][0]) < 3)
        add("retention at the later returns from hospital 2 is higher than at the first return from it", r["hosp_recover"] > r["retention"]["rewire"]["hosp"][0])
        add("the gate wrote every first return from hospital 2 and fewer of the later ones", g["share_first"] >= 99.5 and g["share_later"] < g["share_first"])
        add("the operations were checked on stream B (the two hospitals are the two sites)", S["ops"].get("stream") == "B")
        add("setting the prior to the prevalence of hospital 2 at read time raised the expected calibration error there", S["ops"]["ece_after"] > S["ops"]["ece_before"])
    if S.get("stability"):
        v = {s_: stability(S, s_, ["rewire", "joint"] + gradient_trained(S)) for s_ in ran if s_ in "AB"}
        add("on the EEG streams the recall of a class moves less than a third as far between chunks for REWIRE as for any gradient-trained continual learner, and less than for joint training",
            all(3 * q["rewire"] < min(q[k] for k in gradient_trained(S) if k in q) and q["rewire"] < q["joint"] for q in v.values()))
    P = [S["paired"][k] for k in gradient_trained(S) if k in S["paired"]]
    add("pooled over the stream-seed pairs REWIRE exceeds every gradient-trained learner at P < 0.05 after Holm correction", bool(P) and all(q[0] > 0 and q[3] < 0.05 for q in P))
    add("the smallest of these paired differences is the one to the best gradient baseline of stream A, whose confidence interval the text gives", bool(P) and S["paired"].get(best_grad(S, "A"), [None])[0] == min(q[0] for q in P))
    hy = [h.get("outcome") for h in S.get("hypotheses", [])]
    if "B" in ran: add("three of the six hypotheses pass and three fail", sorted(hy) == ["fail"] * 3 + ["pass"] * 3)
    add("on stream C streaming discriminant analysis on the raw spectra is the most accurate learner, at a higher energy than REWIRE", top(S, "C") == "ctrl_slda_input" and m(S, "ctrl_slda_input", "C", "energy") > m(S, "rewire", "C", "energy"))
    add("the offline network is more accurate than every continual learner and than joint training on stream A", S["refs"]["offline"]["A"] > max(joint["A"], max(m(S, k, "A", "ba") for k in A)))
    add("the lifetime energy of REWIRE is at most half that of the cheapest gradient baseline on every stream with records", all(m(S, "rewire", s_, "energy") <= 0.5 * min(m(S, k, s_, "energy") for k in grads(S)) for s_ in ran))
    add("the cheapest gradient baseline of both EEG streams is synaptic intelligence, and fine-tuning uses less energy than any gradient baseline there", all(min(grads(S), key=lambda k: m(S, k, s_, "energy")) == "si" and m(S, "naive", s_, "energy") < min(m(S, k, s_, "energy") for k in grads(S)) for s_ in ran if s_ in "AB"))
    add("a segment-wise test split raises the balanced accuracy of REWIRE", x["leak"]["rewire"][1] > x["leak"]["rewire"][0])
    add("redrawn returns raise retention and lower the final balanced accuracy of the write-only learners", x["novelty_gain"] > 0 and mx["write"]["novelty"] > 0)
    margin = m(S, "rewire", "A", "ba") - m(S, best_grad(S, "A"), "A", "ba")
    add("the test split and the redrawn returns each move the write-only memory by more than its margin over the best gradient baseline of stream A", min(x["leak"]["rewire"][1] - x["leak"]["rewire"][0], mx["write"]["novelty"]) > margin > 0)
    add("for the write-only learners the test split and patient novelty are the two largest entries of the stressor matrix", sorted(mx["write"], key=lambda k: -abs(mx["write"][k]))[:2] in (["leakage", "novelty"], ["novelty", "leakage"]))
    add("admitting windows with fewer than ten votes changes no family of learners by more than three points and does not lower the write-only learners", max(abs(mx[f]["disagree"]) for f in mx) < 3 and mx["write"]["disagree"] > -0.5)
    add("without boundaries the regularization and projection learners are not the families that lose most", min(mx[f]["boundary"] for f in mx) < min(mx["regular"]["boundary"], mx["structure"]["boundary"]))
    add("without boundaries the write-only learners change by less than half a point, and the analytic and rehearsal learners lose most", abs(mx["write"]["boundary"]) < 0.5 and sorted(mx, key=lambda f: mx[f]["boundary"])[:2] in (["analytic", "rehearsal"], ["rehearsal", "analytic"]))
    add("vote shares bring the probabilities of REWIRE closer to the votes (lower divergence)", x["kl"]["vote"] < x["kl"]["hard"])
    add("worst-class sensitivity: REWIRE above the ridge readout above the best gradient baseline", x["prev"]["rewire"][1] > x["prev"]["abl_dualview_ridge"][1] > x["prev"]["best_gradient"][1])
    add("mean retention: REWIRE at least the best gradient baseline on streams A and B; on stream C not above", all(m(S, "rewire", s_, "ret") >= max(m(S, k, s_, "ret") for k in grads(S)) for s_ in ran if s_ in "AB") and m(S, "rewire", "C", "ret") <= max(m(S, k, "C", "ret") for k in grads(S)))
    sv = r["savings"]; add("REWIRE relearns in fewer steps than the best gradient baseline but shows no savings (score not above zero)", sv["rewire"][0] < sv[r["best_gradient"]][0] and sv["rewire"][2] <= 0)
    add("backward transfer of REWIRE on stream A lies between the rehearsal baselines and the regularization and projection learners", max(m(S, k, "A", "bwt") for k in A if fam(S, k) in ("regular", "structure")) < m(S, "rewire", "A", "bwt") < min(m(S, k, "A", "bwt") for k in A if fam(S, k) == "rehearsal"))
    add("the gate does not reach the recognition bar (AUROC below 0.90 with both forms)", max(g["auroc_cos"], g["auroc_maha"]) < 0.90)
    pts = {s_: next((q for q in g["curves"].get(s_, {}).get("cos", []) if abs(q[0] - 0.85) < 1e-9), None) for s_ in "AC"}
    add("the gate raises lifetime energy on streams A and C", all(p is not None and p[1] < 0 for p in pts.values()))
    add("recognition at test time is at chance (AUROC between 0.4 and 0.6 for every learner)", 0.4 < g["auroc_test"] < 0.6 and g["auroc_test_best"] < 0.6)
    sel = S.get("encoder", {}).get("selected"); add("the encoder chosen on the development cohort is delta modulation", bool(sel) and sel["encoder"] == "delta")
    return out


BLOCK_OF = [("vHw", "hardware"), ("vOps", "ops"), ("vEceVote", "calibration"), ("vEceHard", "calibration"), ("vEce", "ops"), ("vReadm", "costs"), ("vProbe", "costs"), ("vStand", "costs"), ("vAuroc", "gate"), ("vWriteShare", "gate"),
            ("vShare", "gate"), ("vGate", "gate"), ("vRet", "returns"), ("vHosp", "returns"), ("vSav", "returns"), ("vDisagree", "stressors"), ("vVote", "stressors"), ("vHardKL", "stressors"),
            ("vNov", "stressors"), ("vLeak", "stressors"), ("vPrev", "stressors"), ("vBnd", "stressors"), ("vDis", "stressors"), ("vTau", "transfer"), ("vRank", "transfer"), ("vAccOffline", "offline"),
            ("vNtransfer", "transfer"), ("vNpat", "census"), ("vNseg", "census"), ("vNspec", "census"),
            ("vReuse", "census"), ("vNdev", "census"), ("vNchunksLabA", "census"), ("vEnc", "encoder")]


def block_of(name):
    """The part of the study a value comes from (used to keep a value marked while that part has no records)."""
    return next((b for p, b in BLOCK_OF if name.startswith(p)), "main")


def pend(S, placeholder, *blocks):
    return bool(placeholder or (set(blocks) & set(S.get("pending", []))))


# values that rest on one stream, or on all streams together: they stay marked while that stream has no records
ONLY_B = {"vAccRwB", "vAccBgB", "vTauB", "vNchunksB", "vShareFirst", "vShareLater", "vRetRwHosp", "vRetBgHosp", "vHospRecover", "vEceBefore", "vEceAfter",
          "vAccJointB", "vRetRwB", "vRetBgB", "vVolRwB", "vVolJointB", "vHtwoRw", "vHtwoJoint", "vHtwoGradLo", "vHtwoGradHi", "vEratioB"}
ONLY_C = {"vAccRwC", "vAccBgC", "vTauC", "vNspecC", "vRetRwYear", "vRetBgYear", "vAccJointC", "vAccTopC", "vEtopC", "vWriteShareC", "vGateEnergyC", "vGateAccC", "vOccMzMax", "vOccMzTop", "vOccMzShare",
          "vNdevC", "vNdevChunksC", "vNchunksLabA", "vEratioC"}
ACROSS = {"vTauAll", "vTauAllLo", "vTauAllHi", "vRankMoveMax", "vEratioLo", "vEratioHi", "vNpairs", "vNdiffer", "vNcompared", "vPairBgLo", "vPairBgHi", "vPairGradLo", "vPairGradHi", "vPairGradP"}


def stream_pending(S, name):
    miss = missing(S)
    return (name in ONLY_B and "B" in miss) or (name in ONLY_C and "C" in miss) or (name in ACROSS and bool(miss))


def write_values(S, path, placeholder, hardware=True):
    def wrap(k, v):
        if block_of(k) == "hardware" and pend(S, placeholder, "hardware"): return "\\ph{XX}"      # the chip measurement has no record: a gap, never a number
        return "\\ph{n/a}" if v is None else (f"\\ph{{{v}}}" if pend(S, placeholder, block_of(k)) or stream_pending(S, k) else v)
    head = ["% Every number quoted in the text. WRITTEN BY A SCRIPT (plotting.py); do not edit by hand.",
            "% " + ("STAND-IN VALUES (plotting.py --placeholder): no experiment has been run." if placeholder else "Values computed from the run records."
                    + (" Streams with records: " + ", ".join(S.get("streams") or "ABC") + "; values that need another stream are stand-ins and stay marked." if missing(S) else "")
                    + (" The manuscript reports streams " + ", ".join(reported(S)) + "." if S.get("report_streams") else "")),
            "% Each macro is used in the manuscript; a missing macro stops the compilation, so no value can be left stale."]
    with open(path, "w") as f:
        f.write("\n".join(head) + "\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{wrap(k, v)}}}" for k, v in sorted(macros(S, hardware).items())) + "\n")


# ---------------------------------------------------------------------------------------------------- tables
def _cell(v, ph, bold=False):
    v = f"\\textbf{{{v}}}" if bold else v; return f"\\ph{{{v}}}" if ph else v


def table_main(S, path, ph):
    A = admitted(S); order = [k for f in FAMILIES for k in A if fam(S, k) == f]; rs = reported(S); n = len(rs); miss = missing(S)
    best = {(s, q): (max if q != "energy" else min)(order, key=lambda k: m(S, k, s, q)) for s in rs for q in ("ba", "bwt", "ret", "energy")}
    size = "\\tabfont\\fontsize{6.2}{7.9}\\selectfont\\setlength{\\tabcolsep}{1.2pt}" if n > 2 else "\\tabfont\\setlength{\\tabcolsep}{3pt}"
    rows = [size, "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l" + "rrrr" * n + "@{}}", "\\toprule",
            " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{stitle(S, s)}}}" for s in rs) + " \\\\",
            "".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(n)),
            "Learner" + " & BA & BWT & Ret. & $E$" * n + " \\\\", "\\midrule"]
    def cells(k, bold):
        out = []
        for s in rs:
            p_ = ph or s in miss                                           # a reported stream without records keeps marked stand-ins
            out += [_cell(f"{m(S, k, s, 'ba'):.1f}\\,$\\pm$\\,{sd(S, k, s, 'ba'):.1f}", p_, bold and best[(s, "ba")] == k), _cell(f"${m(S, k, s, 'bwt'):+.1f}$", p_, bold and best[(s, "bwt")] == k),
                    _cell(f"{m(S, k, s, 'ret'):.1f}", p_, bold and best[(s, "ret")] == k), _cell(f"{m(S, k, s, 'energy'):.2f}", p_, bold and best[(s, "energy")] == k)]
        return " & ".join(out)
    last = None
    for k in order:
        if fam(S, k) != last:
            last = fam(S, k); rows.append(f"\\multicolumn{{{1 + 4 * n}}}{{l}}{{\\textit{{{FAMILIES[last][0]}}}}} \\\\")
        rows.append(f"\\quad {lab(S, k)} & {cells(k, True)} \\\\")
    out = [k for k, v in S["learners"].items() if not v["admitted"] and not v.get("ghost")]
    if out:
        rows.append(f"\\multicolumn{{{1 + 4 * n}}}{{l}}{{\\textit{{Not ranked (missed the fidelity gate)}}}} \\\\")
        for k in out: rows.append(f"\\quad {lab(S, k)} & {cells(k, False)} \\\\")
    rows.append("\\midrule")
    for key, name in (("joint", "Joint training (reference)"), ("offline", "Offline network (reference)")):
        rows.append(f"{name} & " + " & ".join(f"{_cell(f1(S['refs'][key][s]), ph or s in miss or (key == 'offline' and 'offline' in S.get('pending', [])))} & -- & -- & --" if s in S["refs"][key] else "-- & -- & -- & --" for s in rs) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular*}"]
    open(path, "w").write("% WRITTEN BY A SCRIPT (paperkit.table_main); do not edit by hand.\n" + "\n".join(rows) + "\n")


def table_fidelity(S, path, ph):
    rows = ["\\tabfont", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrl}", "\\toprule",
            " & & \\multicolumn{2}{c}{Split-MNIST} & \\multicolumn{2}{c}{Permuted MNIST} & \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
            "Learner & Code & Accuracy (\\%) & BWT (points) & Accuracy (\\%) & BWT (points) & Outcome \\\\", "\\midrule"]
    for k, v in S["fidelity"].items():
        sa, sb, pa, pb = f1(v["split"][0]), "$%+.1f$" % v["split"][1], f1(v["pmnist"][0]), "$%+.1f$" % v["pmnist"][1]
        verdict = "admitted" if v["pass"] else "reported, not ranked"
        rows.append(" & ".join([lab(S, k), v["code"], _cell(sa, ph), _cell(sb, ph), _cell(pa, ph), _cell(pb, ph), _cell(verdict, ph)]) + " \\\\")
    rows += ["\\midrule", "Bar & & $\\geq90$ & $\\geq-5$ & $\\geq80$ & $\\geq-10$ & \\\\", "\\bottomrule", "\\end{tabular*}"]
    open(path, "w").write("% WRITTEN BY A SCRIPT (paperkit.table_fidelity); do not edit by hand.\n" + "\n".join(rows) + "\n")


def table_hypotheses(S, path, ph):
    rows = ["\\tabfont", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l>{\\raggedright\\arraybackslash}p{0.22\\textwidth}>{\\raggedright\\arraybackslash}p{0.36\\textwidth}>{\\raggedright\\arraybackslash}p{0.25\\textwidth}l}", "\\toprule",
            " & Hypothesis & Pass criterion, as written before the campaign & Observed & Outcome \\\\", "\\midrule"]
    for h in S["hypotheses"]:
        res = h.get("outcome") or ("pass" if h["pass"] else "fail"); mark = ph or bool(h.get("pending"))
        rows.append(f"{h['id']} & {h['statement']} & {h['criterion']} & {_cell(h['observed'], mark)} & {_cell(res, mark)} \\\\")
    rows += ["\\bottomrule", "\\end{tabular*}"]
    open(path, "w").write("% WRITTEN BY A SCRIPT (paperkit.table_hypotheses); do not edit by hand.\n" + "\n".join(rows) + "\n")


def table_ops(S, path, ph):
    o = S["ops"]["table"]
    rows = ["\\tabfont", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}>{\\raggedright\\arraybackslash}p{0.19\\textwidth}>{\\raggedright\\arraybackslash}p{0.30\\textwidth}r>{\\raggedleft\\arraybackslash}p{0.17\\textwidth}>{\\raggedleft\\arraybackslash}p{0.14\\textwidth}@{}}", "\\toprule",
            "Operation & Compared with & Trials & Largest relative difference of the readout & Identical test predictions (\\%) \\\\", "\\midrule"]
    for r in o:
        rows.append(f"{r['op']} & {r['against']} & {_cell(str(r['trials']), ph)} & {_cell(sci(r['diff']) if r['diff'] else '0 (bit-identical)', ph)} & {_cell(f1(r['identical']), ph)} \\\\")
    rows += ["\\bottomrule", "\\end{tabular*}"]
    open(path, "w").write("% WRITTEN BY A SCRIPT (paperkit.table_ops); do not edit by hand.\n" + "\n".join(rows) + "\n")


def table_paired(S, path, ph):
    rows = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule", "Learner & Mean difference (points) & 95\\% confidence interval & $P$ (Holm) \\\\", "\\midrule"]
    order = [k for f in FAMILIES for k in S["paired"] if k in S["learners"] and fam(S, k) == f] + [k for k in S["paired"] if k not in S["learners"]]      # by family, as in Table 1
    for k in order:
        d, lo, hi, pv = S["paired"][k]
        rows.append(" & ".join([lab(S, k), _cell("$%+.1f$" % d, ph), _cell("$%+.1f$ to $%+.1f$" % (lo, hi), ph), _cell("$<0.001$" if pv < 0.001 else "%.3f" % pv, ph)]) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("% WRITTEN BY A SCRIPT (paperkit.table_paired); do not edit by hand.\n" + "\n".join(rows) + "\n")


def table_stability(S, path, ph):
    """Supplementary table: how far the recall of a class moves from one chunk to the next, per learner and stream (mean and s.d. over seeds)."""
    st = S.get("stability") or {}; ss = [x for x in "ABC" if x in st]
    rows = ["\\begin{tabular}{@{}l" + "r" * len(ss) + "@{}}", "\\toprule", "Learner & " + " & ".join("Stream %s" % x for x in ss) + " \\\\", "\\midrule"]
    ks = [k for f in FAMILIES for k in S["learners"] if fam(S, k) == f and not S["learners"][k].get("ghost") and any(k in st.get(x, {}) for x in ss)]
    for k in ks + (["joint"] if any("joint" in st.get(x, {}) for x in ss) else []):
        cells = [_cell("%.1f\\,$\\pm$\\,%.1f" % (np.mean(st[x][k]), np.std(st[x][k], ddof=1) if len(st[x][k]) > 1 else 0.0), ph) if k in st.get(x, {}) else "--" for x in ss]
        rows.append(" & ".join([lab(S, k) if k in S["learners"] else "Joint training (reference)"] + cells) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("% WRITTEN BY A SCRIPT (paperkit.table_stability); do not edit by hand.\n" + "\n".join(rows) + "\n")


MARK_A, MARK_B = "%% >>> %s (written by plotting.py; do not edit by hand) >>>", "%% <<< %s <<<"


def inject(tex_path, name, body):
    """Replace what stands between the two marker lines of `name` in a .tex file. False when the file or the markers are missing."""
    if not os.path.exists(tex_path): return False
    s = open(tex_path, encoding="utf-8").read(); a, b = MARK_A % name, MARK_B % name; i, j = s.find(a), s.find(b)
    if i < 0 or j < i: return False
    open(tex_path, "w", encoding="utf-8").write(s[:i + len(a)] + "\n" + body.strip("\n") + "\n" + s[j:]); return True


def build_all(S, root, placeholder, formats=("png", "eps"), only=None):
    """Write every number, generated table and data figure of the paper into the manuscript folder `root`. A value, table or
    figure stays marked as a placeholder while the part of the study it comes from is listed in S['pending'].

    Two layouts are recognized. Flat (the default; everything beside main.tex): the figures go into `root`, and the numbers
    and the tables are written into main.tex and supplementary.tex themselves, between marker lines of the form
    "% >>> name (written by plotting.py; do not edit by hand) >>>" and "% <<< name <<<". Folders (used when `root` has a
    figures/ folder): results/values.tex, tables/*.tex, supplementary/stab2_paired.tex and figures/*, as in earlier versions."""
    try: from . import figkit
    except ImportError: import figkit
    P = lambda *b: pend(S, placeholder, *b); os.makedirs(root, exist_ok=True); flat = not os.path.isdir(os.path.join(root, "figures"))
    main_tex = os.path.join(root, "main.tex"); text = open(main_tex, encoding="utf-8").read() if flat and os.path.exists(main_tex) else None
    hardware = text is None or "edfig5_hardware" in text or "\\vHw" in text.split(MARK_B % "values")[-1]      # the chip measurement is optional: a manuscript without it gets neither its values nor its figure
    rs = manuscript_streams(text) if text else None
    if rs: S = restrict(S, rs)                                            # the streams this manuscript reports
    if flat:
        import shutil, tempfile
        tmp = tempfile.mkdtemp(prefix="paperkit_"); T = lambda n: os.path.join(tmp, n + ".tex")
    else:
        for d in ("results", "tables", "figures", "supplementary"): os.makedirs(os.path.join(root, d), exist_ok=True)
        T = lambda n: os.path.join(root, {"values": "results", "stab2_paired": "supplementary", "stab3_stability": "supplementary"}.get(n, "tables"), n + ".tex")
    write_values(S, T("values"), placeholder, hardware)
    table_main(S, T("tab1_main"), P("main")); table_fidelity(S, T("edtab2_fidelity"), P("fidelity")); table_hypotheses(S, T("edtab3_hypotheses"), P("hypotheses"))
    table_stability(S, T("stab3_stability"), P("stability") or "stability" not in S)
    table_ops(S, T("edtab4_ops"), P("ops")); table_paired(S, T("stab2_paired"), P("main") or bool(missing(S)))   # the pairs pool every stream: marked while one has no records
    if flat:
        unwritten = []
        for tex, names in (("main.tex", ["values", "tab1_main", "edtab2_fidelity", "edtab3_hypotheses", "edtab4_ops"]), ("supplementary.tex", ["stab2_paired", "stab3_stability"])):
            for n in names:
                if not inject(os.path.join(root, tex), n, open(T(n), encoding="utf-8").read()): unwritten.append("%s in %s" % (n, tex))
        inject(os.path.join(root, "supplementary.tex"), "values", open(T("values"), encoding="utf-8").read())      # optional: a supplement that quotes values carries the block too
        shutil.rmtree(tmp, ignore_errors=True)
        if unwritten: print("  ! not written, no marker lines found: " + ", ".join(unwritten))
    if not hardware and only is None: only = [n for n, _, _ in figkit.FIGURES if n != "edfig5"]
    written = figkit.build_figures(S, root if flat else os.path.join(root, "figures"), P, formats=formats, only=only)
    if flat and text is not None: check_project(S, root, placeholder, hardware)
    if not flat:
        with open(os.path.join(root, "results", "summary.json"), "w") as f: json.dump(S, f, indent=1, default=float)
    return written


def figure_blocks():
    """File stem of every data figure -> the parts of the study it rests on (from figkit.FIGURES)."""
    try: from . import figkit
    except ImportError: import figkit
    return {stem: blocks for stem, blocks in figkit.FIGURE_FILES.items()}


def check_project(S, root, placeholder, hardware=True, log=print):
    """After the fill of a flat project: (1) a data figure is included with \\phgraphic while a part it rests on has no
    records and with \\includegraphics once it has; (2) every value macro used in the text is defined and every defined one
    is used; (3) the statements of direction that the text makes in words still hold (claims). Returns the list of problems."""
    import re
    problems = []; path = os.path.join(root, "main.tex"); s = open(path, encoding="utf-8").read(); n = 0
    for stem, blocks in figure_blocks().items():
        cmd = "\\phgraphic" if pend(S, placeholder, *blocks) else "\\includegraphics"
        for old in ("\\phgraphic", "\\includegraphics"):
            a = old + "[width=\\textwidth]{" + stem + "."
            if old != cmd and a in s: s = s.replace(a, cmd + "[width=\\textwidth]{" + stem + "."); n += 1
    if n: open(path, "w", encoding="utf-8").write(s); log(f"  figures: {n} include command(s) set to match what has records")
    body = s.split(MARK_B % "values")[-1]; sup = os.path.join(root, "supplementary.tex"); body += open(sup, encoding="utf-8").read().split(MARK_B % "values")[-1] if os.path.exists(sup) else ""
    used = set(re.findall(r"\\(v[A-Z][A-Za-z]*)", body)); defined = set(macros(S, hardware))
    if not used: return problems                                          # a skeleton without text: nothing to compare
    for k in sorted(used - defined): problems.append(f"the text uses \\{k}, which the summary does not define")
    for k in sorted(defined - used): problems.append(f"\\{k} is defined but not used in the text")
    if not placeholder:
        for t, ok in claims(S):
            if not ok: problems.append("the text says, in words, something the records no longer show: " + t)
    for q in problems: log("  ! " + q)
    if not problems: log("  checks: every value used is defined and used; " + ("the statements of direction hold" if not placeholder else "stand-in values, statements of direction not checked"))
    return problems
