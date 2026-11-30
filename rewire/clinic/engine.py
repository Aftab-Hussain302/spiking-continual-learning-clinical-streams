"""One learner on one clinical stream: the loop of the benchmark engine with the clinical measures.

Per chunk, before anything is written: familiarity of the chunk and retention at re-admission (balanced accuracy on the
chunk for the classes already known). After the visit: recall of every class on the test cohort of every site. At the end:
balanced accuracy, macro F1, worst-class sensitivity, backward transfer, recognition, agreement with the expert votes,
calibration, the three costs, savings on relearning; per-window test predictions are saved for the patient bootstrap."""
import copy, hashlib, json, os, sys, time, numpy as np, torch
from ..modules import DEV, balanced_acc
from ..models.arms import build, GROUP
from ..engine import auroc, recovery_event, savings
from .streams import make_clinic_stream


@torch.no_grad()
def scores_of(arm, X, classes, batch=4096):
    out = torch.cat([arm.predict(X[i:i + batch], count=False) for i in range(0, len(X), batch)]); mask = torch.full((out.shape[1],), -1e9, device=out.device); mask[classes] = 0
    return out + mask


def recalls(pred, y, classes):
    return {int(c): (float((pred[y == c] == c).float().mean()) if bool((y == c).any()) else float("nan")) for c in classes}


def macro_f1(pred, y, classes):
    f = []
    for c in classes:
        tp = float(((pred == c) & (y == c)).sum()); fp = float(((pred == c) & (y != c)).sum()); fn = float(((pred != c) & (y == c)).sum())
        if tp + fn > 0: f.append(2 * tp / max(2 * tp + fp + fn, 1e-9))
    return float(np.mean(f)) if f else float("nan")


def kl_to_votes(prob, votes, eps=1e-6):
    v = votes.clamp(min=0); return float((v * (torch.log(v.clamp(min=eps)) - torch.log(prob.clamp(min=eps)))).sum(1).mean())


def ece(conf, correct, bins=15):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float); edges = np.linspace(0, 1, bins + 1); e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any(): e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def run_one(name, seed, D, F, cfg, log=print):
    """D: the cache (labels, votes, patients, sites); F: its samples as the learners receive them (events or spectra, on DEV)."""
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.RandomState(seed); st = make_clinic_stream(D, seed, cfg)
    y = torch.as_tensor(D["y"], device=DEV); V = torch.as_tensor(D["votes"], device=DEV); S, Hd = st["stream_classes"], st["holdout"]
    cfg = dict(cfg); cfg["n_classes"] = int(V.shape[1]); cfg["n_stream_classes"] = len(S)
    arm = build(name, cfg, seed, F[torch.as_tensor(st["calib"], device=DEV)]); soft = getattr(arm, "soft", False)   # the vote-weighted learners always write the vote shares
    test = {s: torch.as_tensor(np.asarray(ix), device=DEV) for s, ix in st["test"].items()}; test_all = torch.cat(list(test.values()))
    in_S = lambda ix: ix[torch.isin(y[ix], torch.tensor(S, device=DEV)) & ~torch.as_tensor(D["tie"], device=DEV)[ix]]
    te = in_S(test_all); te_site = {s: in_S(ix) for s, ix in test.items()}
    seen, visits, curve, energy_curve, after_first, t0 = [], [], {c: [] for c in S}, [], {}, time.time()
    for ch in st["chunks"]:
        cs = ch["cls"] if isinstance(ch["cls"], list) else [ch["cls"]]; is_new = any(c not in seen for c in cs); known = [c for c in cs if c in seen]
        tg = torch.as_tensor(ch["target"], device=DEV); cx = torch.as_tensor(ch["context"], device=DEV); Xc, yc, Xx, yx = F[tg], y[tg], F[cx], y[cx]
        pre_fam = float(arm.familiarity(Xc).mean()); pre = float("nan")
        if known:
            Xa, ya = torch.cat([Xc, Xx]), torch.cat([yc, yx]); pred = scores_of(arm, Xa, seen).argmax(1); pre = float(np.mean([balanced_acc(pred, ya, c) for c in known]))
        e0 = arm.meter.energy_uJ()
        if soft: arm.set_votes(V[tg], V[cx])
        info = arm.visit(Xc, yc, Xx, yx, cs if len(cs) > 1 else cs[0], ch["t"], is_new); e1 = arm.meter.energy_uJ()
        seen += [c for c in cs if c not in seen]
        r = recalls(scores_of(arm, F[te], seen).argmax(1), y[te], S)
        for c in S:
            curve[c].append(r[c] if c in seen else float("nan"))
            if c in seen and c not in after_first: after_first[c] = r[c]
        energy_curve.append(e1)
        visits.append(dict(t=int(ch["t"]), cls=(cs[0] if len(cs) == 1 else -1), kind=ch["kind"], site=int(ch["site"]), first_site=bool(ch.get("first_site", False)), pre_fam=pre_fam, pre_comp=pre,
                           energy_uJ=float(e1 - e0), wrote=bool(info.get("wrote", True)), month=int(ch.get("month", -1))))
    R = dict(arm=name, seed=seed, stream=cfg["stream"], dataset=cfg["dataset"], group=GROUP.get(name, ""), label_mode=cfg["label_mode"], train_time_s=time.time() - t0,
             ablation=cfg.get("ablation", "none"), reused_patients=int(st["reused"]), n_chunks=len(st["chunks"]), holdout=[int(h) for h in Hd], stream_classes=[int(c) for c in S],
             schedule=[(v["cls"], v["kind"], v["site"]) for v in visits], versions={"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
             config={k: v for k, v in cfg.items() if not k.startswith("_") and isinstance(v, (str, int, float, bool, list, tuple, type(None)))})
    R["run_id"] = hashlib.sha256(json.dumps([name, seed, R["config"]], sort_keys=True, default=str).encode()).hexdigest()[:16]
    sc = scores_of(arm, F[te], seen); pred = sc.argmax(1); yt = y[te]; rec = recalls(pred, yt, [c for c in S if c in seen]); vals = [v for v in rec.values() if v == v]
    R["final_ba"] = float(np.mean(vals)); R["worst_class"] = float(np.min(vals)); R["macro_f1"] = macro_f1(pred, yt, [c for c in S if c in seen]); R["per_class"] = {str(k): v for k, v in rec.items()}
    R["bwt"] = float(np.mean([rec[c] - after_first[c] for c in rec if c in after_first and rec[c] == rec[c]]))
    for s, ix in te_site.items():
        if len(ix): rr = [v for v in recalls(scores_of(arm, F[ix], seen).argmax(1), y[ix], [c for c in S if c in seen]).values() if v == v]; R[f"ba_site{s}"] = float(np.mean(rr)) if rr else float("nan")
    rc = [v for v in visits if v["kind"] == "recur" and v["pre_comp"] == v["pre_comp"]]; it = [v for v in visits if v["kind"] == "intro" and v["t"] != 0]
    mean = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
    R["retention_new"] = mean([v["pre_comp"] for v in rc if v["site"] == 1]); R["retention_first_site"] = mean([v["pre_comp"] for v in rc if v["first_site"]])
    R["retention_later_site"] = mean([v["pre_comp"] for v in rc if v["site"] != 1 and not v["first_site"]]); R["retention_mean"] = mean([v["pre_comp"] for v in rc])
    R["recog_auroc"] = auroc([v["pre_fam"] for v in visits if v["kind"] == "recur"], [v["pre_fam"] for v in it])
    R["written_within"] = mean([v["wrote"] for v in rc if v["site"] == 1]); R["written_first_site"] = mean([v["wrote"] for v in rc if v["first_site"]]); R["written_later_site"] = mean([v["wrote"] for v in rc if v["site"] != 1 and not v["first_site"]])
    with torch.no_grad():
        neg = test_all[torch.isin(y[test_all], torch.tensor(Hd, device=DEV))] if Hd else test_all[:0]
        R["recog_auroc_test"] = auroc(arm.familiarity(F[te]).cpu().numpy(), arm.familiarity(F[neg]).cpu().numpy()) if len(neg) else float("nan")
        prob = torch.softmax(sc, 1); conf, hit = prob.max(1).values.cpu().numpy(), (pred == yt).float().cpu().numpy(); R["ece"] = ece(conf, hit, cfg["ece_bins"])
        many = torch.as_tensor(D["n_votes"], device=DEV)[te] >= cfg["kl_min_votes"]; R["kl_votes"] = kl_to_votes(prob[many], V[te][many]) if bool(many.any()) else float("nan")
    if 2 in te_site and len(te_site[2]) and hasattr(arm, "mem") and 2 in st.get("prior", {}):      # prior at read time: the prevalence of hospital 2
        from .ops import with_prior
        ix = te_site[2]; s2 = scores_of(arm, F[ix], seen); pr = torch.zeros(s2.shape[1], device=DEV)
        for c, n in st["prior"][2].items(): pr[c] = n
        for tag, z in (("", s2), ("_prior", with_prior(s2, pr / pr.sum()))):
            p2 = torch.softmax(z, 1); R["ece_site2" + tag] = ece(p2.max(1).values.cpu().numpy(), (p2.argmax(1) == y[ix]).float().cpu().numpy(), cfg["ece_bins"])
    known = [c for c in S if c in seen]; R["confusion"] = dict(classes=[int(c) for c in known], counts=[[int(((yt == a) & (pred == b)).sum()) for b in known] for a in known])   # rows: expert majority; columns: prediction
    R["by_agreement"] = _by_agreement(D, te, yt, pred)
    if cfg.get("explain", False):
        try: R["explain_file"] = _explain(arm, F, y, te, seen, S, cfg, name, seed)
        except Exception as e: R["explain_error"] = f"{type(e).__name__}: {e}"[:200]      # the attribution maps are an extra: a failure there must not lose the run
    snap = arm.meter.snapshot(); R.update(lifetime_energy_uJ=snap["energy_uJ"], lifetime_macs=snap["macs"], standing_bytes=int(arm.standing_bytes()))
    R["energy_admission_uJ"] = mean([v["energy_uJ"] for v in visits if v["kind"] == "intro"]); R["energy_recurrence_uJ"] = mean([v["energy_uJ"] for v in visits if v["kind"] == "recur"])
    R["energy_probe_uJ"] = mean([v["energy_uJ"] for v in visits if v["kind"] == "recur" and not v["wrote"]]); R["energy_written_uJ"] = mean([v["energy_uJ"] for v in visits if v["kind"] == "recur" and v["wrote"]])
    R["visits"] = visits; R["curve"] = {str(c): [float(v) for v in cur] for c, cur in curve.items()}; R["energy_curve"] = [float(e) for e in energy_curve]
    if cfg.get("savings", True) and cfg.get("boundaries", True) and len(S) >= 3: R.update(_savings(arm, st, D, F, y, te, S, Hd, curve, cfg, rng))
    if torch.cuda.is_available(): R["gpu_peak_mib"] = float(torch.cuda.max_memory_allocated() / 2 ** 20)
    os.makedirs(cfg["out"], exist_ok=True)
    ti = te.cpu().numpy()
    np.savez_compressed(os.path.join(cfg["out"], f"pred_{name}_s{seed}.npz"), y=yt.cpu().numpy(), pred=pred.cpu().numpy(), conf=conf, patient=D["patient"][ti], site=D["site"][ti],
                        n_votes=D["n_votes"][ti], agree=D["votes"][ti].max(1).astype(np.float32), time=D["time"][ti])
    log(f"  {cfg['stream']} seed {seed} {name:22s} BA {100 * R['final_ba']:5.1f}  BWT {100 * R['bwt']:+5.1f}  ret {100 * R['retention_mean']:5.1f}  E {snap['energy_uJ'] / 1e3:8.2f} mJ  ({R['train_time_s']:.0f}s)")
    return R


AGREE_BINS = [(0.0, 0.5), (0.5, 0.67), (0.67, 0.84), (0.84, 0.999), (0.999, 1.01)]     # share of the experts who gave the majority label
VOTE_BINS = [(1, 2), (3, 4), (5, 7), (8, 9), (10, 14), (15, 19), (20, 28)]              # number of experts who scored the window


def _by_agreement(D, te, yt, pred):
    """Accuracy on the test windows by how many experts scored a window and by how far they agreed (hospital 1; elsewhere one bin)."""
    ti = te.cpu().numpy(); hit = (pred == yt).float().cpu().numpy(); nv = D["n_votes"][ti]; ag = D["votes"][ti].max(1); out = dict(votes=[], agree=[])
    for a, b in VOTE_BINS:
        m = (nv >= a) & (nv <= b); out["votes"].append([f"{a}-{b}", int(m.sum()), float(hit[m].mean()) if m.any() else float("nan")])
    many = nv >= 3                                                           # agreement is only defined where several experts voted
    for a, b in AGREE_BINS:
        m = many & (ag >= a) & (ag < b); out["agree"].append([f"{a:.2f}-{min(b, 1.0):.2f}", int(m.sum()), float(hit[m].mean()) if m.any() else float("nan")])
    return out


def occlusion_groups(F, cfg):
    """The parts of an input that are switched off one at a time, by kind. EEG events (N, T, E, 1, 1): E holds ON then OFF
    events of the encoder's channels, which are the 16 bipolar derivations (delta encoder) or derivation x band (band
    encoder, derivation-major). Spectra (N, 6000): 60 mass ranges of 100 bins. Returns {kind: [index tuples]}."""
    if F.dim() == 2:
        d = F.shape[1]; w = max(1, d // 60); return dict(mz=[(slice(None), slice(i, min(d, i + w))) for i in range(0, d, w)][:60])
    T, E = F.shape[1], F.shape[2]; C = E // 2; B = C // 16 if C % 16 == 0 else 1; nd = C // B; ch = lambda idx: [j for i in idx for j in (i, C + i)]
    g = dict(deriv=[(slice(None), slice(None), ch([d * B + b for b in range(B)])) for d in range(nd)])
    if B > 1:
        g["band"] = [(slice(None), slice(None), ch([d * B + b for d in range(nd)])) for b in range(B)]
        g["deriv_band"] = [(slice(None), slice(None), ch([d * B + b])) for d in range(nd) for b in range(B)]
    ns = min(10, T); edges = np.linspace(0, T, ns + 1).astype(int); g["time"] = [(slice(None), slice(int(a), int(b)), slice(None)) for a, b in zip(edges[:-1], edges[1:])]
    return g


@torch.no_grad()
def _explain(arm, F, y, te, seen, S, cfg, name, seed):
    """Occlusion maps: for each class, how much the probability of the true class falls when one part of the input is switched
    off (no events on a derivation, in a frequency band or in a second of the window; a mass range set to the development
    mean). It needs no gradients and no feature maps, so it is the same measurement for every learner. Also stored: the mean
    input in each part per class (the signature of the class in the data). Written to explain_<learner>_s<seed>.npz."""
    rng = np.random.RandomState(7000 + seed); known = [c for c in S if c in seen]; n = int(cfg.get("explain_n", 64)); sel = []
    for c in known:
        ix = te[y[te] == c].cpu().numpy(); rng.shuffle(ix); sel += list(ix[:n])
    if not sel: return None
    ix = torch.as_tensor(np.array(sel), device=F.device); X = F[ix]; yy = y[ix]; row = torch.arange(len(ix), device=F.device)
    prob = lambda Z: torch.softmax(scores_of(arm, Z, seen), 1)[row, yy]; p0 = prob(X); groups = occlusion_groups(F, cfg); out = dict(classes=np.array(known), n=np.array([int((yy == c).sum()) for c in known]), p_true=np.array([float(p0[yy == c].mean()) for c in known], np.float32))
    for kind, G in groups.items():
        imp = np.zeros((len(known), len(G)), np.float32); sig = np.zeros_like(imp)
        for j, g in enumerate(G):
            sub = (slice(None),) + g[1:]; Z = X.clone(); Z[sub] = 0; drop = p0 - prob(Z); part = X[sub].float().reshape(len(X), -1).mean(1)
            for k, c in enumerate(known): m = yy == c; imp[k, j] = float(drop[m].mean()); sig[k, j] = float(part[m].mean())
        out["imp_" + kind] = imp; out["sig_" + kind] = sig
    f = os.path.join(cfg["out"], f"explain_{name}_s{seed}.npz"); np.savez_compressed(f, **out); return os.path.basename(f)


def _savings(arm, st, D, F, y, te, S, Hd, curve, cfg, rng):
    """Few-shot steps to bring a forgotten class back to its earlier level against the steps for a class never seen (the
    matched protocol of the benchmark study, with pools drawn from development patients, who are outside the stream)."""
    dev = np.asarray(st["dev"]); yd = D["y"][dev]; pool = lambda c: torch.as_tensor(dev[yd == c], device=DEV); best = {c: np.nanmax(curve[c]) if np.isfinite(curve[c]).any() else 0.0 for c in S}
    final = {c: curve[c][-1] for c in S}; last = [v["cls"] for v in st["chunks"][-cfg["recur_gap_min"]:] if not isinstance(v["cls"], list)]
    ctx = torch.cat([pool(c)[:20] for c in last]) if last else torch.zeros(0, dtype=torch.long, device=DEV); c2 = dict(cfg); c2["budget"] = cfg.get("budget", 20)
    cand = sorted([c for c in S if c not in last and len(pool(c)) >= c2["shots"]], key=lambda c: final[c])[: cfg["n_forgotten_events"]]; ev, cz, evn, czn = [], [], [], []
    for c in cand:
        s, z = recovery_event(copy.deepcopy(arm), c, F[pool(c)], y[pool(c)], F[ctx], y[ctx], F[te], y[te], S, c2, rng, max(best[c], 1e-6)); ev.append(s); cz.append(z)
    for c in Hd:
        if len(pool(c)) < c2["shots"]: continue
        cls = S + [c]; tex = torch.cat([te, pool(c)[c2["shots"]:]]) if len(pool(c)) > c2["shots"] else te
        s, z = recovery_event(copy.deepcopy(arm), c, F[pool(c)], y[pool(c)], F[ctx], y[ctx], F[tex], y[tex], cls, c2, rng, float(np.mean(list(best.values())))); evn.append(s); czn.append(z)
    if not ev or not evn: return dict(savings=float("nan"), steps_relearn=float("nan"), steps_novel=float("nan"))
    return dict(savings=savings(ev, evn, cz, czn)[0], steps_relearn=float(np.mean(ev)), steps_novel=float(np.mean(evn)))


def run_grid(cfg, D, F, log=print):
    """Every learner of cfg['arms'] for every seed of cfg['seeds'], resumable: finished (seed, learner) pairs are skipped."""
    os.makedirs(cfg["out"], exist_ok=True); path = os.path.join(cfg["out"], "rows.json"); rows = json.load(open(path)) if os.path.isfile(path) else []
    done = {(r["seed"], r["arm"]) for r in rows}; failures = []
    for seed in cfg["seeds"]:
        for name in cfg["arms"]:
            if (seed, name) in done: continue
            try: rows.append(run_one(name, seed, D, F, cfg, log)); done.add((seed, name))
            except Exception as e:
                import traceback; traceback.print_exc(); failures.append((seed, name, repr(e)))
            with open(path + ".tmp", "w") as f: json.dump(rows, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            os.replace(path + ".tmp", path)
    if failures: raise RuntimeError(f"{len(failures)} failed runs in {cfg['out']}: {failures}")
    return rows
