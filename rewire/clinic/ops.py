"""Operations on the sums of a write-only memory, and the numerical checks of their exactness (research question 6).

  export_sums / add_sums   two sites that share the seed (torch.manual_seed(seed) before build) and the calibration constants add (G, C, n): the readout is the
                           fit on their pooled data
  delete                   subtract the terms of one patient (recomputed from the record that is deleted) and solve again:
                           the fit on everyone else
  with_prior               the discriminant carries no class prior; a site adds the logarithm of its own at read time
Exact for the ungated learner with calibration fixed outside the stream. In floating point 'exact' means to rounding
error; integer_deletion() shows that with integer features and one-hot labels the sums, and so the readouts, are bit-identical."""
import numpy as np, torch
from ..modules import DEV
from ..models.arms import build

KEYS_MEM, KEYS_ARM = ("G", "C", "n"), ("mu", "sq", "cnt")


def export_sums(arm):
    return {**{k: getattr(arm.mem, k).clone() for k in KEYS_MEM}, **{k: getattr(arm, k).clone() for k in KEYS_ARM}}


def add_sums(arm, sums, sign=1.0):
    for k in KEYS_MEM: getattr(arm.mem, k).add_(sign * sums[k].to(getattr(arm.mem, k).dtype))
    for k in KEYS_ARM: getattr(arm, k).add_(sign * sums[k])
    arm.mem.dirty = True; arm.mem.solve(); return arm


@torch.no_grad()
def delete(arm, X, P):
    """Remove the samples X with label vectors P (one-hot or vote shares) from the memory. X is the record being deleted."""
    h = arm.feats(X); t = arm.mem.G.dtype; hd, Pd = h.to(t), P.to(t); arm.mem.G -= hd.t() @ hd; arm.mem.C -= hd.t() @ Pd; arm.mem.n -= Pd.sum(0); arm.mu -= P.t() @ h; arm.sq -= P.t() @ (h * h); arm.cnt -= P.sum(0)
    arm.mem.n.clamp_(min=0); arm.cnt.clamp_(min=0); arm.mem.dirty = True; arm.mem.solve(); return arm


def with_prior(scores, prior):
    return scores + torch.log(torch.as_tensor(prior, device=scores.device, dtype=scores.dtype).clamp(min=1e-12))[None]


def readout(arm):
    """Readout weights and biases (64-bit where the memory keeps them)."""
    W, b = getattr(arm.mem, "W64", arm.mem.W), getattr(arm.mem, "b64", arm.mem.b); return torch.cat([W, b[None]]).clone()
def rel_diff(a, b): return float((a - b).norm() / b.norm().clamp(min=1e-30))


@torch.no_grad()
def _fit(name, cfg, seed, calib, X, P, order=None, parts=1):
    """A fresh memory written with (X, P) in `parts` writes, in the given order."""
    torch.manual_seed(seed)                                               # the frozen expansion is regenerated from the seed: every memory compared here shares it
    arm = build(name, cfg, seed, calib); order = torch.arange(len(X), device=X.device) if order is None else order
    for ids in order.chunk(parts): arm.write(X[ids], P[ids].argmax(1), P=P[ids])
    return arm


def readout64(h, P, eps):
    """The readout of the Methods from features and label vectors, in 64-bit arithmetic (the reference for the identities)."""
    h, P = h.double(), P.double(); G, C, n = h.t() @ h, h.t() @ P, P.sum(0); return _solve64(G, C, n, eps)


def _solve64(G, C, n, eps):
    seen = n > 1e-9; M = (C / n.clamp(min=1e-12)[None]) * seen[None]; Sigma = (G - M @ (C * seen[None]).t()) / max(float(n.sum() - seen.sum()), 1.0)
    A = Sigma + eps * float(Sigma.diagonal().mean()) * torch.eye(len(G), dtype=torch.float64, device=G.device); W = torch.linalg.solve(A, M); return torch.cat([W, (-0.5 * (M * W).sum(0))[None]])


@torch.no_grad()
def check_all(F, V, patient, site, calib, cfg, seed=0, name="rewire_vote", n_perm=20, n_del=100, test=None):
    """Order invariance, site addition and patient deletion on the given samples (features F, label vectors V). For each
    operation: the largest relative difference of the readout with the learner's own 32-bit sums (`diff`), the same in 64-bit
    arithmetic (`diff64`, the check of the identity itself) and the share of identical test predictions."""
    g = torch.Generator(device="cpu").manual_seed(seed); n = len(F); test = F if test is None else test; out = {}; eps = float(cfg.get("rw2_eps", 0.1))
    ref = _fit(name, cfg, seed, calib, F, V, parts=8); Wref = readout(ref); pref = ref.predict(test, count=False).argmax(1); h = ref.feats(F).double(); P = V.double()
    sums = lambda ix: (h[ix].t() @ h[ix], h[ix].t() @ P[ix], P[ix].sum(0)); W64 = readout64(h, P, eps); d, d64, same = 0.0, 0.0, 1.0
    for _ in range(n_perm):
        order = torch.randperm(n, generator=g).to(F.device); parts = int(torch.randint(1, 12, (1,), generator=g)); a = _fit(name, cfg, seed, calib, F, V, order=order, parts=parts)
        acc = [torch.zeros_like(x) for x in sums(order[:1])]
        for ids in order.chunk(parts): acc = [x + y for x, y in zip(acc, sums(ids))]
        d = max(d, rel_diff(readout(a), Wref)); d64 = max(d64, rel_diff(_solve64(*acc, eps), W64)); same = min(same, float((a.predict(test, count=False).argmax(1) == pref).float().mean()))
    out["order"] = dict(trials=n_perm, diff=d, diff64=d64, identical=100 * same)
    s = torch.as_tensor(site, device=F.device); sites = [int(v) for v in torch.unique(s)]
    if len(sites) >= 2:
        m = s == sites[0]; a = _fit(name, cfg, seed, calib, F[m], V[m], parts=4); b = _fit(name, cfg, seed, calib, F[~m], V[~m], parts=4); add_sums(a, export_sums(b))
        out["site"] = dict(trials=1, diff=rel_diff(readout(a), Wref), diff64=rel_diff(_solve64(*[x + y for x, y in zip(sums(m), sums(~m))], eps), W64), identical=100 * float((a.predict(test, count=False).argmax(1) == pref).float().mean()))
    p = torch.as_tensor(patient, device=F.device); pats = torch.unique(p); pick = pats[torch.randperm(len(pats), generator=g)[: min(n_del, len(pats))].to(pats.device)]; d, d64, same = 0.0, 0.0, 1.0; full = sums(torch.ones(n, dtype=torch.bool, device=F.device))
    for q in pick:
        m = p == q; a = _fit(name, cfg, seed, calib, F, V, parts=4); delete(a, F[m], V[m]); r = _fit(name, cfg, seed, calib, F[~m], V[~m], parts=4)
        d = max(d, rel_diff(readout(a), readout(r))); d64 = max(d64, rel_diff(_solve64(*[x - y for x, y in zip(full, sums(m))], eps), readout64(h[~m], P[~m], eps)))
        same = min(same, float((a.predict(test, count=False).argmax(1) == r.predict(test, count=False).argmax(1)).float().mean()))
    out["delete"] = dict(trials=int(len(pick)), diff=d, diff64=d64, identical=100 * same)
    out["delete_integer"] = integer_deletion(h.float(), V.argmax(1), p, pick[: min(20, len(pick))]); out["vote"] = vote_weighted_check(h, V); return out


@torch.no_grad()
def integer_deletion(h, y, patient, pick, bits=4):
    """Features quantized to `bits` bits and one-hot labels: all sums are integers (kept in float64, exact below 2^53), so the
    sums after subtraction equal, bit for bit, the sums of a memory that never saw the patient."""
    q = torch.round((h - h.min()) / (h.max() - h.min()).clamp(min=1e-12) * (2 ** bits - 1)).double(); K = int(y.max()) + 1; Y = torch.eye(K, dtype=torch.float64, device=h.device)[y]
    G, C, n = q.t() @ q, q.t() @ Y, Y.sum(0); identical = True
    for p in pick:
        m = patient == p; G2, C2, n2 = G - q[m].t() @ q[m], C - q[m].t() @ Y[m], n - Y[m].sum(0); Gr, Cr, nr = q[~m].t() @ q[~m], q[~m].t() @ Y[~m], Y[~m].sum(0)
        identical &= bool(torch.equal(G2, Gr) and torch.equal(C2, Cr) and torch.equal(n2, nr))
    return dict(trials=int(len(pick)), diff=0.0 if identical else float("nan"), identical=100.0 if identical else float("nan"), bit_identical=identical)


@torch.no_grad()
def vote_weighted_check(h, P):
    """The readout from the sums against a discriminant fitted directly with fractional class membership (float64)."""
    h, P = h.double(), P.double(); P = P / P.sum(1, keepdim=True).clamp(min=1e-12)   # vote shares stored in 32 bits sum to one only to 1e-7
    n = P.sum(0); keep = n > 1e-9; mu = (P.t() @ h) / n.clamp(min=1e-12)[:, None]
    Sw_direct = sum((P[:, k, None] * (h - mu[k])).t() @ (h - mu[k]) for k in range(P.shape[1]) if keep[k]); Sw_sums = h.t() @ h - (mu[keep] * n[keep, None]).t() @ mu[keep]
    return dict(trials=1, diff=rel_diff(Sw_sums, Sw_direct), identical=100.0)
