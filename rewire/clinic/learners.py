"""Learners added for the clinical study, behind the interface of the benchmark code (Arm.visit / predict / familiarity).

  rewire_vote, rewire_vote_gated  the write-only memory with vote-weighted writes: a window joins every class in proportion
                                  to its expert votes, C <- C + h p^T, n <- n + p (one-hot p gives the benchmark learner)
  si, lwf, derpp                  synaptic intelligence, learning without forgetting, dark experience replay (DER++), on the
                                  spiking network and the cost model of the benchmark baselines
  joint                           joint training on everything the stream has shown so far (an upper reference, not a learner
                                  one could deploy: it stores every sample)
Learners that must run from their authors' code are listed in config.EXTERNAL; see README_CLINIC.md for the adapter."""
import copy, numpy as np, torch, torch.nn.functional as F
from ..modules import DEV
from ..models import arms as A
from ..models.arms import Arm, REWIRE, RidgeMemory, balanced_batch


class SoftRidgeMemory(RidgeMemory):
    """The memory of the benchmark study with fractional class counts (n_k is a sum of vote shares) and 64-bit sums. The
    within-class scatter G - sum_k n_k mu_k mu_k^T is a difference of large sums; in 32-bit arithmetic the rounding of the sums
    is amplified there, so order invariance, site addition and deletion would hold only to about 1e-3. With 64-bit sums they
    hold to about 1e-10. The cost model counts operations, not their precision; the standing memory is reported at 8 bytes."""

    def to_double(self):
        self.G, self.C, self.n = self.G.double(), self.C.double(), self.n.double(); return self

    def write_soft(self, h, P):
        h, P = h.double(), P.double(); self.G += h.t() @ h; self.C += h.t() @ P; self.n += P.sum(0); self.dirty = True

    def write(self, h, y):
        self.write_soft(h, torch.eye(self.K, device=h.device, dtype=torch.float64)[y])

    def _solve_lda(self):
        d, K = self.d, self.K; seen = self.n > 1e-9; ns = self.n.clamp(min=1e-12); M = (self.C / ns[None]) * seen[None]
        Sw = self.G - M @ (self.C * seen[None]).t(); dof = max(float(self.n.sum() - seen.sum()), 1.0); Sigma = Sw / dof
        tr = float(Sigma.diagonal().mean()); Amat = Sigma + self.lda_eps * (tr if tr > 0 else 1.0) * torch.eye(d, device=Sigma.device, dtype=Sigma.dtype)
        if self.keep_inverse:
            Lam = torch.linalg.inv(Amat); W = Lam @ M; self.Lam = Lam.float(); cost = d ** 3 + d * d * K
        else:
            W = torch.linalg.solve(Amat, M); self.Lam = None; cost = 2 * d ** 3 // 3 + d * d * K
        self.W64, self.b64 = W, -0.5 * (M * W).sum(0); self.W, self.b = W.float(), self.b64.float(); return int(cost + d * d * K + d * d)

    def scores(self, h):
        s = h @ self.W + self.b; return s.masked_fill((self.n <= 1e-9)[None], -1e9)

    def bytes(self): return 8 * (self.d * self.d + self.d * self.K + self.K)


class ClinicalREWIRE(REWIRE):
    """REWIRE whose writes can carry expert vote shares. set_votes() is called by the clinical engine before each visit; the
    gate, the familiarity statistics and the cost accounting are those of the benchmark learner."""
    soft = True

    def __init__(self, name, cfg, seed, calib_X, mode="memonly"):
        super().__init__(name, cfg, seed, calib_X, mode); self.mem.__class__ = SoftRidgeMemory; self.mem.to_double(); self._P = None
        if cfg.get("rw_select", "none") != "none": raise ValueError("vote-weighted writes do not combine with selective writes")

    def set_votes(self, P_target, P_context):
        n_ho = max(4, len(P_target) // 5); self._P = torch.cat([P_target[n_ho:], P_context]) if len(P_context) else P_target[n_ho:]

    @torch.no_grad()
    def write(self, X, y, h=None, cached_prefix=0, P=None):
        P = P if P is not None else self._P; self._P = None
        if P is None or len(P) != len(y): return super().write(X, y, h, cached_prefix)
        if h is None: h = self.feats(X)
        self.mem.write_soft(h, P); self.mu += P.t() @ h; self.sq += P.t() @ (h * h); self.cnt += P.sum(0)
        self.meter.forward_pass(self._fwd_stats(), len(X) - cached_prefix, train=False)
        self.meter.overhead(self._extra_macs(len(X) - cached_prefix) + len(X) * self.d * (self.d + self.K)); self.meter.overhead(self.mem.solve())
        self.seen |= set(y.tolist())


class SI(Arm):
    """Synaptic intelligence (Zenke, Poole & Ganguli 2017): a quadratic penalty weighted by each parameter's contribution to the
    drop of the loss along the path, accumulated online and consolidated after every visit."""

    def build_net(self):
        net = super().build_net(); ps = [p for p in net.parameters() if p.requires_grad]
        self.Om = [torch.zeros_like(p) for p in ps]; self.w = [torch.zeros_like(p) for p in ps]; self.star = [p.detach().clone() for p in ps]; self.start = [p.detach().clone() for p in ps]
        return net

    def step(self, Xb, yb, params=None):
        ps = [p for p in self.net.parameters() if p.requires_grad]; self.opt.zero_grad(); out = self.net(Xb); task = F.cross_entropy(out, yb)
        g = torch.autograd.grad(task, ps, retain_graph=True); pen = sum((o * (p - s) ** 2).sum() for o, p, s in zip(self.Om, ps, self.star))
        (task + self.cfg["si_c"] * pen).backward(); old = [p.detach().clone() for p in ps]; self.opt.step()
        for w, gi, p, o in zip(self.w, g, ps, old): w -= gi.detach() * (p.detach() - o)
        self.meter.forward_pass(self.net.stats, len(Xb), train=True); self.meter.steps += 1; self.meter.overhead(5 * sum(p.numel() for p in ps))

    def after_visit(self, X, y, k):
        ps = [p for p in self.net.parameters() if p.requires_grad]
        for i, p in enumerate(ps):
            self.Om[i] += (self.w[i] / ((p.detach() - self.start[i]) ** 2 + self.cfg["si_xi"])).clamp(min=0); self.w[i].zero_()
        self.star = [p.detach().clone() for p in ps]; self.start = [p.detach().clone() for p in ps]

    def standing_bytes(self): return 8 * sum(o.numel() for o in self.Om)


class LwF(Arm):
    """Learning without forgetting (Li & Hoiem 2018): the outputs of the network as it was before the visit are distilled
    on the new data, over the classes seen so far. Stores one copy of the network between chunks."""

    def before_visit(self, k, is_new):
        self.old = copy.deepcopy(self.net).eval() if self.seen else None; self.old_classes = sorted(self.seen)

    def step(self, Xb, yb, params=None):
        self.opt.zero_grad(); out = self.net(Xb); loss = F.cross_entropy(out, yb); stats = dict(self.net.stats)
        if getattr(self, "old", None) is not None and self.old_classes:
            T = self.cfg["lwf_T"]; idx = torch.tensor(self.old_classes, device=out.device)
            with torch.no_grad(): tgt = F.softmax(self.old(Xb)[:, idx] / T, 1)
            loss = loss + self.cfg["lwf_lambda"] * T * T * F.kl_div(F.log_softmax(out[:, idx] / T, 1), tgt, reduction="batchmean")
            self.meter.forward_pass(self.old.stats, len(Xb), train=False)
        loss.backward(); self.opt.step(); self.meter.forward_pass(stats, len(Xb), train=True); self.meter.steps += 1

    def standing_bytes(self): return 4 * sum(p.numel() for p in self.net.parameters())


class DERpp(Arm):
    """Dark experience replay++ (Buzzega et al. 2020): a reservoir of samples with the logits the network gave them when they
    were stored; the loss adds a logit-matching term and a label term on replayed samples."""

    def build_net(self):
        self.buf = []; self.n_seen_samples = 0; return super().build_net()

    def _replay(self, n):
        ii = torch.randint(0, len(self.buf), (min(n, len(self.buf)),)); return (torch.stack([self.buf[i][0] for i in ii]), torch.tensor([self.buf[i][1] for i in ii], device=DEV), torch.stack([self.buf[i][2] for i in ii]))

    def step(self, Xb, yb, params=None):
        self.opt.zero_grad(); out = self.net(Xb); loss = F.cross_entropy(out, yb); stats = dict(self.net.stats); n = len(Xb)
        if self.buf:
            x1, _, l1 = self._replay(self.cfg["batch"]); loss = loss + self.cfg["der_alpha"] * F.mse_loss(self.net(x1), l1)
            x2, y2, _ = self._replay(self.cfg["batch"]); loss = loss + self.cfg["der_beta"] * F.cross_entropy(self.net(x2), y2); n += len(x1) + len(x2)
        loss.backward(); self.opt.step(); self.meter.forward_pass(stats, n, train=True); self.meter.steps += 1

    @torch.no_grad()
    def after_visit(self, X, y, k):
        M = int(self.cfg.get("replay_per_class", 20)) * int(self.cfg["n_stream_classes"]); rng = np.random.RandomState(self.seed + self.n_seen_samples); logits = self.net(X)
        for i in range(len(y)):
            self.n_seen_samples += 1; item = (X[i], int(y[i]), logits[i].clone())
            if len(self.buf) < M: self.buf.append(item)
            else:
                j = rng.randint(0, self.n_seen_samples)
                if j < M: self.buf[j] = item

    def standing_bytes(self): return int(sum(4 * x.numel() + 8 + 4 * l.numel() for x, _, l in self.buf))


class Joint(Arm):
    """Joint training on all data seen so far (every sample is kept): the reference that continual learners approach."""

    def build_net(self):
        self.all_X, self.all_y = [], []; return super().build_net()

    def visit(self, Xt, yt, Xc, yc, k, t, is_new):
        self.all_X.append(Xt); self.all_y.append(yt); X, y = torch.cat(self.all_X), torch.cat(self.all_y); n = self.cfg["full_steps"]
        self.train_steps(X, y, n); cs = k if isinstance(k, list) else [k]; self.seen |= set(cs)
        return dict(steps=n, state="full", deficit=float("nan"), competence=float("nan"), wrote=True)

    def standing_bytes(self): return int(sum(4 * x.numel() for x in self.all_X))


def _register():
    add = {
        "rewire_vote": ("proposed", "REWIRE, vote-weighted", lambda n, c, s, x: ClinicalREWIRE(n, A._rewire_cfg(c), s, x)),
        "rewire_vote_gated": ("proposed", "REWIRE-gated, vote-weighted", lambda n, c, s, x: ClinicalREWIRE(n, A._rewire_cfg(c, rw_gated=True), s, x)),
        "si": ("baseline", "SI", lambda n, c, s, x: SI(n, c, s, x)), "lwf": ("baseline", "LwF", lambda n, c, s, x: LwF(n, c, s, x)),
        "derpp": ("baseline", "DER++", lambda n, c, s, x: DERpp(n, c, s, x)), "joint": ("reference", "Joint training", lambda n, c, s, x: Joint(n, c, s, x)),
    }
    for k, v in add.items():
        A.ARMS.setdefault(k, v); A.GROUP[k] = v[0]; A.LABEL[k] = v[1]


_register()
