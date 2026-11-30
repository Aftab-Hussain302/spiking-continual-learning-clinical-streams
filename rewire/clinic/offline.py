"""The offline reference of a stream: a compact convolutional network trained on all stream patients at once.

It answers what a conventional model reaches when nothing has to be learned in sequence. Per seed it uses the patients,
the classes and the test cohort of the stream of that seed, so its balanced accuracy stands beside the learners' in the
same table. The network (five strided 1-D convolutions with batch normalization, global average pooling, a linear layer;
about 0.16 million weights) reads the filtered 10-s windows of the bipolar montage, scaled by the robust standard deviation
of the development cohort. It is trained on every window of the stream pool that has a majority label (class-weighted
cross-entropy, AdamW, cosine schedule) and the epoch with the best balanced accuracy on the development cohort is kept;
the test cohort is read once, at the end."""
import copy, time
import numpy as np, torch, torch.nn as nn
from ..modules import DEV
from .streams import make_clinic_stream, patient_split


class CompactCNN(nn.Module):
    def __init__(self, channels=16, classes=6, width=32, drop=0.3):
        super().__init__(); layers, c_in = [], channels
        for c_out, k in ((width, 7), (2 * width, 7), (3 * width, 5), (4 * width, 5), (4 * width, 3)):
            layers += [nn.Conv1d(c_in, c_out, k, stride=2, padding=k // 2, bias=False), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]; c_in = c_out
        self.body = nn.Sequential(*layers); self.drop = nn.Dropout(drop); self.head = nn.Linear(c_in, classes)

    def forward(self, x): return self.head(self.drop(self.body(x).mean(-1)))


def _balanced(pred, y, K):
    r = [float((pred[y == k] == k).float().mean()) for k in range(K) if bool((y == k).any())]; return float(np.mean(r)) if r else float("nan"), r


def run_offline(D, X, cfg, seed, scale, log=print):
    """D: the cache without its windows; X: the windows (N, 16, 2000), any float type. Returns the record of one seed."""
    torch.manual_seed(10_000 + seed); np.random.seed(seed); rng = np.random.RandomState(seed); t0 = time.time(); st = make_clinic_stream(D, seed, cfg); S = [int(c) for c in st["stream_classes"]]
    dev_all, pool, _ = patient_split(D, 1, cfg); ok = ~D["tie"] & np.isin(D["y"], S); te = np.concatenate([np.asarray(v) for v in st["test"].values()]); pick = lambda ix: np.asarray(ix)[ok[np.asarray(ix)]]
    tr, dv, te = pick(pool), pick(dev_all), pick(te); cap = int(cfg.get("offline_max_train", 0))
    if cap and len(tr) > cap: tr = rng.choice(tr, cap, replace=False)
    remap = np.full(int(D["votes"].shape[1]), -1); remap[S] = np.arange(len(S)); K = len(S)
    def put(ix): return torch.as_tensor(np.ascontiguousarray(X[np.sort(ix)]), device=DEV), torch.as_tensor(remap[D["y"][np.sort(ix)]], device=DEV)
    (Xtr, ytr), (Xdv, ydv), (Xte, yte) = put(tr), put(dv), put(te); prep = lambda x: (x.float() / scale).clamp_(-20, 20)
    net = CompactCNN(Xtr.shape[1], K, int(cfg.get("offline_width", 32))).to(DEV); E = int(cfg.get("offline_epochs", 30)); B = int(cfg.get("offline_batch", 128)); steps = max(1, len(Xtr) // B)
    w = torch.bincount(ytr, minlength=K).float().clamp(min=1); loss_fn = nn.CrossEntropyLoss(weight=(w.sum() / (K * w)))
    opt = torch.optim.AdamW(net.parameters(), lr=float(cfg.get("offline_lr", 1e-3)), weight_decay=1e-2); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E * steps)
    @torch.no_grad()
    def predict(Z):
        net.eval(); return torch.cat([net(prep(Z[i:i + 1024])).argmax(1) for i in range(0, len(Z), 1024)]) if len(Z) else torch.zeros(0, dtype=torch.long, device=DEV)
    best, best_state, best_epoch, hist = -1.0, None, 0, []
    for ep in range(1, E + 1):
        net.train(); perm = torch.randperm(len(Xtr), device=DEV); tot = 0.0
        for i in range(steps):
            ix = perm[i * B:(i + 1) * B]; opt.zero_grad(set_to_none=True); loss = loss_fn(net(prep(Xtr[ix])), ytr[ix]); loss.backward(); opt.step(); sched.step(); tot += float(loss.detach())
        ba = _balanced(predict(Xdv), ydv, K)[0] if len(Xdv) else float("nan"); hist.append([ep, tot / steps, ba])
        if not len(Xdv) or ba > best: best, best_state, best_epoch = ba, copy.deepcopy(net.state_dict()), ep
        log(f"  offline seed {seed} epoch {ep:2d}/{E}  loss {tot / steps:.3f}  development BA {100 * ba:5.1f}  ({time.time() - t0:.0f}s)")
    net.load_state_dict(best_state); pred = predict(Xte); ba, rec = _balanced(pred, yte, K)
    return dict(arm="offline_cnn", stream=cfg["stream"], seed=seed, final_ba=ba, per_class={str(S[k]): r for k, r in zip([k for k in range(K) if bool((yte == k).any())], rec)}, dev_ba=best, best_epoch=best_epoch, epochs=E,
                n_train=int(len(Xtr)), n_dev=int(len(Xdv)), n_test=int(len(Xte)), params=int(sum(p.numel() for p in net.parameters())), stream_classes=S, history=hist, seconds=round(time.time() - t0, 1))
