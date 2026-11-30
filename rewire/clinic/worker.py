"""One unit of the clinical campaign in one process: (stream, seed, stage, learners). scripts/run_clinic.py schedules these.

    python3 -m rewire.clinic.worker --stream A --seed 0 --stage main --arms rewire hlop --cache cache --out runs/x/parts/A/main/s0/g0

Stages: main (the clinical form of the stream) and one stage per ablation, each switching a single property back to its
benchmark form: votes10 / votes7 / votes5 / votes3 (only windows with at least that many expert votes), redraw (recurrences
from patients already seen), balanced (recurrence classes by absence instead of the natural mix), leak (test split by window),
mixed (no scheduled boundaries); gate075 / gate095 (the gate's competence threshold); ops (exactness of the operations);
offline (the offline reference: a compact convolutional network trained on all stream patients at once, see offline.py)."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, json, time
import numpy as np, torch

# The relearning test (savings) and the occlusion maps are reported for the main grid only, so the other stages leave them out.
STAGES = dict(main={}, votes10=dict(min_votes=10, savings=False), votes7=dict(min_votes=7, savings=False), votes5=dict(min_votes=5, savings=False), votes3=dict(min_votes=3, savings=False),
              redraw=dict(new_patients=False, savings=False), balanced=dict(natural_prevalence=False, savings=False), leak=dict(patient_split=False, savings=False), mixed=dict(boundaries=False, savings=False),
              gate075=dict(theta_hi=0.75, savings=False), gate095=dict(theta_hi=0.95, savings=False), ops={}, offline={})


def load_features(cache, stream, device):
    """The samples as the learners receive them: binned events (EEG) or standardized spectra, on the device."""
    from .data import load_cache
    f = os.path.join(cache, f"{stream}_events.npy"); D = load_cache(os.path.join(cache, f"{stream}.npz"), skip=("X",) if os.path.exists(f) else ())   # the EEG windows themselves are not needed
    if os.path.exists(f):
        ev = np.load(f); F = torch.as_tensor(ev, device=device).float().reshape(ev.shape[0], ev.shape[1], ev.shape[2], 1, 1)
    else:
        X = D.pop("X"); m = json.load(open(os.path.join(cache, f"{stream}_meta.json"))); F = torch.as_tensor((X - np.array(m["mean"], np.float32)) / np.array(m["std"], np.float32), device=device)
    return D, F


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stream", required=True, choices=("A", "B", "C")); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--stage", default="main", choices=list(STAGES)); ap.add_argument("--arms", nargs="*"); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides (JSON values)"); ap.add_argument("--mem-fraction", type=float, default=0.0)
    ap.add_argument("--fast", action="store_true", help="TF32 products and cuDNN autotuning (Ampere cards such as the RTX A6000): faster, not bit-reproducible")
    a = ap.parse_args(); t0 = time.time()
    if a.fast:      # 32-bit products lose a few bits and the convolution algorithm is chosen by timing; the 64-bit sums of the clinical learner are not touched
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    else: torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.benchmark = False
    from ..modules import DEV
    from .config import clinic_config
    from .engine import run_grid
    if a.mem_fraction and torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    over = {kv.split("=", 1)[0]: json.loads(kv.split("=", 1)[1]) for kv in a.set}; over.update(STAGES[a.stage]); over["seeds"] = [a.seed]
    if a.arms: over["arms"] = a.arms
    meta = os.path.join(a.cache, f"{a.stream}_meta.json")
    if os.path.exists(meta):                                               # the encoder settings the cache was built with
        over.update({k: v for k, v in json.load(open(meta)).items() if k in ("encoder", "enc_theta", "enc_T")})
    cfg = clinic_config(a.stream, over); cfg["out"] = a.out; cfg["ablation"] = "none" if a.stage == "main" else a.stage; os.makedirs(a.out, exist_ok=True)
    cfg["explain"] = bool(cfg.get("explain", a.stage == "main"))           # attribution maps for the main grid (switch off with --set explain=false)
    if a.stage == "offline":                                               # reads the windows themselves, not the events
        from .data import load_cache
        from .offline import run_offline
        D = load_cache(os.path.join(a.cache, f"{a.stream}.npz")); X = D.pop("X"); scale = float(json.load(open(meta)).get("scale", 1.0)) if os.path.exists(meta) else float(np.std(X[:256].astype(np.float32)))
        json.dump(run_offline(D, X, cfg, a.seed, scale, print), open(os.path.join(a.out, "offline.json"), "w"), indent=1)
        json.dump(dict(seconds=round(time.time() - t0, 1), gpu_peak_mib=float(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0.0, fast=bool(a.fast)), open(os.path.join(a.out, "DONE"), "w")); return
    D, F = load_features(a.cache, a.stream, DEV)
    if a.stage == "ops":
        from .ops import check_all
        from .streams import make_clinic_stream
        st = make_clinic_stream(D, a.seed, cfg); idx = np.unique(np.concatenate([c["target"] for c in st["chunks"]])); ti = torch.as_tensor(np.concatenate([np.asarray(v) for v in st["test"].values()]), device=DEV)[:4000]
        c2 = dict(cfg); c2["n_classes"] = int(D["votes"].shape[1]); c2["n_stream_classes"] = len(st["stream_classes"]); ix = torch.as_tensor(idx, device=DEV)
        site = D["site"][idx]; two = len(np.unique(site)) >= 2
        if not two: site = 1 + (D["patient"][idx] % 2)                    # one hospital only: the two parts that are added are two halves of its patients
        res = check_all(F[ix], torch.as_tensor(D["votes"], device=DEV)[ix], D["patient"][idx], site, F[torch.as_tensor(st["calib"], device=DEV)], c2, seed=a.seed, n_perm=int(over.get("ops_perm", 20)), n_del=int(over.get("ops_del", 100)), test=F[ti])
        res["stream"] = a.stream; res["samples"] = int(len(idx)); res["parts_added"] = "hospital 1 and hospital 2" if two else "two halves of the patients of one site (by parity of the patient number)"
        json.dump(res, open(os.path.join(a.out, "ops.json"), "w"), indent=1)
    else:
        run_grid(cfg, D, F, print)
    peak = float(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0.0
    json.dump(dict(seconds=round(time.time() - t0, 1), gpu_peak_mib=peak, fast=bool(a.fast)), open(os.path.join(a.out, "DONE"), "w"))


if __name__ == "__main__": main()
