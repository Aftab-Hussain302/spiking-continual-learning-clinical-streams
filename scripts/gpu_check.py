#!/usr/bin/env python3
"""Before a campaign: what the launcher sees of the GPU, and a short rehearsal of the packing.

    python3 scripts/gpu_check.py                 # card, memory, driver, PyTorch build, profile and worker limit
    python3 scripts/gpu_check.py --rehearse      # also runs the smoke campaign on synthetic data and reports the utilisation it reached

The rehearsal uses made-up data and short streams, so its units are much shorter than the real ones and the card spends
more of the time waiting for processes to start. Read its numbers as a lower bound for the campaign."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from rewire.clinic.gpu import gpu_info, gpu_stats, pick_profile, worker_cap  # noqa: E402


def report(index=0, share=1, first=True):
    """One card of the job; `share`: the number of cards the CPU cores of the job are shared between; `first`: also what
    holds for every card (the PyTorch build, MPS)."""
    from rewire.clinic.gpu import usable_cpus
    card = gpu_info(index); prof = pick_profile("auto", index); cores = max(2, usable_cpus() // max(1, share))
    if first: print("CPU cores: %d" % usable_cpus() + ("" if share <= 1 else " for %d cards, %d for each" % (share, cores)))
    if not card: print("GPU: nvidia-smi not found; the launcher will run one worker on the CPU"); return prof, None
    u, used, total = gpu_stats(index) or (None, None, card["memory_mib"]); total = total or card["memory_mib"] or 0.0; used = used or 0.0
    print("GPU %s: %s, %.1f GB (%.1f GB in use, %s), driver %s" % (index, card["name"], total / 1024, used / 1024, "utilisation not reported by this card" if u is None else "%d %% busy now" % u, card["driver"]))
    if u is None: print("  ! nvidia-smi gives no utilisation here. The launcher then starts workers for as long as memory and CPU cores allow, and the\n    utilisation cannot be logged; time per unit (scripts/clinic_status.py) is then the measure of how well the card is used.")
    try:
        if not first: raise ImportError
        import torch
        ok = torch.cuda.is_available(); cap = torch.cuda.get_device_capability(0) if ok else None
        print("PyTorch %s, CUDA build %s, CUDA available: %s%s" % (torch.__version__, torch.version.cuda, ok, "" if not ok else ", device '%s'" % torch.cuda.get_device_name(0)))
        if ok: print("TF32 products (--fast): %s" % ("supported" if cap >= (8, 0) else "not on this card"))
        if not ok: print("  ! PyTorch cannot see the card: install the CUDA build of PyTorch before starting a campaign")
    except ImportError:
        if first: print("PyTorch is not installed")
    if first: print("CUDA MPS (--mps): %s" % ("available" if shutil.which("nvidia-cuda-mps-control") else "not found"))
    cap_w = worker_cap(prof, cores, index)
    print("profile '%s': pack to %.0f %% utilisation, up to %.0f %% of the memory, %d workers at most (%d CPU cores, about %.1f GB assumed per worker until one is measured)"
          % (prof["profile"], prof["target_util"], 100 * prof["mem_cap"], cap_w, cores, prof["first_guess_mib"] / 1024))
    if used > 0.3 * total: print("  ! %.0f GB of the card are already in use by other processes; the workers get what is left" % (used / 1024))
    return prof, card


def rehearse(index=0, keep=None):
    tmp = Path(keep or tempfile.mkdtemp(prefix="rewire_gpu_check_")); cache, runs = tmp / "cache", tmp / "runs"; env = dict(os.environ, PYTHONUNBUFFERED="1")
    print("\nrehearsal in %s" % tmp, flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_clinic_data.py"), "--synthetic", "--out", str(cache)], check=True, cwd=str(ROOT), env=env)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_clinic.py"), "--cache", str(cache), "--out", str(runs), "--smoke", "--gpu", str(index)], cwd=str(ROOT), env=env)
    for f in runs.glob("*/gpu_packing.json"):
        s = json.load(open(f))
        if not s: print("no GPU samples were taken (no card, or the units finished too fast)"); break
        if s.get("mean_util") is None: print("\nthe card reported no utilisation; most workers at once: %d; about %.1f GB per worker" % (s["max_workers_seen"], s["worker_mib"] / 1024)); break
        print("\nutilisation: mean %.0f %%, %.0f %% of the samples at the target, %.0f %% below 50 %%; most workers at once: %d; about %.1f GB per worker; peak memory %.1f GB"
              % (s["mean_util"], s["share_at_target"], s["share_below_50"], s["max_workers_seen"], s["worker_mib"] / 1024, s["peak_mem_mib"] / 1024))
        if s["mean_util"] < 70: print("the card stayed under 70 % on average here. In a real campaign the units run for minutes, not seconds; if it still stays low,\n"
                                      "the workers are waiting on the CPU: add --mps, or raise --max-workers if cores are free.")
    if not keep: shutil.rmtree(tmp, ignore_errors=True)
    return r.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", default=None, help="index or UUID of the card, or several with commas between them (default: the cards of the batch job, else 0)"); ap.add_argument("--rehearse", action="store_true"); ap.add_argument("--keep", help="folder to keep the rehearsal in")
    from rewire.clinic.gpu import resolve_cards, Fleet
    a = ap.parse_args(); cards = resolve_cards(a.gpu)
    for i, c in enumerate(cards): report(c["smi"], len(cards), i == 0)
    if len(cards) > 1: print("%d cards for this job: the launcher packs each of them and starts a unit on the card with the fewest workers; at most %d workers together" % (len(cards), Fleet(cards).max))
    if a.rehearse: sys.exit(rehearse(",".join(str(c["cuda"]) for c in cards), a.keep))
