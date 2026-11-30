#!/usr/bin/env python3
"""Where a clinical campaign stands, as a short text to read or to send: units finished, how long they take, how busy the
GPU was, the results so far and the end of the log of every failed unit.

    python3 scripts/clinic_status.py runs/clinic_2026-11-23_1900            # prints, and writes status_report.txt into the run folder
    python3 scripts/clinic_status.py runs/clinic_2026-11-23_1900 --all      # with the tables of the ablation and gate stages

The numbers come from the records in the run folder (rows.json, DONE, gpu_log.csv); nothing is recomputed. Mean over the seeds
that have finished: a table with one seed is a first look, not a result."""
import csv, glob, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from rewire.clinic.config import LABELS, ARMS                               # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args: sys.exit(__doc__)
    run = Path(os.path.expanduser(args[0])); out = []; P = lambda s="": out.append(s)
    if not (run / "parts").is_dir(): sys.exit(f"{run} is not a run folder of scripts/run_clinic.py")
    st = json.load(open(run / "status.json")) if (run / "status.json").exists() else {}
    from rewire.clinic import OVERLAY
    P(f"run folder {run}   ({time.strftime('%Y-%m-%d %H:%M')}; clinical extension of {OVERLAY})")
    if st: P(f"units: {st.get('finished')} of {st.get('total')} finished, {len(st.get('running', []))} running, {st.get('queued')} queued, {len(st.get('failed', []))} failed; elapsed {st.get('elapsed_min')} min (launcher's last note at {st.get('updated')})")
    mach = json.load(open(run / "machines.json")) if (run / "machines.json").exists() else []
    if mach:
        P(); P("launches of this run folder (machines.json):")
        for m in mach:
            v = m.get("versions") or {}; card = m.get("gpu") or (f"card not named in the records (packing profile '{m.get('profile')}')" if m.get("profile") else "no GPU seen")
            P(f"  {m.get('launch')}: " + (f"host {m['host']}, " if m.get("host") else "") + (f"{m['cards']} x " if (m.get("cards") or 1) > 1 else "") + card + (f", driver {m['driver']}" if m.get("driver") else "") + (f", {m['memory_mib'] / 1024:.0f} GB" if m.get("memory_mib") else "") + f"; streams {', '.join(m.get('streams') or [])}"
              + (f"; python {v.get('python')}, torch {v.get('torch')}, numpy {v.get('numpy')}" if v else "") + (f"; batch job {m['batch_job']}" if m.get("batch_job") else "") + (f"; {m.get('units_finished')} units finished" if m.get("units_finished") is not None else "") + (f", {m.get('elapsed_min')} min" if m.get("elapsed_min") is not None else ""))
    # ---- unit times and memory
    units = []
    for f in glob.glob(str(run / "parts" / "*" / "*" / "s*" / "*" / "DONE")):
        d = json.load(open(f)); s, stage, seed, tag = Path(f).parts[-5:-1]; units.append((s, stage, tag, d.get("seconds", float("nan")), d.get("gpu_peak_mib", 0.0)))
    if units:
        dur = lambda sec: f"{sec / 60:6.1f} min" if sec >= 90 else f"{sec:6.0f} s  "
        P(); P("time per unit (median, longest) and largest GPU memory of a worker, by stream and kind of unit:")
        for s in sorted({u[0] for u in units}):
            kind_of = lambda stage: stage if stage in ("main", "ops", "offline") else "gate" if stage.startswith("gate") else "ablation"
            for kind in ("main", "ops", "offline", "gate", "ablation"):
                sel = [u for u in units if u[0] == s and kind_of(u[1]) == kind]
                for tag in sorted({u[2] for u in sel}):
                    t = [u[3] for u in sel if u[2] == tag]; m = max(u[4] for u in sel if u[2] == tag)
                    P(f"  {s}  {kind:8s} {tag:10s} {len(t):4d} units   {dur(float(np.median(t)))}  {dur(max(t))}   {m / 1024:5.1f} GB")
        P(f"  all finished units together: {sum(u[3] for u in units) / 3600:.2f} worker-hours (" + ", ".join(f"stream {s}: {sum(u[3] for u in units if u[0] == s) / 3600:.2f}" for s in sorted({u[0] for u in units})) + ")")
    # ---- GPU
    logs = [run / "gpu_log.csv"] + sorted(run.glob("gpu_log_card*.csv"))         # the first card, then each further card of the last launch
    for i, log in enumerate(q for q in logs if q.exists()):
        num = lambda v: float(v) if v not in ("", None) else np.nan; who = "GPU" if len(logs) == 1 else f"GPU, card {i + 1} of {len(logs)},"
        rows = list(csv.DictReader(open(log))); u = np.array([num(r["gpu_util_percent"]) for r in rows]); w = np.array([num(r["workers"]) for r in rows]); m = np.array([num(r["memory_used_mib"]) for r in rows])
        if len(u) and np.isfinite(u).any():
            ok = np.isfinite(u); busy = u[ok & (w > 0)] if (ok & (w > 0)).any() else u[ok]
            P(); P(f"{who} while workers were running ({len(busy)} samples): mean utilisation {busy.mean():.0f} %, at 90 % or more in {100 * (busy >= 90).mean():.0f} % of the samples, below 50 % in {100 * (busy < 50).mean():.0f} %; "
                   f"workers at once: up to {int(np.nanmax(w))}, mean {w[w > 0].mean() if (w > 0).any() else 0:.1f}; memory in use: up to {np.nanmax(m) / 1024 if np.isfinite(m).any() else float('nan'):.1f} GB")
            for k in sorted(set(int(x) for x in w if x > 0)): P(f"    with {k} workers: mean utilisation {u[ok & (w == k)].mean():.0f} % ({int((ok & (w == k)).sum())} samples)")
        elif len(u):
            P(); P(f"{who}: the card reported no utilisation ({len(u)} samples); workers at once: up to {int(np.nanmax(w))}, mean {w[w > 0].mean() if (w > 0).any() else 0:.1f}; memory in use: up to {np.nanmax(m) / 1024 if np.isfinite(m).any() else float('nan'):.1f} GB")
    # ---- results
    rows = []
    for f in glob.glob(str(run / "parts" / "*" / "*" / "s*" / "*" / "rows.json")):
        try: rows += json.load(open(f))
        except Exception: pass
    mean = lambda v: float(np.nanmean(v)) if len(v) and not np.all(np.isnan(v)) else float("nan"); get = lambda R, k: np.array([float(r[k]) if r.get(k) is not None else np.nan for r in R], float)
    everything = "--all" in sys.argv; hidden = sorted({(r["stream"], r.get("ablation", "none")) for r in rows if r.get("ablation", "none") != "none"})
    if hidden and not everything: P(); P(f"ablation and gate stages with records ({len(hidden)}; add --all to see their tables): " + ", ".join(f"{s} {a}" for s, a in hidden))
    for s in sorted({r["stream"] for r in rows}):
        for stage in sorted({r.get("ablation", "none") for r in rows if r["stream"] == s}, key=lambda x: (x != "none", x)):
            if stage != "none" and not everything: continue
            R0 = [r for r in rows if r["stream"] == s and r.get("ablation", "none") == stage]; seeds = sorted({r["seed"] for r in R0})
            P(); P(f"stream {s}, {'main grid' if stage == 'none' else 'ablation ' + stage}, seeds {seeds}  (per cent; mean over finished seeds)")
            P(f"  {'learner':30s} seeds   BA  worst    F1    BWT   ret-new  ret-site  AUROC  written  lifetime mJ  minutes")
            for a in [x for x in ARMS if any(r["arm"] == x for r in R0)]:
                R = [r for r in R0 if r["arm"] == a]; pc = lambda k: 100 * mean(get(R, k))
                P(f"  {LABELS.get(a, a)[:30]:30s} {len(R):3d}  {pc('final_ba'):5.1f} {pc('worst_class'):5.1f} {pc('macro_f1'):5.1f} {pc('bwt'):+6.1f}   {pc('retention_new'):6.1f}   {pc('retention_first_site'):6.1f}  {mean(get(R, 'recog_auroc')):5.2f}   {pc('written_within'):5.0f}  {mean(get(R, 'lifetime_energy_uJ')) / 1e3:11.2f}  {mean(get(R, 'train_time_s')) / 60:7.1f}")
    # ---- failures
    for name in st.get("failed", []):
        f = run / "logs" / (name.replace(" ", "_") + ".log"); P(); P(f"FAILED {name}; the end of {f.name}:")
        if f.exists():
            for line in open(f, errors="replace").read().splitlines()[-12:]: P("    " + line[:300])
    text = "\n".join(out); print(text); open(run / "status_report.txt", "w").write(text + "\n")


if __name__ == "__main__": main()
