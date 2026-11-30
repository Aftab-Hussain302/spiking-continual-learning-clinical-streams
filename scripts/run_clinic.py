#!/usr/bin/env python3
"""The clinical campaign on the GPUs of one machine or batch job, packed, resumable, into a time-stamped folder.

    python3 scripts/run_clinic.py --cache cache --streams A C         # everything for the streams whose caches exist
    python3 scripts/run_clinic.py --cache cache --smoke               # pre-flight: one seed, short streams, every learner once
    python3 scripts/run_clinic.py --cache cache --resume runs/clinic_2027-03-01_0900
    python3 scripts/run_clinic.py --cache cache --max-hours 10        # start no new unit after ten hours; finish with --resume

Every unit of work (stream, seed, stage, group of learners) is one process of `python -m rewire.clinic.worker` with its own
output folder, so a finished unit is never repeated. Units start in the order of what the paper needs first: the main grid
(seed by seed, the analytic learners before the gradient-trained ones), then the check of the operations and the offline
reference, the gate thresholds and the ablations. A unit that fails is tried once more at the end; the others are not held up.
Workers are started for as long as a GPU has room: utilisation below --target-util (default 95 %) and memory for one
more worker under --mem-cap (default 92 % of the card). A job that was given several cards uses all of them: every card is
packed in the same way, and a unit starts on the card with the fewest workers (one unit never spans two cards, so its
result does not depend on how many cards the job has). Gradient-based learners run one per process; the analytic ones
share a process per unit. status.json in the run folder shows what is running, the measured utilisation and the time the
rest is expected to take (also in ETA.txt); gpu_log.csv holds every sample and gpu_packing.json the summary.
machines.json lists every launch of the run folder: when, on which host and card, with which libraries, for which streams.
A campaign that is continued on another machine keeps the entry and the files of its earlier part (launch_<n>/)."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from rewire.clinic.config import ARMS, FAMILY                               # noqa: E402
from rewire.clinic.gpu import Fleet, MPS, resolve_cards   # noqa: E402

GRADIENT = [a for a in ARMS if FAMILY[a] in ("regular", "rehearsal", "structure", "reference")]
ABLATION_ARMS = ["rewire", "rewire_vote", "abl_dualview_ridge", "ctrl_slda_input", "ranpac", "ewc", "si", "lwf", "replay", "derpp", "hlop", "naive"]
ABLATIONS = ["votes10", "votes7", "votes5", "votes3", "redraw", "balanced", "leak", "mixed"]
GATED = ["rewire_gated", "rewire_gated_maha", "rewire_vote_gated"]
SMOKE = ["n_recur=6", "full_steps=6", "hosp2_chunks=6", "budget=6", "ops_perm=3", "ops_del=5", "explain_n=8", "offline_epochs=2", "offline_max_train=2000"]
SMOKE_ARMS = ["rewire", "rewire_vote", "rewire_gated", "ctrl_slda_input", "replay", "lwf", "naive"]   # the learners of the ablation stages in a smoke run
TIER = dict(main=0, ops=1, offline=1, gate=2, ablation=3)


def kind_of(stage): return stage if stage in ("main", "ops", "offline") else "gate" if stage.startswith("gate") else "ablation"


def plan(streams, seeds, stages, arms, ablation_arms=None):
    """(order key, stream, seed, stage, tag, learners): gradient learners alone, analytic learners together, in the order
    they are started: main grid first (seed by seed, analytic units first), then operations, gate, ablations."""
    units = []; ab = [a for a in (ablation_arms or ABLATION_ARMS) if a in arms]; ops_stream = "B" if "B" in streams else streams[0]
    def add(s, seed, stage, names):
        slow = [a for a in names if a in GRADIENT]; fast = [a for a in names if a not in GRADIENT]; t = TIER[kind_of(stage)]
        if fast: units.append(((t, seed, 0, s, stage), s, seed, stage, "analytic", fast))
        for i, a in enumerate(slow): units.append(((t, seed, 1 + i, s, stage), s, seed, stage, a, [a]))
    for s in streams:
        for seed in seeds:
            if "main" in stages: add(s, seed, "main", arms)
            if s == "A" and "ablations" in stages:
                for st in ABLATIONS: add(s, seed, st, ab)
            if "gate" in stages and seed in seeds[:3]:
                for st in ("gate075", "gate095"): add(s, seed, st, [a for a in GATED if a in arms])
            if s == ops_stream and "ops" in stages: units.append(((TIER["ops"], seed, 0, s, "ops"), s, seed, "ops", "ops", []))
            if s == "A" and "offline" in stages: units.append(((TIER["offline"], seed, 1, s, "offline"), s, seed, "offline", "offline", []))
    units.sort(key=lambda u: u[0]); return units


class Clock:
    """How long the rest will take: the mean time of the finished units of each kind, summed over what is left, divided by
    the number of units that ran side by side so far."""

    def __init__(self): self.done = {}; self.t0 = time.time(); self.work = 0.0

    def add(self, u, seconds): self.done.setdefault((u[1], kind_of(u[3]), u[4] if u[4] in ("analytic", "ops", "offline") else "gradient"), []).append(seconds); self.work += seconds

    def expect(self, u):
        key = (u[1], kind_of(u[3]), u[4] if u[4] in ("analytic", "ops", "offline") else "gradient")
        for sel in (lambda k: k == key, lambda k: k[0] == key[0] and k[2] == key[2], lambda k: k[2] == key[2], lambda k: True):
            v = [x for k, xs in self.done.items() if sel(k) for x in xs]
            if v: return sum(v) / len(v)
        return None

    def eta_hours(self, queued, running):
        if not self.done: return None
        side = max(1.0, self.work / max(1.0, time.time() - self.t0)); rest = sum(self.expect(u) for u in queued) + sum(max(0.0, self.expect(u) - (time.time() - ts)) for u, ts in running)
        return rest / side / 3600.0


def unit_dir(run, u): return run / "parts" / u[1] / u[3] / f"s{u[2]}" / u[4]


def cache_id(cache, stream):
    """What identifies the cache a unit was computed on: the counts of the census and the encoder settings. Rebuilding the
    cache from the same data with the same settings gives the same value, so a stream can be continued on another machine;
    other data, another selection of windows or another encoder gives another value."""
    import hashlib
    c = Path(cache); h = hashlib.sha256(); J = lambda f: json.load(open(c / f)) if (c / f).exists() else {}
    cen = J(f"{stream}_census.json"); meta = J(f"{stream}_meta.json")
    keep = dict(windows=cen.get("windows"), patients=cen.get("patients"), per_class={k: [v.get("windows"), v.get("patients")] for k, v in cen.get("per_class", {}).items()}, by_site=cen.get("by_site"),
                encoder=meta.get("encoder"), theta=meta.get("enc_theta"), T=meta.get("enc_T"), dev_months=meta.get("dev_months"), dev_spectra=meta.get("dev_spectra"))
    h.update(json.dumps(keep, sort_keys=True).encode()); return h.hexdigest()[:16]


def check_cache(run, cache, streams):
    """A run folder holds results of one cache per stream. Stops when a stream's cache is missing or was rebuilt since the folder's first units."""
    f = run / "cache_id.json"; known = json.load(open(f)) if f.exists() else {}; missing = [s for s in streams if not (Path(cache) / f"{s}.npz").exists()]
    if missing: sys.exit(f"no cache for stream {', '.join(missing)} in {cache}: build it with scripts/prepare_clinic_data.py, or leave the stream out with --streams")
    for s in streams:
        cid = cache_id(cache, s)
        if known.get(s, cid) != cid: sys.exit(f"the cache of stream {s} in {cache} is not the one this run folder was started with. Results from two caches must not be mixed:\n"
                                              f"start a new run folder (leave out --resume), or delete {run / 'parts' / s} and the entry for {s} in {f} to recompute this stream here.")
        known[s] = cid
    json.dump(known, open(f, "w"), indent=1)


def note_launch(run, a, card, prof, units, done, cards=None):
    """Add this launch to machines.json of the run folder, and keep the status files of the launch before it (they are
    written anew by every launch). Returns the list; the last entry is completed when the launch ends."""
    import platform
    f = run / "machines.json"; M = json.load(open(f)) if f.exists() else []; st = json.load(open(run / "status.json")) if (run / "status.json").exists() else None
    if st and st.get("finished"):
        keep = run / f"launch_{max(1, len(M))}"; keep.mkdir(exist_ok=True)
        for n in ["status.json", "gpu_packing.json", "gpu_log.csv", "status_report.txt", "ETA.txt"] + [q.name for q in run.glob("gpu_log_card*.csv")]:
            if (run / n).exists(): shutil.copy2(run / n, keep / n)
        if not M:                                                          # launches of a copy that kept no list: what the run folder itself says about them
            before = sorted({p.parts[-5] for p in run.glob("parts/*/*/s*/*/DONE")}); row = next((json.load(open(p))[0] for p in sorted(run.glob("parts/*/main/s*/*/rows.json"))), {})
            M.append(dict(launch="before this list was kept; taken from status.json of the run folder", host=None, gpu=None, profile=st.get("profile"), note="the card is known here by its packing profile only", streams=before, units_finished=st.get("finished"),
                          elapsed_min=st.get("elapsed_min"), peak_mem_mib=(st.get("packing") or {}).get("peak_mem_mib"), max_workers=(st.get("packing") or {}).get("max_workers_seen"), versions=row.get("versions"), files=keep.name))
    def ver(pkg):
        try:
            mod = __import__(pkg); return str(mod.__version__)
        except Exception: return None
    M.append(dict(launch=time.strftime("%Y-%m-%d %H:%M"), host=platform.node(), gpu=card.get("name") if card else None, driver=card.get("driver") if card else None, memory_mib=card.get("memory_mib") if card else None, cards=len(cards) if cards else 1, profile=prof["profile"],
                  streams=list(a.streams), stages=list(a.stages), seeds=list(a.seeds), units_planned=len(units), units_finished_before=done, versions=dict(python=sys.version.split()[0], torch=ver("torch"), numpy=ver("numpy")),
                  batch_job=os.environ.get("SLURM_JOB_ID"), partition=os.environ.get("SLURM_JOB_PARTITION"), fast=bool(a.fast), mps=bool(a.mps), smoke=bool(a.smoke)))
    json.dump(M, open(f, "w"), indent=1); return M


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True); ap.add_argument("--out", default="runs"); ap.add_argument("--resume")
    ap.add_argument("--streams", nargs="+", default=["A", "B", "C"]); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--stages", nargs="+", default=["main", "ops", "offline", "gate", "ablations"], choices=["main", "ablations", "gate", "ops", "offline"]); ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--profile", default="auto", choices=["auto", "a6000", "h100", "default"], help="packing numbers for the card; auto picks by the card's name")
    ap.add_argument("--target-util", type=float, default=None, help="start workers until the GPU's utilisation reaches this (per cent; profile default 95)")
    ap.add_argument("--mem-cap", type=float, default=None, help="share of the GPU's memory the workers may fill (profile default 0.92 on the A6000)")
    ap.add_argument("--max-workers", type=int, default=0, help="most workers at once, over all cards (0 = as many as the CPU cores and the cards' memory allow)")
    ap.add_argument("--fast", action="store_true", help="TF32 matrix products and cuDNN autotuning in the workers: faster, last digits differ between runs")
    ap.add_argument("--workers", type=int, default=0, help="a fixed number of workers (over all cards) instead of packing by utilisation"); ap.add_argument("--gpu", default=None, help="index or UUID of the card, or several with commas between them (default: every card the batch system assigned, CUDA_VISIBLE_DEVICES; else card 0)")
    ap.add_argument("--mps", action="store_true", help="run the workers under the CUDA Multi-Process Service"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--max-hours", type=float, default=0.0, help="start no new unit after this many hours (0: no limit); the units that run are finished, the rest waits for --resume")
    ap.add_argument("--name", help="name of the run folder under --out (default: clinic_<date>_<time>)")
    a = ap.parse_args()
    if a.smoke: a.seeds = a.seeds[:1]
    extra = list(a.set) + (SMOKE if a.smoke else []); run = Path(os.path.expanduser(a.resume)) if a.resume else Path(os.path.expanduser(a.out)) / (a.name or f"{'smoke' if a.smoke else 'clinic'}_{time.strftime('%Y-%m-%d_%H%M')}")
    a.cache = os.path.expanduser(a.cache); (run / "logs").mkdir(parents=True, exist_ok=True); check_cache(run, a.cache, a.streams); units = plan(a.streams, a.seeds, a.stages, a.arms, SMOKE_ARMS if a.smoke else None); todo = [u for u in units if not (unit_dir(run, u) / "DONE").exists()]
    cards = resolve_cards(a.gpu)                                          # on a shared cluster node: the cards of this job, never card 0 by default
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    fleet = Fleet(cards, a.profile, target_util=a.target_util, mem_cap=a.mem_cap, max_workers=a.max_workers, fixed_workers=a.workers); packer, prof = fleet.packers[0], fleet.profiles[0]; card = cards[0] if cards[0].get("name") else None
    t0 = time.time(); active, failed, done = {}, [], len(units) - len(todo); on = lambda k: [pid for pid, v in active.items() if v[4] == k]
    machines = note_launch(run, a, card, prof, units, done, cards) if todo else None        # a call that finds nothing left to do is not a launch
    if todo:
        for q in run.glob("gpu_log_card*.csv"): q.unlink()                 # logs of further cards of an earlier launch (kept in its launch_<n> folder)
    for c, pk, pf in zip(cards, fleet.packers, fleet.profiles):
        if c.get("name"): print(f"GPU {c['cuda']}: {c['name']}, " + (f"{c['memory_mib'] / 1024:.0f} GB, " if c.get("memory_mib") else "") + f"driver {c['driver']}; profile '{pf['profile']}', at most {pk.max} workers", flush=True)
    if len(cards) > 1: print(f"{len(cards)} cards: every card is packed on its own, a unit starts on the card with the fewest workers; at most {fleet.max} workers together", flush=True)
    if packer.blind: print("this card does not report its utilisation (nvidia-smi answers N/A): workers are started for as long as memory and CPU cores allow", flush=True)
    print(f"run folder {run}: {len(units)} units, {done} finished, {len(todo)} to run; " + (f"{a.workers} workers" if a.workers else (f"packing by memory, up to {packer.mem_cap:.0%} of the card" if packer.blind else f"packing to {packer.target:.0f} % utilisation, {packer.mem_cap:.0%} of the memory") if packer.has_gpu else "no GPU found: one worker"), flush=True)

    def cmd(u):
        c = [sys.executable, "-m", "rewire.clinic.worker", "--stream", u[1], "--seed", str(u[2]), "--stage", u[3], "--cache", a.cache, "--out", str(unit_dir(run, u))]
        return c + (["--arms", *u[5]] if u[5] else []) + (["--set", *extra] if extra else []) + (["--fast"] if a.fast else [])

    clock = Clock(); tried = set(); state = dict(eta=None, told=0.0, stopped=False); name = lambda u: f"{u[1]} s{u[2]} {u[3]} {u[4]}"

    def status():
        utils = fleet.last_util(); known = [v for v in utils if v is not None]; s = (utils[0] if len(utils) == 1 else (round(sum(known) / len(known), 1) if known else None)); el = time.time() - t0
        json.dump(dict(finished=done, total=len(units), running=[name(v[1]) for v in active.values()], queued=len(todo), failed=[name(u) for u in failed],
                       gpu_util=s, workers=len(active), elapsed_min=round(el / 60, 1), eta_hours=None if state["eta"] is None else round(state["eta"], 2), stopped_by_time_limit=state["stopped"],
                       profile=prof["profile"], packing=fleet.summary(), updated=time.strftime("%H:%M:%S"), **({} if len(cards) == 1 else dict(cards=len(cards), gpu_util_by_card=utils, workers_by_card=[len(on(k)) for k in range(len(cards))]))),
                  open(run / "status.json", "w"), indent=1)

    def tell_eta(force=False):
        """The expected time for the rest, printed when it is first known and then every twenty minutes, and kept in ETA.txt."""
        state["eta"] = clock.eta_hours(todo, [(v[1], v[2]) for v in active.values()])
        if state["eta"] is None or not (force or time.time() - state["told"] >= 1200): return
        state["told"] = time.time(); end = time.strftime("%a %H:%M", time.localtime(time.time() + 3600 * state["eta"]))
        line = f"ESTIMATE {time.strftime('%H:%M')}: {done} of {len(units)} units finished after {(time.time() - t0) / 3600:.2f} h; about {state['eta']:.1f} h left (until about {end}, machine time), {clock.work / max(1.0, time.time() - t0):.1f} units side by side on average"
        print(line, flush=True); open(run / "ETA.txt", "a").write(line + "\n")

    with (MPS() if a.mps else _Null()) as mps:
        if a.mps: print("CUDA MPS " + ("on" if mps.on else "not available; continuing without it"), flush=True)
        while todo or active:
            for pid, (p, u, ts, log, _) in list(active.items()):
                if p.poll() is None: continue
                log.close(); del active[pid]
                if p.returncode == 0:
                    done += 1; clock.add(u, time.time() - ts); print(f"finished {name(u)} in {(time.time() - ts) / 60:.1f} min ({done}/{len(units)})", flush=True)
                    if done in (3, 10): tell_eta(True)
                elif name(u) not in tried and not state["stopped"]: tried.add(name(u)); todo.append(u); print(f"FAILED   {name(u)} (exit {p.returncode}); it will be tried once more at the end; see logs/", flush=True)
                else: failed.append(u); print(f"FAILED   {name(u)} (exit {p.returncode}); see logs/", flush=True)
            if a.max_hours and not state["stopped"] and time.time() - t0 >= 3600 * a.max_hours:
                state["stopped"] = True; print(f"TIME LIMIT of {a.max_hours:g} h reached: {len(todo)} units are left for a later --resume {run}; waiting for the {len(active)} that run", flush=True); todo.clear()
            fleet.tick([on(k) for k in range(len(cards))])
            while todo:
                k = fleet.next_card([len(on(j)) for j in range(len(cards))])
                if k is None: break
                u = todo.pop(0); unit_dir(run, u).mkdir(parents=True, exist_ok=True); log = open(run / "logs" / f"{u[1]}_s{u[2]}_{u[3]}_{u[4]}.log", "a")
                p = subprocess.Popen(cmd(u), stdout=log, stderr=subprocess.STDOUT, env=dict(env, CUDA_VISIBLE_DEVICES=str(cards[k]["cuda"])), cwd=str(ROOT)); active[p.pid] = (p, u, time.time(), log, k); fleet.started(k)
                print(f"started  {name(u)}" + (f" on GPU {cards[k]['cuda']}" if len(cards) > 1 else "") + f"  ({len(active)} running, {len(todo)} queued)", flush=True)
            tell_eta(); status(); time.sleep(3)
            if len(packer.log) % 100 == 1: fleet.write_logs(run)
    if machines is not None: status(); json.dump(fleet.summary(), open(run / "gpu_packing.json", "w"), indent=1); fleet.write_logs(run)     # a call that found nothing to do leaves the notes of the last launch as they are
    left = [u for u in units if not (unit_dir(run, u) / "DONE").exists()]
    if machines: machines[-1].update(ended=time.strftime("%Y-%m-%d %H:%M"), elapsed_min=round((time.time() - t0) / 60, 1), units_finished=len(units) - len(left), units_failed=len(failed), stopped_by_time_limit=state["stopped"], packing=fleet.summary()); json.dump(machines, open(run / "machines.json", "w"), indent=1)
    print(f"{'stopped by the time limit' if state['stopped'] else 'all units finished'} after {(time.time() - t0) / 60:.1f} min; finished {len(units) - len(left)} of {len(units)}; failed: {len(failed)}" + (": " + ", ".join(name(u) for u in failed[:12]) if failed else "") + f"; GPU packing: { {k: v for k, v in fleet.summary().items() if k != 'per_card'} }", flush=True)
    print(f"next: python3 scripts/make_results_zip.py --run {run} --cache {a.cache}")
    sys.exit(1 if failed else 0)


class _Null:
    on = False
    def __enter__(self): return self
    def __exit__(self, *e): pass


if __name__ == "__main__": main()
