"""Packing the GPUs of a job: start another worker process whenever a card still has room, until its utilisation sits at the target.

nvidia-smi reports the share of time in which at least one kernel was running. Small learners leave the card idle between
kernels, so several processes side by side raise that share; the gain in throughput flattens once it is near 100 %.
With the CUDA Multi-Process Service (run_clinic.py --mps) the kernels of different processes overlap instead of taking turns.
Memory is the hard limit: a worker is started only if the largest footprint seen so far still fits under the cap.

Profiles hold the numbers for a card. The RTX A6000 (48 GB) is the card this campaign was laid out for: its memory holds a
dozen or more workers, so the launcher ramps up two at a time while the card is mostly idle and one at a time near the target."""
import collections, csv, os, shutil, subprocess, time

PROFILES = {
    # target_util: stop adding workers at this utilisation (%); mem_cap: share of the card's memory the workers may fill;
    # first_guess_mib: memory assumed for a worker before one has been measured; settle_s: wait after a launch before judging again;
    # burst: workers started together while utilisation is below burst_below.
    "a6000": dict(match=("A6000",), vram_mib=49140, target_util=95.0, mem_cap=0.92, first_guess_mib=2600.0, settle_s=12.0, burst=2, burst_below=60.0, min_workers=2),
    # NVIDIA H100 (80 or 94 GB): a worker of the EEG streams holds about 9 to 11 GB, so the first guess is set near that and the
    # launcher does not overshoot the card before it has measured a worker
    "h100": dict(match=("H100",), vram_mib=None, target_util=95.0, mem_cap=0.90, first_guess_mib=9500.0, settle_s=20.0, burst=2, burst_below=60.0, min_workers=2),
    "default": dict(match=(), vram_mib=None, target_util=95.0, mem_cap=0.90, first_guess_mib=3000.0, settle_s=20.0, burst=1, burst_below=50.0, min_workers=1),
}


def usable_cpus():
    """CPU cores this process may use: the cores of its affinity mask, and no more than a batch system granted the job on
    this node (SLURM_CPUS_ON_NODE; SLURM_CPUS_PER_TASK when that is not set). On a shared cluster node this is far fewer
    than os.cpu_count(), which counts every core of the machine."""
    try: n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError): n = os.cpu_count() or 2
    for k in ("SLURM_CPUS_ON_NODE", "SLURM_CPUS_PER_TASK"):
        v = os.environ.get(k, "").strip()
        if v.isdigit() and int(v) > 0: n = min(n, int(v)); break
    return max(1, n)


def _smi(args, timeout=10):
    """nvidia-smi with these arguments. A batch system may name the card of a job in a way nvidia-smi does not accept inside
    the job (an index of the whole node where the job sees one card only): when the query fails for the card asked for and
    exactly one card is visible, that card is meant."""
    try: return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=timeout, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        asked = [a for a in args if a.startswith("--id=")]
        if not asked: raise
        seen = [l.strip() for l in subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True, timeout=timeout, stderr=subprocess.DEVNULL).splitlines() if l.strip()]
        if len(seen) != 1 or f"--id={seen[0]}" == asked[0]: raise
        return subprocess.check_output(["nvidia-smi", *[f"--id={seen[0]}" if a == asked[0] else a for a in args]], text=True, timeout=timeout, stderr=subprocess.DEVNULL).strip()


def _num(v):
    try: return float(str(v).strip())
    except (TypeError, ValueError): return None


def assigned_gpus(given=None):
    """Every card to use, as CUDA names them: the ones asked for (--gpu, one name or several with commas between them), else
    every card a batch system assigned to this job (CUDA_VISIBLE_DEVICES, indices or UUIDs), else card 0. On a shared node the
    launcher must not pick a card itself: card 0 may belong to another job."""
    if given is not None and str(given).strip() != "": return [v.strip() for v in str(given).split(",") if v.strip()]
    vis = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    return vis or ["0"]


def assigned_gpu(given=None):
    """The first of the cards to use (see assigned_gpus)."""
    return assigned_gpus(given)[0]


def resolve_cards(given=None):
    """The cards of this job as a list of dictionaries: 'cuda', the name a worker gets in CUDA_VISIBLE_DEVICES; 'smi', the
    name nvidia-smi answers to; and the card's name, driver and memory where nvidia-smi is there. The two names are the same
    unless the job sees its cards under other numbers than the batch system gave them; then they are matched in order."""
    ids = assigned_gpus(given); seen = []
    if shutil.which("nvidia-smi"):
        try: seen = [[v.strip() for v in l.split(",")] for l in _smi(["--query-gpu=index,uuid", "--format=csv,noheader"]).splitlines() if l.strip()]
        except Exception: seen = []
    known = {x for row in seen for x in row}; out = []
    for k, g in enumerate(ids):
        smi = g if (g in known or not seen or len(seen) != len(ids)) else seen[k][0]
        out.append(dict(cuda=g, smi=smi, **(gpu_info(smi) or {})))
    return out


def gpu_stats(index=0):
    """(utilisation %, memory used MiB, memory total MiB) of one GPU, or None when nvidia-smi is not available.
    A value the card does not report comes back as None: some virtualized cards answer "[N/A]" for the utilisation."""
    if not shutil.which("nvidia-smi"): return None
    try:
        u, used, total = [_num(v) for v in _smi([f"--id={index}", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]).splitlines()[0].split(",")]
        return u, used, total
    except Exception: return None


def gpu_info(index=0):
    """Name, driver and memory of the card, or None without nvidia-smi."""
    if not shutil.which("nvidia-smi"): return None
    try:
        name, driver, total = [v.strip() for v in _smi([f"--id={index}", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]).splitlines()[0].split(",")]
        return dict(name=name, driver=driver, memory_mib=_num(total))
    except Exception: return None


def process_memory(index=0):
    """{pid: MiB} of the compute processes on the GPU."""
    try:
        out = _smi([f"--id={index}", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        return {int(l.split(",")[0]): _num(l.split(",")[1]) for l in out.splitlines() if l.strip() and _num(l.split(",")[1]) is not None}
    except Exception: return {}


def pick_profile(name="auto", index=0):
    """The profile asked for, or the one whose name matches the card ('auto'). Returns a copy with its key under 'profile'."""
    if name == "auto":
        info = gpu_info(index); card = info["name"] if info else ""
        name = next((k for k, p in PROFILES.items() if any(m.lower() in card.lower() for m in p["match"])), "default")
    p = dict(PROFILES[name]); p["profile"] = name; return p


def worker_cap(profile, cores=None, index=0):
    """Most workers worth starting: one CPU core each (one is left for the launcher), and no more than the memory can hold."""
    cores = cores or usable_cpus(); info = gpu_info(index); total = (info or {}).get("memory_mib") or profile.get("vram_mib")
    by_mem = int(profile["mem_cap"] * total // (0.6 * profile["first_guess_mib"])) if total else cores
    return max(1, min(cores - 1, by_mem))


class Packer:
    """Decides when one more worker may start. Call tick() every few seconds, may_start(n_active) before a launch and
    started() after it.

    There are two kinds of launch. A further worker, one more than the card has carried so far, starts only when the last
    such launch has had settle_s seconds to reach the card and the utilisation is still under the target. A replacement
    for a worker that finished starts at once, because the card has already been found to take that many; without this,
    units that last under a minute would leave the card half empty. Both kinds respect the memory cap."""

    def __init__(self, target_util=95.0, mem_cap=0.92, max_workers=None, min_workers=1, settle_s=20.0, first_guess_mib=3000.0, index=0, fixed_workers=0, burst=1, burst_below=50.0):
        self.target, self.mem_cap, self.index, self.settle, self.min = target_util, mem_cap, index, settle_s, min_workers
        self.max = max(max_workers or max(1, usable_cpus() - 1), fixed_workers); self.guess = first_guess_mib; self.fixed = fixed_workers
        self.burst, self.burst_below, self._burst = max(1, burst), burst_below, 0
        self.level, self._refill = 0, False                                 # level: the most workers approved so far
        self.launches = collections.deque(maxlen=256)                       # times of the last launches: for settle_s seconds their memory may not show in the reading
        first = gpu_stats(index); self.has_gpu = first is not None; self.blind = bool(first) and first[0] is None; self.base_mib = (first[1] or 0.0) if first else 0.0   # memory in use before any worker
        self.util = collections.deque(maxlen=6); self.last_launch = 0.0; self.log = []; self.t0 = time.time()

    @classmethod
    def from_profile(cls, profile, **over):
        keys = ("target_util", "mem_cap", "min_workers", "settle_s", "first_guess_mib", "burst", "burst_below")
        kw = {k: profile[k] for k in keys}; kw.update({k: v for k, v in over.items() if v is not None}); return cls(**kw)

    @property
    def unseen(self):
        now = time.time(); return sum(1 for t in self.launches if now - t < self.settle)

    def tick(self, pids=()):
        s = gpu_stats(self.index)
        if s is None: return None
        n = len(pids); self.util.append(s[0]); mem = process_memory(self.index); mine = [mem[p] for p in pids if p in mem]
        if mine: self.guess = max(self.guess * 0.5, max(mine) * 1.15)       # the largest worker so far, with headroom
        elif s[1] is not None and n: self.guess = max(self.guess, 1.15 * max(0.0, s[1] - self.base_mib) / n)   # the card lists no processes (containers often hide them): the mean share of the memory in use; this guess only grows
        self.log.append((time.time(), s[0], s[1], n)); return s

    def _fits(self, s, n_active, lag):
        """Room for one more worker: under the cap by the card's reading (counting, when `lag`, the launches that may not show
        in it yet) and still under it if every worker grew to the largest one seen."""
        if s[1] is None or s[2] is None: return True
        cap = self.mem_cap * s[2]; return s[1] + self.guess * (1 + (self.unseen if lag else 0)) < cap and self.base_mib + self.guess * (n_active + 1) < cap

    def may_start(self, n_active):
        """True when one more worker may start now. The caller starts exactly one worker per True and then calls started()."""
        ok = self._decide(n_active)
        if ok and not self._refill: self.level = max(self.level, n_active + 1)
        return ok

    def _decide(self, n_active):
        self._refill = False
        if n_active >= self.max: return False
        if self.fixed: return n_active < self.fixed
        if not self.has_gpu: return n_active < self.min
        s = gpu_stats(self.index)
        if s is not None and self._burst == 0 and n_active < self.level:    # a worker finished: its place is filled at once
            self._refill = self._fits(s, n_active, False)
            if self._refill: return True
        if n_active < self.min: return True
        if s is None: return False
        if self._burst > 0: return self._fits(s, n_active, True)            # the rest of a burst of launches
        if n_active < self.level: return False                              # no room for the replacement yet
        if time.time() - self.last_launch < self.settle or not self._fits(s, n_active, True): return False   # a further worker: let the last one reach the GPU first
        if s[0] is None: self.blind = True; self._burst = 1; return True    # the card does not report its utilisation: fill by memory and CPU cores
        known = [u for u in self.util if u is not None]
        if len(known) < 3: return False
        avg = sum(known) / len(known)
        if avg >= self.target: return False
        self._burst = self.burst if avg < self.burst_below else 1; return True

    def started(self):
        self.launches.append(time.time())
        if self._refill: self._refill = False; return                       # a replacement changes nothing about how many the card takes
        self._burst = max(0, self._burst - 1)
        if self._burst == 0: self.last_launch = time.time(); self.util.clear()

    def summary(self):
        if not self.log: return {}
        u = [x[1] for x in self.log if x[1] is not None]; n = len(u); mem = [x[2] for x in self.log if x[2] is not None]
        out = dict(utilisation_reported=bool(n), max_workers_seen=max(x[3] for x in self.log), peak_mem_mib=max(mem) if mem else None, worker_mib=round(self.guess / 1.15), samples=len(self.log))
        if not n: return dict(out, mean_util=None, share_at_target=None, share_above_90=None, share_below_50=None, seconds_to_target=None)
        reached = next((x[0] - self.t0 for x in self.log if x[1] is not None and x[1] >= self.target), None)
        return dict(out, mean_util=round(sum(u) / n, 1), share_at_target=round(100.0 * sum(v >= self.target for v in u) / n, 1), share_above_90=round(100.0 * sum(v >= 90 for v in u) / n, 1),
                    share_below_50=round(100.0 * sum(v < 50 for v in u) / n, 1), seconds_to_target=None if reached is None else round(reached))

    def write_log(self, path):
        """Every sample of the campaign: seconds since start, utilisation, memory in use, workers running (empty where the card reports no value)."""
        with open(path, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["seconds", "gpu_util_percent", "memory_used_mib", "workers"])
            for t, u, m, k in self.log: w.writerow([round(t - self.t0, 1), "" if u is None else u, "" if m is None else m, k])


class Fleet:
    """One Packer for each card of the job. A unit starts on a card that has room, the card with the fewest workers first,
    so that the cards fill evenly. The CPU cores of the job are shared out between the cards. With one card this is the
    single Packer, decision for decision."""

    def __init__(self, cards, profile="auto", target_util=None, mem_cap=None, max_workers=0, fixed_workers=0):
        self.cards = list(cards); n = max(1, len(self.cards)); cores = max(2, usable_cpus() // n); self.most = 0
        self.profiles = [pick_profile(profile, c["smi"]) for c in self.cards]
        self.packers = [Packer.from_profile(p, target_util=target_util, mem_cap=mem_cap, max_workers=(max(1, max_workers // n) if max_workers else worker_cap(p, cores, c["smi"])), index=c["smi"],
                                            fixed_workers=(-(-fixed_workers // n) if fixed_workers else 0)) for p, c in zip(self.profiles, self.cards)]

    @property
    def max(self): return sum(pk.max for pk in self.packers)

    def tick(self, pids_by_card):
        """Read every card; pids_by_card[k] are the worker processes on card k."""
        self.most = max(self.most, sum(len(p) for p in pids_by_card))
        return [pk.tick(list(p)) for pk, p in zip(self.packers, pids_by_card)]

    def next_card(self, n_by_card):
        """The card on which one more worker may start now, or None. The caller starts exactly one worker there and calls started(k)."""
        for k in sorted(range(len(self.packers)), key=lambda k: (n_by_card[k], k)):
            if self.packers[k].may_start(n_by_card[k]): return k
        return None

    def started(self, k): self.packers[k].started()

    def last_util(self):
        """The newest utilisation of each card (None where a card reports none)."""
        return [pk.util[-1] if pk.util else None for pk in self.packers]

    def summary(self):
        S = [pk.summary() for pk in self.packers]
        if len(S) == 1: return S[0]
        have = [x for x in S if x]
        if not have: return {}
        w = [x["samples"] for x in have]; mean = lambda key: (None if any(x.get(key) is None for x in have) else round(sum(x[key] * k for x, k in zip(have, w)) / max(1, sum(w)), 1))
        peaks = [x["peak_mem_mib"] for x in have if x.get("peak_mem_mib") is not None]
        return dict(cards=len(S), utilisation_reported=all(x["utilisation_reported"] for x in have), max_workers_seen=self.most, max_workers_seen_on_one_card=max(x["max_workers_seen"] for x in have),
                    peak_mem_mib=max(peaks) if peaks else None, worker_mib=max(x["worker_mib"] for x in have), samples=sum(w), mean_util=mean("mean_util"), share_at_target=mean("share_at_target"),
                    share_above_90=mean("share_above_90"), share_below_50=mean("share_below_50"), per_card={str(c["cuda"]): x for c, x in zip(self.cards, S)})

    def write_logs(self, folder):
        """gpu_log.csv for the first card (the name a single card always had), gpu_log_card<k>.csv for each further one."""
        for k, pk in enumerate(self.packers): pk.write_log(os.path.join(str(folder), "gpu_log.csv" if k == 0 else f"gpu_log_card{k + 1}.csv"))


class MPS:
    """Start the CUDA Multi-Process Service for the duration of a campaign (needs no root on a single-user workstation)."""

    def __enter__(self):
        self.on = bool(shutil.which("nvidia-cuda-mps-control")) and subprocess.call(["nvidia-cuda-mps-control", "-d"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0; return self

    def __exit__(self, *exc):
        if self.on: subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
