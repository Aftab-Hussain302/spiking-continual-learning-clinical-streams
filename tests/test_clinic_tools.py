"""The tools around the campaign as executable checks (CPU, no data, about a minute):  python3 -m pytest tests/test_clinic_tools.py -q
  the reader of hospital 2 selects, under its default rule, the windows the earlier reader selected, says what it leaves out,
  and reads an EDF file that pyedflib refuses; the launcher takes the CPU cores and every card of its batch job, fills the
  cards evenly, and plans only the missing units of a campaign that is continued; a records zip without the result files of the offline network gets its
  reference from the summary of the same campaign and never from a typed value; the lettering check finds text that touches
  text, a line or the edge, and every figure of the paper passes it for the three-stream stand-in."""
import json, os, subprocess, sys, zipfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from rewire.clinic import data, figcheck, figkit, gpu
from rewire.clinic import paperkit as pk
from rewire.clinic.config import clinic_config, ALL_CLASSES, ELECTRODES, TUEV_CODE


def _final_e_windows(ev, n_out, cfg):
    """The selection of the reader before final f, kept here as the reference: [(central second, class)]."""
    by_sec = {}
    for _, a, b, code in ev:
        if int(code) in TUEV_CODE: by_sec.setdefault(int((a + b) / 2), set()).add(TUEV_CODE[int(code)])
    out, used = [], -1e9; W = cfg["window_s"]; L = cfg["fs"] * W
    for sec in sorted(by_sec):
        near = set().union(*[by_sec.get(s, set()) for s in (sec - 1, sec, sec + 1)]) - {"other"}; own = by_sec[sec] - {"other"} or {"other"}
        if len(near) > 1 or len(own) > 1 or sec - used < W: continue
        a = int((sec + 0.5 - W / 2) * cfg["fs"])
        if a < 0 or a + L > n_out or n_out / cfg["fs"] < W: continue
        out.append((sec, next(iter(own)))); used = sec
    return out


def _events(rng, secs):
    """One-second events on several channels, as the release annotates them: runs of a pattern, isolated spikes, background."""
    rows = []; kind = int(rng.integers(0, 4)); pat = {}
    if kind == 0: pat = {int(s): 1 for s in rng.choice(np.arange(3, secs - 3), size=min(8, secs - 6), replace=False)}
    if kind == 1: pat = {s: 2 for s in range(5, min(secs - 3, 5 + int(rng.integers(3, 60))))}
    if kind == 2: pat = {s: int(rng.choice([1, 2, 3])) for s in range(4, min(secs - 3, 4 + int(rng.integers(3, 40))))}
    for s in range(0, secs):
        if rng.random() < 0.15: continue
        code = pat.get(s, int(rng.choice([4, 5, 6])))
        for c in rng.choice(22, size=int(rng.integers(1, 4)), replace=False): rows.append((int(c), float(s), float(s + 1), code if rng.random() < 0.9 else 6))
    return rows


def test_default_rule_selects_the_windows_of_the_earlier_reader():
    cfg = clinic_config("B"); rng = np.random.default_rng(0); n = 0
    for _ in range(400):
        secs = int(rng.integers(8, 240)); ev = _events(rng, secs); n_out = secs * cfg["fs"]; win, lost, seconds = data.tuev_plan(ev, n_out, cfg)
        assert win == _final_e_windows(ev, n_out, cfg); n += len(win)
        assert all(a[0] + cfg["window_s"] <= b[0] for a, b in zip(win[:-1], win[1:])), "windows of one recording do not overlap"
        assert sum(seconds.values()) >= len(win), "every window is centred on an annotated second"
    assert n > 1000


def test_window_rule_names_a_window_by_the_pattern_inside_it():
    cfg = dict(clinic_config("B"), tuev_label="window"); ev = [(0, 20.0, 21.0, 6), (3, 23.0, 24.0, 1), (0, 60.0, 61.0, 6), (1, 100.0, 101.0, 3), (2, 103.0, 104.0, 2)]; n_out = 200 * cfg["fs"]
    win, lost, _ = data.tuev_plan(ev, n_out, cfg); centre, _, _ = data.tuev_plan(ev, n_out, dict(cfg, tuev_label="centre"))
    assert centre[0] == (20, "other"), "the central second decides: the spike three seconds later is not seen"
    assert win[0] == (20, "spsw"), "the spike lies inside the window that is centred on second 20"
    assert (60, "other") in win and not any(100 <= s <= 103 for s, _ in win) and sum(lost["two_patterns"].values()) >= 1, "two different patterns in one window: left out and counted"
    try: data.tuev_plan(ev, n_out, dict(cfg, tuev_label="nearest")); raise AssertionError("an unknown rule must be refused")
    except ValueError: pass


def test_pattern_rule_centres_windows_on_the_patterns_first():
    cfg = dict(clinic_config("B"), tuev_label="pattern"); W = cfg["window_s"]; rng = np.random.default_rng(1); n_spsw = {"centre": 0, "pattern": 0}
    for _ in range(300):
        secs = int(rng.integers(30, 240)); ev = _events(rng, secs); n_out = secs * cfg["fs"]; win, lost, _ = data.tuev_plan(ev, n_out, cfg); centre, _, _ = data.tuev_plan(ev, n_out, dict(cfg, tuev_label="centre"))
        by = {}
        for _, a, b, code in ev: by.setdefault(int((a + b) / 2), set()).add(TUEV_CODE[int(code)])
        secs_of = [s for s, _ in win]; assert secs_of == sorted(secs_of) and all(b - a >= W for a, b in zip(secs_of[:-1], secs_of[1:])), "windows of one recording do not overlap"
        for sec, label in win:
            inside = set().union(*[by.get(s, set()) for s in range(sec - W // 2, sec + W // 2 + 1)]) - {"other"}
            assert (label == "other" and not inside) or (label != "other" and inside == {label} and label in by[sec]), "a pattern window has its pattern at the centre and no other pattern; an 'other' window holds none"
        n_spsw["pattern"] += sum(l == "spsw" for _, l in win); n_spsw["centre"] += sum(l == "spsw" for _, l in centre)
    assert n_spsw["pattern"] > 2 * n_spsw["centre"] > 0, n_spsw             # isolated spikes get their own windows
    ev = [(0, float(s), float(s + 1), 6) for s in range(0, 60)] + [(3, 27.0, 28.0, 1)]; win, lost, _ = data.tuev_plan(ev, 60 * cfg["fs"], cfg)
    assert (27, "spsw") in win and all(abs(s - 27) >= W for s, l in win if l == "other") and data.tuev_plan(ev, 60 * cfg["fs"], dict(cfg, tuev_label="centre"))[0][2][1] == "other"


def _edf(path, fs, secs, seed=0, suffix="-REF"):
    import pyedflib
    names = [f"EEG {e.upper()}{suffix}" for e in ELECTRODES] + ["EEG EKG1-REF", "PHOTIC-REF"]; w = pyedflib.EdfWriter(path, len(names), file_type=pyedflib.FILETYPE_EDF)
    w.setSignalHeaders([dict(label=n, dimension="uV", sample_frequency=fs, physical_min=-1000, physical_max=1000, digital_min=-32768, digital_max=32767) for n in names])
    w.writeSamples([np.random.default_rng(seed + i).standard_normal(int(fs * secs)) * 25 for i in range(len(names))]); w.close()


def test_reader_of_hospital_2_reports_what_it_reads_and_leaves_out(tmp_path):
    root = str(tmp_path); a = os.path.join(root, "edf", "train", "aaaaaaar"); b = os.path.join(root, "edf", "eval", "000"); c = os.path.join(root, "edf", "train", "aaaaaabb")
    for d in (a, b, c): os.makedirs(d)
    f1, f2, f3, f4 = os.path.join(a, "aaaaaaar_00000001.edf"), os.path.join(b, "bckg_000_a_.edf"), os.path.join(c, "aaaaaabb_00000001.edf"), os.path.join(c, "aaaaaabb_00000002.edf")
    _edf(f1, 250, 60, 0); _edf(f2, 256, 40, 100, "-LE"); _edf(f3, 250, 30, 200); _edf(f4, 250, 30, 300)
    open(f1[:-4] + ".rec", "w").write("0,10.0,11.0,3\n1,10.0,11.0,3\n0,30.0,31.0,6\n0,45.0,46.0,1\n")       # PLED at 10 s, background at 30 s, a spike at 45 s
    open(f2[:-4] + ".rec", "w").write("5,15.0,16.0,6\n\nnot a line of the release\n7,2.0,3.0,6\n")             # one background window; a line that is not an annotation; an event too close to the start
    open(f3[:-4] + ".rec", "w").write("0,12.0,13.0,2\n")                                                        # f4 has no .rec file
    raw = bytearray(open(f3, "rb").read()); raw[168:176] = b"99.99.99"; open(f3, "wb").write(bytes(raw))      # a start date that pyedflib refuses
    info = {}; D = data.load_tuev(root, clinic_config("B"), info=info); got = sorted(ALL_CLASSES[i] for i in D["votes"].argmax(1))
    assert got == ["gpd", "lpd", "other", "other", "spsw"] and D["X"].shape[1:] == (16, 2000) and (D["site"] == 2).all() and len(set(D["patient"])) == 3
    assert info["recordings"] == 4 and info["patients"] == 3 and info["windows"] == 5 and info["recordings_failed"] == 0 and info["recordings_without_rec"] == 1 and info["unreadable_lines"] == 1
    assert info["recordings_by_partition"] == {"eval": 1, "train": 3} and info["patients_with_windows"] == 3 and info["label_rule"] == "centre"
    assert sum(info["readers"].values()) == 3 and len(info["readers"]) == 2, "the damaged file was read by another reader than pyedflib, and the report says so"
    assert sum(info["seconds_left_out"]["window_past_the_recording"].values()) == 1 and info["annotated_seconds"] == {"bckg": 3, "gped": 1, "pled": 1, "spsw": 1}
    assert 10 < info["window_spread_uv"]["median"] < 60, "the windows are in microvolts (the signals were written with a spread of 25)"
    x, names, fs = data._plain_edf(f1)[:3]; y, names2, fs2 = data.read_edf(f1)[:3]
    assert names == names2 and fs == fs2 and np.abs(np.asarray(x) - np.asarray(y)).max() < 1e-6, "the plain reader gives the samples pyedflib gives"


def test_launcher_takes_the_cores_and_the_card_of_its_batch_job(monkeypatch):
    here = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False); monkeypatch.delenv("SLURM_CPUS_ON_NODE", raising=False); assert gpu.usable_cpus() == here
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "1"); monkeypatch.setenv("SLURM_CPUS_PER_TASK", "64"); assert gpu.usable_cpus() == 1, "what the job has on this node, not what one task was promised"
    monkeypatch.delenv("SLURM_CPUS_ON_NODE"); monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1"); assert gpu.usable_cpus() == 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-3f2a,GPU-77b0"); assert gpu.assigned_gpu() == "GPU-3f2a" and gpu.assigned_gpu(2) == "2"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3"); assert gpu.assigned_gpu() == "3"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES"); assert gpu.assigned_gpu() == "0"
    monkeypatch.setattr(gpu, "gpu_info", lambda index=0: dict(name="NVIDIA H100", driver="0", memory_mib=95830.0)); assert gpu.pick_profile("auto")["profile"] == "h100"
    monkeypatch.setattr(gpu, "gpu_info", lambda index=0: dict(name="NVIDIA RTX A6000", driver="0", memory_mib=49140.0)); assert gpu.pick_profile("auto")["profile"] == "a6000"


def test_one_visible_card_is_found_under_the_name_the_batch_system_gave(monkeypatch):
    import subprocess
    def fake(cmd, **kw):                                                   # a job that sees one card, numbered 0, while the batch system calls it 2
        if "--query-gpu=index" in cmd: return "0\n"
        if "--id=0" in cmd: return "NVIDIA H100, 570.00, 95830\n"
        raise subprocess.CalledProcessError(6, cmd)
    monkeypatch.setattr(gpu.subprocess, "check_output", fake); monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/" + name)
    assert gpu.gpu_info("2") == dict(name="NVIDIA H100", driver="570.00", memory_mib=95830.0) and gpu.gpu_info("0")["name"] == "NVIDIA H100"
    def two(cmd, **kw):                                                    # two cards visible: a card that is not there stays not there
        if "--query-gpu=index" in cmd: return "0\n1\n"
        raise subprocess.CalledProcessError(6, cmd)
    monkeypatch.setattr(gpu.subprocess, "check_output", two); assert gpu.gpu_info("5") is None


def _sim_cards(monkeypatch, n_cards, per_worker_mib=10000.0, util_per_worker=9.0, cores=88):
    """Made-up 94-GB cards on which every worker holds per_worker_mib and adds util_per_worker per cent utilisation."""
    state = dict(t=0.0, on={str(k): [] for k in range(n_cards)})
    monkeypatch.setattr(gpu, "usable_cpus", lambda: cores); monkeypatch.setattr(gpu.time, "time", lambda: state["t"])
    monkeypatch.setattr(gpu, "gpu_info", lambda index=0: dict(name="NVIDIA H100", driver="0", memory_mib=95830.0))
    monkeypatch.setattr(gpu, "gpu_stats", lambda index=0: (min(100.0, util_per_worker * len(state["on"][str(index)])), 600.0 + per_worker_mib * len(state["on"][str(index)]), 95830.0))
    monkeypatch.setattr(gpu, "process_memory", lambda index=0: {pid: per_worker_mib for pid in state["on"][str(index)]})
    return state, [dict(cuda=str(k), smi=str(k), name="NVIDIA H100", driver="0", memory_mib=95830.0) for k in range(n_cards)]


def test_every_card_of_a_job_is_packed_and_the_cards_fill_evenly(monkeypatch):
    state, cards = _sim_cards(monkeypatch, 4); fleet = gpu.Fleet(cards); pid = [0]
    assert [p["profile"] for p in fleet.profiles] == ["h100"] * 4 and fleet.max == 4 * 15, "the 88 cores are shared out, 22 to a card; memory allows 15 before a worker is measured"
    for step in range(200):                                              # ten simulated minutes in steps of three seconds
        state["t"] += 3.0; fleet.tick([list(state["on"][str(k)]) for k in range(4)])
        while True:
            k = fleet.next_card([len(state["on"][str(j)]) for j in range(4)])
            if k is None: break
            pid[0] += 1; state["on"][str(k)].append(pid[0]); fleet.started(k)
        n = [len(state["on"][str(k)]) for k in range(4)]
        assert max(n) - min(n) <= 2 and all(600.0 + 10000.0 * v <= 0.90 * 95830.0 for v in n), (step, n)
    assert n == [7, 7, 7, 7], n                                           # seven 10-GB workers and their headroom fit under 90 % of 94 GB
    for _ in range(3): state["on"]["2"].pop()                             # three workers of one card finish: their places are filled at once, on that card
    state["t"] += 3.0; fleet.tick([list(state["on"][str(k)]) for k in range(4)]); got = []
    while (k := fleet.next_card([len(state["on"][str(j)]) for j in range(4)])) is not None: pid[0] += 1; state["on"][str(k)].append(pid[0]); fleet.started(k); got.append(k)
    assert got == [2, 2, 2]; s = fleet.summary(); assert s["cards"] == 4 and s["max_workers_seen"] == 28 and s["max_workers_seen_on_one_card"] == 7 and set(s["per_card"]) == {"0", "1", "2", "3"}


def test_one_card_is_packed_as_it_always_was(monkeypatch):
    runs = []
    for make in (lambda cards: gpu.Fleet(cards), None):
        state, cards = _sim_cards(monkeypatch, 1, per_worker_mib=8700.0, util_per_worker=14.0, cores=22); trace = []
        if make is not None: f = make(cards); tick = lambda: f.tick([list(state["on"]["0"])]); may = lambda: f.next_card([len(state["on"]["0"])]) is not None; started = lambda: f.started(0)
        else: pk = gpu.Packer.from_profile(gpu.pick_profile("auto", "0"), max_workers=gpu.worker_cap(gpu.pick_profile("auto", "0"), index="0"), index="0"); tick = lambda: pk.tick(list(state["on"]["0"])); may = lambda: pk.may_start(len(state["on"]["0"])); started = pk.started
        for step in range(160):
            state["t"] += 3.0; tick()
            while may(): state["on"]["0"].append(len(state["on"]["0"]) + 1); started()
            if step == 100: state["on"]["0"] = state["on"]["0"][:-2]      # two workers finish
            trace.append(len(state["on"]["0"]))
        runs.append(trace)
    assert runs[0] == runs[1] and max(runs[0]) >= 6, "a fleet of one card takes the decisions of the single packer"


def test_cards_are_matched_when_the_job_sees_them_under_other_numbers(monkeypatch):
    import subprocess
    def smi(cards):
        def fake(cmd, **kw):
            if "--query-gpu=index,uuid" in cmd: return "".join(f"{i}, {u}\n" for i, u in cards)
            for i, u in cards:
                if f"--id={i}" in cmd or f"--id={u}" in cmd: return "NVIDIA H100, 570.00, 95830\n"
            raise subprocess.CalledProcessError(6, cmd)
        return fake
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/" + name)
    four = [("0", "GPU-a"), ("1", "GPU-b"), ("2", "GPU-c"), ("3", "GPU-d")]; monkeypatch.setattr(gpu.subprocess, "check_output", smi(four))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3"); c = gpu.resolve_cards(); assert [(x["cuda"], x["smi"]) for x in c] == [("0", "0"), ("1", "1"), ("2", "2"), ("3", "3")] and c[3]["name"] == "NVIDIA H100"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b,GPU-d"); assert [(x["cuda"], x["smi"]) for x in gpu.resolve_cards()] == [("GPU-b", "GPU-b"), ("GPU-d", "GPU-d")]
    assert [x["cuda"] for x in gpu.resolve_cards("1")] == ["1"] and gpu.assigned_gpus("0, 2") == ["0", "2"]
    monkeypatch.setattr(gpu.subprocess, "check_output", smi([("0", "GPU-c"), ("1", "GPU-d")]))        # a job with two cards of a node, which it sees as 0 and 1 while the batch system calls them 2 and 3
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3"); assert [(x["cuda"], x["smi"]) for x in gpu.resolve_cards()] == [("2", "0"), ("3", "1")]


def test_a_continued_campaign_plans_only_the_second_hospital():
    import collections, run_clinic
    stages = ["main", "ops", "offline", "gate", "ablations"]; seeds = [0, 1, 2, 3, 4]; arms = list(run_clinic.ARMS)
    b = run_clinic.plan(["B"], seeds, stages, arms); kinds = collections.Counter(run_clinic.kind_of(u[3]) for u in b)
    assert set(kinds) == {"main", "ops", "gate"} and kinds["ops"] == 5 and kinds["gate"] == 6 and kinds["main"] % 5 == 0, "no ablation and no offline network on stream B"
    ab = run_clinic.plan(["A", "B"], seeds, stages, arms); assert sum(u[1] == "B" for u in ab) == len(b) and not any(u[1] == "A" and u[3] == "ops" for u in ab), "with two hospitals the operations are checked on stream B"
    ac = run_clinic.plan(["A", "C"], seeds, stages, arms); assert sum(u[1] == "A" and u[3] == "ops" for u in ac) == 5


def test_launches_of_a_run_folder_are_listed_with_their_machine(tmp_path):
    import types, run_clinic
    run = tmp_path / "clinic_x"; d = run / "parts" / "A" / "main" / "s0" / "analytic"; d.mkdir(parents=True); (d / "DONE").write_text("{}")
    json.dump([dict(arm="rewire", versions=dict(python="3.12.13", torch="2.12.1+cu130", numpy="2.5.0"))], open(d / "rows.json", "w"))
    json.dump(dict(finished=1, total=1, elapsed_min=12.5, profile="a6000", packing=dict(peak_mem_mib=8000.0, max_workers_seen=5)), open(run / "status.json", "w"))
    a = types.SimpleNamespace(streams=["A", "B"], stages=["main"], seeds=[0], fast=False, mps=False, smoke=False)
    M = run_clinic.note_launch(run, a, dict(name="NVIDIA H100", driver="1", memory_mib=95830.0), dict(profile="h100"), [1, 2, 3], 1)
    assert len(M) == 2 and M[0]["profile"] == "a6000" and M[0]["gpu"] is None and M[0]["streams"] == ["A"] and M[0]["versions"]["torch"] == "2.12.1+cu130", "the earlier part keeps what its records say, and no card name that they do not hold"
    assert M[1]["gpu"] == "NVIDIA H100" and M[1]["units_finished_before"] == 1 and (run / "launch_1" / "status.json").exists() and json.load(open(run / "machines.json")) == M


def _records_zip(tmp, with_result):
    z = os.path.join(tmp, "REWIRE_records_test.zip")
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("clinic_x/cache_id.json", json.dumps(dict(A="aa", C="cc"))); f.writestr("clinic_x/parts/A/main/s0/analytic/DONE", "{}")
        f.writestr("clinic_x/parts/A/offline/s0/offline/DONE", "{}"); f.writestr("cache/A_census.json", "{}"); f.writestr("cache/C_census.json", "{}"); f.writestr("cache/encoder_grid.json", "{}")
        if with_result: f.writestr("clinic_x/parts/A/offline/s0/offline/offline.json", json.dumps(dict(stream="A", final_ba=0.5)))
    return z


def test_offline_reference_of_restored_records_comes_from_the_summary_of_the_campaign(tmp_path):
    tool = [sys.executable, os.path.join(ROOT, "scripts", "check_resume.py"), "restore"]; summ = os.path.join(str(tmp_path), "summary.json")
    json.dump(dict(refs=dict(joint=dict(A=40.0), offline=dict(A=61.25)), offline=dict(A=dict(seeds=5, mean=61.25, sd=2.0)), pending=[], run=dict(folder="clinic_x", units=2)), open(summ, "w"))
    w1 = tmp_path / "w1"; out = subprocess.run(tool + ["--zip", _records_zip(str(tmp_path), False), "--work", str(w1)], capture_output=True, text=True); assert out.returncode == 0, out.stderr
    assert "[CHECK]" in out.stdout and not (w1 / "runs" / "clinic_x" / "offline.json").exists(), "without the summary nothing is written: the reference stays a marked stand-in"
    w2 = tmp_path / "w2"; out = subprocess.run(tool + ["--zip", _records_zip(str(tmp_path), False), "--results", summ, "--work", str(w2)], capture_output=True, text=True); assert out.returncode == 0, out.stderr
    run = w2 / "runs" / "clinic_x"; assert json.load(open(run / "offline.json")) == {"A": 61.25} and json.load(open(run / "offline_source.json"))["taken_from"] == "summary.json"
    assert sorted(os.listdir(w2 / "cache")) == ["C_census.json", "encoder_grid.json", "from_records"], "reports of the stream that is not rebuilt and the encoder grid; stream A is rebuilt from the data"
    w3 = tmp_path / "w3"; out = subprocess.run(tool + ["--zip", _records_zip(str(tmp_path), True), "--results", summ, "--work", str(w3)], capture_output=True, text=True); assert out.returncode == 0, out.stderr
    assert not (w3 / "runs" / "clinic_x" / "offline.json").exists(), "the result files are in the zip: they are read, the summary is not needed"


def _fig():
    import matplotlib.pyplot as plt
    figkit.style(); fig = plt.figure(figsize=(3.0, 2.0)); ax = fig.add_axes([0.2, 0.2, 0.7, 0.7]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); return fig, ax


def test_two_campaigns_are_compared_unit_by_unit(tmp_path):
    def run(name, shift, sched):
        for seed in (0, 1):
            d = tmp_path / name / "parts" / "A" / "main" / f"s{seed}" / "analytic"; d.mkdir(parents=True)
            json.dump([dict(arm=k, final_ba=v + (shift if k == "rewire" and seed == 1 else 0.0), retention_mean=0.6, lifetime_energy_uJ=5.0, visits=[dict(wrote=True)], schedule=sched, config=dict(T=200, out=name), versions=dict(torch=name))
                       for k, v in (("rewire", 0.41), ("naive", 0.30))], open(d / "rows.json", "w"))
        return str(tmp_path / name)
    tool = [sys.executable, os.path.join(ROOT, "scripts", "check_resume.py"), "compare-runs"]; a = run("one", 0.0, [1, 2]); b = run("two", 0.003, [1, 2]); c = run("three", 0.0, [2, 1])
    out = subprocess.run(tool + ["--old", a, "--new", b, "--report", str(tmp_path / "r.txt")], capture_output=True, text=True); assert out.returncode == 0, out.stdout + out.stderr
    assert "learner records compared: 4" in out.stdout and "at most 0.30 points" in out.stdout and "the same to 0.005 points in 3 of 4" in out.stdout and "the same in both campaigns" in out.stdout
    assert "A/main/s1/analytic" in out.stdout and os.path.exists(tmp_path / "r.txt")              # the one record that moved is listed
    out = subprocess.run(tool + ["--old", a, "--new", c], capture_output=True, text=True); assert out.returncode == 2 and "[STOP]" in out.stdout      # other streams: not a comparison of two machines


def test_lettering_check_finds_text_that_touches_text_a_line_or_the_edge():
    import matplotlib.pyplot as plt
    fig, ax = _fig(); ax.plot([1, 9], [2, 2], color="k"); ax.text(5, 6, "alone", ha="center"); assert figcheck.check(fig) == []; plt.close(fig)
    fig, ax = _fig(); ax.text(5, 5, "first label", ha="center"); ax.text(5.6, 5.1, "second", ha="center"); kinds = {p["kind"] for p in figcheck.check(fig)}; assert kinds == {"overlap"}; plt.close(fig)
    fig, ax = _fig(); ax.plot([1, 9], [5, 5], color="k"); ax.text(5, 5, "on the line", ha="center", va="center"); kinds = {p["kind"] for p in figcheck.check(fig)}; assert kinds == {"line"}; plt.close(fig)
    fig, ax = _fig(); ax.bar([5], [8], width=4, color="0.6", zorder=2); ax.plot([1, 9], [5, 5], color="k", zorder=1); ax.text(5, 5, "in the bar", ha="center", va="center", zorder=3); assert figcheck.check(fig) == [], "a line hidden behind a bar does not cross the label"; plt.close(fig)
    fig, ax = _fig(); ax.text(11.5, 5, "runs off the page", ha="left", clip_on=False); kinds = {p["kind"] for p in figcheck.check(fig)}; assert "edge" in kinds; plt.close(fig)


def test_a_placed_label_stays_clear_and_on_the_side_of_its_point():
    import matplotlib.pyplot as plt
    fig, ax = _fig(); ax.axhline(8.3, color="0.3", linestyle=(0, (3, 2)), linewidth=0.6); ax.plot([4.0, 4.6, 5.0], [8.0, 7.4, 7.4], "o", color="C0"); ax.plot([2, 3, 8], [3, 6, 4], "s", color="C3")
    t = figkit.place_label(ax, "REWIRE", (4.0, 8.0), color="C0"); fig.canvas.draw(); e = t.get_window_extent(fig.canvas.get_renderer()); line_y = ax.transData.transform((0, 8.3))[1]
    assert e.y1 < line_y, "the reference line just above the point does not come between the point and its name"
    assert figcheck.check(fig) == []; plt.close(fig)


def test_every_figure_passes_the_lettering_check_for_three_streams(tmp_path):
    S = json.load(open(os.path.join(ROOT, "rewire", "clinic", "placeholder_summary.json"))); figkit.LAYOUT.clear()
    files = figkit.build_figures(S, str(tmp_path), lambda *b: pk.pend(S, True, *b), formats=("png", "eps"))
    assert len(figkit.LAYOUT) == 9 and all(v == [] for v in figkit.LAYOUT.values()), "\n".join(figkit.layout_report())
    for f in files:
        if f.endswith(".eps"): c = figkit.check_eps(f); assert c["eps"] and abs(c["width_mm"] - 180.0) < 0.6 and c["type3"] == 0 and c["type42"] > 0, (os.path.basename(f), c)
