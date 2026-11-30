"""The clinical extension, as executable checks on a synthetic stand-in (CPU, about a minute):  python3 -m pytest tests/test_clinic.py -q
  the readers parse files written in the layout of the releases, skip what they cannot read and count it, and give every
  case the same identifier in every process; the delta encoder reconstructs its input to
  within its threshold; a recurrence never reuses a patient and the test cohort shares no patient with the stream; a vote-weighted
  write with one-hot votes equals the benchmark write; order invariance, site addition and patient deletion are exact to rounding
  and bit-identical with integer sums; every added learner runs a stream; the report and the paper kit accept the records."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rewire.clinic  # noqa: F401
from rewire.modules import DEV
from rewire.models.arms import build
from rewire.clinic import data, ops
from rewire.clinic.config import clinic_config, ALL_CLASSES, ELECTRODES
from rewire.clinic.encode import encode, robust_std, delta_modulate
from rewire.clinic.streams import make_clinic_stream, patient_split

SMALL = dict(n_recur=5, full_steps=3, hosp2_chunks=5, budget=4, hidden=64, rw_hidden=64, rw_sketch=32, rw_skip_max=32, enc_T=20, calib_n=64, chunk_target=24, chunk_context=12, max_per_patient=6, seeds=[0])


def _cache(tmp):
    h1 = data.synthetic_eeg(260, 8, 1, 0); h2 = data.synthetic_eeg(120, 8, 2, 1, classes=["lpd", "gpd", "other", "spsw"], pid0=10_000_000); p = os.path.join(tmp, "B.npz"); data.save_cache(p, data.concat([h1, h2])); return data.load_cache(p)


def _features(D, cfg):
    dev, _, _ = patient_split(D, 1, cfg); F, st = encode(D["X"], cfg, robust_std(D["X"][dev])); return F, st


def test_hms_reader_on_the_documented_layout(tmp_path):
    import pandas as pd
    root = str(tmp_path); os.makedirs(os.path.join(root, "train_eegs")); rng = np.random.default_rng(0); rows = []
    for eid, pid in ((11, 1), (12, 2)):
        pd.DataFrame(rng.standard_normal((200 * 70, 20)).astype(np.float32) * 30, columns=ELECTRODES + ["EKG"]).to_parquet(os.path.join(root, "train_eegs", f"{eid}.parquet"))
        for sub, off in enumerate((0.0, 2.0, 12.0)):                       # the second segment overlaps the first and is dropped
            rows.append(dict(eeg_id=eid, eeg_sub_id=sub, eeg_label_offset_seconds=off, patient_id=pid, seizure_vote=3, lpd_vote=0, gpd_vote=1, lrda_vote=0, grda_vote=0, other_vote=0))
    pd.DataFrame(rows).to_csv(os.path.join(root, "train.csv"), index=False); D = data.load_hms(root, clinic_config("A"))
    assert D["X"].shape == (4, 16, 2000) and D["votes"].shape == (4, len(ALL_CLASSES)) and np.allclose(D["votes"][0, :3], [0.75, 0, 0.25]) and set(D["patient"]) == {1, 2} and (D["n_votes"] == 4).all()


def test_hms_reader_skips_what_it_cannot_read_and_counts_it(tmp_path):
    import pandas as pd
    root = str(tmp_path); os.makedirs(os.path.join(root, "train_eegs")); rng = np.random.default_rng(0); rows = []
    for eid in (21, 22, 23, 24):
        x = rng.standard_normal((200 * 60, 20)).astype(np.float32) * 30
        if eid == 22: x[200 * 22: 200 * 23, 5] = np.nan                    # missing samples inside the scored window
        if eid == 23: open(os.path.join(root, "train_eegs", "23.parquet"), "wb").write(b"broken")
        elif eid != 24: pd.DataFrame(x, columns=ELECTRODES + ["EKG"]).to_parquet(os.path.join(root, "train_eegs", f"{eid}.parquet"))   # 24 has no file
        rows.append(dict(eeg_id=eid, eeg_sub_id=0, eeg_label_offset_seconds=0.0, patient_id=eid, seizure_vote=1, lpd_vote=0, gpd_vote=0, lrda_vote=0, grda_vote=0, other_vote=2))
    pd.DataFrame(rows).to_csv(os.path.join(root, "train.csv"), index=False); info = {}; D = data.load_hms(root, clinic_config("A"), info=info)
    assert len(D["X"]) == 1 and set(D["patient"]) == {21} and np.isfinite(D["X"].astype(np.float32)).all()
    assert info["recordings_missing"] == 1 and info["recordings_failed"] == 1 and info["windows_with_missing_samples"] == 1 and info["windows"] == 1


def test_spectra_reader_on_the_layout_of_the_release(tmp_path):
    import pandas as pd, subprocess
    root = str(tmp_path); rng = np.random.default_rng(0)
    def site(name, year, tab):
        os.makedirs(os.path.join(root, f"DRIAMS-{name}", "id", year)); b = os.path.join(root, f"DRIAMS-{name}", "binned_6000", year); os.makedirs(b); tab.to_csv(os.path.join(root, f"DRIAMS-{name}", "id", year, f"{year}_clean.csv"), index=False)
        for c in set(tab["code"]) - {"gone"}: np.savetxt(os.path.join(b, c + ".txt"), np.c_[np.arange(6000), rng.gamma(0.3, 1.0, 6000)], fmt=["%d", "%.5f"], header="bin_index binned_intensity", comments="")
    ec, kp, sa = "Escherichia coli", "Klebsiella pneumoniae", "Staphylococcus aureus"
    site("A", "2016", pd.DataFrame(dict(code=["a1", "a2", "a3", "a4", "a5"], species=[ec, ec, sa, kp, "MIX!" + ec], case_no=["7", "7", "8", None, "9"], acquisition_date=["25.01.2016", "03.02.2016", "14.02.2016", None, "01.03.2016"],
                                        Ceftriaxone=["R", "S", "S", "I", "R"], Oxacillin=["-", None, "S", "S", "S"])))
    site("A", "2015", pd.DataFrame(dict(code=["o1", "o2"], species=[ec, sa], case_no=["1", "2"], Ceftriaxone=["S", "-"], Oxacillin=[None, "R"])))                      # a year without dates
    site("B", "2018", pd.DataFrame(dict(code=["b1", "b1", "b2", "b2", "gone", "b3"], species=[ec, ec, kp, kp, ec, sa], Ceftriaxone=["S", "S", "R", "S", "S", "S"], Oxacillin=[None, None, None, None, None, "R(1), S(1)"])))
    info = {}; D = data.load_driams(root, clinic_config("C"), info=info); cls = [str(c) for c in D["classes"]]; got = lambda m: sorted(cls[k] for k in D["votes"][m].argmax(1))
    assert D["X"].shape == (7, 6000) and np.allclose(D["X"].sum(1), 1, atol=1e-4) and (D["site"] == 1).sum() == 6 and (D["site"] == 2).sum() == 1
    assert got(D["site"] == 2) == [f"{ec} | Ceftriaxone | S"], "listed twice counts once; two different labels and a missing file are left out"
    assert info["tables"]["B 2018"]["duplicate_rows"] == 1 and info["tables"]["B 2018"]["conflicting_labels"] == 1 and info["spectra_unreadable"] == 1 and info["tables"]["B 2018"]["other_label_values"] == {"R(1), S(1)": 1}
    a16 = (D["site"] == 1) & (D["year"] == 2016); assert info["tables"]["A 2016"]["date_format"] == "%d.%m.%Y" and sorted(D["time"][a16 & D["dated"]].tolist()) == [12, 13, 13] and int((a16 & ~D["dated"]).sum()) == 1
    assert set(D["time"][a16 & ~D["dated"]].tolist()) <= {12, 13}, "an undated spectrum falls into a month that its year has"
    a15 = (D["site"] == 1) & (D["year"] == 2015); assert not D["dated"][a15].any() and ((D["time"][a15] >= 0) & (D["time"][a15] < 12)).all(), "a year without dates stays before the next year"
    two = D["patient"][(D["site"] == 1) & (D["year"] == 2016) & (D["votes"][:, :2].sum(1) > 0)]; assert len(set(two.tolist())) == 1, "two spectra of one case share the identifier"
    days, fmt = data.parse_days(pd.Series(["2018-03-04 10:00:00", "2031-01-01 00:00:00", "unknown", None]), "2018"); assert fmt == "ISO8601" and days[0] == 17594 and (days[1:] == -1).all()
    code = "import sys; sys.path.insert(0, %r); from rewire.clinic.data import stable_id; print(stable_id('A', 'case 7'))" % os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ids = {subprocess.run([sys.executable, "-c", code], env=dict(os.environ, PYTHONHASHSEED=h), capture_output=True, text=True).stdout.strip() for h in ("1", "2")}
    assert ids == {str(data.stable_id("A", "case 7"))}, "identifiers are the same in every process"


def test_tuev_reader_on_the_documented_layout(tmp_path):
    import pyedflib
    root = str(tmp_path); d = os.path.join(root, "edf", "train", "aaaaaaar"); os.makedirs(d); f = os.path.join(d, "aaaaaaar_00000001.edf"); n = len(ELECTRODES); fs = 250
    w = pyedflib.EdfWriter(f, n, file_type=pyedflib.FILETYPE_EDFPLUS); w.setSignalHeaders([dict(label=f"EEG {e.upper()}-REF", dimension="uV", sample_frequency=fs, physical_min=-500, physical_max=500, digital_min=-32768, digital_max=32767) for e in ELECTRODES])
    w.writeSamples([np.random.default_rng(i).standard_normal(fs * 60) * 20 for i in range(n)]); w.close()
    open(f[:-4] + ".rec", "w").write("0,10.0,11.0,3\n1,10.0,11.0,3\n0,30.0,31.0,6\n0,45.0,46.0,1\n")       # PLED at 10 s, background at 30 s, spike at 45 s
    D = data.load_tuev(root, clinic_config("B")); got = [ALL_CLASSES[i] for i in D["votes"].argmax(1)]
    assert D["X"].shape[1:] == (16, 2000) and got == ["lpd", "other", "spsw"] and (D["site"] == 2).all() and len(set(D["patient"])) == 1


def test_delta_encoder_tracks_its_input():
    x = torch.cumsum(torch.randn(8, 4, 400, device=DEV) * 0.2, -1); ev, se, cnt = delta_modulate(x, 0.5, 20)
    assert ev.shape == (8, 20, 8) and set(ev.unique().tolist()) <= {0.0, 1.0} and (se / x.numel()) ** 0.5 < 0.5 and cnt > 0


def test_recurrences_come_from_new_patients(tmp_path):
    D = _cache(str(tmp_path)); cfg = clinic_config("B", SMALL); st = make_clinic_stream(D, 0, cfg); seen = set(); pat = D["patient"]
    test_pats = set(np.concatenate([pat[np.asarray(v)] for v in st["test"].values()])); assert st["reused"] == 0
    for ch in st["chunks"]:
        p = set(pat[ch["target"]]); assert not (p & seen), "a chunk reused a patient"; assert not (p & test_pats) and not (set(pat[ch["context"]]) & test_pats); seen |= p
    assert not (set(pat[st["dev"]]) & (seen | test_pats)) and any(c["site"] == 2 and c["first_site"] for c in st["chunks"]) and any(c["kind"] == "intro" and c["site"] == 2 for c in st["chunks"])
    again = make_clinic_stream(D, 0, cfg); assert all((a["target"] == b["target"]).all() for a, b in zip(st["chunks"], again["chunks"])), "the schedule depends on the seed only"
    redraw = make_clinic_stream(D, 0, clinic_config("B", dict(SMALL, new_patients=False))); s2 = set(); reuse = 0
    for ch in redraw["chunks"]: reuse += len(set(pat[ch["target"]]) & s2); s2 |= set(pat[ch["target"]])
    assert reuse > 0, "the redraw ablation must reuse patients"


def test_vote_weighted_write_and_operations(tmp_path):
    D = _cache(str(tmp_path)); cfg = clinic_config("B", SMALL); cfg["n_classes"] = len(ALL_CLASSES); cfg["n_stream_classes"] = 6; F, _ = _features(D, cfg)
    y = torch.as_tensor(D["y"], device=DEV); V = torch.as_tensor(D["votes"], device=DEV); calib = F[:64]; idx = torch.arange(0, 600, device=DEV)
    torch.manual_seed(0); a = build("rewire", cfg, 0, calib); a.write(F[idx], y[idx]); torch.manual_seed(0); b = build("rewire_vote", cfg, 0, calib); b.write(F[idx], y[idx], P=torch.eye(len(ALL_CLASSES), device=DEV)[y[idx]])
    assert torch.allclose(a.mem.G.double(), b.mem.G, rtol=1e-4) and torch.allclose(a.mem.C.double(), b.mem.C, rtol=1e-4, atol=1e-3) and torch.equal(a.mem.n.double(), b.mem.n), "one-hot votes must give the sums of the benchmark write"
    assert float((a.predict(F[600:900], count=False).argmax(1) == b.predict(F[600:900], count=False).argmax(1)).float().mean()) > 0.9   # the benchmark learner keeps 32-bit sums
    res = ops.check_all(F[idx], V[idx], D["patient"][:600], np.r_[np.ones(300), 2 * np.ones(300)], calib, cfg, n_perm=3, n_del=4, test=F[600:900])
    assert res["order"]["diff64"] < 1e-8 and res["site"]["diff64"] < 1e-8 and res["delete"]["diff64"] < 1e-8, res      # the identities, in 64-bit arithmetic
    assert all(res[k]["diff"] < 1e-6 and res[k]["identical"] == 100.0 for k in ("order", "site", "delete")), res                 # the learner itself, with its 64-bit sums
    assert res["delete_integer"]["bit_identical"] and res["vote"]["diff"] < 1e-9, res
    print({k: (v.get("diff"), v.get("diff64"), v.get("identical")) for k, v in res.items()})
    s = b.predict(F[600:700], count=False); assert torch.equal(ops.with_prior(s, torch.full((s.shape[1],), 1.0 / s.shape[1])).argmax(1), s.argmax(1)), "a uniform prior changes nothing"


def test_every_learner_runs_and_the_paper_kit_accepts_the_records(tmp_path):
    from rewire.clinic.engine import run_grid
    from rewire.clinic.report import build_summary
    from rewire.clinic import paperkit
    tmp = str(tmp_path); D = _cache(tmp); cache = os.path.join(tmp, "cache"); os.makedirs(cache); run = os.path.join(tmp, "run")
    arms = ["rewire", "rewire_vote", "rewire_gated", "rewire_gated_maha", "abl_dualview_ridge", "ctrl_slda_input", "si", "lwf", "derpp", "replay", "replay_iso", "hlop", "naive", "joint"]
    for stream in "AB":
        cfg = clinic_config(stream, dict(SMALL, arms=arms, explain=True, explain_n=6)); cfg["out"] = os.path.join(run, "parts", stream, "main", "s0", "all"); cfg["ablation"] = "none"; F, st = _features(D, cfg); rows = run_grid(cfg, D, F, log=lambda *a: None)
        assert len(rows) == len(arms) and all(0 <= r["final_ba"] <= 1 and r["lifetime_energy_uJ"] > 0 for r in rows)
        assert all("explain_error" not in r and r["confusion"]["counts"] and len(r["by_agreement"]["agree"]) == 5 for r in rows), "every run records its confusion matrix, its accuracy by agreement and its occlusion maps"
        if stream == "B": assert any(r["retention_first_site"] == r["retention_first_site"] for r in rows) and "ece_site2_prior" in next(r for r in rows if r["arm"] == "rewire")
    C = data.synthetic_spectra(900, 6, 14); p = os.path.join(tmp, "C.npz"); data.save_cache(p, C); C = data.load_cache(p); X = C.pop("X"); FC = torch.as_tensor((X - X.mean(0)) / (X.std(0) + 1e-6), device=DEV)
    cfg = clinic_config("C", dict(SMALL, arms=arms, month_cap=80, explain=True, explain_n=6)); cfg["out"] = os.path.join(run, "parts", "C", "main", "s0", "all"); cfg["ablation"] = "none"; rows = run_grid(cfg, C, FC, log=lambda *a: None); assert len(rows) == len(arms)
    json.dump(data.census(D, ALL_CLASSES), open(os.path.join(cache, "A_census.json"), "w")); json.dump(data.census(C, [str(c) for c in C["classes"]]), open(os.path.join(cache, "C_census.json"), "w"))
    S = build_summary(run, cache); assert "main" not in S["pending"] and "returns" not in S["pending"] and "hardware" in S["pending"] and "stressors" in S["pending"]
    paper = os.path.join(tmp, "paper"); os.makedirs(paper)                # a flat manuscript folder: everything beside main.tex
    open(os.path.join(paper, "main.tex"), "w").write("".join((paperkit.MARK_A % n) + "\n" + (paperkit.MARK_B % n) + "\n" for n in ("values", "tab1_main", "edtab2_fidelity", "edtab3_hypotheses", "edtab4_ops"))
                                                     + "\\phgraphic[width=\\textwidth]{edfig5_hardware.\\figext}\n\\includegraphics[width=\\textwidth]{fig3_transfer.\\figext}\n")   # this manuscript keeps the optional hardware figure
    open(os.path.join(paper, "supplementary.tex"), "w").write((paperkit.MARK_A % "stab2_paired") + "\n" + (paperkit.MARK_B % "stab2_paired") + "\n")
    paperkit.build_all(S, paper, placeholder=False); vals = open(os.path.join(paper, "main.tex")).read()
    assert "\\newcommand{\\vAccRwA}{" in vals and "\\newcommand{\\vAccRwA}{\\ph" not in vals and "\\newcommand{\\vHwUJ}{\\ph" in vals, "computed values are plain, pending ones stay marked"
    assert os.path.exists(os.path.join(paper, "fig3_transfer.png")) and vals.count("\\toprule") == 4 and "\\toprule" in open(os.path.join(paper, "supplementary.tex")).read()
    assert os.path.exists(os.path.join(paper, "edfig5_hardware.eps")) and "\\phgraphic[width=\\textwidth]{edfig5_hardware." in vals, "a figure without records stays included as a stand-in"
    assert all(h["outcome"] in ("pass", "fail", "open") for h in S["hypotheses"]) and S["built_by"]
    from rewire.clinic import figkit
    for name in ("fig3_transfer", "fig4_stressors", "fig5_returns", "edfig1_census", "edfig2_streamc", "edfig3_retention"):
        c = figkit.check_eps(os.path.join(paper, name + ".eps")); assert c["eps"] and abs(c["width_mm"] - 180) < 0.5 and c["type3"] == 0 and c["type42"] > 0, (name, c)
    X = S["extras"]; assert X["explain"]["A"]["rewire"]["imp_deriv"] and len(X["explain"]["A"]["rewire"]["imp_deriv"][0]) == 16 and len(X["explain"]["C"]["rewire"]["imp_mz"][0]) == 60
    assert X["confusion"]["A"]["rewire"]["labels"] and X["course"]["C"]["rewire"][0] and X["months"]["C"]["rewire"]["label"] and X["agreement"]["A"]["rewire"]["agree"], "the material of the added panels is in the summary"
    c = figkit.check_eps(os.path.join(paper, "fig3_transfer.eps")); assert abs(c["height_mm"] - 216) < 0.6, "with that material the main figures take the full page"
    import shutil                                                          # the same records without stream B: streams A and C are reported, stream B stays a marked stand-in
    run2 = os.path.join(tmp, "run_AC"); shutil.copytree(run, run2); shutil.rmtree(os.path.join(run2, "parts", "B")); S2 = build_summary(run2, cache)
    assert S2["streams"] == ["A", "C"] and S2["pending_streams"] == ["B"] and "main" not in S2["pending"] and "returns" not in S2["pending"]
    paper2 = os.path.join(tmp, "paper_AC"); shutil.copytree(paper, paper2)
    t2 = open(os.path.join(paper2, "main.tex")).read().replace("\\phgraphic[width=\\textwidth]{edfig5_hardware.\\figext}\n", ""); open(os.path.join(paper2, "main.tex"), "w").write(t2); os.remove(os.path.join(paper2, "edfig5_hardware.eps"))
    paperkit.build_all(S2, paper2, placeholder=False); v2 = open(os.path.join(paper2, "main.tex")).read()        # a manuscript without the hardware figure gets neither its values nor the figure
    assert "\\vHw" not in v2 and not os.path.exists(os.path.join(paper2, "edfig5_hardware.eps"))
    assert "\\newcommand{\\vAccRwA}{\\ph" not in v2 and "\\newcommand{\\vAccRwC}{\\ph" not in v2 and "\\newcommand{\\vAccRwB}{\\ph" in v2 and "\\newcommand{\\vEratioLo}{\\ph" in v2 and "\\newcommand{\\vRetRwHosp}{\\ph" in v2
    for name in ("fig3_transfer", "fig4_stressors", "fig5_returns", "edfig1_census", "edfig3_retention", "edfig4_gate"):
        c = figkit.check_eps(os.path.join(paper2, name + ".eps")); assert c["eps"] and abs(c["width_mm"] - 180) < 0.5 and c["type3"] == 0, (name, c)
    old = os.path.join(tmp, "paper_folders"); os.makedirs(os.path.join(old, "figures"))        # the earlier layout with subfolders still works
    paperkit.build_all(S, old, placeholder=False, formats=("png",), only=["edfig5"])
    assert os.path.exists(os.path.join(old, "results", "values.tex")) and os.path.exists(os.path.join(old, "tables", "tab1_main.tex")) and os.path.exists(os.path.join(old, "figures", "edfig5_hardware.png"))


def test_packer_fills_a_simulated_card_and_respects_its_memory(monkeypatch):
    """A made-up 48-GB card on which every worker adds 14 % utilisation: the packer stops once the target is reached, and a
    worker that needs 11 GB is never started when it would cross the memory cap."""
    from rewire.clinic import gpu
    for per_worker_mib, expect in ((2600.0, 7), (11000.0, 3)):       # 3 x 11 GB fit; a fourth, with 15 % headroom, would cross 92 % of 48 GB
        state = dict(n=0, t=0.0)
        monkeypatch.setattr(gpu, "gpu_stats", lambda index=0: (min(100.0, 14.0 * state["n"]), 600.0 + per_worker_mib * state["n"], 49140.0))
        monkeypatch.setattr(gpu, "process_memory", lambda index=0: {i: per_worker_mib for i in range(state["n"])})
        monkeypatch.setattr(gpu.time, "time", lambda: state["t"])
        pk = gpu.Packer.from_profile(gpu.pick_profile("a6000"), max_workers=40); assert pk.has_gpu and pk.target == 95.0
        for _ in range(400):                                             # twenty simulated minutes in steps of three seconds
            state["t"] += 3.0; pk.tick(range(state["n"]))
            while pk.may_start(state["n"]): state["n"] += 1; pk.started()
            assert 600.0 + per_worker_mib * state["n"] <= 0.92 * 49140.0, "the workers stay under the memory cap"
        assert state["n"] == expect, (per_worker_mib, state["n"]); s = pk.summary(); assert s["max_workers_seen"] == expect and (expect < 7 or s["share_at_target"] > 80)


def test_packer_replaces_finished_workers_at_once(monkeypatch):
    """Units that last only a few seconds: every worker that finishes is replaced without the wait that a further worker
    needs, so the card stays filled. The made-up card gains 14 % utilisation per worker and holds seven at the target; its
    reading covers the interval since the last look, in which the workers that have just finished were still running."""
    from rewire.clinic import gpu
    state = dict(t=0.0, ends=[], busy=0); rng = np.random.RandomState(0)
    monkeypatch.setattr(gpu, "gpu_stats", lambda index=0: (min(100.0, 14.0 * state["busy"]), 600.0 + 2600.0 * len(state["ends"]), 49140.0))
    monkeypatch.setattr(gpu, "process_memory", lambda index=0: {i: 2600.0 for i in range(len(state["ends"]))}); monkeypatch.setattr(gpu.time, "time", lambda: state["t"])
    pk = gpu.Packer.from_profile(gpu.pick_profile("a6000"), max_workers=40); seen = []
    for step in range(600):                                              # thirty simulated minutes; a unit runs for 6 to 15 seconds
        state["t"] += 3.0; state["ends"] = [e for e in state["ends"] if e > state["t"]]; pk.tick(range(len(state["ends"])))
        while pk.may_start(len(state["ends"])): state["ends"].append(state["t"] + rng.uniform(6, 15)); pk.started()
        state["busy"] = len(state["ends"]); seen.append(len(state["ends"])); assert 600.0 + 2600.0 * len(state["ends"]) <= 0.92 * 49140.0
    assert max(seen) == 7 and np.mean(seen[300:]) > 6.9, (max(seen), np.mean(seen[300:]))


def test_packer_fills_a_card_that_does_not_report_its_utilisation(monkeypatch):
    """Some virtualized cards answer N/A for the utilisation. The packer then fills by memory and by the worker limit, and
    keeps to the memory cap even when the card lists no processes (as inside a container)."""
    from rewire.clinic import gpu
    for per_worker_mib, limit, expect in ((2600.0, 5, 5), (11000.0, 40, 3)):
        state = dict(n=0, t=0.0)
        monkeypatch.setattr(gpu, "gpu_stats", lambda index=0: (None, 600.0 + per_worker_mib * state["n"], 49140.0))
        monkeypatch.setattr(gpu, "process_memory", lambda index=0: {}); monkeypatch.setattr(gpu.time, "time", lambda: state["t"])
        pk = gpu.Packer.from_profile(gpu.pick_profile("a6000"), max_workers=limit); assert pk.has_gpu and pk.blind
        for _ in range(400):
            state["t"] += 3.0; pk.tick(range(state["n"]))
            while pk.may_start(state["n"]): state["n"] += 1; pk.started()
            assert 600.0 + per_worker_mib * state["n"] <= 0.92 * 49140.0, "the workers stay under the memory cap"
        s = pk.summary(); assert state["n"] == expect and s["utilisation_reported"] is False and s["mean_util"] is None and s["max_workers_seen"] == expect


def test_flat_manuscript_folder_gets_numbers_tables_and_figures_beside_main_tex(tmp_path):
    """The manuscript keeps everything beside main.tex: numbers and tables are written between marker lines of main.tex and
    supplementary.tex, figures land in the same folder, and no subfolder is created."""
    from rewire.clinic import paperkit
    S = json.load(open(os.path.join(os.path.dirname(paperkit.__file__), "placeholder_summary.json"))); paper = str(tmp_path / "paper"); os.makedirs(paper)
    block = lambda n: (paperkit.MARK_A % n) + "\nSTALE-BLOCK\n" + (paperkit.MARK_B % n) + "\n"
    open(os.path.join(paper, "main.tex"), "w").write("\\documentclass{article}\n" + block("values") + "text\n" + block("tab1_main") + block("edtab4_ops") + "end\n")
    open(os.path.join(paper, "supplementary.tex"), "w").write(block("stab2_paired"))
    files = paperkit.build_all(S, paper, True, formats=("png", "eps"), only=["edfig5"]); main = open(os.path.join(paper, "main.tex")).read()
    assert "STALE-BLOCK" not in main and "\\newcommand{\\vNrun}{\\ph" in main and main.count("\\toprule") == 2 and main.startswith("\\documentclass{article}") and main.rstrip().endswith("end")
    assert "\\toprule" in open(os.path.join(paper, "supplementary.tex")).read()
    assert sorted(os.path.basename(f) for f in files) == ["edfig5_hardware.eps", "edfig5_hardware.png"] and all(os.path.dirname(f) == paper for f in files)
    assert not [d for d in os.listdir(paper) if os.path.isdir(os.path.join(paper, d))], "no subfolder is created"
    paperkit.build_all(S, paper, True, formats=("png",), only=["edfig5"]); again = open(os.path.join(paper, "main.tex")).read(); assert again == main, "writing twice changes nothing"



def test_hypotheses_stay_open_while_a_stream_has_no_records():
    """A hypothesis that names a stream without records is reported as open unless the streams that ran decide it; a summary
    of an earlier copy is brought up to date without the run records; the statements of direction of the text are checked."""
    from rewire.clinic import paperkit
    from rewire.clinic.report import evaluate_hypotheses, upgrade_summary
    PH = json.load(open(os.path.join(os.path.dirname(paperkit.__file__), "placeholder_summary.json"))); H = PH["hypotheses"]
    full = evaluate_hypotheses(PH, H); assert [h["id"] for h in full] == ["H1", "H2", "H3", "H4", "H5", "H6"] and not any(h["pending"] for h in full)
    assert all(a["criterion"] == b["criterion"] and a["statement"] == b["statement"] for a, b in zip(full, H)), "the wording fixed in advance is not touched"
    S = json.loads(json.dumps(PH)); S["placeholder"] = False; S["streams"] = ["A", "C"]; S["pending_streams"] = ["B"]; S["pending"] = []
    part = {h["id"]: h for h in evaluate_hypotheses(S, H)}
    assert part["H3"]["outcome"] == "open" and part["H3"]["pending"], "met on stream A, but the criterion also names stream B"
    assert part["H4"]["outcome"] == "open" and "no records" in part["H4"]["observed"] and part["H1"]["pending"] and not part["H5"]["pending"]
    S["gate"]["auroc_cos"] = S["gate"]["auroc_maha"] = 0.6; assert {h["id"]: h for h in evaluate_hypotheses(S, H)}["H4"]["outcome"] == "fail", "the first clause alone decides a failure"
    x = S["stressors"]; x["disagree_learner"] = dict(rewire=2.0, ewc=-0.1, hlop=1.5); assert {h["id"]: h for h in evaluate_hypotheses(S, H)}["H6"]["outcome"] == "pass", "a rise counts as less lowering than a fall"
    x["disagree_learner"] = dict(rewire=0.4, ewc=5.3, hlop=-10.9); assert {h["id"]: h for h in evaluate_hypotheses(S, H)}["H6"]["outcome"] == "fail"
    del x["disagree_learner"]; h6 = {h["id"]: h for h in evaluate_hypotheses(S, H)}["H6"]; assert h6["pending"] and "family means" in h6["observed"]
    old = json.loads(json.dumps(PH)); old["placeholder"] = False; old["streams"] = ["A", "C"]; old["pending_streams"] = ["B"]; old["pending"] = ["fidelity", "hardware"]
    old["learners"]["ghost_arm"] = dict(old["learners"]["naive"], ghost=True, admitted=False); n = len(old["learners"])
    up = upgrade_summary(old, bench=None); assert up["built_by"] and len(up["learners"]) == n - 1 and up["upgraded"] and all("outcome" in h for h in up["hypotheses"])
    assert up["gate"]["curve_seeds"]["A"]["0.75"] == 3 and upgrade_summary(up) is up, "a summary of this copy is left as it is"
    cl = paperkit.claims(up); assert len(cl) >= 15 and all(isinstance(t, str) and isinstance(ok, bool) for t, ok in cl)
    M = paperkit.macros(up, hardware=False); assert not any(k.startswith("vHw") for k in M) and M["vDisWrite"].startswith("$") and paperkit.sg(-0.04) == "$0.0$" and paperkit.sg(1.26) == "$+1.3$"


def test_a_manuscript_can_leave_a_stream_out(tmp_path):
    """The line "% paperkit streams: A C" in main.tex leaves stream B out of the numbers, the tables and the figures; the
    streams are then named by their content, and hypotheses that name the left-out stream are undecided, not marked."""
    from rewire.clinic import paperkit
    from rewire.clinic.report import evaluate_hypotheses
    PH = json.load(open(os.path.join(os.path.dirname(paperkit.__file__), "placeholder_summary.json")))
    assert paperkit.manuscript_streams("x\n% paperkit streams: A C\ny") == ["A", "C"] and paperkit.manuscript_streams("no line") is None
    S = json.loads(json.dumps(PH)); S["placeholder"] = False; S["streams"] = ["A", "C"]; S["pending_streams"] = ["B"]; S["pending"] = []
    R = paperkit.restrict(S, ["A", "C"]); assert R["pending_streams"] == [] and paperkit.reported(R) == ["A", "C"] and paperkit.sname(R, "C", True) == "Spectra stream"
    h = {x["id"]: x for x in R["hypotheses"]}; assert h["H2"]["outcome"] in ("undecided", "pass", "fail") and not h["H1"]["pending"] and not h["H2"]["pending"]
    assert paperkit.sname(S, "C") == "stream C" and paperkit.stitle(S, "A") == "Stream A: hospital 1", "without the line the letters stay"
    try: paperkit.restrict(S, ["A"]); assert False, "a stream with records cannot be left out"
    except SystemExit: pass
    paper = str(tmp_path / "paper"); os.makedirs(paper); blocks = ("values", "tab1_main", "edtab2_fidelity", "edtab3_hypotheses", "edtab4_ops")
    open(os.path.join(paper, "main.tex"), "w").write("% paperkit streams: A C\n" + "".join((paperkit.MARK_A % n) + "\n" + (paperkit.MARK_B % n) + "\n" for n in blocks)
                                                     + "\\includegraphics[width=\\textwidth]{edfig4_gate.\\figext}\n")
    open(os.path.join(paper, "supplementary.tex"), "w").write((paperkit.MARK_A % "stab2_paired") + "\n" + (paperkit.MARK_B % "stab2_paired") + "\n")
    files = paperkit.build_all(S, paper, placeholder=False, formats=("png",), only=["edfig1", "edfig4"]); t = open(os.path.join(paper, "main.tex")).read()
    assert "\\vAccRwB" not in t and "\\vShareFirst" not in t and "\\vTauB" not in t and "\\vAccRwC" in t and "\\vHw" not in t
    assert "EEG stream: one hospital" in t and "Spectra stream: four laboratories" in t and "Stream B" not in t and t.count("\\multicolumn{4}{c}") == 2
    assert "undecided" in t and sorted(os.path.basename(f) for f in files) == ["edfig1_census.png", "edfig4_gate.png"]
