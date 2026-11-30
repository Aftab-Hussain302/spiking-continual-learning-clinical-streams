"""Every setting of the clinical study in one place. clinic_config(stream) returns the full configuration of one stream:
the benchmark DEFAULT (learners, cost model) plus the clinical protocol below plus overrides. Every run records it."""
from ..configure import DEFAULT

EEG_CLASSES = ["seizure", "lpd", "gpd", "lrda", "grda", "other"]            # order of the vote columns of hospital 1
ALL_CLASSES = EEG_CLASSES + ["spsw"]                                        # hospital 2 adds one class
SHORT = dict(seizure="SZ", lpd="LPD", gpd="GPD", lrda="LRDA", grda="GRDA", other="Other", spsw="SPSW")
TUEV_CODE = {1: "spsw", 2: "gpd", 3: "lpd", 4: "other", 5: "other", 6: "other"}   # SPSW, GPED, PLED, EYEM, ARTF, BCKG
ONLY_HOSPITAL_1 = ["seizure", "lrda", "grda"]                              # classes that hospital 2 does not annotate
ELECTRODES = ["Fp1", "F3", "C3", "P3", "F7", "T3", "T5", "O1", "Fz", "Cz", "Pz", "Fp2", "F4", "C4", "P4", "F8", "T4", "T6", "O2"]
BIPOLAR = [("Fp1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"), ("Fp2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),
           ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"), ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2")]
DRIAMS_PANEL = [("Escherichia coli", "Ceftriaxone"), ("Klebsiella pneumoniae", "Ceftriaxone"), ("Staphylococcus aureus", "Oxacillin")]

# the learners of the study that this package can run (the benchmark arms plus the ones added in clinic/learners.py)
ARMS = ["rewire", "rewire_vote", "rewire_gated", "rewire_gated_maha", "rewire_vote_gated", "abl_dualview_ridge", "ctrl_slda_input", "ridge_input", "ranpac", "hd_memory",
        "ewc", "si", "lwf", "replay", "replay_iso", "derpp", "hlop", "naive", "joint"]
# learners that must run from their authors' code: add an adapter (see README_CLINIC.md) before they can enter the campaign
EXTERNAL = dict(dsd_snn="https://github.com/BrainCog-X/Brain-Cog", sor_snn="arXiv:2309.09550", sca_snn="arXiv:2411.05802",
                latent_replay="doi:10.1109/ISVLSI61997.2024.00052", staer="https://github.com/matteogianferrari/staer", clp="arXiv:2404.00418 (Lava)")
FAMILY = dict(rewire="write", rewire_vote="write", rewire_gated="write", rewire_gated_maha="write", rewire_vote_gated="write", abl_dualview_ridge="analytic",
              ctrl_slda_input="analytic", ridge_input="analytic", ranpac="analytic", hd_memory="analytic", clp="analytic", ewc="regular", si="regular", lwf="regular",
              replay="rehearsal", replay_iso="rehearsal", derpp="rehearsal", latent_replay="rehearsal", staer="rehearsal", hlop="structure", dsd_snn="structure",
              sor_snn="structure", sca_snn="structure", naive="reference", joint="reference")
LABELS = dict(rewire="REWIRE", rewire_vote="REWIRE, vote-weighted", rewire_gated="REWIRE-gated", rewire_gated_maha="REWIRE-gated, Mahalanobis",
              rewire_vote_gated="REWIRE-gated, vote-weighted", abl_dualview_ridge="Ridge readout, same features", ctrl_slda_input="SLDA on the inputs",
              ridge_input="Ridge on the inputs", ranpac="Random-feature ridge", hd_memory="HD bundling", clp="CLP prototypes", ewc="EWC", si="SI", lwf="LwF",
              replay="Rehearsal, 20 per class", replay_iso="Iso-memory rehearsal", derpp="DER++", latent_replay="Latent replay", staer="STAER", hlop="HLOP",
              dsd_snn="DSD-SNN", sor_snn="SOR-SNN", sca_snn="SCA-SNN", naive="Fine-tuning", joint="Joint training")

CLINIC = dict(
    # ---- signal
    fs=200, window_s=10, band=(0.5, 40.0), notch=60.0,
    max_gap=0.0,                             # share of a window's samples that may be missing in the recording (0: such windows are left out)
    # ---- spike encoder (chosen once on the development cohort; see scripts/prepare_clinic_data.py --encoder-grid)
    encoder="delta",                         # "delta": UP/DOWN level crossings per channel; "band": the same on four band envelopes
    enc_theta=1.0, enc_T=100, enc_bands=((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0)), enc_smooth_s=0.25,
    # ---- patients
    split=(0.10, 0.70, 0.20),                # development cohort, stream pool, test cohort (by patient, stratified by majority class)
    calib_n=512,                             # development windows that fix the drive scale and the gain of the dual view
    max_per_patient=8,                       # at most this many windows of one patient in a chunk
    # ---- stream (class-incremental with repetition; the chunk anatomy of the benchmark study)
    n_recur=24, chunk_target=80, chunk_context=40, recur_gap_min=2, n_holdout=1,
    hosp2_chunks=14,                         # stream B: chunks appended from hospital 2
    month_cap=600, month_test=0.2,           # stream C: spectra per monthly chunk, share of each month held out for testing
    dev_months=3, dev_min=512,               # stream C: the first months of laboratory A are the development data: three, or as many as it takes to hold dev_min spectra
    label_mode="hard",                       # "hard": majority label; "soft": the vote-weighted learners write the vote shares
    # ---- the five stressors (each switched alone in the ablations; the main grid uses the clinical form of all of them
    #      except boundaries, where chunks stay single-class as in the benchmark protocol)
    new_patients=True,                       # recurrences from patients new to the stream (False: redraw from patients already seen)
    min_votes=1,                             # 10: only high-agreement windows
    natural_prevalence=True,                 # recurrence classes drawn at the natural class mix (False: by absence, as the benchmarks do)
    patient_split=True,                      # test cohort split by patient (False: by window, the leaky split)
    boundaries=True,                         # single-class chunks (False: patients in arbitrary order, mixed-class chunks)
    # ---- evaluation
    kl_min_votes=10, ece_bins=15, savings=True, n_forgotten_events=2, budget=20,
    # ---- added baselines (set on the development cohort; see Supplementary Table 1 of the paper)
    si_c=0.5, si_xi=1e-3, lwf_T=2.0, lwf_lambda=1.0, der_alpha=0.1, der_beta=0.5,
    # ---- io
    arms=None, seeds=[0, 1, 2, 3, 4],
)
STREAMS = dict(A=dict(sites=("hms",), classes=EEG_CLASSES), B=dict(sites=("hms", "tuev"), classes=ALL_CLASSES), C=dict(sites=("driams",), classes=None))


def clinic_config(stream, overrides=None):
    cfg = dict(DEFAULT); cfg.update(CLINIC); cfg.update(overrides or {}); cfg["_overrides"] = dict(overrides or {})
    cfg["stream"] = stream; cfg["dataset"] = f"clinic_{stream}"; cfg["shift_mode"] = "none"; cfg["T"] = int(cfg["enc_T"]) if stream in "AB" else 6
    cfg["event_input_cost"] = "spikes"
    if cfg.get("arms") is None: cfg["arms"] = list(ARMS)
    return cfg
