# The clinical study in detail

`README.md` is the short entry and `scripts/cluster/README_CLUSTER.md` gives the steps on a cluster with a batch system.
This file describes every part: the data, the campaign on a single GPU machine, how records become figures and the
manuscript, what was tested, and what you should know.

```
rewire/clinic/config.py     every setting of the clinical study; the learners; the label mapping between hospitals
rewire/clinic/data.py       readers for HMS (Kaggle layout), TUH EEG Events (EDF + .rec) and DRIAMS; cache format; census
rewire/clinic/encode.py     delta-modulation and band-event spike encoders, on the GPU
rewire/clinic/streams.py    class-incremental streams with repetition: patient-disjoint recurrences, second hospital, calendar order
rewire/clinic/learners.py   vote-weighted REWIRE (64-bit sums), SI, LwF, DER++, joint training; registered beside the benchmark learners
rewire/clinic/ops.py        site addition, patient deletion, prior at read time, and the checks of their exactness
rewire/clinic/engine.py     one learner on one stream, with the clinical measures
rewire/clinic/worker.py     one unit of the campaign in one process
rewire/clinic/gpu.py        packs every GPU of the job to a target utilisation
rewire/clinic/report.py     run records -> summary;  paperkit.py: summary -> numbers and tables;  figkit.py: summary -> figures
rewire/clinic/figcheck.py   the lettering check of every figure;  rewire/clinic/fonts/: Liberation Sans, bundled
plotting.py   scripts/prepare_clinic_data.py   scripts/run_clinic.py   scripts/clinic_status.py   scripts/gpu_check.py
scripts/run_everything.py   scripts/start_gpu.sh   scripts/stop_gpu.sh   scripts/make_results_zip.py   scripts/make_code_zip.py
scripts/verify_driams_site.py   scripts/tuev_dryrun.py   scripts/check_resume.py   scripts/make_benchmark_reference.py
scripts/make_schematics.py   scripts/paper_wordcount.py   scripts/cluster/ (batch scripts and README_CLUSTER.md)
tests/test_clinic.py   tests/test_clinic_tools.py   tests/test_memory.py
```

## Tools for a cluster, several GPUs and a second machine

| File | What it does |
|---|---|
| `scripts/cluster/` | batch scripts for a Slurm cluster (written for MUSICA) and `README_CLUSTER.md` with the steps in order |
| `rewire/clinic/gpu.py`, `scripts/run_clinic.py` | the launcher uses every GPU and every CPU core a batch job was given: one packer for each card (class `Fleet`), a unit starts on the card with the fewest workers. A unit is one process on one card, so the results do not depend on the number of cards. `machines.json` in the run folder lists which launch ran where |
| `scripts/tuev_dryrun.py` | the TUEV release on disk against the published table (recordings, patients, annotated seconds per class), and the windows the reader gives under each of the three labelling rules, with the chunks of hospital 2 each class can fill, before any cache is built |
| `rewire/clinic/data.py` | the reader of hospital 2 counts what it leaves out and why. Labelling rules: `centre` (default: the class of the central second), `window` (a pattern anywhere inside the window names it) and `pattern` (windows are centred on the pattern seconds first) |
| `scripts/check_resume.py` | for a campaign that is continued or repeated on another machine: `restore` the records of the earlier machine, `check` rebuilt caches against them (cache identifier, schedules, test cohorts), `replicate` one unit, `compare` two run folders unit by unit |
| `rewire/clinic/figcheck.py`, `figkit.py` | every figure is checked before it is written: lettering against lettering, against drawn lines and markers, against the edge; the result is `figures/figure_check.txt` |
| `scripts/make_results_zip.py` | time-stamped zips: results, figures alone, records, the filled manuscript project, and with `--bundle` one file with results, records and logs |
| `scripts/make_benchmark_reference.py` | writes `records/results_*/`, the part of the benchmark study's records that this study reads (see `README.md`) |
| `tests/test_clinic_tools.py` | sixteen tests for the above (three of them for several cards, on simulated cards); they need neither data nor a GPU |

```
python3 scripts/tuev_dryrun.py --tuev ~/data/tuev/v2.0.1 --out ~/cache --windows       # before the cache of stream B is built
python3 -m pytest tests -q                                                               # 38 tests, about four minutes on a CPU
```

## 0. The whole study in one command

On the GPU machine, with the datasets in `~/data/hms` and `~/data/driams` (section 2):

```
bash scripts/start_gpu.sh                    # streams A and C; runs in the background, output in ~/rewire_run.log
bash scripts/start_gpu.sh --max-hours 12     # the same, but no new training unit is started after twelve hours of training
bash scripts/start_gpu.sh --tuev ~/data/tuev/v2.0.1      # later: adds stream B to the same run folder
bash scripts/stop_gpu.sh                     # stop; finished units are kept and the start command continues
```

`scripts/run_everything.py` then does, in this order, and skips what an earlier call has finished:

1. reports what it sees of the GPU and runs the tests (their result is recorded and does not stop the run);
2. in the background, fetches DRIAMS laboratory C from the public record, compares its MD5 with the published value and
   its files with the copy on the machine, and replaces the copy if it differs (`scripts/verify_driams_site.py`);
3. reads the datasets once and writes the caches; the encoder is chosen on the development cohort;
4. compares the counts with what the releases are known to hold (`cache/data_check.txt`) and stops if they are far off;
5. runs every learner and every stage once on short streams and stops if any unit fails;
6. trains: the main grid for five seeds, then the check of the operations, the gate thresholds and the ablations.
   After the first finished units the launcher prints how long the rest will take (`ESTIMATE` lines, also in
   `runs/<name>/ETA.txt`). Zips are written after the main grid, every three hours, and at the end;
7. writes the zips into `~/results`, each named with date and time:

| Zip | Content |
|---|---|
| `REWIRE_results_<stamp>.zip` | `figures/` (EPS for the paper, PNG for viewing), `tables/`, `results/values.tex`, `results/summary.json`, `RESULTS.md`, `reports/` |
| `REWIRE_records_<stamp>.zip` | the run records: enough to rebuild the summary on another computer |
| `REWIRE_overleaf_<stamp>.zip` | with `--paper <zip or folder>`: the manuscript project with numbers, tables and figures written into it |
| `REWIRE_code_<stamp>.zip` | a clean copy of the code (`scripts/make_code_zip.py`; `--full` adds the stored benchmark records) |

Figures without any training, from the records or from a summary alone:

```
python3 scripts/make_results_zip.py --run ~/runs/clinic_final --cache ~/cache          # also while a campaign is running
python3 scripts/make_results_zip.py --summary summary.json                               # on any computer with matplotlib
```

With records for streams A and C only, every figure and table shows these two streams; values of the manuscript that
need stream B keep their stand-ins and stay marked. The check of the operations then runs on stream A, with the two
parts that are added being two halves of its patients.

The main figures take the full page when the records hold the material for it: Fig. 3 adds recall per class, the
accuracy over the stream and the laboratories of stream C; Fig. 4 adds accuracy by expert agreement, confusion with the
expert majority and calibration; Fig. 5 adds retention at successive returns, familiarity, stream C month by month and
occlusion maps. An occlusion map shows how far the probability of the true class falls when one part of the input is
switched off: a bipolar derivation, a frequency band or a second of the EEG window, or a mass range of a spectrum. It
needs neither gradients nor feature maps, so it is the same measurement for every learner (Grad-CAM, which needs
convolutional feature maps, does not apply to a frozen spiking layer with a solved readout).

## 1. Install and test (no data, no GPU needed)

```
pip install -r requirements.txt
python3 -m pytest tests/test_clinic.py -q            # 14 tests, about three minutes on a CPU
python3 scripts/prepare_clinic_data.py --synthetic --out cache_synth
python3 scripts/run_clinic.py --cache cache_synth --smoke --stages main ops
```

## 2. Data (check each licence before you download)

| Stream | Dataset | Expected layout under the folder you pass |
|---|---|---|
| A | HMS Harmful Brain Activity (Kaggle) | `train.csv`, `train_eegs/<eeg_id>.parquet` |
| B | A plus TUH EEG Events v2.0.1 | `edf/train/<subject>/*.edf` with `*.rec` beside each file; `edf/eval/...` |
| C | DRIAMS (Dryad) | `DRIAMS-A/id/<year>/<year>_clean.csv`, `DRIAMS-A/binned_6000/<year>/<code>.txt`, the same for B, C, D |

```
python3 scripts/prepare_clinic_data.py --hms ~/data/hms --driams ~/data/driams --out ~/cache --workers 6 --encoder-grid
python3 scripts/prepare_clinic_data.py --tuev ~/data/tuev/v2.0.1 --out ~/cache      # later: stream B, built from the saved hospital-1 cache
```

Reading and filtering use `--workers` CPU processes; the spike encoding runs on the GPU. The script prints the census
(patients and windows per class, windows by number of expert votes) and writes it to `cache/*_census.json`.
**Compare it with the dataset papers before any run.** `--encoder-grid` chooses the encoder, its threshold and the number
of frames on the development cohort of hospital 1 and warns when the binned events are close to saturation.

The readers skip what they cannot read and count it. `cache/prepare_report.txt` holds everything the script printed,
and `cache/*_reader.json` the counts: recordings without a file or unreadable, windows that run past the end of their
recording, windows with missing samples (left out; `max_gap` in `config.py`), spectra listed twice (counted once),
listed with two different labels (left out), with a label other than R, I or S (left out), or without a readable file.

Stream C needs a month for every spectrum of laboratory A. Where the release gives an acquisition date, the month is
the month of that date. The reader tries a list of fixed date formats on the column and takes the one that reads most
values into the folder's year; a column written in two ways is read in both; the report names the formats used and
shows how the dates are written. A spectrum without a date keeps the order of the years, which the folders give, and is placed
inside its year by a fixed draw from its code: among the months of the dated spectra of that year in proportion to
their numbers, or among twelve equal blocks where the year has no date at all. The report says how many spectra this
concerns; the cache keeps `year`, `day` and `dated` for every spectrum. Laboratories B, C and D enter as one chunk each.
Where a table has no `case_no`, every spectrum counts as its own case.

A run folder remembers which cache each of its streams was computed on (`cache_id.json`). If a cache is rebuilt, the
launcher refuses to continue that stream in the old folder, so results from two caches cannot be mixed.

## 3. The campaign on one RTX A6000

```
python3 scripts/gpu_check.py                 # what the launcher sees: card, memory, driver, PyTorch build, worker limit
python3 scripts/gpu_check.py --rehearse      # five-minute rehearsal on made-up data, reports the utilisation reached
python3 scripts/run_clinic.py --cache cache  # the campaign; add --mps and compare on the rehearsal
```

* Every unit (stream, seed, stage, learner) is its own process. The launcher starts another one whenever the GPU's
  utilisation, averaged over the last samples of `nvidia-smi`, is below the target (95 %) **and** the largest worker
  seen so far, with 15 % headroom, still fits under the memory cap (92 % of the 48 GB).
* The numbers come from a profile, chosen by the card's name (`--profile auto`, or `--profile a6000`). On the A6000
  the launcher starts two workers at once, adds two at a time while the card is under 60 % busy and one at a time
  after that, and waits 12 s between decisions so that new workers reach the card first. The worker limit is the
  smaller of CPU cores minus one and what the memory can hold; `--max-workers` overrides it, `--workers N` runs a
  fixed number, and `--target-util` and `--mem-cap` override the profile.
* A worker that finishes is replaced at once; only a worker beyond the number the card has carried so far waits for
  the readings. Units that last under a minute therefore keep the card as full as long ones.
* Some virtualized cards answer `N/A` when `nvidia-smi` is asked for the utilisation. The launcher then starts workers
  for as long as the memory cap and the worker limit allow, says so at the start, and leaves the utilisation column of
  `gpu_log.csv` empty; the time per unit in `scripts/clinic_status.py` is then the measure of how well the card is used.
* `--mps` runs the workers under the CUDA Multi-Process Service, so that kernels of different processes overlap
  instead of taking turns. Without it the reported utilisation still rises with more workers, but the gain in
  throughput flattens earlier.
* `--fast` switches the workers to TF32 matrix products and cuDNN autotuning, which the A6000 supports. It is faster
  for the gradient-trained learners, and the last digits then differ from run to run, so say so in the Methods if you
  use it. The 64-bit sums of the clinical write-only learner are not affected. Each unit records the setting in `DONE`.
* The run is resumable (`--resume <folder>`): a finished unit has a `DONE` file and is skipped.
* `python3 scripts/clinic_status.py <run folder>` prints where the campaign stands as a short text: units finished,
  minutes per unit, how busy the card was for each number of workers, the results so far, and the end of the log of
  every failed unit. `--streams A C` runs the streams whose caches exist; a stream added later joins with `--resume`.
* `status.json` shows what runs, the utilisation and the workers. At the end `gpu_packing.json` gives the mean
  utilisation, the share of the time at the target, the share below 50 %, the seconds until the target was first
  reached and the memory per worker; `gpu_log.csv` holds every sample.
* Utilisation is low at the very start, and at the end when fewer units are left than the card could run. If it
  stays low in between with all workers running, the workers are waiting on the CPU rather than the card.
* Stages: `main` (20 learners minus those that need an adapter, 3 streams, 5 seeds), `ablations` (the five stressors on
  stream A), `gate` (two more thresholds, 3 seeds), `ops` (exactness of the operations on stream B).

## 4. From records to the figures and the manuscript

```
python plotting.py --run runs/clinic_<date> --cache cache --paper <Overleaf project folder> --bench <results folder of the benchmark campaign>
```

One command writes every result figure, merged into its final multi-panel form at 180 mm, as **PNG and EPS**
(`fig3_transfer`, `fig4_stressors`, `fig5_returns`, `edfig1_census`, `edfig2_streamc`, `edfig3_retention` ... `edfig6_encoder`) into the manuscript folder,
beside `main.tex`. The manuscript keeps everything in that one folder, so the numbers and the generated tables are
written into `main.tex` and `supplementary.tex` themselves, between marker lines:

```
% >>> tab1_main (written by plotting.py; do not edit by hand) >>>
...
% <<< tab1_main <<<
```

The blocks are `values` (the numbers, in the preamble), `tab1_main`, `edtab2_fidelity`, `edtab3_hypotheses`,
`edtab4_ops` and, in the supplement, `stab2_paired`. Text outside the markers is never touched, no folder is created,
and a block whose markers were deleted is skipped with a message. The summary of the run is saved as `summary.json`
in the run folder. Other uses:

```
python plotting.py --run RUN --cache cache --out my_figures         # figures only
python plotting.py --summary RUN/summary.json --out my_figures      # redraw from a saved summary
python plotting.py --placeholder --paper <folder>                   # stand-in values, to judge the layout
python plotting.py ... --only fig3 edfig2 --formats png eps pdf
python3 scripts/paper_wordcount.py --paper <folder>                 # journal limits of the manuscript
python3 scripts/make_schematics.py --out <folder>                   # Figs. 1 and 2 as SVG, PNG and EPS (overwrites edits)
```

The drawing code is `rewire/clinic/figkit.py` (style at the top: palette, fonts, sizes). EPS has no transparency, so
the code uses none. Text is set in Arial if it is installed, otherwise in a metric-compatible font (Liberation Sans);
the script says which one it used. Figures 1 and 2 are schematics kept as SVG in the manuscript folder
(`rewire/clinic/svgkit.py` holds the drawing helpers).

To fill the manuscript after a campaign without touching the code folder that produced the records, use a second
copy of the code in its own folder:

```
python3 scripts/make_results_zip.py --run ~/runs/clinic_final --cache ~/cache --paper <manuscript zip or folder> --out ~/results --tag paper
```

It writes `REWIRE_overleaf_<date>_<time>_paper.zip`, the manuscript project with the results in it.

The fidelity gate is read from the native-protocol records of the benchmark campaign
(`records/results_*/native/native_summary.csv`, found by itself or given with `--bench`): the protected baselines that
have records there (EWC, HLOP) are listed and judged against the bars; a baseline without a record stays admitted and
is not in the table. A file `fidelity.json` in the run folder takes precedence. Extended Data Fig. 2 is stream C class
by class (recall per class and learner, two confusion matrices); the calibration panels are in Fig. 4.

What the fill does besides writing numbers, tables and figures (copy "final c" of 24 November 2026):

* **A learner that missed the fidelity gate** is listed last in Table 1, without bold, and is left out of the ranking,
  the rank comparison and the bar charts.
* **Hypotheses** have three outcomes: pass, fail and open. A hypothesis whose criterion names a stream without records
  is open unless the streams that ran already decide it, and its row stays marked. Hypothesis six compares the signed
  change of each named learner (EWC, HLOP) with that of REWIRE; a rise counts as less lowering than a fall.
* **The gate thresholds** 0.75 and 0.95 run on three seeds and are compared with the ungated learner on those seeds.
* **The hardware measurement is optional.** A manuscript that does not include `edfig5_hardware` gets neither that
  figure nor the values `\vHw...`.
* **Include commands.** A result figure is included with `\includegraphics` once every part it rests on has records,
  and with `\phgraphic` before.
* **Checks at the end of a fill**: every value used in the text is defined; every defined value is used; and each
  statement of direction that the text makes in words (`paperkit.claims`: for example "the gate raised lifetime
  energy", "the benchmark ranking carried over") still holds for the numbers. A statement that fails is printed; the
  sentence then has to be rewritten by hand.
* **Streams of a manuscript** (copy "final d"). A line `% paperkit streams: A C` in `main.tex` names the streams the
  manuscript reports. A stream that is not named is left out of the values, the tables and the figures (no stand-ins,
  no empty panels), and hypotheses that name it are "undecided". With stream B (the second hospital) left out, the
  streams are named by their content: "EEG stream" and "spectra stream". Without the line all three streams are
  reported, and a stream without records keeps marked stand-ins. Leaving out a stream that has records is refused.
* **Extended Data Fig. 1**. The schedules are drawn with class rows of fixed height, so the cells keep
  their shape with two or three streams and the figure is only as tall as the schedules need. The class withheld in the
  seed is named in a grey row; above the spectra stream stand the years of laboratory A and the letters of laboratories
  B, C and D (from the census of the cache, checked against the chunk labels of the run).
* **Adding stream B later**, on the machine that ran A and C (the run folder and `~/cache` are kept):
  `python3 scripts/prepare_clinic_data.py --tuev ~/data/tuev/v2.0.1 --out ~/cache` (hospital 1 is taken from the saved
  `A.npz`), then `python3 scripts/run_clinic.py --cache ~/cache --resume ~/runs/clinic_final --streams A B C`, which runs
  only the units without a `DONE` file. Then fill a three-stream manuscript (`% paperkit streams: A B C`).
* **A summary of an earlier copy** (`--summary`, a `summary.json` without `built_by`) is brought up to date without the
  run records (`report.upgrade_summary`): fidelity gate from the benchmark records, rank comparison and hypotheses
  again, the gate curve on the same seeds, and the facts of the data preparation from the `reports/` folder beside
  the summary. Hypothesis six then rests on family means and stays marked until the summary is built from the records.

`python3 scripts/make_placeholder_summary.py` rewrites the stand-in summary behind `--placeholder`: the learners of the
campaign, three streams and the records behind the added panels, all synthetic except the benchmark accuracies and the
native-protocol values of EWC and HLOP, which are records of the benchmark campaign.

A part of the study without records keeps its stand-in values, stays marked, and is listed at the end. Two parts
can be given as a small JSON file in the run folder:

| File | Content |
|---|---|
| `fidelity.json` | `{"hlop": {"code": "authors' code", "split": [acc, bwt], "pmnist": [acc, bwt], "pass": true}, ...}` from your native-protocol stage |
| `hardware.json` | `{"ms":, "uJ":, "ratio":, "model_uJ":, "acc_float":, "acc_4bit":, "idle_W":, "active_W":}` from the chip (optional) |

## 5. What was tested, and what was not

**State after the campaign (29 November 2026).** The study ran once completely, as one Slurm job on a node of the MUSICA
cluster with four NVIDIA H100 (job 231993: 498 of 498 units finished, none failed, 54 minutes; the tests passed on the
node first). The readers of all three releases, the batch scripts, the H100 profile and the packing against live cards
were exercised there; `records/campaign_2026-11-29/` holds the records and the job logs. The summary rebuilt from those
records here, without a GPU, agrees with the summary written on the node (`records/README.md` gives the comparison). Streams A and C had also been run
completely once before on an RTX A6000 (`records/earlier_run_2026-11-24/`); `scripts/make_replication_table.py` compares
the two runs. The rest of this section is the state before the first job, kept as it was written.

Tested here (CPU, synthetic stand-in and files written in the documented layouts): both EEG readers; the encoder; the
patient-disjoint streams; every learner on streams A, B and C; the operations (order, site addition and deletion agree
with a refit to about 1e-11 and give identical predictions; integer sums are bit-identical); the launcher end to end
on a CPU; the packing rule against a simulated 48-GB card (it stops at the target and stays under the memory cap);
the report, `plotting.py` and the manuscript build; the EPS files (header, size, fonts kept as text).

Tested the same way: the reader of hospital 2 against the selection of the earlier reader
(400 random recordings in the test, 10,000 when it was written) and on a small tree in the layout of the release,
including a file that pyedflib refuses; the launch list; the restore of a records zip; the lettering check, and every
figure through it for the three-stream stand-in, for the records of streams A and C, and for 36 randomly changed summaries (30 with three streams, 6 with two). Not tested before the first job:
the reader on the real TUEV files (`scripts/tuev_dryrun.py --windows` is that test), the batch scripts on the cluster,
and the H100 profile against a live card.

**Not tested: anything on a real GPU.** That covers the packing against a live `nvidia-smi`, MPS, `--fast`, and the
utilisation the A6000 actually reaches. The readers have not seen the real releases either: the DRIAMS reader assumes
the columns `code`, `species`, the drug names and, if present, `acquisition_date` and `case_no`; check them against
your download. Start with `python3 scripts/gpu_check.py --rehearse`.

## 6. Things you should know

* **Learners that need their authors' code** (DSD-SNN, SOR-SNN, SCA-SNN, latent replay, STAER, CLP) are listed in
  `config.EXTERNAL` and are not run. To add one: subclass `rewire.models.arms.Arm` around the authors' model, register
  it in `rewire.models.arms.ARMS`, and add its name to `ARMS`, `FAMILY` and `LABELS` in `rewire/clinic/config.py`.
* **64-bit sums.** The vote-weighted learner keeps (G, C, n) in 64-bit arithmetic. With 32-bit sums the within-class
  scatter loses precision (it is a difference of large sums) and the identities hold only to about 1e-3; the plain
  `rewire` learner is unchanged from the benchmark study and keeps 32-bit sums.
* **Seed.** The frozen expansion is drawn from the global random state: two memories share it only if
  `torch.manual_seed(seed)` is called before each `build` (the engine and `ops.py` do this).
* **Dual view on EEG.** Its dimension is 512 + the number of event channels (544 for delta events, 640 for band events).
* **Calibration** (drive scale, gain) uses `calib_n` windows of the development cohort, not the first chunk of the stream.
* **No hardware measurement.** The article reports energy as operation counts only. The report and the figure code still
  accept an optional `hardware.json` in the run folder (see the table of record files above); the article does not use it.
