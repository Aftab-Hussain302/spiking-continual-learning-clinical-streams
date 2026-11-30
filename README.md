# Spiking continual learning when diagnoses return in new patients

Code, run records and results of the study by **Aftab Hussain and Alois Ferscha** (Institute of Pervasive Computing,
Johannes Kepler University Linz). Manuscript in preparation for *Nature Machine Intelligence*.

Clinical models must keep learning while the same diagnoses return, each time in patients they have never seen.
Continual learners, spiking ones included, are nevertheless ranked on benchmarks that show each class once. This study
builds three class-incremental streams with repetition from public data, runs 18 continual learners and two references
under one protocol, and tests six hypotheses whose pass criteria were fixed before the campaign. Everything needed to
rebuild the streams, rerun the campaign and regenerate every number, table and figure of the article is here, together
with the complete records of the campaign.

![The write-only spiking memory and the four operations on its sums](docs/figures/system_model.png)

*System model. **a**, the three data sources. **b**, REWIRE: a spike encoder, a frozen random layer of 1,024 leaky
integrate-and-fire units and a fixed sketch; every sample is added to the sums G = Σhhᵀ, C = Σhpᵀ and n = Σp, and a
discriminant without class counts is solved from them in closed form; a gate decides whether a returning class is
written. **c**, four operations that follow from the sums: writing expert vote shares, merging two hospitals, deleting a
patient, and setting a prior at read time.*

![Clinical streams and study design](docs/figures/study_design.png)

*The three streams. **A**, critical-care EEG patterns (seizure, LPD, GPD, LRDA, GRDA, other) returning in new patients
of one hospital (HMS); **B**, stream A followed by 14 chunks from a second hospital (TUH EEG Events), where LPD, GPD and
other return and SPSW is new; **C**, bacterial mass spectra of four laboratories in the order of their years (DRIAMS).*

## Main results (campaign of 29 November 2026; mean over five seeds per stream)

Final balanced accuracy (%):

| | Stream A | Stream B | Stream C |
|---|---|---|---|
| **REWIRE** (write-only spiking memory) | **41.5** | **40.6** | 78.2 |
| best gradient baseline of the stream | 39.7 (iso-memory rehearsal) | 34.1 (iso-memory rehearsal) | 75.1 (DER++) |
| joint training on all stream data (reference) | 41.9 | 37.7 | 79.2 |
| offline network on the whole stream pool (reference) | 60.0 | – | – |
| lifetime energy of REWIRE ÷ that of the cheapest gradient baseline (modelled) | 0.39 | 0.44 | 0.25 |

* Pooled over the 15 stream–seed pairs, REWIRE exceeded every gradient-trained learner by 4.6 to 11.5 points
  (P ≤ 0.007, exact Wilcoxon signed-rank test with Holm correction).
* On the test cohort of the second hospital alone: REWIRE 52.5 %, joint training 42.3 %, gradient-trained learners
  42.8 to 50.9 %.
* Between updates, the recall of a class moved 3.1 and 2.5 points (streams A and B) for REWIRE, against 12.1 to 24.8
  points for the gradient-trained learners.
* Order of writing, adding the sums of two hospitals and deleting a patient by subtraction held to rounding
  (largest relative differences 5.9 × 10⁻⁷, 3.6 × 10⁻⁷ and 7.2 × 10⁻⁸; bit-identical with integer sums).
* Not in favour: the recognition gate did not recognize returning patterns (AUROC 0.56 cosine, 0.88 Mahalanobis, bar
  0.90) and cost energy; a prior set at read time worsened calibration at the second hospital (ECE 0.10 → 0.17); on
  stream C streaming discriminant analysis on the raw spectra was more accurate (80.1 %) at 27 times the energy; an
  offline network was far more accurate than every continual learner.

The six hypotheses, fixed before the campaign ([docs/HYPOTHESES.md](docs/HYPOTHESES.md)):

| | Hypothesis | Outcome |
|---|---|---|
| H1 | Benchmark rankings do not transfer (τ < 0.5) | **fail**: τ = 0.78 |
| H2 | Retention is free in new patients | pass: 2 of 3 streams |
| H3 | Accuracy at lower energy | pass: +1.8 points at 0.39×, +6.5 points at 0.44× |
| H4 | Returns are recognized and changes are written | **fail**: AUROC 0.56 / 0.88 (bar 0.90); 100 % written |
| H5 | No prior, no bias | pass: worst class 29.9 % against 25.3 % |
| H6 | Votes beat gradients under disagreement | **fail**: +0.7 against −0.2 and +0.9 points |

Every learner, every stream and every measure: [results/RESULTS.md](results/RESULTS.md); figures (EPS and PNG) in
[results/figures](results/figures); LaTeX tables in [results/tables](results/tables); the complete summary in
`results/results/summary.json`.

![Benchmark rankings carried over, and the write-only memory matched joint training](results/figures/fig3_transfer.png)

All energy figures are operation counts at the level of the algorithm (45-nm model), not measurements on neuromorphic
hardware.

## Quick start (no data, no GPU)

```
git clone https://github.com/Aftab-Hussain302/spiking-continual-learning-clinical-streams.git
cd spiking-continual-learning-clinical-streams
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest tests -q                                          # 38 tests; they need neither data nor a GPU
python3 scripts/prepare_clinic_data.py --synthetic --out cache_synth  # synthetic stand-in data, for a smoke run only
python3 scripts/run_clinic.py --cache cache_synth --smoke           # every learner and every stage once, on short streams
```

## Reproduce the article

**1. From the released records, without data or a GPU (minutes).** Every number, table and figure of the article:

```
cd records/campaign_2026-11-29 && unzip -q run_records.zip && cd ../..
python3 scripts/make_results_zip.py --run records/campaign_2026-11-29/records/clinic_final \
        --cache records/campaign_2026-11-29/records/cache --out <folder>
```

writes a results zip (summary, tables, `RESULTS.md`), a figures zip (EPS and PNG) and, with `--paper <manuscript folder>`,
the manuscript filled with the values. It also checks that every value the text uses is defined and that the 36
statements of direction the text makes in words hold for the numbers. The comparison with the earlier run
(Supplementary Note 4 and Table 5):

```
cd records/earlier_run_2026-11-24 && unzip -q run_records.zip && cd ../..
python3 scripts/make_replication_table.py \
    --old records/earlier_run_2026-11-24/clinic_final --old-cache records/earlier_run_2026-11-24/cache \
    --new records/campaign_2026-11-29/records/clinic_final --new-cache records/campaign_2026-11-29/records/cache \
    --old-summary records/earlier_run_2026-11-24/clinic_final/summary.json \
    --new-summary <folder>/REWIRE_results_<time>/results/summary.json --out <folder>
```

**2. The whole campaign from the raw data (one GPU node, under an hour on four H100).** Obtain the three datasets
([docs/DATASETS.md](docs/DATASETS.md)), then:

```
python3 scripts/run_everything.py --hms <hms> --tuev <tuev>/v2.0.1 --driams <driams> --work <work folder>
```

checks the machine, builds the caches, compares the counts with the releases, runs a pre-flight, trains the 498 units
(stream A 381, B 61, C 56) and writes figures, tables, `summary.json`, records and reports as time-stamped zips. It is
resumable: the same command continues. On a Slurm cluster follow
[scripts/cluster/README_CLUSTER.md](scripts/cluster/README_CLUSTER.md) (the campaign of the article ran as one job:
`scripts/cluster/submit.sh` with `job_campaign.sh`); on a single GPU machine see section 0 of
[README_CLINIC.md](README_CLINIC.md).

Each unit (stream, seed, stage, group of learners) is one process with its own record, carrying its configuration, its
schedule and the versions of Python, PyTorch and NumPy. The seeds fix the streams, so every learner sees the identical
stream for a given seed. Runs use deterministic algorithms; a rerun on other hardware can differ in the last digits, and
the encoder grid can then choose another of its near-tied settings (this happened between the two runs released here;
see `records/reports_2026-11-29/replication.txt`).

## Hardware and software of the campaign

One GPU node of the MUSICA cluster of Austrian Scientific Computing (Linz site): 2 × AMD EPYC 9654 (176 cores available
to the job), 768 GB memory, 4 × NVIDIA H100 (94 GB each; driver 595.71, CUDA 13.2), allocated exclusively through Slurm.
Python 3.12.13, PyTorch 2.12.1 (CUDA 13.0 build), NumPy 2.5.0 (`requirements.txt`). 498 units, up to seven processes per
card, 54 minutes for the whole job (43 minutes for the units, 11.2 worker-hours). The datasets were downloaded and
verified in separate jobs on CPU nodes. The earlier run of streams A and C (24 November 2026) and the benchmark study
ran on one NVIDIA RTX A6000.

## What is in this repository

```
rewire/clinic/        the study: data readers, spike encoders, streams, learners, operations on the sums, engine, GPU packing,
                      report (records -> summary), numbers and tables for the manuscript, figures, lettering check
rewire/ (the rest)    the model code of the benchmark study, unchanged (see "The link to the benchmark study")
scripts/              prepare_clinic_data.py, run_clinic.py, run_everything.py, make_results_zip.py,
                      make_replication_table.py, tuev_label_check.py, tuev_dryrun.py, paper_wordcount.py, and more
scripts/cluster/      batch scripts for a Slurm cluster and README_CLUSTER.md
plotting.py           the figures from a run folder or from a summary.json
results/              the results of the campaign of 29 November 2026: summary, tables, figures (rebuilt from the records)
records/              run records of the campaign and of the earlier run, reports, the benchmark reference
docs/                 system diagrams, dataset guide, hypotheses, where the typed numbers of the manuscript come from
tests/                38 tests (no data, no GPU)
README_CLINIC.md      the detailed guide: data, campaign, figures and manuscript, what was tested
CHANGELOG.md          what changed after the campaign
```

## Data

| Stream | Dataset | Access |
|---|---|---|
| A, B | HMS Harmful Brain Activity Classification (Kaggle) | Kaggle account; accept the rules of the competition |
| B | TUH EEG Events corpus v2.0.1 | data use agreement of the Neural Engineering Data Consortium |
| C | DRIAMS, doi:10.5061/dryad.bzkh1899q | public |

No dataset is redistributed here. The run records contain only derived numbers (accuracies, schedules, counts) and the
de-identified patient numbers of the releases. See [docs/DATASETS.md](docs/DATASETS.md) for downloads, checks and the
citations each provider asks for.

## The link to the benchmark study

The study compares the ranking of the learners on six benchmarks with their ranking on the clinical streams, and reuses
two things of the benchmark study ("Write-only continual learning: a spiking memory that retains for free and recognises
what returns", same authors; https://github.com/Aftab-Hussain302/write-only-continual-learning-a-spiking-memory-that-retains-free,
commit `0cf600ce326c98fc3262932b632fc813ac2c0a76`):

1. **Model code**, unchanged: `rewire/__init__.py`, `configure.py`, `engine.py`, `native.py`, `dataloader/`, `metrics/`,
   `models/`, `modules/`, `baselines/hlop_official/` (the Hebbian module of the HLOP authors, see `NOTICE`),
   `tests/test_memory.py`, `BASELINES.md`. `rewire/clinic/` registers its learners
   beside them and changes none.
2. **Benchmark reference**, `records/results_2026-10-29_1457/`: the final accuracy of every learner on every benchmark and
   seed, and the native-protocol summary for the fidelity gate; `SOURCE.json` there names the source files and their
   SHA-256.

## Acknowledgements

The computational results have been achieved using the Austrian Scientific Computing (ASC) infrastructure. We thank the
groups that made the Harmful Brain Activity data, the Temple University Hospital EEG corpora and DRIAMS public. Users of
the TUH EEG Events corpus are asked to cite Harati et al. (2015) and Obeid & Picone (2016); see
[docs/DATASETS.md](docs/DATASETS.md).

## Citation

See [CITATION.cff](CITATION.cff). The article is in preparation; please cite this repository until it is published.

## Licence

Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). The Liberation Sans fonts in `rewire/clinic/fonts/` are under
the SIL Open Font License. The datasets are not covered by this licence.
