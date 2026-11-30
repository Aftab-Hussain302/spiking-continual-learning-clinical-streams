# Where the numbers of the manuscript come from

Almost every number of the manuscript is a macro (`\v...`, `\r...`) or a cell of a generated table, written by
`scripts/make_results_zip.py` and `scripts/make_replication_table.py` from the run records. This file lists the numbers
that are typed in the text and the record each was copied from, so that a reader can check them. Paths are inside
`records/campaign_2026-11-29/run_records.zip` (folder `records/`) unless stated otherwise. Each was compared with its
record on 29 November 2026.

## Methods: hospital 2 (stream B)

| Text | Value | Record and field |
|---|---|---|
| windows, recordings with windows, recordings, patients | 1,329; 510; 518; 364 | `cache/B_reader.json`: `windows`, `recordings_with_windows`, `recordings`, `patients_with_windows` |
| windows per class | SPSW 38, LPD 239, GPD 252, other 800 | `cache/B_reader.json`: `windows_by_class` |
| patient split (development, pool, test) | 37, 254, 73 patients; 131, 940, 258 windows | `cache/tuev_dryrun.txt`, section 5, rule `centre` |
| chunks the pool fills with unseen patients | LPD 2, GPD 1, other 7, SPSW 0 (31 windows) | `cache/tuev_dryrun.txt`, section 5, rule `centre` |
| patients drawn again, per seed | 95 to 114 (112, 95, 111, 108, 114) | `cache/B_preview.json`: `reused` per seed |
| SPSW chunks that repeat windows | 2 or 3 per seed | `cache/B_preview.json`: `chunks_with_repeated_windows` |
| chunks from hospital 2 | 14 of 42 | `cache/B_preview.json`: `chunks_by_site` (also `\vNchunksB`) |
| test cohort of hospital 2 | SPSW 5, LPD 40, GPD 76, other 137 | `cache/B_preview.json`: `test_by_class["2"]` |
| withheld class of stream B | seizure, LRDA, GRDA, seizure, LRDA (seeds 0–4) | `cache/B_preview.json`: `withheld` |

## Methods: encoder

| Text | Value | Record and field |
|---|---|---|
| scores with θ = 2 for T = 50, 100, 200 | 58.1, 58.1, 57.8 % (58.09, 58.14, 57.77) | `cache/encoder_grid.json`: `grid`, rows with `encoder` = delta and `enc_theta` = 2 |
| setting chosen | delta modulation, θ = 2, T = 100 | `cache/encoder_grid.json`: `selected`; `cache/A_meta.json` |

## Methods: computation

| Text | Value | Record and field |
|---|---|---|
| node, cards, driver | n3021-028; 4 × NVIDIA H100 (95,830 MiB); driver 595.71.05 | `clinic_final/machines.json` |
| software | Python 3.12.13, PyTorch 2.12.1+cu130 (CUDA build 13.0), NumPy 2.5.0 | `clinic_final/machines.json`: `versions`; job log `logs/rewire_campaign_231993.out` |
| units, failures | 498 of 498, 0 failed | `clinic_final/status_report.txt`, line 2 |
| processes per card | at most 7 | `clinic_final/gpu_packing.json`: `max_workers_seen_on_one_card` |
| wall-clock time of the job | 54 min (00:23:44 to 01:17:05, 53 min 33 s) | start: job log `logs/rewire_campaign_231993.out` (in `job_logs.zip`), line 2; end and elapsed time: the batch system's accounting of job 231993, as reported on the cluster |
| time of the 498 units | 43 min (15.3 + 1.7 + 25.7) | `clinic_final/machines.json`: `elapsed_min` of the three launches (150, then 28, then 320 units) |
| worker-hours | 11.2 (11.17) | `clinic_final/status_report.txt`: "all finished units together" |
| CPU cores available to the job | 176 | job log, line 2 ("CPUs on this node 176") |
| memory, processors, CUDA version of the driver | 768 GB; 2 × AMD EPYC 9654; CUDA 13.2 | the cluster's description of the partition `zen4_0768_h100x4` and `nvidia-smi` on the node, as given by the authors; the processor model is also in the job log (`platform` line) |

## Supplementary Note 3 and Supplementary Table 4

| Text | Value | Record |
|---|---|---|
| events and recordings per code, release and published | the whole table | `records/reports_2026-11-28/tuev_label_check.txt` (repository), check 1 |
| written labels | all but 3 of 113,087 events (266 without an entry) | same file, check 3 (row sums of the table; the line "events without a .lab entry") |
| laterality | 0.21 (code 2), 0.71 (code 3); 4.9 and 3.0 channels per second | same file, check 3 of laterality |
| labelling rules | 1,329 / 38; 1,326 / 49; 1,322 / 48 windows / SPSW windows | `cache/tuev_dryrun.txt`, section 4 |
| windows labelled other with a pattern off centre | 20 of 800 (2.5 %) | `cache/tuev_dryrun.txt`, section 4 |
| published table | GPED 6,184 / 1,998, PLED 11,254 / 4,677, EYEM 1,170 | Golmohammadi et al. 2019, Table 1 (read on PubMed Central) |

## Supplementary Note 4

Every number of the note is a macro `\r...` written by `scripts/make_replication_table.py` into `supplementary.tex`;
its output for the two runs is `records/reports_2026-11-29/` (repository). The date of the earlier run (24 November 2026)
and its machine (one RTX A6000) are from `records/earlier_run_2026-11-24/run_records.zip` (`clinic_final/machines.json`).

## README of the manuscript

The percentages of fine-tuning (43.8 % and 50.3 %) are `\vEftA` and `\vEftB`. The counts of statements (36) and of
references (76; 54 in the main text) were counted from `rewire.clinic.paperkit.claims` and from `main.tex`.
