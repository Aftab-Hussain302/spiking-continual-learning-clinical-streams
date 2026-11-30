# Datasets

The study uses three public datasets. None of them is redistributed in this repository; each has to be obtained from
its provider under its own terms. Read the terms before you download.

| Stream | Dataset | Provider | Access | Size on disk (campaign) |
|---|---|---|---|---|
| A, B | HMS Harmful Brain Activity Classification (hospital 1) | Kaggle competition `hms-harmful-brain-activity-classification` | Kaggle account; the rules of the competition must be accepted on the competition page | about 18 GB |
| B | TUH EEG Events corpus (TUEV) v2.0.1 (hospital 2) | Neural Engineering Data Consortium, Temple University | on request: sign the data use agreement of the consortium; you receive a user name and password for its server | about 19 GB (518 recordings) |
| C | DRIAMS (four laboratories, A to D) | Dryad, doi:10.5061/dryad.bzkh1899q | public (CC0) | parts A to D and their `binned_6000` spectra |

## Hospital 1: HMS (Kaggle)

1. Create a Kaggle account, open the competition page, and accept its rules.
2. Create an API token in your Kaggle account settings and store it **on your own machine only** (for the cluster:
   `scripts/cluster/kaggle_token.sh`, which asks for it without echoing and stores it readable only by you). Never paste
   a token into a chat, an issue, a commit or a log.
3. `scripts/cluster/get_hms.sh` (or `kaggle competitions download -c hms-harmful-brain-activity-classification`) and
   unpack. The reader needs `train.csv` and `train_eegs/`.

Cite: Jing, J. et al. HMS - Harmful Brain Activity Classification (Kaggle, 2024), the competition data; and the two
articles that describe the data: Jing et al., *Neurology* 100, e1737 and e1750 (2023).

## Hospital 2: TUH EEG Events v2.0.1

1. Request access at the Neural Engineering Data Consortium (isip.piconepress.com/projects/nedc/html/tuh_eeg/) and
   sign its data use agreement.
2. Download `tuh_eeg_events/v2.0.1/` with the credentials you receive (rsync, as the consortium describes). Keep the
   release layout (`edf/train`, `edf/eval`, with `.edf`, `.rec` and per-channel `.lab` files).
3. Before building the cache, run the two checks that were run for the study:

       python3 scripts/tuev_label_check.py --tuev <corpus>/v2.0.1      # which numeric code is which class (Supplementary Note 3)
       python3 scripts/tuev_dryrun.py --tuev <corpus>/v2.0.1 --windows  # census of the windows each labelling rule gives

   Their output for the release used in the study is in `records/reports_2026-11-28/tuev_label_check.txt` and in the
   run records (`records/cache/tuev_dryrun.txt` inside `records/campaign_2026-11-29/run_records.zip`).

The documentation of the corpus asks users to cite: Harati, A. et al. Improved EEG event classification using
differential energy. *IEEE Signal Processing in Medicine and Biology Symposium* 1–4 (2015), and Obeid, I. & Picone, J.
The Temple University Hospital EEG data corpus. *Front. Neurosci.* 10, 196 (2016). The data use agreement does not allow
the recordings to be passed on; do not upload them anywhere.

**Label codes.** In the release the numeric codes 2 and 3 are GPED and PLED, as its documentation states. The table of
event counts published with the corpus (Golmohammadi et al., *Front. Hum. Neurosci.* 13, 76 (2019), Table 1) has the
counts of these two classes the other way round. The reader follows the documentation of the release; the three checks
that support this are in Supplementary Note 3 and in `scripts/tuev_label_check.py`.

## DRIAMS (Dryad)

1. Download the four parts and the readme from doi:10.5061/dryad.bzkh1899q (mirror: zenodo.org/records/5640517).
   `scripts/cluster/get_data.sh` downloads them and compares every file with the published MD5 checksums.
2. Unpack each part (`DRIAMS-A` to `DRIAMS-D`); the reader uses the tables `id/<year>/*_clean.csv` and the binned
   spectra in `binned_6000/`. `scripts/verify_driams_site.py --site <A-D>` compares one laboratory on disk, file by file,
   with the published archive.

Cite: Weis, C. et al. Direct antimicrobial resistance prediction from clinical MALDI-TOF mass spectra using machine
learning. *Nat. Med.* 28, 164–174 (2022); and the dataset: Weis, C., Cuénod, A., Rieck, B., Borgwardt, K. & Egli, A.
DRIAMS: Database of Resistance Information on Antimicrobials and MALDI-TOF Mass Spectra. Dryad (2021),
doi:10.5061/dryad.bzkh1899q.

## From the downloads to the caches

    python3 scripts/prepare_clinic_data.py --hms <hms> --tuev <corpus>/v2.0.1 --driams <driams> --out <cache> --workers 32 --encoder-grid

builds the caches of the three streams (`A`, `B`, `C`: `.npz`, the event tensors of the EEG streams, meta data and a
census), chooses the encoder setting on the development cohort of hospital 1 (`--encoder-grid`; the spike encoding runs
on a GPU), and prints the census of each stream. `scripts/run_everything.py` does all of this as its first step. The census
files of the campaign are in the run records (`records/cache/*_census.json`, `*_preview.json`, `*_reader.json`); a new
build from the same releases should reproduce them. On a cluster, `scripts/cluster/job_data.sh` and
`scripts/cluster/README_CLUSTER.md` give the steps.

## Ethics

The study is a secondary analysis of public, de-identified data released under the approvals of the institutions that
provide them. No patient was contacted and no attempt was made to identify anyone. The patient numbers in the run
records are the de-identified numbers of the releases.
