# The campaign on a cluster with a batch system

Written for MUSICA (Slurm, nodes with four NVIDIA H100 cards, partition `zen4_0768_h100x4`). On another Slurm cluster,
change the `#SBATCH` lines at the top of the three `job_*.sh` files and the places in `paths.sh`.

Nothing is computed on the login node except the installation of the Python environment. Every command below is given on
the login node, from the folder of this package.

## The steps, in order

| # | Command | What it does | Time |
|---|---|---|---|
| 1 | `bash scripts/cluster/setup_env.sh` | Python environment in `$DATA/rewire_env`: python 3.12, torch 2.12.1 (CUDA 13.0 build), numpy 2.5.0, the versions of the earlier campaign | 10 min |
| 2 | `bash scripts/cluster/kaggle_token.sh` | asks for your Kaggle token without showing it, saves it for you only, and tests it | 1 min |
| 3 | `bash scripts/cluster/submit.sh data` | batch job without a GPU: hospital 1 from Kaggle and the mass spectra from the public record, with checksums; hospital 2 is counted | hours |
| 4 | `bash scripts/cluster/submit.sh check` | batch job on one node: the 38 tests, the four cards, a smoke campaign on stand-in data, the reader of hospital 2 on the real files | under 1 h |
| 5 | `bash scripts/cluster/submit.sh campaign` | batch job on one whole node: caches, data check, pre-flight, the 498 units, figures, tables and zips | several hours |
| any time | `bash scripts/cluster/status.sh` | the queue, the marks of the newest logs, the launcher's last note, the zips so far | seconds |

Steps 3 and 4 can run at the same time: the check job does not need hospital 1 or the spectra. Step 5 needs both.

## Where things are (`paths.sh`)

```
$DATA/rewire_clinic/            this package (any other place works: the scripts find it from where they are)
$DATA/datasets/hms/             hospital 1: train.csv and train_eegs/ of the Kaggle competition
$DATA/datasets/tuev/v2.0.1/     hospital 2: TUH EEG Events v2.0.1 (the folder that holds edf/)
$DATA/datasets/driams/          mass spectra: DRIAMS-A ... DRIAMS-D (id/ and binned_6000/)
$DATA/rewire_env/               the Python environment
$DATA/rewire_results/           the final zips, copied here when the campaign job ends
$DATA/rewire_archive/           records of an earlier campaign on another machine (optional; used for the comparison)
$SCRATCH/rewire_work/           cache/  runs/  results/  logs/  check/   (can be made again from the data)
$SCRATCH/rewire_downloads/      downloaded archives, deleted after unpacking
```

## The Kaggle token

Never type or paste the token into a chat or an e-mail. On kaggle.com, signed in: open the page of the competition
"HMS - Harmful Brain Activity Classification" and accept its rules, then create a token under Settings, API. Step 2
asks for it in the terminal; what you paste is not shown and is stored in `~/.kaggle/`, readable by you only.

## After the check job

`bash scripts/cluster/status.sh` prints its summary (from the line `CHECK SUMMARY` on). Before the campaign is submitted:

* line 1 says `38 passed`;
* line 2 counts the cards of the job (4);
* line 3 says `finished 70 of 70; failed: 0` and `0 places to look at`;
* line 4: the dry run ended with code 0. Its text (`$SCRATCH/rewire_work/cache/tuev_dryrun.txt`) compares the release on
  disk with the published table and counts the windows of hospital 2 under the three labelling rules. The rule is chosen
  now, because the cache of stream B is built with it: `centre` is the default and the rule the manuscript describes;
  `TUEV_LABEL=window` or `TUEV_LABEL=pattern` in front of the submit command selects another.

## The campaign job

One whole node: four cards, 176 cores, about 745 GB of memory. The launcher starts workers on every card for as long as
the card has memory and utilisation left; a unit is one process on one card, so the results do not depend on the number
of cards. The job

* A builds the caches of streams A, B and C and compares the counts with the releases (it stops here if they are far off);
* B, if `$DATA/rewire_archive` holds the records of the earlier campaign: says whether the caches of streams A and C are
  the ones that campaign used;
* C runs every learner and stage once on short streams (pre-flight; it stops here if a unit fails), then the 498 units:
  stream A 381 (main grid 50, ablations 320, gate 6, offline reference 5), stream B 61, stream C 56;
* D compares every unit of streams A and C with its record on the earlier machine (`machine_comparison.txt` in the reports);
* E writes the zips and copies them to `$DATA/rewire_results/`.

The job's limit is 24 hours and no new unit is started after 20 hours of training (`MAX_HOURS`). If it ends early, the
same command continues: finished units and caches are kept.

Fewer cards: `CARDS=2 bash scripts/cluster/submit.sh campaign` (two cards of a shared node; a job with one to three cards usually starts sooner than one that needs a whole free node).
Caches and checks only: `ONLY_PREPARE=1 bash scripts/cluster/submit.sh campaign --time=03:00:00`.

## What comes out

| File in `$DATA/rewire_results/` | Content |
|---|---|
| `REWIRE_final_<stamp>.zip` | the one file to download: `results/` (figures as EPS and PNG, tables, values, `summary.json`, reports), `records/` (the run records), `logs/`, and a list of all files with checksums |
| `REWIRE_figures_<stamp>.zip` | the figures alone, EPS and PNG, under the names the manuscript includes, and `figure_check.txt` |
| `REWIRE_results_<stamp>.zip`, `REWIRE_records_<stamp>.zip` | the two parts of the final zip as separate files |

`figure_check.txt` has to say "0 places to look at". The manuscript project is filled from the final zip on any computer:
`python3 scripts/make_results_zip.py --summary <final zip unpacked>/results/results/summary.json --paper <manuscript zip or folder> --out <folder>`.

## If something stops

Every script marks what needs attention with `[STOP]` (nothing further was done) or `[CHECK]` (it went on; look at the
line). `status.sh` shows these lines. The complete output of a job is `$SCRATCH/rewire_work/logs/rewire_<job>_<id>.out`.

* The data job cannot reach the network: it says so at once; run `nohup bash scripts/cluster/get_data.sh > $SCRATCH/rewire_work/logs/get_data_login.out 2>&1 &` on the login node instead.
* Kaggle answers 401 or 403: see the text that step 2 prints.
* torch cannot use the cards: the check job names the command that makes the environment with an older CUDA build.
