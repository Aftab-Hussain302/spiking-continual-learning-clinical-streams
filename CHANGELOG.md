# Changes

## 2026-11-29 release (this repository)

The campaign of the article ran with the package of 28 November 2026 (`rewire.clinic.OVERLAY` = "2026-11-28 complete
package (h)") as job 231993 on 29 November 2026. The code that reads the data, builds the streams and runs the learners
(`rewire/clinic/` except the three reporting modules below, and the model code) is unchanged since. Changed since, all in
the reporting, the tools and the documentation:

- `rewire/clinic/report.py`: new summary block `stability` (mean absolute change of the recall of a class from one chunk to
  the next, per learner, stream and seed). Descriptive; added after the campaign.
- `rewire/clinic/paperkit.py`: values for three streams (stream B on each hospital's test cohort, energy ratio to
  fine-tuning, stability, paired tests against all gradient-trained learners); `\vRetBgHosp` is now the best gradient
  baseline's retention at the first return from hospital 2 (before: a mean over a stream); the statements of direction that are checked against the summary now match the
  text of the article (36); new generated table `stab3_stability`.
- `rewire/clinic/figkit.py`: the optional hardware figure is drawn only for a manuscript that includes it; the article
  of this release does not (the neuromorphic-hardware part was removed from the article).
- New: `scripts/make_replication_table.py` (the two complete runs side by side, and every number of Supplementary
  Note 4), `scripts/tuev_label_check.py` (label codes of the TUH EEG Events release), `docs/`, `results/`, `records/` with the run
  records of both runs.
- Cluster helpers (`scripts/cluster/`), fixed after problems met while the campaign was prepared on the cluster (they
  change how jobs are submitted, not what a unit computes): `submit.sh` asks for 1 to 4 cards correctly (`--gres` without `--nodes` for fewer
  than four), separates sbatch's messages from the job id; `setup_env.sh` installs `six` and repairs a Kaggle tool that
  cannot start; `kaggle_token.sh` and `get_hms.sh` say when the Kaggle tool itself fails; `paths.sh` ignores an empty
  module file; `job_check.sh` returns 1 when a part fails.

## 2026-11-28 complete package (h)

The package that ran the campaign: three streams, 18 learners, the stressor ablations, the operations, the offline
reference, the GPU packing for one to four cards, and the batch scripts for MUSICA.
