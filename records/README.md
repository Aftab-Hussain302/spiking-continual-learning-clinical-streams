# Records

| Folder | Content |
|---|---|
| `campaign_2026-11-29/` | the campaign of the article: one Slurm job (231993) on a MUSICA node with four NVIDIA H100, 29 November 2026, 498 of 498 units |
| `earlier_run_2026-11-24/` | the earlier complete run of streams A and C on one NVIDIA RTX A6000, 23–24 November 2026 (Supplementary Note 4) |
| `reports_2026-11-28/` | the check of the label codes of the TUH EEG Events release, run on the cluster before the caches were built |
| `reports_2026-11-29/` | the comparison of the two runs (`scripts/make_replication_table.py`): the table and the numbers of Supplementary Note 4 |
| `results_2026-10-29_1457/` | the benchmark reference of the benchmark study (rank comparison and fidelity gate) |

## The campaign of 29 November 2026

`run_records.zip` (1,614 files) unpacks to `records/clinic_final/` (every unit: `rows.json` with configuration, schedule,
versions and results; launcher notes, GPU logs, machine record, status report) and `records/cache/` (census, reader
reports, encoder grid, dry run of hospital 2; not the data). `job_logs.zip` holds the Slurm logs of the test job, the two
data jobs and the campaign job.

In these two archives, and only there, the cluster account and project names in file paths were replaced by `USER` and
`PROJECT`; nothing else was changed. The summary rebuilt from them equals the summary rebuilt from the original records
in all 57,293 values (only the name of the code release that built it differs). Against the summary written on the node
(57,008 values compared), eight entries differ in the seventh significant digit or later, and the block `stability` (added
after the campaign) is new. Of the 117 values of the manuscript that both code versions compute, all are identical except
`\vRetBgHosp`, which this release defines as the best gradient baseline's retention at the first return from hospital 2,
and the hardware values, which this release prints as XX because no measurement exists.

| File | SHA-256 |
|---|---|
| `campaign_2026-11-29/run_records.zip` | `023986a51284caddb4fb47ee3b253ccac62ccda8ed37c54dc80caca285afa658` |
| `campaign_2026-11-29/job_logs.zip` | `04ceb4f2ab0d7367b0ed7cc6feaadc57a2ee7a74ad3446ddc95b48eade2e95be` |
| `earlier_run_2026-11-24/run_records.zip` | `6fe90a7128aa89fcef58651610f8e1d4cc879422bfcd8b60c4645d5f43ceb8e7` |

The earlier run's archive is the one written on its machine, unchanged (1,276 files; `clinic_final/` and `cache/`).

To use them:

    cd records/campaign_2026-11-29 && unzip -q run_records.zip && cd ../..
    python3 scripts/make_results_zip.py --run records/campaign_2026-11-29/records/clinic_final \
            --cache records/campaign_2026-11-29/records/cache --out <folder>

The datasets themselves are not in the records; the records hold derived numbers and the de-identified patient numbers
of the releases.
