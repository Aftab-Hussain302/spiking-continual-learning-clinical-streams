# Results of the campaign of 29 November 2026

Rebuilt from the released run records (`records/campaign_2026-11-29/run_records.zip`) with

    python3 scripts/make_results_zip.py --run <records>/clinic_final --cache <records>/cache --out <folder>

Compared with the summary written on the cluster node: eight entries differ in the seventh significant digit or later,
and the block `stability` was added after the campaign; `records/README.md` gives the details.

| Path | Content |
|---|---|
| `RESULTS.md` | every learner on every stream, the stressors, the hypotheses, in tables |
| `results/summary.json` | the complete summary: every number of the article |
| `results/values.tex` | the values of the manuscript as LaTeX macros |
| `tables/`, `supplementary/` | the generated tables of the manuscript and of the Supplementary Information |
| `figures/` | Figs. 3 to 5 and Extended Data Figs. 1 to 5 as EPS (180 mm wide, text as text) and PNG (`edfig6_encoder` is Extended Data Fig. 5) |
| `reports/` | census of the caches, encoder grid, status report, GPU logs, machine record, data checks |

**There is no hardware measurement.** `summary.json` lists `hardware` under `pending`; the values in its `hardware` block
are layout stand-ins from the code's template, not measurements. The article does not use them. Do not quote them.
