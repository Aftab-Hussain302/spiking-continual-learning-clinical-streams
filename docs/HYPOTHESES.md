# The six hypotheses and their outcomes

The hypotheses and their pass criteria were written before the first clinical run and were not changed afterwards. They
are stored with their wording in `rewire/clinic/placeholder_summary.json` (written by `scripts/make_placeholder_summary.py`),
from where `rewire.clinic.report` copies them unchanged into every summary and evaluates them; the summaries of both complete runs (24 and 29 November 2026) carry the identical statements and criteria
(`scripts/make_replication_table.py` checks this and reports `same_wording`). They were not entered in a public registry,
and no dated record other than these files exists in this repository.

| | Hypothesis | Pass criterion | Observed (29 November 2026) | Outcome |
|---|---|---|---|---|
| H1 | Benchmark rankings do not transfer | Kendall's τ < 0.5 between benchmark and clinical rankings | τ = 0.78 | fail |
| H2 | Retention is free in new patients | REWIRE's retention at re-admission at least the best gradient baseline's on two of three streams | 2 of 3 streams | pass |
| H3 | Accuracy at lower energy | within 2 points of the best gradient baseline at ≤ 50 % of the cheapest one's lifetime energy, on both EEG streams | +1.8 points, 0.39×; +6.5 points, 0.44× | pass |
| H4 | Returns are recognized and changes are written | stream recognition AUROC ≥ 0.90 within one hospital; ≥ 80 % of first returns from the other hospital written | 0.56 (cosine), 0.88 (Mahalanobis); 100 % | fail |
| H5 | No prior, no bias | under natural prevalence, worst-class sensitivity of the count-free readout above that of the ridge readout | 29.9 % against 25.3 % | pass |
| H6 | Votes beat gradients under disagreement | low-agreement windows lower REWIRE's balanced accuracy less than they lower that of EWC and HLOP | +0.7 against −0.2 and +0.9 points | fail |

In the earlier run (streams A and C only) H1 and H4 failed, H5 and H6 passed, and H2 and H3 could not be decided without
stream B; see
`records/reports_2026-11-29/replication.txt` for both outcomes side by side. Effects of one or two points did not
replicate between the two runs, and the manuscript does not interpret them.

What was decided after the earlier run and before this campaign: the labelling rule of hospital 2 (fixed on a census of
its annotations before any learner saw them); the encoder setting (chosen again by the same rule on the development
cohort); the machine. Added after the campaign: the measure of stability (Supplementary Table 3), reported as
descriptive.
