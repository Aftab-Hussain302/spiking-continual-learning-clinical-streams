"""Clinical extension of the benchmark code: class-incremental streams with repetition built from public clinical data
(critical-care EEG of two hospitals, mass spectra in calendar order), the vote-weighted write and the operations on the
sums of the write-only memory, added baselines, clinical measures and a campaign launcher that packs one GPU.

Nothing in the benchmark package is changed; this package registers its learners in rewire.models.arms.ARMS on import."""
from . import learners  # noqa: F401  (registers the added learners)

OVERLAY = "2026-11-29 release"
# "final g" (28 Nov 2026) is "final f" with a launcher that uses every GPU a batch job was given: one packer for each card
# (gpu.Fleet), a unit starts on the card with the fewest workers, the CPU cores of the job are shared out between the cards.
# A unit is one process on one card, as before, so its result does not depend on the number of cards. With one card the
# launcher takes the decisions it took before. Also: a call that finds nothing left to do no longer empties the notes of
# the last launch; scripts/cluster/ says how to ask for one to four cards and reports what the account may use.
# "final f" (28 Nov 2026) prepares stream B (the second hospital, TUH EEG Events v2.0.1) on a cluster and the merge with the
# records of streams A and C. The files that train are those of "final e", byte for byte: config, encode, streams, learners,
# ops, engine, worker and offline. Changed or added:
#   data.py            the reader of hospital 2 only (the readers of hospital 1 and of the spectra are untouched). It selects
#                      the same windows as before under its default rule and now counts what it leaves out and why; two other
#                      rules ('window', 'pattern') can be chosen before the cache is built; EDF files that pyedflib refuses are
#                      read by MNE or by a plain reader, and the report says which reader read what.
#   scripts/tuev_dryrun.py     the release on disk against the published table, before any cache is built.
#   scripts/check_resume.py    records of an earlier machine brought back, the rebuilt caches checked against them (cache
#                      identifier, schedules, test cohorts), one unit computed again to compare two machines.
#   gpu.py, run_clinic.py, gpu_check.py, prepare_clinic_data.py, run_everything.py   a shared cluster node: the CPU cores
#                      and the card a batch system granted, a packing profile for the H100, machines.json (which launch ran
#                      where), a data check for stream B, the steps for a campaign continued on another machine.
#   figkit.py, figcheck.py     every figure is checked for lettering that touches other lettering, a drawn line or the edge
#                      before it is written (figures/figure_check.txt); labels whose place depends on the results are placed
#                      where they are clear (the "REWIRE" label of Fig. 3e among them); fonts/ holds the typeface.
#   make_results_zip.py        offline.json kept in the records zip (it was left out), the reports of stream B, --bundle.
# "final e" (25 Nov 2026) is "final d" with Extended Data Fig. 1 redrawn: class rows of fixed height so that cells keep their
# shape for two or three streams, the class withheld in the seed in a grey row, the years of laboratory A and the letters of
# the later laboratories above the spectra stream. Same values; nothing else changed.
# "final d" (24 Nov 2026) adds the streams a manuscript reports ("% paperkit streams: A C" in main.tex): a stream left out
# disappears from values, tables and figures, and the streams are then named by content. Nothing that trains was changed.
# "final c" (24 Nov 2026) is "final b" with the paper-building parts revised after the first real results: hypotheses with three
# outcomes, the gate curve on the same seeds, values for the rewritten text, a check of the statements of direction, the optional
# hardware part, and the upgrade of a summary written by an earlier copy. Nothing that trains was changed.
# "final b" trains exactly as "final" does (config, data, encode, streams, learners, ops, engine, worker, offline, gpu and the
# launcher are the same files). Revised: the figures (figkit), the tables and values (paperkit), the summary (report: fidelity gate
# from the benchmark records, hypothesis six on the two learners it names) and the stand-in summary with its generator.
