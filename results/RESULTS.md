# REWIRE clinical study: results of 2026-11-29_2122

Written by `scripts/make_results_zip.py` from the run records. Nothing here is typed by hand.

- Run folder: `clinic_final`; finished units: 498; stages with records: balanced, gate075, gate095, leak, main, mixed, redraw, votes10, votes3, votes5, votes7
- Streams with records: A, B, C
- Seeds per stream: A: [0, 1, 2, 3, 4]; B: [0, 1, 2, 3, 4]; C: [0, 1, 2, 3, 4]
- Parts of the study that still show stand-in values: hardware

## Main grid (mean over seeds)

| Learner | A: BA % | A: retention % | A: energy mJ | B: BA % | B: retention % | B: energy mJ | C: BA % | C: retention % | C: energy mJ |
|---|---|---|---|---|---|---|---|---|---|
| REWIRE, vote-weighted | 41.9 | 62.3 | 32.75 | 40.1 | 65.9 | 48.53 | 78.2 | 85.3 | 963.19 |
| REWIRE-gated, vote-weighted | 41.8 | 62.2 | 34.35 | 39.8 | 65.6 | 49.59 | 76.6 | 84.0 | 1116.65 |
| REWIRE | 41.5 | 62.0 | 32.75 | 40.6 | 65.4 | 48.53 | 78.2 | 85.3 | 963.19 |
| REWIRE-gated | 41.5 | 62.0 | 34.17 | 40.4 | 65.3 | 50.13 | 76.6 | 84.0 | 1116.65 |
| REWIRE-gated, Mahalanobis | 41.3 | 62.0 | 45.05 | 40.5 | 65.3 | 65.93 | 76.6 | 84.0 | 1203.87 |
| Ridge readout, same features | 40.7 | 61.5 | 32.75 | 35.2 | 65.1 | 48.53 | 68.2 | 81.3 | 963.19 |
| Random-feature ridge | 39.8 | 60.9 | 26.67 | 37.0 | 63.7 | 40.08 | 61.6 | 78.9 | 574.68 |
| Iso-memory rehearsal | 39.7 | 59.8 | 158.02 | 34.1 | 64.7 | 218.55 | 72.6 | 85.8 | 7676.86 |
| DER++ | 37.8 | 58.1 | 246.15 | 33.3 | 62.7 | 318.68 | 75.1 | 85.9 | 11585.92 |
| Rehearsal, 20 per class | 36.8 | 58.2 | 158.22 | 33.8 | 62.4 | 222.35 | 73.0 | 85.7 | 7676.84 |
| SI | 33.5 | 55.2 | 83.14 | 31.2 | 57.7 | 109.51 | 71.6 | 85.5 | 3977.23 |
| SLDA on the inputs | 33.2 | 56.2 | 0.02 | 32.9 | 55.9 | 0.04 | 80.1 | 87.0 | 25800.45 |
| HLOP | 32.3 | 54.0 | 96.85 | 29.3 | 58.2 | 128.68 | 73.0 | 85.4 | 3817.95 |
| LwF | 31.7 | 54.5 | 99.78 | 31.5 | 59.8 | 128.08 | 74.3 | 82.8 | 4989.82 |
| HD bundling | 30.9 | 56.8 | 14.40 | 29.6 | 58.2 | 20.98 | 68.2 | 80.4 | 803.65 |
| Fine-tuning | 29.6 | 52.5 | 74.83 | 27.4 | 56.3 | 96.49 | 68.7 | 85.4 | 3767.83 |
| Ridge on the inputs | 27.5 | 54.9 | 0.02 | 20.8 | 53.7 | 0.04 | 67.5 | 83.0 | 25800.45 |

Joint training (reference): A 41.9 %, B 37.7 %, C 79.2 %

## Data check

```
data check of 2026-11-29 00:29, streams A, B, C
  [ok]       HMS train.csv has 106800 rows (the release has 106,800)
  [ok]       HMS has 17089 labelled recordings (the release has 17,089)
  [ok]       recordings without a file: 0; unreadable: 0
  [ok]       patients with at least one window: 1949 (the release has 1,950 patients)
  [ok]       windows read: 49143; without a majority label: 2431
  [ok]       windows left out: 320 with missing samples, 0 past the end of the recording, of 49463
  [ok]       classes with windows: seizure 11465 (991 patients), lpd 7411 (247 patients), gpd 6255 (225 patients), lrda 4455 (316 patients), grda 7436 (718 patients), other 12121 (1112 patients)
  [ok]       encoder delta, theta 2.0, T 100 (encoder grid): 24 % of the event bins are filled, reconstruction error nan
  [ok]       TUEV has 518 recordings (the release has 518: 359 for training, 159 for evaluation); here: eval 159, train 359
  [ok]       TUEV recordings that could not be read: 0; without a .rec file: 0; without a readable annotation: 0
  [ok]       windows of hospital 2 per class (rule 'centre'): spsw 38, lpd 239, gpd 252, other 800; patients of hospital 2: 364
  [ok]       hospital 1 inside stream B: 49143 windows (stream A has 49143)
  [ok]       encoder of stream B: delta, theta 2.0, T 100, amplitude scale 11.0153 (stream A: delta, 2.0, 100, 11.0153)
  [ok]       amplitude of hospital 2: median spread of a recording 7.1 microvolts, 0.64 times the scale of hospital 1 that sets the encoder threshold
  [ok]       event bins filled in stream B: 24 %
  [CHECK]    patients drawn a second time by a return or an admission, per seed: 0: 112, 1: 95, 2: 111, 3: 108, 4: 114 (stream A, hospital 1 alone: 0: 0, 1: 0, 2: 0, 3: 10, 4: 7); of these at hospital 2, by class: seed 0: SPSW 42, LPD 39, GPD 31; seed 1: SPSW 24, GPD 46, LPD 23; seed 2: SPSW 23, GPD 51, LPD 37; seed 3: SPSW 44, GPD 25, LPD 39; seed 4: SPSW 22, GPD 51, LPD 41; chunks from hospital 2 per seed: 0: 14, 1: 14, 2: 14, 3: 14, 4: 14
  [CHECK]    chunks of hospital 2 that had to repeat windows (a class with fewer than 80 usable windows, at most 8 per patient): seed 0: SPSW 3; seed 1: SPSW 2; seed 2: SPSW 2; seed 3: SPSW 3; seed 4: SPSW 2  -> decide before training: say so in the Methods, or take the labelling rule 'window' (more pattern windows), or shorten the chunks of hospital 2
  [ok]       panel spectra listed 18487, read 18487, missing or unreadable 0
  [ok]       laboratory B: 711 panel spectra (the describe report of 23 November counted 711)
  [ok]       laboratory C: 2020 panel spectra (the describe report of 23 November counted 2020)
  [ok]       laboratory D: 4145 panel spectra (the describe report of 23 November counted 4145)
  [ok]       laboratory A: 11611 panel spectra from 11611 cases, 0 with an acquisition date, 48 months
  [CHECK]    laboratory A, spectra with a date: 0 of 11611  -> the others were placed inside their year by a fixed draw; the Methods must say so
  [ok]       development data of stream C: 755 spectra (the calibration asks for 512)
  [CHECK]    laboratory C against the published archive: not checked
```

