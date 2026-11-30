#!/usr/bin/env python3
"""Which numeric label of the TUH EEG Events corpus is which class? Three checks on the release itself.

    python3 scripts/tuev_label_check.py --tuev <corpus>/v2.0.1 [--out report.txt]

The README of the release (v2.0.1) gives the codes of the .rec files as 1 spsw, 2 gped, 3 pled, 4 eyem, 5 artf, 6 bckg.
The table of event counts published with the corpus (Golmohammadi et al., Front. Hum. Neurosci. 13, 76 (2019), Table 2)
lists the counts of GPED and PLED the other way round. Because GPED and PLED are two of the three classes that return
from the second hospital, the reader of this study was checked against the release in three ways that do not rest on
either document alone:
  1  events and recordings per numeric code, beside the published table and the file counts of the README;
  2  the numeric code of every event against the written label of the same channel and second in the .lab files, and
     against the class in the file name of the evaluation recordings;
  3  laterality: a generalized pattern is marked over both halves of the head, a lateralized one over one half. For
     every recording, |left - right| / (left + right) over the channel-seconds marked with a code (0: both halves
     alike, 1: one half only), with the channels of the 22-channel montage of the release split by hemisphere.
It reads annotation files only (no recording is opened) and changes nothing."""
import argparse, collections, glob, os, re, sys
NAME = {1: "spsw", 2: "gped", 3: "pled", 4: "eyem", 5: "artf", 6: "bckg"}          # the codes as the README of the release gives them
README = dict(train=dict(spsw=27, gped=51, pled=48, eyem=46, artf=164, bckg=211), eval=dict(spsw=9, gped=28, pled=33, eyem=35, artf=46, bckg=89))
PAPER = dict(train=dict(spsw=645, gped=6184, pled=11254, eyem=1170, artf=11053, bckg=53726), eval=dict(spsw=567, gped=1998, pled=4677, eyem=329, artf=2204, bckg=19646))
LEFT = {0, 1, 2, 3, 8, 9, 10, 14, 15, 16, 17}; RIGHT = {4, 5, 6, 7, 11, 12, 13, 18, 19, 20, 21}      # channels over the left and the right half of the head


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tuev", required=True, help="the folder that holds edf/ (v2.0.1)"); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv); root = os.path.join(os.path.expanduser(a.tuev), "edf"); L = []; say = lambda *p: L.append(" ".join(str(q) for q in p))
    events = {p: collections.Counter() for p in ("train", "eval")}; files = {p: collections.defaultdict(set) for p in ("train", "eval")}
    prefix = collections.defaultdict(collections.Counter); table = collections.Counter(); nolab = 0; nrec = 0
    sec = {c: collections.defaultdict(set) for c in (1, 2, 3)}
    for part in ("train", "eval"):
        for rec in sorted(glob.glob(os.path.join(root, part, "*", "*.rec"))):
            stem = rec[:-4]; base = os.path.basename(stem); nrec += 1; rows = []
            for line in open(rec):
                f = line.strip().split(",")
                if len(f) == 4: rows.append((int(f[0]), float(f[1]), float(f[2]), int(f[3])))
            labs = {}
            for lab in glob.glob(glob.escape(stem) + "*.lab"):
                m = re.search(r"(\d+)\.lab$", lab)
                if m: labs[int(m.group(1))] = [(int(x[0]) / 1e5, x[2]) for x in (l.split() for l in open(lab)) if len(x) == 3]
            for ch, t0, t1, c in rows:
                events[part][c] += 1; files[part][c].add(base)
                if part == "eval": prefix[base.split("_")[0]][c] += 1
                hit = [name for t, name in labs.get(ch, []) if abs(t - t0) < 0.051]
                if hit: table[(c, hit[0])] += 1
                else: nolab += 1
                if c in sec: sec[c][(rec, round(t0, 1))].add(ch)
    if not nrec: sys.exit(f"[STOP] no .rec file under {root}")
    say("recordings read: %d" % nrec); say("")
    say("1. events per numeric code, and recordings that contain the code")
    say("   code (README name)   train events   paper    eval events   paper   | train recordings  README   eval recordings  README")
    for c in sorted(set(events["train"]) | set(events["eval"])):
        n = NAME.get(c, "?"); say("   %d (%s)           %10d %8s %12d %8s   | %12d %8s %14d %8s" % (c, n, events["train"][c], PAPER["train"].get(n, ""), events["eval"][c], PAPER["eval"].get(n, ""), len(files["train"][c]), README["train"].get(n, ""), len(files["eval"][c]), README["eval"].get(n, "")))
    say(""); say("2. numeric code in the .rec file against the written label in the .lab file of the same channel and second")
    labels = sorted({l for _, l in table}); say("   code   " + "".join("%8s" % l for l in labels))
    for c in sorted({c for c, _ in table}): say("   %d      " % c + "".join("%8d" % table[(c, l)] for l in labels))
    say("   events without a .lab entry at the same channel and second: %d" % nolab)
    codes = sorted(set(events["eval"])); say("   evaluation recordings by the class in their file name: events of each numeric code"); say("   name in the file    " + "".join("code %d   " % c for c in codes))
    for q in sorted(prefix): say("   %-18s" % q + "".join("%8d " % prefix[q][c] for c in codes))
    say(""); say("3. laterality of the marked channels"); side = {}
    say("   code (README name)   marked seconds   channels per second   seconds with both halves   one-sidedness of a recording (0: both halves alike, 1: one half only)")
    for c in (1, 2, 3):
        S = sec[c]; n = max(len(S), 1); both = sum(1 for ch in S.values() if ch & LEFT and ch & RIGHT); per = collections.defaultdict(lambda: [0, 0])
        for (r, _), ch in S.items(): per[r][0] += len(ch & LEFT); per[r][1] += len(ch & RIGHT)
        idx = sorted(abs(x - y) / max(x + y, 1) for x, y in per.values()); side[c] = sum(idx) / max(len(idx), 1)
        say("   %d (%s)                %10d %18.1f %21.1f %%        mean %.2f, median %.2f, over %d recordings" % (c, NAME[c], len(S), sum(len(ch) for ch in S.values()) / n, 100 * both / n, side[c], idx[len(idx) // 2] if idx else 0, len(idx)))
    agree = sum(v for (c, l), v in table.items() if NAME.get(c) == l); total = sum(table.values())
    ok = side[3] - side[2] >= 0.2 and agree >= 0.99 * total
    say(""); say("VERDICT: " + ("the numeric codes are as the README of the release gives them (code 2 generalized, code 3 lateralized; %.2f %% of the events carry the same class in the .lab files)." % (100.0 * agree / max(total, 1)) if ok
                               else "the checks do not agree with the README of the release: do not build the cache of stream B before this is understood."))
    text = "\n".join(L); print(text)
    if a.out: open(a.out, "w").write(text + "\n")
    return 0 if ok else 2


if __name__ == "__main__": sys.exit(main())
