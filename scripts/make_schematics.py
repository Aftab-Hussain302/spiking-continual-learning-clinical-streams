#!/usr/bin/env python3
"""Figures 1 and 2 (study design and method) as editable SVG, plus PNG and EPS renderings.

    python3 scripts/make_schematics.py --out <manuscript folder>

writes fig1_streams.svg and fig2_method.svg into that folder, with fig1_streams.png/.eps and fig2_method.png/.eps beside
them. The SVG files are the masters: open them in Illustrator, edit, and export EPS over the rendered files. Running this
script again overwrites the SVG files, so run it only to start again from the generated version. Rendering needs
`rsvg-convert` (librsvg); without it only the SVG files are written.
"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rewire.clinic import svgkit as k                                       # noqa: E402
from rewire.clinic.svgkit import (BLUE, BLUE_M, BLUE_S, BLUE_L, BLUE_XL, NAVY, RED, RED_M, RED_S, RED_L, RED_XL, GOLD, GOLD_L, ROSE, INK, INK2, GREY, GREY_M, GREY_L, GREY_XL, WHITE,  # noqa: E402
                                  rect, circle, line, poly, path, text, lines, math_text, arrow, elbow, block_arrow, bracket, Panel)

W = 180 * 72 / 25.4
CLASSES = ["Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other", "SPSW"]
FAMILY = [("Write-only (this work)", BLUE, "o"), ("Rehearsal", RED, "s"), ("Regularization", GOLD, "^"), ("Structure, projection", BLUE_M, "D"), ("Analytic, prototype", ROSE, "v"), ("Reference", GREY, "X")]


def card(x, y, w, h, fill=GREY_XL):
    return rect(x, y, w, h, fill=fill, rx=3)


# ============================================================================================================ Figure 1
def figure1():
    H = 424.0; P = []

    # ---- a: the three data sources
    p = Panel("a", "Clinical data", 0, 6, 318, 136); P.append(p)
    spec = [("Hospital 1", "ICU scalp EEG", BLUE, BLUE_L, BLUE_XL, ["HMS data set (Boston)", "expert votes on every window"]),
            ("Hospital 2", "second site", RED, RED_L, RED_XL, ["Temple TUEV corpus", "three shared classes, one new"]),
            ("Laboratory", "mass spectra", INK2, GREY_L, GREY_XL, ["DRIAMS data set", "three species–drug pairs"])]
    for i, (title, sub, col, light, tint, foot) in enumerate(spec):
        x0 = 6 + i * 101; cw = 95
        p.add(card(x0, 12, cw, 118, tint))
        if i < 2:
            p.add(k.hospital(x0 + 5, 17, 0.9, col, WHITE), k.head_top(x0 + 21, 62, 13.5, INK2, col, BLUE_S if i == 0 else RED_S),
                  k.eeg(x0 + 40, 43, 50, 38, ["lpd", "bg", "grda", "bg"] if i == 0 else ["bg", "spsw", "gpd", "bg"], seed=3 + 20 * i))
            tg = ([(c, WHITE, INK, False) for c in CLASSES[:6]] if i == 0 else [(c, WHITE, INK, False) for c in ("LPD", "GPD", "Other")] + [("SPSW", RED, WHITE, False)])
        else:
            p.add(circle(x0 + 14, 26, 8.2, WHITE, col, 0.7), circle(x0 + 14, 26, 6.4, GREY_XL, GREY_M, 0.4))
            for dx, dy, r in ((-2.5, -1.5, 1.3), (2.2, -2.6, 0.9), (1.0, 2.4, 1.5), (-3.0, 2.6, 0.8), (3.6, 1.0, 0.7)): p.add(circle(x0 + 14 + dx, 26 + dy, r, RED_M))
            p.add(k.spectrum(x0 + 9, 44, 54, 34, seed=8), text(x0 + 36, 85.5, "m/z", 5.5, anchor="middle", italic=True, fill=INK2, box=(x0, x0 + cw)), k.calendar(x0 + 71, 47, 1.0),
                  text(x0 + 78, 69.5, "calendar", 5.5, anchor="middle", fill=INK2, box=(x0, x0 + cw)), text(x0 + 78, 76, "order", 5.5, anchor="middle", fill=INK2, box=(x0, x0 + cw)))
            tg = [("E. coli", WHITE, INK, True), ("S. aureus", WHITE, INK, True), ("K. pneumoniae", WHITE, INK, True)]
        p.add(text(x0 + 27, 25, title, 7, bold=True, box=(x0, x0 + cw)), text(x0 + 27, 33, sub, 5.8, fill=INK2, box=(x0, x0 + cw)))
        p.add(k.tags(x0 + 6, 89 if i < 2 else 90, tg, cw - 12), lines(x0 + 6, 117, foot, 5.5, lh=6.8, fill=INK2, box=(x0, x0 + cw)))

    # ---- b: expert votes become soft targets
    p = Panel("b", "Expert votes", 326, 6, W - 326, 136); P.append(p)
    votes = [RED] * 5 + [GOLD] * 2 + [GREY]
    p.add(rect(8, 14, 50, 22, fill=GREY_XL, rx=2), k.eeg(11, 16, 44, 18, ["lpd", "lpd"], seed=5), text(33, 44, "one 10-s window", 5.5, anchor="middle", fill=INK2),
          block_arrow(62, 25, 12, 9), k.people(88, 35, votes, 0.86, 10.4), text(124.5, 44, "expert raters, one vote each", 5.5, anchor="middle", fill=INK2),
          block_arrow(124.5, 48, 9, 9, "d"))
    p.add(k.stacked(30, 61, 136, 9, [5 / 8, 2 / 8, 1 / 8], [RED, GOLD, GREY]), text(26, 68, "votes", 5.8, anchor="end"),
          text(72.5, 68, "LPD 5/8", 5.6, anchor="middle", fill=WHITE), text(132, 68, "GPD 2/8", 5.6, anchor="middle", fill=WHITE), text(157.5, 68, "1/8", 5.6, anchor="middle", fill=WHITE))
    p.add(text(127, 83.5, "six classes", 5.5, anchor="middle", fill=INK2))
    for j in range(6):   # one-hot row and soft row
        p.add(rect(98 + j * 9.7, 88, 8.7, 7.5, fill=INK2 if j == 1 else WHITE, stroke=GREY_M, sw=0.4), rect(98 + j * 9.7, 104, 8.7, 7.5, fill={1: RED, 2: GOLD_L, 5: GREY_L}.get(j, WHITE), stroke=GREY_M, sw=0.4))
    p.add(text(92, 94.2, "majority label", 5.8, anchor="end"), text(92, 110.2, "vote shares p", 5.8, anchor="end", fill=BLUE),
          text(87, 125, "written as a soft target, not as one label", 5.6, anchor="middle", fill=BLUE))

    # ---- c: the stream
    p = Panel("c", "Class-incremental stream with repetition", 0, 154, W, 152); P.append(p)
    gx, cw, gy, rh, ncol, nh1 = 54.0, 11.6, 42.0, 10.5, 30, 18
    sched = [(0, 1), (1, 1), (0, 0), (2, 1), (1, 0), (0, 0), (3, 1), (2, 0), (1, 0), (4, 1), (0, 0), (3, 0), (5, 1), (2, 0), (4, 0), (1, 0), (5, 0), (3, 0),
             (1, 0), (2, 0), (5, 0), (6, 1), (1, 0), (5, 0), (6, 0), (2, 0), (1, 0), (6, 0), (5, 0), (2, 0)]          # (class row, 1 = first admission)
    gxe, gye = gx + ncol * cw, gy + 7 * rh
    p.add(rect(gx + nh1 * cw, gy - 3, (ncol - nh1) * cw, 7 * rh + 6, fill=RED_XL))
    p.add(k.hospital(gx + 54, 9, 0.5, BLUE, WHITE), text(gx + 67, 17.5, "Hospital 1", 6, fill=BLUE), k.hospital(gx + nh1 * cw + 36, 9, 0.5, RED, WHITE), text(gx + nh1 * cw + 49, 17.5, "Hospital 2", 6, fill=RED))
    p.add(line(gx, 21.5, gx + nh1 * cw - 2, 21.5, BLUE, 0.6), line(gx + nh1 * cw + 2, 21.5, gxe, 21.5, RED, 0.6))
    h1c, h2c = [BLUE, BLUE_S, NAVY, BLUE_M], [RED, RED_S, "#7a1020", RED_M]
    for c in range(ncol): p.add(k.person(gx + (c + 0.5) * cw, 37, 0.6, (h1c if c < nh1 else h2c)[c % 4]))
    p.add(text(gx - 6, 33.5, "new patients", 5.6, anchor="end", fill=INK2))
    for r, name in enumerate(CLASSES):
        p.add(line(gx, gy + (r + 0.5) * rh, gxe, gy + (r + 0.5) * rh, GREY_L, 0.35), text(gx - 6, gy + (r + 0.5) * rh + 2.1, name, 6, anchor="end"))
    for c, (r, new) in enumerate(sched):
        p.add(rect(gx + c * cw + 1.6, gy + r * rh + 1.6, cw - 3.2, rh - 3.2, fill=RED if new else BLUE, rx=0.8))
    p.add(arrow(gx, gye + 7, gxe + 8, gye + 7, INK2, 0.6, 3.2), text(gxe + 11, gye + 9, "time", 5.8, fill=INK2))
    p.add(bracket(gx, gx + nh1 * cw, gye + 18, "Stream A: hospital 1"), bracket(gx, gxe, gye + 29, "Stream B: hospital 1, then hospital 2"))
    lx = 428.0
    p.add(rect(lx, 30, 7, 6, fill=RED, rx=0.8), text(lx + 10, 35.4, "first admission", 5.6), rect(lx, 40.5, 7, 6, fill=BLUE, rx=0.8), text(lx + 10, 45.9, "return, in new patients", 5.6),
          rect(lx, 51, 7, 6, fill=RED_XL, stroke=RED_S, sw=0.4), text(lx + 10, 56.4, "recorded at hospital 2", 5.6))
    p.add(text(lx, 72, "One chunk", 5.8, bold=True), rect(lx, 76, 8.8, 7, fill=WHITE, stroke=BLUE, sw=0.5), rect(lx + 8.8, 76, 35.2, 7, fill=BLUE), rect(lx + 44, 76, 22, 7, fill=BLUE_L),
          lines(lx, 91, ["80 target windows,", "the first 16 held out;", "40 context windows"], 5.5, lh=6.8, fill=INK2))
    p.add(lines(lx, 128.5, ["Stream C: laboratory", "spectra, by calendar month"], 5.6, lh=7, fill=INK))

    # ---- d: stressors
    p = Panel("d", "What the clinic adds", 0, 320, 304, 100); P.append(p)
    labels = [("Experts", "disagree"), ("Returns come", "in new patients"), ("Natural", "class mix"), ("Patients held", "out entirely"), ("No clean task", "boundaries")]
    for i, (l1, l2) in enumerate(labels):
        x0 = 6 + i * 57.4; cx = x0 + 26.5
        p.add(card(x0, 12, 53, 50), text(cx, 73, l1, 5.8, anchor="middle", box=(x0 - 2, x0 + 55)), text(cx, 80.2, l2, 5.8, anchor="middle", box=(x0 - 2, x0 + 55)))
        if i == 0: p.add(k.people(cx - 16.4, 40, [RED, RED, GOLD, GOLD, GREY], 0.72, 8.2), k.stacked(cx - 20, 46, 40, 5, [0.4, 0.4, 0.2], [RED, GOLD, GREY]))
        if i == 1: p.add(k.people(cx - 19, 43, [BLUE, BLUE], 0.78, 8), block_arrow(cx - 5.5, 35, 11, 8), k.people(cx + 11, 43, [RED, RED], 0.78, 8))
        if i == 2: p.add(k.bars(cx - 18, 22, 36, 30, [0.22, 0.18, 0.14, 0.11, 0.16, 0.95], [BLUE_M] * 5 + [GREY]))
        if i == 3: p.add(k.people(cx - 19, 44, [BLUE, BLUE, BLUE], 0.66, 7), line(cx + 2.5, 20, cx + 2.5, 54, INK2, 0.6, "2 1.6"), k.people(cx + 9, 44, [GREY, GREY], 0.66, 7),
                         text(cx - 12, 54.5, "train", 5.2, anchor="middle", fill=INK2), text(cx + 12.5, 54.5, "test", 5.2, anchor="middle", fill=INK2))
        if i == 4:
            for j in range(8):
                p.add(rect(cx - 20 + j * 5, 24, 4.2, 9, fill=BLUE if j < 4 else RED), rect(cx - 20 + j * 5, 42, 4.2, 9, fill=(BLUE, RED, BLUE, BLUE, RED, BLUE, RED, RED)[j]))
            p.add(block_arrow(cx, 34.5, 6.5, 7, "d"))
    p.add(text(147, 93, "each one is switched on and off in the ablations", 5.6, anchor="middle", fill=INK2))

    # ---- e: learners and measures
    p = Panel("e", "Learners and measures", 312, 320, W - 312, 100); P.append(p)
    p.add(text(8, 16, "Learner families", 6, bold=True), text(108, 16, "Measured on", 6, bold=True), text(108, 23.2, "held-out patients", 6, bold=True))
    for i, (name, col, mk) in enumerate(FAMILY): p.add(k.marker(11, 26 + i * 10.6, mk, col, 2.3), text(18, 28.1 + i * 10.6, name, 5.8))
    for i, name in enumerate(["balanced accuracy", "retention at a return", "recognition of returns", "calibration to votes", "energy and memory"]):
        p.add(rect(108, 32.6 + i * 10.6, 2.6, 2.6, fill=BLUE), text(114, 36.1 + i * 10.6, name, 5.8))
    p.add(line(100, 12, 100, 90, GREY_L, 0.5))
    return k.document(180, H, P, "Figure 1: clinical streams and study design")


# ============================================================================================================ Figure 2
def figure2():
    H = 396.0; P = []

    # ---- a: encoding
    p = Panel("a", "Spike encoding", 0, 6, 176, 134); P.append(p)
    p.add(k.eeg(8, 14, 58, 44, ["lpd", "bg", "lrda", "bg"], seed=9), text(37, 66.5, "EEG window", 5.8, anchor="middle"), text(37, 73.3, "16 derivations, 10 s", 5.4, anchor="middle", fill=INK2),
          block_arrow(72, 36, 13, 10), k.raster(92, 14, 66, 44, 8, 34, 0.2, 3), text(125, 66.5, "ON and OFF events", 5.8, anchor="middle"), text(125, 73.3, "binned in time", 5.4, anchor="middle", fill=INK2))
    import numpy as np
    t = np.linspace(0, 1, 140); s = 0.55 * np.sin(2 * np.pi * 1.25 * t + 0.4) + 0.3 * np.sin(2 * np.pi * 3.1 * t + 1.3) + 0.12 * np.sin(2 * np.pi * 7 * t)
    th, lvl, stair, up, dn = 0.24, s[0], [], [], []
    for i, v in enumerate(s):
        while v - lvl >= th: lvl += th; up.append(t[i])
        while lvl - v >= th: lvl -= th; dn.append(t[i])
        stair.append(lvl)
    X = lambda a: 8 + 150 * a; Y = lambda b: 99 - 11.5 * b
    p.add(rect(4, 82, 158, 37, fill=GREY_XL, rx=3), poly([(X(a), Y(b)) for a, b in zip(t, stair)], stroke=BLUE_M, sw=0.55, close=False, join="miter"),
          poly([(X(a), Y(b)) for a, b in zip(t, s)], stroke=INK, sw=0.6, close=False), k.ticks([X(a) for a in up], 112, 116.5, BLUE, 0.7), k.ticks([X(a) for a in dn], 112, 116.5, RED, 0.7))
    p.add(text(83, 127.5, "an event each time the signal moves by θ", 5.6, anchor="middle", fill=INK2))

    # ---- b: frozen expansion and dual view
    p = Panel("b", "Frozen spiking expansion", 184, 6, W - 184, 134); P.append(p)
    p.add(block_arrow(5, 50, 12, 10), rect(21, 13, 112, 74, fill=WHITE, stroke=GREY_L, sw=0.5, rx=3), k.reservoir(25, 16, 104, 68, 7, 4, 5, 3.1), circle(126, 20, 6.4, WHITE), k.snowflake(126, 20, 4.4),
          text(77, 96, "random LIF layer, 1,024 neurons", 5.8, anchor="middle"), text(77, 103, "weights fixed at initialization", 5.4, anchor="middle", fill=INK2))
    p.add(block_arrow(137, 50, 12, 10), k.strip(153, 16, [1, 3, 0, 2, 4, 0, 1, 3, 2, 0, 4, 1], 5.7), text(156.5, 92.5, "rates", 5.6, anchor="middle"),
          block_arrow(164, 50, 12, 10), rect(180, 30, 58, 40, fill=BLUE_XL, rx=3), lines(206, 44.5, ["random", "projection", "and ReLU"], 5.8, lh=7.2, anchor="middle"), circle(231.5, 36.5, 5, WHITE), k.snowflake(231.5, 36.5, 3.4),
          text(209, 78.5, "fixed sketch", 5.4, anchor="middle", fill=INK2), block_arrow(242, 50, 12, 10))
    p.add(k.strip(260, 14, [3, 1, 4, 2, 0, 3, 1, 4], 6.0), k.strip(260, 62.8, [1, 3, 2, 4], 6.0, tints=(RED_XL, RED_L, RED_S, RED_M, RED)),
          text(272, 23, "dual view h", 6, fill=BLUE, bold=True), text(272, 39, "sketch", 5.8), text(272, 45.8, "512 units", 5.4, fill=INK2), text(272, 74, "input view", 5.8), text(272, 80.8, "E channels", 5.4, fill=INK2))
    # membrane inset
    mx, my = 146.0, 104.0
    tt = np.linspace(0, 1, 120); v, vm, sp = 0.0, [], []
    for i, a in enumerate(tt):
        v = 0.93 * v + 0.085 * (1 + 0.9 * np.sin(2 * np.pi * 2.2 * a + 1)) + 0.02
        if v >= 1: sp.append(a); v = 0.0
        vm.append(v)
    p.add(rect(mx, my - 2, 72, 26, fill=GREY_XL, rx=2), line(mx + 3, my + 6, mx + 69, my + 6, RED, 0.5, "1.6 1.4"),
          poly([(mx + 3 + 66 * a, my + 21 - 15 * b) for a, b in zip(tt, vm)], stroke=INK, sw=0.5, close=False, join="miter"), k.ticks([mx + 3 + 66 * a for a in sp], my, my + 5, BLUE, 0.8),
          lines(mx + 77, my + 5.5, ["leaky integrate-and-fire:", "a spike at threshold,", "then reset"], 5.4, lh=6.6, fill=INK2))

    # ---- c: the memory
    p = Panel("c", "Write-only memory", 0, 152, 318, 118); P.append(p)
    p.add(k.strip(12, 14, [3, 1, 4, 2, 0, 3, 1, 4], 6.0), text(15.5, 70, "h", 6.4, anchor="middle", italic=True), k.stacked(27, 31, 30, 7, [5 / 8, 2 / 8, 1 / 8], [RED, GOLD, GREY]),
          text(42, 46.5, "p", 6.4, anchor="middle", italic=True), text(42, 53.3, "votes", 5.4, anchor="middle", fill=INK2), block_arrow(62, 34.5, 12, 10))
    p.add(k.matrix(79, 14, 7, 7, 5.6, 2, sym=True), math_text(98.6, 63, [("G", "i"), (" ← ", ""), ("G", "i"), (" + ", ""), ("h", "i"), ("h", "i"), ("T", "^")]),
          k.matrix(131, 14, 7, 4, 5.6, 4), math_text(142.2, 63, [("C", "i"), (" ← ", ""), ("C", "i"), (" + ", ""), ("h", "i"), ("p", "i"), ("T", "^")]),
          k.matrix(170, 30.8, 1, 4, 5.6, 6), math_text(181.2, 63, [("n", "i"), (" ← ", ""), ("n", "i"), (" + ", ""), ("p", "i")]),
          text(136, 72.5, "three running sums over every written window", 5.4, anchor="middle", fill=INK2))
    p.add(block_arrow(197, 34.5, 12, 10), rect(213, 18, 40, 33, fill=BLUE_XL, rx=3), lines(233, 31, ["solve once", "per written", "chunk"], 5.7, lh=6.9, anchor="middle"),
          block_arrow(257, 34.5, 12, 10), k.matrix(273, 23, 4, 5, 5.6, 9), text(287, 63, "readout", 5.8, anchor="middle"), math_text(287, 70, [("W", "i")], 6.2))
    p.add(rect(8, 84, 292, 24, fill=GREY_XL, rx=3))
    for cx, s in ((20, "no gradient steps"), (112, "no stored samples"), (203, "unchanged between writes")):
        p.add(k.tick_mark(cx, 96, 1.0), text(cx + 9, 98.2, s, 5.8))

    # ---- d: the gate
    p = Panel("d", "Gate", 326, 152, W - 326, 118); P.append(p)
    p.add(k.window_stack(7, 28, 22, 15), text(20.5, 58, "incoming", 5.5, anchor="middle", fill=INK2), text(20.5, 64.6, "chunk", 5.5, anchor="middle", fill=INK2))
    for y0, t1, t2 in ((14, "familiar?", "near its class reference"), (48, "competent?", "held-out accuracy ≥ θ")):
        p.add(rect(44, y0, 78, 26, fill=BLUE_XL, rx=3), text(83, y0 + 10.5, t1, 6, anchor="middle", bold=True, box=(44, 122)), text(83, y0 + 19.5, t2, 5.3, anchor="middle", fill=INK2, box=(44, 122)))
    p.add(elbow([(36, 36), (40, 36), (40, 27), (44, 27)], INK2, 0.6, 3), elbow([(36, 36), (40, 36), (40, 61), (44, 61)], INK2, 0.6, 3),
          elbow([(122, 27), (130, 27), (130, 44), (138, 44)], INK2, 0.6, 3), elbow([(122, 61), (130, 61), (130, 44), (138, 44)], INK2, 0.6, 3))
    p.add(poly([(138, 44), (150, 33), (162, 44), (150, 55)], fill=WHITE, stroke=INK2, sw=0.6, join="miter"), text(150, 46, "both", 5.3, anchor="middle"),
          arrow(150, 33, 150, 25.5, INK2, 0.6, 3), arrow(150, 55, 150, 62.5, INK2, 0.6, 3), text(153.5, 31.5, "yes", 5.3, fill=INK2), text(153.5, 60.5, "no", 5.3, fill=INK2),
          rect(133, 11, 34, 14, fill=GREY_L, rx=7), text(150, 20.2, "skip", 6, anchor="middle"), rect(133, 63, 34, 14, fill=BLUE, rx=7), text(150, 72.2, "write", 6, anchor="middle", fill=WHITE, bold=True))
    p.add(rect(8, 84, 158, 24, fill=GREY_XL, rx=3), lines(87, 94, ["a skipped chunk costs one forward pass", "and leaves the sums as they were"], 5.4, lh=6.8, anchor="middle", fill=INK2))

    # ---- e: operations
    p = Panel("e", "Four operations on the sums", 0, 282, W, 110); P.append(p)
    titles = ["Vote-weighted write", "Site addition", "Exact patient deletion", "Prior at read time"]
    notes = [("each window enters with its", "vote shares, not one label"), ("equal to one memory written", "with both hospitals"), ("equal to a memory refitted", "without that patient"), ("prevalence is applied when", "reading; the sums stay as they are")]
    for i in range(4):
        x0 = 6 + i * 124.0; cw = 119.0; cx = x0 + cw / 2; bx = (x0 + 2, x0 + cw - 2)
        p.add(card(x0, 10, cw, 94), text(x0 + 7, 21.5, titles[i], 6.4, bold=True, fill=BLUE, box=bx), lines(cx, 90, notes[i], 5.3, lh=6.6, anchor="middle", fill=INK2, box=bx))
        if i == 0:
            p.add(k.people(x0 + 13, 46, [RED, RED, RED, GOLD, GREY], 0.66, 7.2), k.stacked(x0 + 9, 51, 37, 5.5, [0.6, 0.2, 0.2], [RED, GOLD, GREY]), block_arrow(x0 + 56, 44, 13, 9),
                  k.matrix(x0 + 80, 28, 7, 4, 4.4, 4, strong=[(1, 0), (3, 0), (5, 1)]),
                  math_text(cx, 76, [("C", "i"), (" ← ", ""), ("C", "i"), (" + ", ""), ("h", "i"), ("p", "i"), ("T", "^")], box=bx))
        if i == 1:
            p.add(k.hospital(x0 + 14, 26, 0.6, BLUE, WHITE), k.matrix(x0 + 10, 41, 5, 5, 4.0, 2, sym=True), text(x0 + 37.5, 54, "+", 8, anchor="middle", box=bx),
                  k.hospital(x0 + 49, 26, 0.6, RED, WHITE), k.matrix(x0 + 45, 41, 5, 5, 4.0, 7, sym=True, tints=(RED_XL, RED_L, RED_S, RED_M, RED)), text(x0 + 72.5, 54, "=", 8, anchor="middle", box=bx),
                  k.matrix(x0 + 81, 35, 6, 6, 4.4, 5, sym=True, tints=(GREY_XL, BLUE_L, RED_S, BLUE_M, NAVY)),
                  math_text(cx, 76, [("G", "i"), (" = ", ""), ("G", "i"), ("1", "_"), (" + ", ""), ("G", "i"), ("2", "_")], box=bx))
        if i == 2:
            p.add(k.matrix(x0 + 10, 30, 6, 6, 4.4, 2, sym=True), text(x0 + 44, 47, "−", 8, anchor="middle", box=bx), k.person(x0 + 57, 51, 1.15, RED), text(x0 + 70.5, 47, "=", 8, anchor="middle", box=bx),
                  k.matrix(x0 + 80, 30, 6, 6, 4.4, 2, sym=True, tints=(BLUE_XL, BLUE_XL, BLUE_L, BLUE_S, BLUE_M)),
                  math_text(cx, 76, [("G", "i"), (" ← ", ""), ("G", "i"), (" − Σ ", ""), ("h", "i"), ("h", "i"), ("T", "^")], box=bx))
        if i == 3:
            p.add(k.bars(x0 + 10, 30, 26, 26, [0.55, 0.9, 0.4, 0.3], BLUE_M), text(x0 + 23, 64, "scores", 5.3, anchor="middle", fill=INK2, box=bx), text(x0 + 43.5, 47, "+", 8, anchor="middle", box=bx),
                  k.bars(x0 + 51, 30, 26, 26, [0.15, 0.2, 0.95, 0.25], GOLD), text(x0 + 64, 64, "log prior", 5.3, anchor="middle", fill=INK2, box=bx), block_arrow(x0 + 81, 44, 9, 8),
                  k.bars(x0 + 93, 30, 20, 26, [0.35, 0.6, 0.95, 0.3], [BLUE_M, BLUE_M, BLUE, BLUE_M]),
                  math_text(cx, 76, [("score", ""), (" = ", ""), ("W", "i"), ("T", "^"), ("h", "i"), (" + log ", ""), ("π", "i")], box=bx))
    return k.document(180, H, P, "Figure 2: write-only memory and operations on its sums")


# ============================================================================================ Figure 2, hybrid version
def figure2_hybrid():
    """The data as a ring of sources and classes, then the method as four stages, each drawn twice: the biological
    analogy on top and the artificial system below it."""
    import numpy as np
    from rewire.clinic.svgkit import PURPLE, PURPLE_L, GOLD_XL, GOLD_M
    H = 488.0; P = []
    # ---- a: the data, as a ring of sources (inner) and their classes (outer); every class takes the same angle, no amounts
    p = Panel("a", "Clinical data", 0, 6, W, 84); P.append(p)
    SRC = [("Hospital 1", "ICU scalp EEG", BLUE, BLUE_XL, (BLUE_M, BLUE_S, BLUE_L), ["Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other"], "encoded as spikes"),
           ("Hospital 2", "EEG, second site", RED, RED_XL, (RED_M, RED_S, RED_L), ["LPD", "GPD", "Other", "SPSW"], "encoded as spikes"),
           ("Laboratory", "mass spectra", GOLD, GOLD_XL, (GOLD_M, "#e6d98f", GOLD_L), ["E. coli", "K. pneumoniae", "S. aureus"], "fed in directly")]
    rx, ry, ang = 46.0, 44.0, 0.0; step = 360.0 / sum(len(q[5]) for q in SRC)
    for i, (name, sub, col, tint, ramp, classes, how) in enumerate(SRC):
        p.add(k.ring_sector(rx, ry, 15, 23.5, ang, ang + step * len(classes), col))
        for j in range(len(classes)): p.add(k.ring_sector(rx, ry, 24.5, 36, ang + j * step, ang + (j + 1) * step, ramp[j % 3]))
        ang += step * len(classes); x0 = 92.0 + i * 136.0; bx = (x0, x0 + 132)
        p.add(rect(x0, 10, 132, 68, fill=tint, rx=3), text(x0 + 25, 21, name, 6.6, bold=True, box=bx), text(x0 + 25, 28.5, sub, 5.4, fill=INK2, box=bx))
        if i < 2: p.add(k.hospital(x0 + 5, 13, 0.8, col, WHITE), k.head_top(x0 + 92, 24, 8.5, INK2, col, ramp[1]), k.eeg(x0 + 104, 14, 24, 20, ["lpd" if i == 0 else "spsw", "bg"], seed=3 + 20 * i))
        else:
            p.add(circle(x0 + 13, 21, 7.6, WHITE, INK2, 0.7), circle(x0 + 13, 21, 5.9, GREY_XL, GREY_M, 0.4), k.spectrum(x0 + 88, 13, 38, 19, seed=8))
            for dx, dy, r in ((-2.4, -1.4, 1.2), (2.1, -2.4, 0.8), (1.0, 2.2, 1.4), (-2.8, 2.4, 0.8)): p.add(circle(x0 + 13 + dx, 21 + dy, r, RED_M))
        tg = [(c, RED if c == "SPSW" else WHITE, WHITE if c == "SPSW" else INK, i == 2) for c in classes]
        p.add(k.tags(x0 + 6, 37, tg, 120), block_arrow(x0 + 6, 70, 8, 6.5), text(x0 + 17, 72, how, 5.4, fill=INK2, box=bx))
    p.add(text(rx, 42.6, "3 public", 5.4, anchor="middle"), text(rx, 49.2, "sources", 5.4, anchor="middle"))

    ST = [("Sensing and encoding", GOLD, GOLD_XL), ("Frozen spiking expansion", BLUE, BLUE_XL), ("Write-only memory", RED, RED_XL), ("Recognition gate", PURPLE, PURPLE_L)]
    X = [(22.0, 102.0), (126.0, 148.0), (276.0, 120.0), (398.0, 96.0)]
    p = Panel("b", "From the biological analogy to the write-only spiking memory", 0, 102, W, 258); P.append(p); ai, bio = [], []
    A = lambda *fr: ai.extend(fr); B = lambda *fr: bio.extend(fr)          # the two rows are drawn once and then set in place
    p.add(rect(4, 30, 13, 100, fill=RED_M, rx=3), k.vtext(10.5, 80, "Biology (analogy)"), rect(4, 134, 13, 118, fill=BLUE, rx=3), k.vtext(10.5, 193, "AI method (ours)"))
    for i, ((x0, w), (title, col, tint)) in enumerate(zip(X, ST)):
        cx = x0 + w / 2; bx = (x0, x0 + w)
        p.add(rect(x0, 11, w, 15, fill=tint, rx=7.5), circle(x0 + 8.5, 18.5, 5.2, col), text(x0 + 8.5, 20.8, str(i + 1), 6.4, anchor="middle", bold=True, fill=WHITE, box=bx),
              text(x0 + 17, 20.8, title, 6.4, bold=True, box=bx), rect(x0, 134, w, 118, fill=tint, rx=3), rect(x0, 30, w, 100, fill=WHITE, stroke=col, sw=0.6, rx=3))
    # ---- 1: sensing and encoding
    x0 = 22.0
    A(k.eeg(x0 + 6, 38, 36, 44, ["lpd", "bg", "lrda", "bg"], seed=9), block_arrow(x0 + 45, 60, 10, 9), k.raster(x0 + 58, 38, 38, 44, 8, 20, 0.22, 3),
          text(x0 + 24, 91, "EEG", 5.8, anchor="middle"), text(x0 + 77, 91, "ON / OFF spikes", 5.8, anchor="middle"))
    t = np.linspace(0, 1, 120); sg = 0.55 * np.sin(2 * np.pi * 1.25 * t + 0.4) + 0.3 * np.sin(2 * np.pi * 3.1 * t + 1.3) + 0.12 * np.sin(2 * np.pi * 7 * t)
    th, lvl, stair, up, dn = 0.24, sg[0], [], [], []
    for i, v in enumerate(sg):
        while v - lvl >= th: lvl += th; up.append(t[i])
        while lvl - v >= th: lvl -= th; dn.append(t[i])
        stair.append(lvl)
    Xf = lambda a: x0 + 8 + 86 * a; Yf = lambda b: 113 - 9 * b
    A(rect(x0 + 4, 98, 94, 37, fill=WHITE, rx=3), poly([(Xf(a), Yf(b)) for a, b in zip(t, stair)], stroke=BLUE_M, sw=0.55, close=False, join="miter"),
          poly([(Xf(a), Yf(b)) for a, b in zip(t, sg)], stroke=INK, sw=0.6, close=False), k.ticks([Xf(a) for a in up], 126, 131, BLUE, 0.7), k.ticks([Xf(a) for a in dn], 126, 131, RED, 0.7),
          text(x0 + 51, 143.8, "delta modulation", 5.6, anchor="middle", fill=INK2))
    B(k.head_top(x0 + 27, 197, 18, INK2, GOLD, GOLD_M), k.neuron(x0 + 75, 206, 1.25, RED_M, axon=9), k.spikes_trace(x0 + 56, 163, 40, 15), arrow(x0 + 62, 200, x0 + 49, 200, INK2, 0.6, 3),
          text(x0 + 27, 240, "scalp EEG", 5.8, anchor="middle"), text(x0 + 77, 240, "neurons fire", 5.8, anchor="middle"))
    # ---- 2: frozen expansion
    x0 = 126.0
    A(rect(x0 + 5, 36, 68, 62, fill=WHITE, stroke=GREY_L, sw=0.5, rx=3), k.reservoir(x0 + 8, 39, 62, 56, 5, 4, 5, 2.9), circle(x0 + 67, 42, 5.6, WHITE), k.snowflake(x0 + 67, 42, 4),
          block_arrow(x0 + 76, 67, 9, 8), k.strip(x0 + 88, 41, [1, 3, 0, 2, 4, 0, 1, 3, 2], 5.8, thick=6.5, tints=(WHITE, BLUE_L, BLUE_S, BLUE_M, BLUE)), block_arrow(x0 + 97, 67, 9, 8),
          rect(x0 + 109, 52, 20, 30, fill=WHITE, stroke=BLUE_S, sw=0.6, rx=3), k.snowflake(x0 + 119, 61, 3.4), text(x0 + 119, 76.5, "sketch", 5.4, anchor="middle"), block_arrow(x0 + 131, 67, 7, 8),
          k.strip(x0 + 140, 38, [3, 1, 4, 2, 0, 3], 5.8, thick=6.5, tints=(WHITE, BLUE_L, BLUE_S, BLUE_M, BLUE)), k.strip(x0 + 140, 73.6, [1, 3, 2, 4], 5.8, tints=(WHITE, RED_L, RED_S, RED_M, RED), thick=6.5))
    A(text(x0 + 39, 106, "frozen LIF layer", 5.8, anchor="middle"), text(x0 + 39, 112.8, "1,024 neurons, never trained", 5.2, anchor="middle", fill=INK2), text(x0 + 91.3, 106, "rates", 5.6, anchor="middle"),
          text(x0 + 143.3, 106, "h", 6.4, anchor="middle", italic=True), text(x0 + 146.5, 113, "dual view", 5.2, anchor="end", fill=INK2))
    tt = np.linspace(0, 1, 110); v, vm, sp = 0.0, [], []
    for a in tt:
        v = 0.93 * v + 0.085 * (1 + 0.9 * np.sin(2 * np.pi * 2.2 * a + 1)) + 0.02
        if v >= 1: sp.append(a); v = 0.0
        vm.append(v)
    A(rect(x0 + 5, 119, 68, 25, fill=WHITE, rx=2), line(x0 + 8, 127, x0 + 70, 127, RED, 0.5, "1.6 1.4"), poly([(x0 + 8 + 62 * a, 141 - 14 * b) for a, b in zip(tt, vm)], stroke=INK, sw=0.5, close=False, join="miter"),
          k.ticks([x0 + 8 + 62 * a for a in sp], 121, 126, BLUE, 0.8), text(x0 + 78, 130, "leaky integrate-and-fire", 5.2, fill=INK2), text(x0 + 78, 137, "spike, then reset", 5.2, fill=INK2))
    B(k.microcircuit(x0 + 10, 163, 0.9), text(x0 + 74, 240, "a wired population of neurons", 5.8, anchor="middle"))
    # ---- 3: write-only memory
    x0 = 276.0
    A(k.strip(x0 + 7, 40, [3, 1, 4, 2, 0, 3], 5.8, thick=6.5, tints=(WHITE, BLUE_L, BLUE_S, BLUE_M, BLUE)), text(x0 + 10.3, 82, "h", 6.4, anchor="middle", italic=True), k.stacked(x0 + 4, 90, 22, 5, [5 / 8, 2 / 8, 1 / 8], [RED, GOLD, GREY]),
          text(x0 + 15, 103, "p", 6.4, anchor="middle", italic=True), block_arrow(x0 + 18, 58, 9, 8), k.matrix(x0 + 31, 40, 6, 6, 5.2, 2, sym=True), k.matrix(x0 + 68, 40, 6, 3, 5.2, 4), k.matrix(x0 + 90, 53, 1, 3, 5.2, 6))
    A(text(x0 + 46.6, 79.5, "G", 6.4, anchor="middle", italic=True), text(x0 + 75.8, 79.5, "C", 6.4, anchor="middle", italic=True), text(x0 + 97.8, 79.5, "n", 6.4, anchor="middle", italic=True),
          math_text(x0 + 46.6, 88, [("+ ", ""), ("h", "i"), ("h", "i"), ("T", "^")], 5.8), math_text(x0 + 75.8, 88, [("+ ", ""), ("h", "i"), ("p", "i"), ("T", "^")], 5.8), math_text(x0 + 97.8, 88, [("+ ", ""), ("p", "i")], 5.8))
    A(rect(x0 + 31, 100, 46, 13, fill=WHITE, stroke=RED_S, sw=0.6, rx=6.5), text(x0 + 54, 108.7, "solve once", 5.6, anchor="middle"), block_arrow(x0 + 79, 106.5, 8, 8), k.matrix(x0 + 90, 99, 3, 5, 5.2, 9),
          text(x0 + 103, 123, "readout", 5.6, anchor="middle"), k.tick_mark(x0 + 6, 136, 0.9, RED), text(x0 + 14, 138, "no gradients", 5.4), k.tick_mark(x0 + 62, 136, 0.9, RED), text(x0 + 70, 138, "no stored data", 5.4))
    B(k.synapse(x0 + 8, 166, 1.3), k.brain(x0 + 66, 170, 50), text(x0 + 60, 240, "traces add up at synapses", 5.8, anchor="middle"))
    # ---- 4: gate
    x0 = 398.0
    A(k.window_stack(x0 + 2, 44, 20, 14), rect(x0 + 36, 37, 56, 17, fill=WHITE, stroke=PURPLE, sw=0.6, rx=3), text(x0 + 64, 48, "familiar?", 6, anchor="middle", bold=True),
          rect(x0 + 36, 59, 56, 17, fill=WHITE, stroke=PURPLE, sw=0.6, rx=3), text(x0 + 64, 70, "competent?", 6, anchor="middle", bold=True),
          elbow([(x0 + 28, 53), (x0 + 32, 53), (x0 + 32, 45.5), (x0 + 36, 45.5)], INK2, 0.6, 2.8), elbow([(x0 + 28, 53), (x0 + 32, 53), (x0 + 32, 67.5), (x0 + 36, 67.5)], INK2, 0.6, 2.8))
    A(line(x0 + 64, 76, x0 + 64, 84, INK2, 0.6), line(x0 + 25, 84, x0 + 71, 84, INK2, 0.6), arrow(x0 + 25, 84, x0 + 25, 92, INK2, 0.6, 2.8), arrow(x0 + 71, 84, x0 + 71, 92, INK2, 0.6, 2.8),
          rect(x0 + 4, 92, 42, 21, fill=GREY_L, rx=10.5), text(x0 + 25, 100.6, "skip", 6, anchor="middle", bold=True), text(x0 + 25, 107.8, "both yes", 5.2, anchor="middle", fill=INK2),
          rect(x0 + 50, 92, 42, 21, fill=PURPLE, rx=10.5), text(x0 + 71, 100.6, "write", 6, anchor="middle", bold=True, fill=WHITE), text(x0 + 71, 107.8, "otherwise", 5.2, anchor="middle", fill=WHITE),
          text(x0 + 48, 130, "a skip costs one pass", 5.3, anchor="middle", fill=INK2))
    B(k.brain(x0 + 5, 168, 46, spot=(46, 52, PURPLE)), k.tick_mark(x0 + 56, 178, 1.0, PURPLE), text(x0 + 64, 180, "familiar", 5.8), text(x0 + 64, 187, "recognized", 5.2, fill=INK2),
          text(x0 + 58.5, 203.5, "+", 8, anchor="middle", fill=RED), text(x0 + 64, 202, "novel", 5.8), text(x0 + 64, 209, "learned", 5.2, fill=INK2), text(x0 + 48, 240, "recognition memory", 5.8, anchor="middle"))
    for (x0, w), (_, col, _) in zip(X, ST):   # the sign that pairs the two rows
        p.add(circle(x0 + w / 2, 132, 5.4, WHITE, col, 0.6), text(x0 + w / 2, 134.5, "\u2248", 7, anchor="middle", fill=col, box=(x0, x0 + w)))
    p.body.insert(-4, k.group("row_biology", "".join(bio), 0, -122) + k.group("row_ai", "".join(ai), 0, 104))

    # ---- b: operations
    p = Panel("c", "Four operations on the sums", 0, 372, W, 110); P.append(p)
    titles = ["Vote-weighted write", "Site addition", "Exact patient deletion", "Prior at read time"]; tints = [GOLD_XL, BLUE_XL, RED_XL, PURPLE_L]; cols = [GOLD, BLUE, RED, PURPLE]
    notes = [("each window enters with its", "vote shares, not one label"), ("equal to one memory written", "with both hospitals"), ("equal to a memory refitted", "without that patient"), ("prevalence is applied when", "reading; the sums stay as they are")]
    for i in range(4):
        x0 = 6 + i * 124.0; cw = 119.0; cx = x0 + cw / 2; bx = (x0 + 2, x0 + cw - 2)
        p.add(rect(x0, 10, cw, 94, fill=tints[i], rx=3), text(x0 + 7, 21.5, titles[i], 6.4, bold=True, fill=cols[i] if i != 0 else "#8a7412", box=bx), lines(cx, 90, notes[i], 5.3, lh=6.6, anchor="middle", fill=INK2, box=bx))
        if i == 0:
            p.add(k.people(x0 + 13, 46, [RED, RED, RED, GOLD, GREY], 0.66, 7.2), k.stacked(x0 + 9, 51, 37, 5.5, [0.6, 0.2, 0.2], [RED, GOLD, GREY]), block_arrow(x0 + 56, 44, 13, 9),
                  k.matrix(x0 + 80, 28, 7, 4, 4.4, 4, strong=[(1, 0), (3, 0), (5, 1)]), math_text(cx, 76, [("C", "i"), (" \u2190 ", ""), ("C", "i"), (" + ", ""), ("h", "i"), ("p", "i"), ("T", "^")], box=bx))
        if i == 1:
            p.add(k.hospital(x0 + 14, 26, 0.6, BLUE, WHITE), k.matrix(x0 + 10, 41, 5, 5, 4.0, 2, sym=True), text(x0 + 37.5, 54, "+", 8, anchor="middle", box=bx),
                  k.hospital(x0 + 49, 26, 0.6, RED, WHITE), k.matrix(x0 + 45, 41, 5, 5, 4.0, 7, sym=True, tints=(RED_XL, RED_L, RED_S, RED_M, RED)), text(x0 + 72.5, 54, "=", 8, anchor="middle", box=bx),
                  k.matrix(x0 + 81, 35, 6, 6, 4.4, 5, sym=True, tints=(GREY_XL, BLUE_L, RED_S, BLUE_M, NAVY)), math_text(cx, 76, [("G", "i"), (" = ", ""), ("G", "i"), ("1", "_"), (" + ", ""), ("G", "i"), ("2", "_")], box=bx))
        if i == 2:
            p.add(k.matrix(x0 + 10, 30, 6, 6, 4.4, 2, sym=True), text(x0 + 44, 47, "\u2212", 8, anchor="middle", box=bx), k.person(x0 + 57, 51, 1.15, RED), text(x0 + 70.5, 47, "=", 8, anchor="middle", box=bx),
                  k.matrix(x0 + 80, 30, 6, 6, 4.4, 2, sym=True, tints=(BLUE_XL, BLUE_XL, BLUE_L, BLUE_S, BLUE_M)), math_text(cx, 76, [("G", "i"), (" \u2190 ", ""), ("G", "i"), (" \u2212 \u03a3 ", ""), ("h", "i"), ("h", "i"), ("T", "^")], box=bx))
        if i == 3:
            p.add(k.bars(x0 + 10, 30, 26, 26, [0.55, 0.9, 0.4, 0.3], BLUE_M), text(x0 + 23, 64, "scores", 5.3, anchor="middle", fill=INK2, box=bx), text(x0 + 43.5, 47, "+", 8, anchor="middle", box=bx),
                  k.bars(x0 + 51, 30, 26, 26, [0.15, 0.2, 0.95, 0.25], GOLD), text(x0 + 64, 64, "log prior", 5.3, anchor="middle", fill=INK2, box=bx), block_arrow(x0 + 81, 44, 9, 8),
                  k.bars(x0 + 93, 30, 20, 26, [0.35, 0.6, 0.95, 0.3], [BLUE_M, BLUE_M, BLUE, BLUE_M]), math_text(cx, 76, [("score", ""), (" = ", ""), ("W", "i"), ("T", "^"), ("h", "i"), (" + log ", ""), ("\u03c0", "i")], box=bx))
    return k.document(180, H, P, "Figure 2: a write-only spiking memory beside its biological counterpart")


def render(svg, base):
    """PNG (300 dpi) and EPS next to each other; returns the list of formats written."""
    exe = shutil.which("rsvg-convert"); done = []
    if not exe: return done
    for fmt, extra in (("png", ["-d", "300", "-p", "300"]), ("eps", [])):
        if subprocess.run([exe, "-f", fmt, *extra, "-o", base + "." + fmt, svg]).returncode == 0: done.append(fmt)
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=".", help="folder for the SVG files and their renderings (the manuscript folder)")
    out = ap.parse_args().out; os.makedirs(out, exist_ok=True)
    for name, make in (("fig1_streams", figure1), ("fig2_method", figure2), ("fig2_method_hybrid", figure2_hybrid)):
        k.CHECK.clear(); svg = os.path.join(out, name + ".svg")
        with open(svg, "w", encoding="utf-8") as f: f.write(make())
        bad = k.report(); print("%s.svg: %d text items, %d to fix; rendered: %s" % (name, len(k.CHECK), bad, ", ".join(render(svg, os.path.join(out, name))) or "no converter found"))
