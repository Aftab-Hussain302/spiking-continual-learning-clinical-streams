"""svgkit: a small set of drawing helpers for journal schematics as plain, editable SVG.

The output is meant to be opened in Adobe Illustrator and edited there, so the helpers keep to what Illustrator
imports cleanly: one user unit = one point, live <text> in Arial, explicit arrowheads (no markers), flat fills,
no filters, masks, clipping paths, gradients, <use> or CSS classes. Every icon is drawn here from primitives.
"""
import math
import numpy as np

# ---------------------------------------------------------------------------------------------------- palette
BLUE, BLUE_M, BLUE_S, BLUE_L, BLUE_XL, NAVY = "#2166ac", "#4a9cc7", "#92c5de", "#d1e5f0", "#eaf2f9", "#0b3c6d"
RED, RED_M, RED_S, RED_L, RED_XL = "#b2182b", "#d6604d", "#f4a582", "#fddbc7", "#fdf0ea"
GOLD, GOLD_L, ROSE = "#bfa01f", "#f3ecc8", "#e3708a"
INK, INK2, GREY, GREY_M, GREY_L, GREY_XL, WHITE = "#1a1a1a", "#555555", "#8a8a8a", "#b8b8b8", "#e3e3e3", "#f4f4f4", "#ffffff"
PURPLE, PURPLE_L, GOLD_XL, GOLD_M = "#6a51a3", "#efeaf6", "#f8f1d4", "#d9c66a"
FONT = "Arial"

# ---------------------------------------------------------------------------------------------------- text metrics
_FONT_FILES = {"": ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "C:/Windows/Fonts/arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"],
               "b": ["/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"],
               "i": ["/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf", "C:/Windows/Fonts/ariali.ttf", "/System/Library/Fonts/Supplemental/Arial Italic.ttf"]}
_fonts = {}


def tw(s, size, bold=False, italic=False):
    """Width of a string in points (Arial metrics); falls back to an average if no font file is found."""
    key = "b" if bold else ("i" if italic else "")
    if key not in _fonts:
        _fonts[key] = None
        try:
            from PIL import ImageFont
            for f in _FONT_FILES[key]:
                try: _fonts[key] = ImageFont.truetype(f, 200); break
                except OSError: continue
        except ImportError: pass
    f = _fonts[key]
    return f.getlength(s) * size / 200 if f else 0.5 * size * len(s)


# ---------------------------------------------------------------------------------------------------- primitives
def n(v): return ("%.2f" % v).rstrip("0").rstrip(".") if "." in ("%.2f" % v) else "%.2f" % v
def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _paint(fill, stroke, sw, dash=None, cap=None, join=None):
    a = ' fill="%s"' % (fill or "none")
    if stroke:
        a += ' stroke="%s" stroke-width="%s"' % (stroke, n(sw))
        if dash: a += ' stroke-dasharray="%s"' % dash
        if cap: a += ' stroke-linecap="%s"' % cap
        if join: a += ' stroke-linejoin="%s"' % join
    return a


def rect(x, y, w, h, fill=None, stroke=None, sw=0.5, rx=0, dash=None):
    r = ' rx="%s"' % n(rx) if rx else ""
    return '<rect x="%s" y="%s" width="%s" height="%s"%s%s/>\n' % (n(x), n(y), n(w), n(h), r, _paint(fill, stroke, sw, dash))


def circle(cx, cy, r, fill=None, stroke=None, sw=0.5):
    return '<circle cx="%s" cy="%s" r="%s"%s/>\n' % (n(cx), n(cy), n(r), _paint(fill, stroke, sw))


def line(x1, y1, x2, y2, stroke=INK2, sw=0.5, dash=None, cap="butt"):
    return '<line x1="%s" y1="%s" x2="%s" y2="%s"%s/>\n' % (n(x1), n(y1), n(x2), n(y2), _paint(None, stroke, sw, dash, cap))


def poly(pts, fill=None, stroke=None, sw=0.5, close=True, dash=None, join="round"):
    tag = "polygon" if close else "polyline"
    return '<%s points="%s"%s/>\n' % (tag, " ".join("%s,%s" % (n(a), n(b)) for a, b in pts), _paint(fill, stroke, sw, dash, "round" if not close else None, join))


def path(d, fill=None, stroke=None, sw=0.5, dash=None, cap="round", join="round"):
    return '<path d="%s"%s/>\n' % (d, _paint(fill, stroke, sw, dash, cap if stroke else None, join if stroke else None))


def group(name, body, tx=0, ty=0):
    t = ' transform="translate(%s,%s)"' % (n(tx), n(ty)) if (tx or ty) else ""
    return '<g id="%s"%s>\n%s</g>\n' % (name, t, body)


# ---------------------------------------------------------------------------------------------------- text
CHECK = []          # (panel, text, x0, x1) of every text drawn, for the overflow report
_ctx = {"name": "figure", "w": 1e9}


def text(x, y, s, size=6.0, anchor="start", bold=False, italic=False, fill=INK, box=None):
    w = tw(s, size, bold, italic); x0 = x - (w if anchor == "end" else w / 2 if anchor == "middle" else 0)
    lo, hi = box if box else (1.5, _ctx["w"] - 1.5)
    CHECK.append((_ctx["name"], s, x0, x0 + w, lo, hi, size))
    a = ' text-anchor="%s"' % anchor if anchor != "start" else ""
    a += ' font-weight="bold"' if bold else ""
    a += ' font-style="italic"' if italic else ""
    return '<text x="%s" y="%s" font-family="%s" font-size="%s"%s fill="%s">%s</text>\n' % (n(x), n(y), FONT, n(size), a, fill, esc(s))


def lines(x, y, rows, size=6.0, lh=None, **kw):
    lh = lh or size * 1.22
    return "".join(text(x, y + i * lh, r, size, **kw) for i, r in enumerate(rows))


def math_text(x, y, spec, size=6.4, anchor="middle", fill=INK, box=None):
    """One line of simple mathematics as a single editable <text>. `spec` is a list of (string, style) with style
    '' upright, 'i' italic, 'b' bold, '^' superscript, '_' subscript."""
    parts, total = [], 0.0
    for s, st in spec:
        small = st in ("^", "_"); sz = size * 0.66 if small else size
        w = tw(s, sz, bold=(st == "b"), italic=(st == "i")); parts.append((s, st, sz, w)); total += w
    x0 = x - (total if anchor == "end" else total / 2 if anchor == "middle" else 0)
    lo, hi = box if box else (1.5, _ctx["w"] - 1.5)
    CHECK.append((_ctx["name"], "".join(p[0] for p in parts), x0, x0 + total, lo, hi, size))
    out, shift = "", 0.0
    for s, st, sz, w in parts:
        want = -0.36 * size if st == "^" else (0.2 * size if st == "_" else 0.0)
        a = ' font-size="%s"' % n(sz) if st in ("^", "_") else ""
        a += ' font-style="italic"' if st == "i" else ""
        a += ' font-weight="bold"' if st == "b" else ""
        if abs(want - shift) > 1e-6: a += ' dy="%s"' % n(want - shift)
        shift = want
        out += '<tspan%s>%s</tspan>' % (a, esc(s))
    return '<text x="%s" y="%s" font-family="%s" font-size="%s" fill="%s" xml:space="preserve">%s</text>\n' % (n(x0), n(y), FONT, n(size), fill, out)


# ---------------------------------------------------------------------------------------------------- arrows
def arrow(x1, y1, x2, y2, col=INK2, sw=0.7, head=3.6, dash=None):
    """Straight arrow with a solid triangular head drawn as its own polygon."""
    a = math.atan2(y2 - y1, x2 - x1); c, s = math.cos(a), math.sin(a); bx, by = x2 - head * c, y2 - head * s; hw = 0.4 * head
    return line(x1, y1, bx + 0.3 * c, by + 0.3 * s, col, sw, dash) + poly([(x2, y2), (bx - hw * s, by + hw * c), (bx + hw * s, by - hw * c)], fill=col)


def elbow(pts, col=INK2, sw=0.7, head=3.6, dash=None):
    """Arrow along a list of corner points; the head sits on the last segment."""
    (xa, ya), (xb, yb) = pts[-2], pts[-1]; a = math.atan2(yb - ya, xb - xa); c, s = math.cos(a), math.sin(a)
    bx, by = xb - head * c, yb - head * s; hw = 0.4 * head; body = pts[:-1] + [(bx + 0.3 * c, by + 0.3 * s)]
    return poly(body, stroke=col, sw=sw, close=False, dash=dash, join="miter") + poly([(xb, yb), (bx - hw * s, by + hw * c), (bx + hw * s, by - hw * c)], fill=col)


def block_arrow(x, y, w=13.0, h=10.0, direction="r", stroke=GREY, fill=WHITE, sw=0.6):
    """Hollow block arrow; (x, y) is the middle of its tail."""
    t, hl = h * 0.27, min(w * 0.5, h * 0.62)
    p = [(0, -t), (w - hl, -t), (w - hl, -h / 2), (w, 0), (w - hl, h / 2), (w - hl, t), (0, t)]
    rot = {"r": lambda a, b: (a, b), "d": lambda a, b: (-b, a), "l": lambda a, b: (-a, b), "u": lambda a, b: (b, -a)}[direction]
    return poly([(x + rot(a, b)[0], y + rot(a, b)[1]) for a, b in p], fill=fill, stroke=stroke, sw=sw, join="miter")


def bracket(x1, x2, y, label, size=5.8, col=INK2, tick=3.0, fill=INK):
    """Horizontal bracket with end ticks and a centred label that interrupts the line."""
    w = tw(label, size) + 6; xm = (x1 + x2) / 2
    out = line(x1, y, xm - w / 2, y, col, 0.6) + line(xm + w / 2, y, x2, y, col, 0.6) + line(x1, y - tick, x1, y, col, 0.6) + line(x2, y - tick, x2, y, col, 0.6)
    return out + text(xm, y + size * 0.35, label, size, anchor="middle", fill=fill)


# ---------------------------------------------------------------------------------------------------- icons
def person(x, y, s=1.0, fill=INK2):
    """Solid silhouette; (x, y) is the middle of the base line, height about 12 s."""
    body = "M%s,%s v%s q0,%s %s,%s q%s,0 %s,%s v%s z" % (n(x - 4.2 * s), n(y), n(-2.2 * s), n(-4.4 * s), n(4.2 * s), n(-4.4 * s), n(4.2 * s), n(4.2 * s), n(4.4 * s), n(2.2 * s))
    return circle(x, y - 9.4 * s, 2.55 * s, fill) + path(body, fill=fill)


def people(x, y, cols, s=0.8, gap=None):
    gap = gap or 9.6 * s
    return "".join(person(x + i * gap, y, s, c) for i, c in enumerate(cols))


def hospital(x, y, s=1.0, col=BLUE, light=BLUE_L):
    """Building with a cross sign; (x, y) top-left of a 20 s square."""
    o = rect(x + 2 * s, y + 5 * s, 16 * s, 15 * s, fill=light, stroke=col, sw=0.6)
    o += rect(x + 6.2 * s, y, 7.6 * s, 7.6 * s, fill=col)
    o += rect(x + 7.6 * s, y + 3.1 * s, 4.8 * s, 1.4 * s, fill=WHITE) + rect(x + 9.3 * s, y + 1.4 * s, 1.4 * s, 4.8 * s, fill=WHITE)
    for wx in (4.3, 13.2):
        for wy in (10.2, 14.6): o += rect(x + wx * s, y + wy * s, 2.5 * s, 2.5 * s, fill=col)
    return o + rect(x + 8.6 * s, y + 14.4 * s, 2.8 * s, 5.6 * s, fill=col)


_EL = dict(Fp1=(-.25, -.80), Fp2=(.25, -.80), F7=(-.70, -.45), F3=(-.36, -.42), Fz=(0, -.40), F4=(.36, -.42), F8=(.70, -.45), T3=(-.84, 0), C3=(-.42, 0), Cz=(0, 0),
           C4=(.42, 0), T4=(.84, 0), T5=(-.70, .45), P3=(-.36, .42), Pz=(0, .40), P4=(.36, .42), T6=(.70, .45), O1=(-.25, .80), O2=(.25, .80))
_CHAINS = [("Fp1", "F7", "T3", "T5", "O1"), ("Fp1", "F3", "C3", "P3", "O1"), ("Fp2", "F4", "C4", "P4", "O2"), ("Fp2", "F8", "T4", "T6", "O2")]


def head_top(cx, cy, r, col=INK2, el=BLUE, chain=BLUE_S):
    """Scalp seen from above with the 10-20 electrodes and the four longitudinal chains (16 bipolar derivations)."""
    o = path("M%s,%s L%s,%s L%s,%s" % (n(cx - .15 * r), n(cy - .985 * r), n(cx), n(cy - 1.17 * r), n(cx + .15 * r), n(cy - .985 * r)), stroke=col, sw=0.7)
    for sgn in (-1, 1):
        o += path("M%s,%s q%s,%s 0,%s" % (n(cx + sgn * .99 * r), n(cy - .17 * r), n(sgn * .15 * r), n(.17 * r), n(.34 * r)), stroke=col, sw=0.7)
    o += circle(cx, cy, r, WHITE, col, 0.7)
    for ch in _CHAINS:
        o += poly([(cx + _EL[k][0] * r, cy + _EL[k][1] * r) for k in ch], stroke=chain, sw=0.6, close=False)
    for k, (a, b) in _EL.items(): o += circle(cx + a * r, cy + b * r, max(0.75, r * 0.065), el)
    return o


def wave(kind, m=150, seed=0):
    """A ten-second trace with the look of one EEG pattern (illustration only, not data)."""
    g = np.random.default_rng(seed); t = np.linspace(0, 10, m)
    base = sum(a * np.sin(2 * np.pi * (f + g.random() * 0.4) * t + g.random() * 6.3) for a, f in ((0.20, 0.9), (0.13, 2.4), (0.08, 5.8), (0.05, 9.5)))
    if kind == "sz": y = (0.25 + 0.075 * t) * np.sin(2 * np.pi * (1.4 * t + 0.11 * t ** 2)) + 0.35 * base
    elif kind in ("lpd", "gpd", "spsw"):
        per = 1.15 if kind != "spsw" else 3.3; w = 0.07; y = 0.55 * base
        for tk in np.arange(0.5 + g.random() * 0.4, 10, per): y = y - 2.2 * ((t - tk) / w) * np.exp(-((t - tk) / w) ** 2) * 0.55 + 0.25 * np.exp(-((t - tk - 0.22) / 0.16) ** 2)
    elif kind in ("lrda", "grda"): y = 0.8 * np.sin(2 * np.pi * 1.55 * t + g.random() * 6) * (0.82 + 0.18 * np.sin(0.8 * t)) + 0.3 * base
    else: y = 1.7 * base
    return y / np.abs(y).max()


def eeg(x, y, w, h, kinds, col=INK, sw=0.45, seed=1):
    out = ""
    for i, k in enumerate(kinds):
        v = wave(k, seed=seed + 7 * i); cy = y + h * (i + 0.5) / len(kinds); amp = 0.44 * h / len(kinds)
        out += poly([(x + w * j / (len(v) - 1), cy - amp * a) for j, a in enumerate(v)], stroke=col, sw=sw, close=False)
    return out


def ticks(xs, y0, y1, col, sw=0.6):
    """Many short vertical strokes as one compound path."""
    return path(" ".join("M%s,%s V%s" % (n(x), n(y0), n(y1)) for x in xs), stroke=col, sw=sw, cap="butt") if len(xs) else ""


def raster(x, y, w, h, rows=8, cols=34, p=0.2, seed=3, on=BLUE, off=RED):
    """Event raster: even rows carry ON events, odd rows OFF events."""
    g = np.random.default_rng(seed); out = ""; rh = h / rows
    for r in range(rows):
        xs = [x + w * (c + 0.5) / cols for c in range(cols) if g.random() < p]
        out += ticks(xs, y + r * rh + 0.9, y + (r + 1) * rh - 0.9, on if r % 2 == 0 else off)
    return out


def reservoir(x, y, w, h, nx=7, ny=4, seed=5, r=3.0, active=0.3):
    """Sparse random network: pale nodes are silent, blue nodes fire."""
    g = np.random.default_rng(seed); P = []
    for j in range(ny):
        for i in range(nx):
            P.append((x + w * (i + 0.5 + (g.random() - 0.5) * 0.55) / nx, y + h * (j + 0.5 + (g.random() - 0.5) * 0.55) / ny))
    edges = set()
    for a, (xa, ya) in enumerate(P):
        d = sorted(range(len(P)), key=lambda b: (P[b][0] - xa) ** 2 + (P[b][1] - ya) ** 2)[1:6]
        for b in g.choice(d, 2, replace=False): edges.add((min(a, int(b)), max(a, int(b))))
    out = path(" ".join("M%s,%s L%s,%s" % (n(P[a][0]), n(P[a][1]), n(P[b][0]), n(P[b][1])) for a, b in sorted(edges)), stroke=GREY_M, sw=0.4)
    on = g.random(len(P)) < active
    return out + "".join(circle(px, py, r, BLUE if on[i] else RED_L, WHITE, 0.5) for i, (px, py) in enumerate(P))


def matrix(x, y, rows, cols, cell=5.0, seed=1, tints=(BLUE_XL, BLUE_L, BLUE_S, BLUE_M, BLUE), sym=False, gap=0.5, strong=None):
    """Grid of flat tinted cells standing for a matrix of sums."""
    g = np.random.default_rng(seed); v = g.integers(0, len(tints) - 1, (rows, cols))
    if sym:
        v = np.minimum(v, v.T)
        for i in range(min(rows, cols)): v[i, i] = len(tints) - 1
    if strong is not None:
        for (i, j) in strong: v[i, j] = len(tints) - 1
    return "".join(rect(x + j * cell, y + i * cell, cell - gap, cell - gap, fill=tints[int(v[i, j])]) for i in range(rows) for j in range(cols))


def strip(x, y, values, cell=6.0, tints=(BLUE_XL, BLUE_L, BLUE_S, BLUE_M, BLUE), vertical=True, gap=0.5, thick=7.0):
    out = ""
    for i, v in enumerate(values):
        out += rect(x, y + i * cell, thick, cell - gap, fill=tints[v]) if vertical else rect(x + i * cell, y, cell - gap, thick, fill=tints[v])
    return out


def stacked(x, y, w, h, shares, cols):
    out, c = "", x
    for s, col in zip(shares, cols):
        out += rect(c, y, w * s, h, fill=col); c += w * s
    return out


def snowflake(cx, cy, r=4.0, col=BLUE, sw=0.6):
    """Six-armed flake: the mark used for weights that are frozen."""
    d = ""
    for k in range(6):
        a = math.radians(60 * k + 30); c, s = math.cos(a), math.sin(a)
        d += "M%s,%s L%s,%s " % (n(cx), n(cy), n(cx + r * c), n(cy + r * s))
        bx, by = cx + 0.58 * r * c, cy + 0.58 * r * s
        for da in (-0.9, 0.9):
            d += "M%s,%s L%s,%s " % (n(bx), n(by), n(bx + 0.34 * r * math.cos(a + da)), n(by + 0.34 * r * math.sin(a + da)))
    return path(d.strip(), stroke=col, sw=sw)


def calendar(x, y, s=1.0, col=INK2):
    o = rect(x, y + 2 * s, 14 * s, 12 * s, fill=WHITE, stroke=col, sw=0.6, rx=1.2 * s) + rect(x, y + 2 * s, 14 * s, 3.6 * s, fill=col, rx=1.2 * s)
    o += line(x + 3.6 * s, y, x + 3.6 * s, y + 3.4 * s, col, 0.8) + line(x + 10.4 * s, y, x + 10.4 * s, y + 3.4 * s, col, 0.8)
    for i in range(3):
        for j in range(2): o += rect(x + (2.4 + 3.7 * i) * s, y + (7.3 + 3.1 * j) * s, 1.9 * s, 1.7 * s, fill=RED if (i, j) == (1, 1) else GREY_M)
    return o


def spectrum(x, y, w, h, seed=4, col=INK, k=22):
    """Stick mass spectrum with axes."""
    g = np.random.default_rng(seed); xs = np.sort(g.random(k)) * 0.92 + 0.04; hs = g.random(k) ** 2.2
    hs[g.integers(0, k, 4)] = 0.6 + 0.4 * g.random(4)
    d = " ".join("M%s,%s V%s" % (n(x + w * a), n(y + h), n(y + h - (h - 2) * b)) for a, b in zip(xs, hs))
    return path(d, stroke=col, sw=0.6, cap="butt") + poly([(x, y), (x, y + h), (x + w, y + h)], stroke=INK2, sw=0.6, close=False, join="miter")


def bars(x, y, w, h, values, cols, gap=0.25):
    """Small bar chart on a base line; values in 0..1."""
    k = len(values); bw = w / k; out = ""
    for i, (v, c) in enumerate(zip(values, cols if isinstance(cols, (list, tuple)) else [cols] * k)):
        out += rect(x + i * bw + bw * gap / 2, y + h * (1 - v), bw * (1 - gap), h * v, fill=c)
    return out + line(x - 1, y + h, x + w + 1, y + h, INK2, 0.6)


def window_stack(x, y, w=22, h=15, k=3, off=2.6):
    """A chunk: a few overlapping windows with a trace on the front one."""
    out = "".join(rect(x + (k - 1 - i) * off, y + i * off, w, h, fill=WHITE if i == k - 1 else GREY_XL, stroke=INK2, sw=0.5, rx=1) for i in range(k))
    return out + eeg(x + 2, y + (k - 1) * off + 2, w - 4, h - 4, ["lpd"], col=INK, sw=0.4, seed=11)


def tick_mark(x, y, s=1.0, col=BLUE):
    return path("M%s,%s l%s,%s l%s,%s" % (n(x), n(y), n(1.9 * s), n(2.1 * s), n(3.6 * s), n(-4.6 * s)), stroke=col, sw=0.9)


def marker(x, y, shape, col, r=2.3):
    """Plot markers that match the ones used in the data figures."""
    if shape == "o": return circle(x, y, r, col)
    if shape == "s": return rect(x - r * .9, y - r * .9, 1.8 * r, 1.8 * r, fill=col)
    if shape == "^": return poly([(x, y - r * 1.1), (x - r * 1.05, y + r * .85), (x + r * 1.05, y + r * .85)], fill=col)
    if shape == "v": return poly([(x, y + r * 1.1), (x - r * 1.05, y - r * .85), (x + r * 1.05, y - r * .85)], fill=col)
    if shape == "D": return poly([(x, y - r * 1.2), (x + r * 1.2, y), (x, y + r * 1.2), (x - r * 1.2, y)], fill=col)
    return path("M%s,%s l%s,%s M%s,%s l%s,%s" % (n(x - r), n(y - r), n(2 * r), n(2 * r), n(x - r), n(y + r), n(2 * r), n(-2 * r)), stroke=col, sw=1.1, cap="butt")


def tags(x, y, items, maxw, size=5.5, gap=3.0, rowh=10.0, pad=3.2):
    """Rounded labels flowed into rows. items: (text, fill, text colour, italic)."""
    out, cx, cy = "", x, y
    for s, fill, col, it in items:
        w = tw(s, size, italic=it) + 2 * pad
        if cx + w > x + maxw + 0.1 and cx > x: cx, cy = x, cy + rowh
        out += rect(cx, cy, w, size + 2.6, fill=fill, rx=(size + 2.6) / 2) + text(cx + w / 2, cy + size + 0.15, s, size, anchor="middle", fill=col, italic=it, box=(cx, cx + w))
        cx += w + gap
    return out


# ---------------------------------------------------------------------------------------------------- biological icons
def ring_sector(cx, cy, r0, r1, a0, a1, fill, stroke=WHITE, sw=0.6):
    """Part of a ring between the radii r0 and r1 and the angles a0 and a1 (degrees, clockwise from the top)."""
    pt = lambda r, a: (cx + r * math.sin(math.radians(a)), cy - r * math.cos(math.radians(a))); big = 1 if (a1 - a0) > 180 else 0
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = pt(r1, a0), pt(r1, a1), pt(r0, a1), pt(r0, a0)
    d = "M%s,%s A%s,%s 0 %d 1 %s,%s L%s,%s A%s,%s 0 %d 0 %s,%s Z" % (n(x1), n(y1), n(r1), n(r1), big, n(x2), n(y2), n(x3), n(y3), n(r0), n(r0), big, n(x4), n(y4))
    return path(d, fill=fill, stroke=stroke, sw=sw)


def vtext(x, y, s, size=6.2, fill=WHITE, bold=True):
    """Text read from bottom to top, centred on (x, y)."""
    return ('<text transform="rotate(-90 %s %s)" x="%s" y="%s" text-anchor="middle" font-family="%s" font-size="%s"%s fill="%s">%s</text>\n'
            % (n(x), n(y), n(x), n(y + size * 0.35), FONT, n(size), ' font-weight="bold"' if bold else "", fill, esc(s)))


def neuron(x, y, s=1.0, col=RED_M, axon=12.0, soma=None):
    """Pyramidal neuron: apical and basal dendrites, a triangular cell body at (x, y) and an axon that ends in a bouton."""
    d = []
    L = lambda a, b, c, e: d.append("M%s,%s L%s,%s" % (n(x + a * s), n(y + b * s), n(x + c * s), n(y + e * s)))
    L(0, -4, 0, -15); L(0, -9, -4.5, -14); L(0, -9, 4.5, -14); L(0, -15, -3, -19.5); L(0, -15, 3, -19.5); L(-4.5, -14, -7, -15.5); L(4.5, -14, 7, -15.5)
    L(-3.5, 3, -9, 7); L(3.5, 3, 9, 7); L(-9, 7, -11, 10); L(-9, 7, -12, 6); L(9, 7, 11, 10)
    out = path(" ".join(d), stroke=col, sw=0.7)
    if axon: out += path("M%s,%s L%s,%s L%s,%s" % (n(x), n(y + 4 * s), n(x), n(y + 8 * s), n(x + axon * s), n(y + 8 * s)), stroke=col, sw=0.7) + circle(x + axon * s, y + 8 * s, 1.3 * s, col)
    return out + poly([(x, y - 5 * s), (x + 4.6 * s, y + 4 * s), (x - 4.6 * s, y + 4 * s)], fill=soma or col, stroke=col, sw=0.5)


def spikes_trace(x, y, w, h, col=INK, sw=0.6):
    """Two action potentials on a resting line."""
    pts = [(0, .72), (.16, .72), (.22, .66), (.28, 0), (.34, .96), (.42, .70), (.58, .72), (.64, .66), (.70, 0), (.76, .96), (.84, .70), (1, .72)]
    return poly([(x + w * a, y + h * b) for a, b in pts], stroke=col, sw=sw, close=False)


def brain(x, y, w, fill=RED_L, col=RED_M, spot=None):
    """Brain seen from the side, facing left, about 0.84 w high. spot = (cx, cy, colour) marks a region (units of w/100)."""
    s = w / 100.0; sw = n(0.6 / s); a = 'fill="%s" stroke="%s" stroke-width="%s" stroke-linejoin="round" stroke-linecap="round"' % (fill, col, sw)
    g = '<g transform="translate(%s,%s) scale(%s)">\n' % (n(x), n(y), ("%.4f" % s))
    g += '<path d="M60,63 C62,70 64,76 68,84 L75,82 C71,75 70,68 70,62 Z" %s/>\n<ellipse cx="80" cy="64" rx="11.5" ry="8" %s/>\n' % (a, a)
    g += '<path d="M70,62 C76,59 84,59 90,62 M70,66 C76,63.5 84,63.5 90.5,66.5 M72,69.5 C77,67.5 83,67.5 88.5,70" fill="none" stroke="%s" stroke-width="%s"/>\n' % (col, sw)
    g += '<path d="M10,46 C8,30 22,12 45,9 C68,6 90,20 92,38 C93,50 86,58 76,58 C70,66 56,68 48,62 C40,66 28,64 24,58 C14,58 10,52 10,46 Z" %s/>\n' % a
    if spot: g += '<ellipse cx="%s" cy="%s" rx="8" ry="5.5" fill="%s"/>\n' % (n(spot[0]), n(spot[1]), spot[2])
    g += ('<path d="M47,11 C44,22 50,30 45,42 M22,52 C34,44 50,46 62,42 M26,22 C32,26 30,34 36,38 M66,14 C64,24 72,30 70,40 M80,26 C76,34 82,42 78,50 M30,58 C38,54 46,58 52,56 M16,36 C22,38 24,44 20,48" '
          'fill="none" stroke="%s" stroke-width="%s" stroke-linecap="round"/>\n' % (col, sw))
    return g + "</g>\n"


def synapse(x, y, s=1.0):
    """Chemical synapse, 40 s wide and high: terminal with vesicles above, cleft, receiving spine with receptors below."""
    sw = n(0.6 / s); g = '<g transform="translate(%s,%s) scale(%s)">\n' % (n(x), n(y), ("%.4f" % s))
    g += '<rect x="17" y="0" width="6" height="9" fill="%s" stroke="%s" stroke-width="%s"/>\n' % (GOLD_L, GOLD, sw)
    g += '<path d="M17,8 C8,8 4,17 9,22 L31,22 C36,17 32,8 23,8 Z" fill="%s" stroke="%s" stroke-width="%s" stroke-linejoin="round"/>\n' % (GOLD_L, GOLD, sw)
    for cx, cy in ((14, 14), (20, 12.5), (26, 14), (17, 18), (23, 18)): g += '<circle cx="%s" cy="%s" r="1.7" fill="%s"/>\n' % (cx, cy, GOLD)
    for cx in (13, 20, 27): g += '<circle cx="%s" cy="25.3" r="0.9" fill="%s"/>\n' % (cx, GOLD)
    g += '<path d="M7,29 L33,29 C33,35 27,40 20,40 C13,40 7,35 7,29 Z" fill="%s" stroke="%s" stroke-width="%s" stroke-linejoin="round"/>\n' % (RED_L, RED_M, sw)
    for rx in (11, 18.5, 26): g += '<rect x="%s" y="27.4" width="3" height="3" fill="%s"/>\n' % (rx, RED_M)
    return g + "</g>\n"


def microcircuit(x, y, s=0.9):
    """Five pyramidal neurons in two rows, each axon reaching the next cell; two of them are drawn as firing (blue)."""
    P = [(x + 14, y + 24), (x + 39, y + 50), (x + 64, y + 24), (x + 89, y + 50), (x + 114, y + 24)]; out = ""
    for i in range(len(P) - 1):
        (px, py), (qx, qy) = P[i], P[i + 1]; ax, ay = px + 12 * s, py + 8 * s
        if i % 2 == 0: d = "M%s,%s C%s,%s %s,%s %s,%s" % (n(ax), n(ay), n(ax + 9), n(ay), n(qx), n(qy - 30), n(qx), n(qy - 19.5 * s))
        else: d = "M%s,%s C%s,%s %s,%s %s,%s" % (n(ax), n(ay), n(ax + 9), n(ay), n(qx - 16), n(qy + 16), n(qx - 9 * s), n(qy + 7 * s))
        out += path(d, stroke=GREY, sw=0.6)
    return out + "".join(neuron(px, py, s, BLUE if i in (1, 3) else RED_M, axon=12.0 if i < len(P) - 1 else 0) for i, (px, py) in enumerate(P))


# ---------------------------------------------------------------------------------------------------- panels and files
class Panel:
    """A lettered panel in a dashed frame whose title sits in the top edge."""

    def __init__(self, letter, title, x, y, w, h):
        self.letter, self.title, self.x, self.y, self.w, self.h = letter, title, x, y, w, h; self.body = []
        _ctx["name"], _ctx["w"] = "panel " + letter, w - 10

    def add(self, *frags):
        self.body.extend(frags); return self

    def svg(self):
        fx, t = self.x + 10, tw(self.title, 7)
        frame = rect(fx, self.y, self.w - 10, self.h, stroke=BLUE, sw=0.6, rx=4, dash="2.4 1.8") + rect(fx + 8, self.y - 4, t + 8, 8, fill=WHITE)
        old = dict(_ctx); _ctx["name"], _ctx["w"] = "figure", 1e9
        head = text(self.x, self.y + 2.9, self.letter, 8, bold=True, box=(-1, 1e9)) + text(fx + 12, self.y + 2.5, self.title, 7, fill=BLUE)
        _ctx.update(old)
        return group("panel_" + self.letter, group("frame_" + self.letter, frame + head) + group("content_" + self.letter, "".join(self.body), fx, self.y))


def document(width_mm, height_pt, panels, title):
    wpt = width_mm * 72 / 25.4
    head = ('<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="%smm" height="%smm" viewBox="0 0 %s %s">\n<title>%s</title>\n'
            % (n(width_mm), n(height_pt * 25.4 / 72), n(wpt), n(height_pt), esc(title)))
    return head + rect(0, 0, wpt, height_pt, fill=WHITE) + "".join(p.svg() for p in panels) + "</svg>\n"


def report():
    """Print every text that leaves its allowed span or is smaller than 5 pt; returns the number of problems."""
    bad = 0
    for name, s, x0, x1, lo, hi, size in CHECK:
        if x0 < lo - 0.05 or x1 > hi + 0.05 or size < 5:
            bad += 1; print("  ! %s: '%s' spans %.1f-%.1f, allowed %.1f-%.1f, %.1f pt" % (name, s[:40], x0, x1, lo, hi, size))
    return bad
