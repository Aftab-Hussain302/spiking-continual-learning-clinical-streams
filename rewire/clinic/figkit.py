"""figkit: every data figure of the paper in one visual style, written as PNG and EPS (PDF on request).

Style (after the multi-panel figures of recent Nature Machine Intelligence articles): red-blue colour language with
"this work" in blue, bars that carry their values, a thin red line at the level of this work with the gap to the
strongest gradient-trained learner marked, no grid, left and bottom axes only, square legend swatches, bold
lower-case panel letters. Journal artwork rules applied: 180 mm wide, sans-serif 5-7 pt, RGB, text kept as text.

EPS has no transparency, so nothing here uses alpha: lighter shades are mixed with white by tint().

Lettering: a label that names a point or a line is put where it is clear of every line, marker and other label of its panel
(place_label), never on a line. save() checks every figure it writes (figcheck: text against text, lines, markers and the
edge of the page) and keeps what it finds in LAYOUT; layout_report() prints it. The check only reads the figure.
"""
import logging, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.text as mtext
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle

try: from . import paperkit as pk, figcheck
except ImportError: import paperkit as pk, figcheck

MM = 1 / 25.4
INK, INK2, RULE = "#1a1a1a", "#555555", "#b8b8b8"
BLUE, RED, NAVY = "#2166ac", "#b2182b", "#0b3c6d"
FAMILIES, STREAMS, STRESSORS = pk.FAMILIES, pk.STREAMS, pk.STRESSORS
CLASS_COL = {"SZ": "#b2182b", "LPD": "#bfa01f", "GPD": "#4a9cc7", "LRDA": "#e3708a", "GRDA": "#2166ac", "Other": "#7a7a7a", "SPSW": "#0b3c6d"}
SEQ = ["#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2166ac", "#08306b"]
RDBU = LinearSegmentedColormap.from_list("rdbu", ["#b2182b", "#d6604d", "#f4a582", "#fddbc7", "#f7f7f7", "#d1e5f0", "#92c5de", "#4393c3", "#2166ac"])
FORMATS = ("png", "eps")
FONTS = ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "FreeSans", "DejaVu Sans"]
LAYOUT = {}                                                              # figure name -> what the lettering check found (empty list: nothing)
CHECK = True                                                             # set to False to write figures without the lettering check
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")


def _fonts():
    """Register the fonts shipped beside this file (Liberation Sans, which has the metrics of Arial), so that the lettering
    has the same widths on a machine without Arial as on the one the figures were laid out on."""
    from matplotlib import font_manager as fm
    if getattr(_fonts, "done", False): return
    _fonts.done = True; have = {f.fname for f in fm.fontManager.ttflist}
    for f in sorted(os.listdir(FONT_DIR)) if os.path.isdir(FONT_DIR) else []:
        if f.lower().endswith((".ttf", ".otf")) and os.path.join(FONT_DIR, f) not in have:
            try: fm.fontManager.addfont(os.path.join(FONT_DIR, f))
            except Exception: pass


# ---------------------------------------------------------------------------------------------------- style helpers
def style():
    _fonts()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONTS, "font.size": 6.0, "axes.titlesize": 6.5, "axes.labelsize": 6.2,
                         "xtick.labelsize": 5.6, "ytick.labelsize": 5.6, "legend.fontsize": 5.6, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                         "ytick.major.width": 0.5, "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
                         "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "lines.linewidth": 1.0, "lines.markersize": 3.2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": INK, "axes.facecolor": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "legend.frameon": False, "savefig.dpi": 300,
                         "figure.dpi": 150, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titleweight": "normal", "axes.titlepad": 3.5, "axes.labelpad": 2.5,
                         "hatch.linewidth": 0.4, "axes.unicode_minus": True})


def font_in_use():
    from matplotlib import font_manager as fm
    style(); return fm.get_font(fm.findfont(fm.FontProperties(family=["sans-serif"]))).family_name


def tint(c, a):
    """Colour c mixed with white; a = 1 keeps it, a = 0 gives white (the opaque stand-in for transparency)."""
    r, g, b = to_rgb(c); return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def on(c):
    """Ink that reads on a fill of colour c."""
    r, g, b = to_rgb(c); return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else INK


def new_fig(h_mm, w_mm=180, extra=0):
    """A figure of the given size. With `extra` millimetres it is made that much taller for added panels below; the panels
    laid out for the base height keep their size (place them with _gs) and the added ones use _low."""
    style(); fig = plt.figure(figsize=(w_mm * MM, (h_mm + extra) * MM)); fig._base = h_mm / float(h_mm + extra); return fig


def _gs(fig, *a, top, bottom, **kw):
    k = getattr(fig, "_base", 1.0); return fig.add_gridspec(*a, top=1 - (1 - top) * k, bottom=1 - (1 - bottom) * k, **kw)


def _low(fig, *a, top, bottom, **kw):
    """A grid in the added lower part of a figure; top and bottom are fractions of that part (1 is its upper edge)."""
    k = 1 - getattr(fig, "_base", 1.0); return fig.add_gridspec(*a, top=k * top, bottom=k * bottom, **kw)


def streams_of(S): return [x for x in (S.get("streams") or "ABC") if x in pk.reported(S)]


def _absent(ax, text):
    ax.axis("off"); ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=5.6, color=INK2)


def letter(ax, s, dx=-22, dy=4):
    ax._panel = s
    ax._letter = ax.annotate(s, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points", fontsize=8, fontweight="bold", ha="left", va="bottom", annotation_clip=False)


def swatches(where, cols, labels, **kw):
    h = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="none") for c in cols]
    opt = dict(handlelength=0.8, handleheight=0.8, handletextpad=0.45, columnspacing=1.3, labelspacing=0.3, borderaxespad=0.2); opt.update(kw)
    return where.legend(h, labels, **opt)


def _obstacles(ax, px, strokes=False, markers=False):
    """Points along every line and around every marker of a panel, in pixels: what a label must stay clear of. With
    `strokes`, the points along the lines alone, one array for each segment (what must not run between a point and its
    label); with `markers`, the centres of the markers alone."""
    pts = []; only = []; centres = []
    for ln in ax.lines:
        d = ln.get_transform().transform(np.asarray(ln.get_xydata(), float)); d = d[np.isfinite(d).all(1)]
        if not len(d): continue
        if ln.get_linestyle() not in ("None", "none", " ", ""):
            for a, b in zip(d[:-1], d[1:]):
                k = max(2, int(np.hypot(*(b - a)) / (1.2 * px)) + 1); pts.append(a + (b - a) * np.linspace(0, 1, k)[:, None]); only.append(pts[-1])
        if ln.get_marker() not in ("None", "none", " ", "", None):
            rad = 0.5 * ln.get_markersize() * px; ang = np.linspace(0, 2 * np.pi, 12, endpoint=False); ring = np.c_[np.cos(ang), np.sin(ang)] * rad
            pts.append((d[:, None, :] + ring[None, :, :]).reshape(-1, 2)); pts.append(d); centres.append(d)
    if strokes: return only
    if markers: return np.concatenate(centres) if centres else np.zeros((0, 2))
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def place_label(ax, text, xy, taken=None, radii=(5.5, 8.0, 11.0, 15.0), clear=2.0, apart=2.5, leader=True, **kw):
    """Write `text` beside the data point xy, at the nearest place that lies inside the panel and is at least `clear` points
    away from every line, marker and label placed before (`taken`, a list this call extends). At each distance of `radii`
    (points), the nearest first, twenty places are tried: beside the point, above and below it (centred, and with a quarter
    of the label over the point), and with a corner of the label towards the point in twelve directions. If no place is
    that clear, the clearest one is taken. Two things make a place count as less clear than it measures: a line that runs
    between the point and the place (a reference line just above the point; `apart` points), and another marker that lies
    nearer to the place than the point itself (one point less), so that the name stays on the side of its point and reads
    as its name when there is room. A label that still ends up more than 8.5 points away, or nearer to another marker than
    to its own, is joined to its point by a thin line (`leader`). Call it when everything else of the panel is drawn and
    its limits are set."""
    fig = ax.figure; fig.canvas.draw(); r = fig.canvas.get_renderer(); px = fig.dpi / 72.0; kw.setdefault("fontsize", 5.4)
    t = ax.annotate(text, xy, xytext=(0, 0), textcoords="offset points", ha="center", va="center", annotation_clip=False, **kw)
    e = t.get_window_extent(r); w, h = e.width / 2.0, e.height / 2.0; p = ax.transData.transform(xy); box = ax.get_window_extent(); P = _obstacles(ax, px); taken = taken if taken is not None else []
    L = [q for q in _obstacles(ax, px, strokes=True) if np.hypot(q[:, 0] - p[0], q[:, 1] - p[1]).min() > 1.0 * px]; L = np.concatenate(L) if L else np.zeros((0, 2))   # every stroke but the curve the point itself lies on
    M = _obstacles(ax, px, markers=True); M = M[np.hypot(M[:, 0] - p[0], M[:, 1] - p[1]) > 2.5 * px] if len(M) else M                                                  # the other markers of the panel
    def gaps(cx, cy):
        """How far the label at this place is from its own point, and from the nearest other marker (pixels)."""
        x0, x1, y0, y1 = cx - w, cx + w, cy - h, cy + h; q = np.array([min(max(p[0], x0), x1), min(max(p[1], y0), y1)])
        other = float(np.hypot(np.maximum(np.maximum(x0 - M[:, 0], 0), M[:, 0] - x1), np.maximum(np.maximum(y0 - M[:, 1], 0), M[:, 1] - y1)).min()) if len(M) else 1e9
        return q, float(np.hypot(*(q - p))), other
    def score(cx, cy):
        x0, x1, y0, y1 = cx - w, cx + w, cy - h, cy + h
        if x0 < box.x0 + 1.5 * px or x1 > box.x1 - 1.5 * px or y0 < box.y0 + 1.5 * px or y1 > box.y1 - 1.5 * px: return -1.0
        d = np.hypot(np.maximum(np.maximum(x0 - P[:, 0], 0), P[:, 0] - x1), np.maximum(np.maximum(y0 - P[:, 1], 0), P[:, 1] - y1)).min() if len(P) else 1e9
        for a0, b0, a1, b1 in taken: d = min(d, float(np.hypot(max(a0 - x1, 0, x0 - a1), max(b0 - y1, 0, y0 - b1))))
        q, own, other = gaps(cx, cy)
        if len(L) and own > 0:                                                   # does a stroke run between the point and this place?
            v = q - p; u = np.clip(((L - p) @ v) / float(v @ v), 0.0, 1.0)
            if float(np.hypot(*(L - (p + u[:, None] * v)).T).min()) < 0.9 * px: d = d - apart * px
        if other < own: d = d - 1.0 * px                                         # it would read as the name of another marker
        return float(d) / px
    def places(rad):
        out = []
        for i in (0, 15, 1, 14, 2, 13, 3, 12, 4, 11, 5, 10, 6, 9, 7, 8):         # to the right first, then right below and above, the left side last
            a = 2 * np.pi * i / 16.0; c, s_ = np.cos(a), np.sin(a); ax_, ay_ = p[0] + rad * c, p[1] + rad * s_
            if i in (0, 8): out.append((ax_ + (w if i == 0 else -w), ay_))
            elif i in (4, 12): out.append((ax_, ay_ + (h if i == 4 else -h)))
            else: out.append((ax_ + (w if c > 0 else -w), ay_ + (h if s_ > 0 else -h)))
        return out + [(p[0] + sx * w, p[1] + sy * (rad + h)) for sy in (-1, 1) for sx in (0.5, -0.5)]
    best = (-2.0, 0.0, 0.0)
    for rad in radii:
        here = (-2.0, 0.0, 0.0)
        for cx, cy in places(rad * px):
            sc = score(cx, cy)
            if sc > here[0] + 0.25: here = (sc, cx, cy)
        if here[0] > best[0]: best = here
        if here[0] >= clear: best = here; break
    if best[0] < 0: best = (0.0, p[0] + (5.5 * px + w), p[1])                    # no place inside the panel: to the right of the point
    t.xyann = ((best[1] - p[0]) / px, (best[2] - p[1]) / px); taken.append((best[1] - w, best[2] - h, best[1] + w, best[2] + h)); q, own, other = gaps(best[1], best[2])
    if leader and own > 3.5 * px and (own > 8.5 * px or other < own):            # tie the name to its point
        v = (q - p) / own; a, b = p + v * 2.4 * px, q - v * 0.9 * px
        if float((b - a) @ v) > 1.2 * px:
            inv = ax.transData.inverted(); (xa, ya), (xb, yb) = inv.transform(a), inv.transform(b)
            ax.plot([xa, xb], [ya, yb], color=kw.get("color", INK2), linewidth=0.4, solid_capstyle="butt", scalex=False, scaley=False, zorder=2.5)
    return t


def line_key(ax, text, row=0, color=INK2, ls=(0, (3, 2)), size=5.2):
    """A short sample of a reference line and its name, in the top right corner of a panel on text row `row` (0 is the first).
    Used where a name written on the line itself would meet bars or their values for some results."""
    t = ax.annotate(text, (0.985, 0.99), xycoords="axes fraction", xytext=(0, -row * (size + 2.0)), textcoords="offset points", ha="right", va="top", fontsize=size, color=color)
    fig = ax.figure; fig.canvas.draw(); e = t.get_window_extent(fig.canvas.get_renderer()); px = fig.dpi / 72.0; inv = ax.transAxes.inverted(); ym = (e.y0 + e.y1) / 2.0
    (x0, y), (x1, _) = inv.transform((e.x0 - 12.5 * px, ym)), inv.transform((e.x0 - 2.5 * px, ym))
    ax.plot([x0, x1], [y, y], transform=ax.transAxes, color=color, linestyle=ls, linewidth=0.6, clip_on=False); return t


def legend_below(ax, ncol=1, span=1.24, **kw):
    """A legend under a panel that stays on the page: with `ncol` columns if it is then no wider than `span` panel widths and
    inside the figure, otherwise with fewer columns (the names of the learners drawn, and so the width, depend on the results)."""
    fig = ax.figure; px = fig.dpi / 72.0; leg = None
    for k in range(max(1, ncol), 0, -1):
        if leg is not None: leg.remove()
        leg = ax.legend(ncol=k, **kw); fig.canvas.draw(); e = leg.get_window_extent(fig.canvas.get_renderer()); W = fig.bbox.width
        if e.width <= span * ax.get_window_extent().width and e.x0 >= 1.5 * px and e.x1 <= W - 1.5 * px: break
    e = leg.get_window_extent(fig.canvas.get_renderer()); W = fig.bbox.width; shift = max(0.0, 1.5 * px - e.x0) - max(0.0, e.x1 - (W - 1.5 * px))
    if shift:                                                              # one column and still over the edge: moved in by the overhang
        a = leg.get_bbox_to_anchor().transformed(ax.transAxes.inverted()); leg.set_bbox_to_anchor((a.x0 + shift / ax.get_window_extent().width, a.y0), transform=ax.transAxes)
    return leg


def settle_titles(fig, margin=2.0):
    """Keep the title of a panel on the page: a title wider than a panel at the edge of the figure is moved inwards."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); px = fig.dpi / 72.0; W = fig.bbox.width
    for ax in fig.axes:
        for t in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)):
            if t is None or not t.get_visible() or not t.get_text().strip(): continue
            b = t.get_window_extent(r); shift = min(0.0, W - margin * px - b.x1) or max(0.0, margin * px - b.x0)
            if shift and b.width < W - 2 * margin * px: w = ax.get_window_extent(r).width; x, y = t.get_position(); t.set_position((x + shift / w, y))


def settle_letters(fig):
    """Move a panel letter to the left where the label or the tick labels of its vertical axis reach it (a label longer than a
    short axis, or wide tick labels, depending on the values)."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); px = fig.dpi / 72.0; W, H = fig.bbox.width, fig.bbox.height
    letters = {id(getattr(a, "_letter", None)) for a in fig.axes}; others = []
    for o in fig.findobj(mtext.Text):                                      # every other piece of lettering of the figure
        if id(o) in letters or not o.get_visible() or not o.get_text().strip(): continue
        try: b = o.get_window_extent(r)
        except Exception: continue
        if b.width > 0 and b.height > 0: others.append((o, b))
    hit = lambda e, b, m: b.x0 - m < e.x1 and b.x1 + m > e.x0 and b.y0 - m < e.y1 and b.y1 + m > e.y0
    for ax in fig.axes:
        t = getattr(ax, "_letter", None)
        if t is None: continue
        e = t.get_window_extent(r); near = [ax.yaxis.label] + [l for l in ax.get_yticklabels() if l.get_visible() and l.get_text()]; left = up = 0.0
        for o in near:
            if not o.get_text().strip(): continue
            b = o.get_window_extent(r)
            if hit(e, b, 1.5 * px): left = max(left, e.x1 - (b.x0 - 1.5 * px)); up = max(up, (b.y1 + 1.5 * px) - e.y0)
        if not left > 0: continue
        free = lambda dx, dy: e.x0 - dx > 1.0 * px and e.y1 + dy < H - 1.0 * px and not any(hit(type(e).from_extents(e.x0 - dx, e.y0 + dy, e.x1 - dx, e.y1 + dy), b, 2.0 * px) for _, b in others)
        x, y = t.xyann                                                         # to the left when that is free; otherwise up, past the end of the label (a neighbouring title may reach as far as the letter)
        if free(left, 0.0): t.xyann = (x - left / px, y)
        elif free(0.0, up): t.xyann = (x, y + up / px)
        elif free(left, up): t.xyann = (x - left / px, y + up / px)
        else: t.xyann = (x - min(left, max(0.0, e.x0 - 1.0 * px)) / px, y)


def vbars(ax, xs, vals, cols, width=0.74, fmt="%.1f", size=5.0, inside=True, errs=None, rot=90):
    """Bars that carry their value: inside the top of the bar when it is tall enough, above it otherwise."""
    ax.bar(xs, vals, width, color=cols, linewidth=0, zorder=2); floor = 0.34 * max(vals)
    for i, (x, v, c) in enumerate(zip(xs, vals, cols)):
        if errs is not None:
            lo, hi = errs[i]; ax.plot([x, x], [lo, hi], color=INK, linewidth=0.6, zorder=3)
            ax.annotate(fmt % v, (x, hi), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom", rotation=rot, fontsize=size)
        elif inside and v > floor:
            ax.annotate(fmt % v, (x, v), xytext=(0, -2), textcoords="offset points", ha="center", va="top", rotation=rot, fontsize=size, color=on(c), zorder=4)
        else:
            ax.annotate(fmt % v, (x, v), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom", rotation=rot, fontsize=size)


def hbars(ax, vals, cols, labels, fmt="%.2f", size=5.2, height=0.68):
    ys = np.arange(len(vals)); ax.barh(ys, vals, height, color=cols, linewidth=0, zorder=2)
    for y, v in zip(ys, vals): ax.annotate(fmt % v, (v, y), xytext=(2 if v >= 0 else -2, 0), textcoords="offset points", ha="left" if v >= 0 else "right", va="center", fontsize=size)
    ax.set_yticks(ys); ax.set_yticklabels(labels); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)


def rot_labels(ax, labels, rot=55, size=5.2):
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=rot, ha="right", rotation_mode="anchor", fontsize=size); ax.tick_params(axis="x", length=0, pad=2)


def stamp(fig, on_):
    """Mark a figure that shows synthetic stand-in values (opaque, so that it survives in EPS)."""
    if not on_: return
    fig.text(0.5, 0.5, "PLACEHOLDER DATA", fontsize=40, color="#f6e9df", ha="center", va="center", rotation=22, fontweight="bold", zorder=-10)
    fig.text(0.995, 0.004, "Synthetic placeholder values: no experiment has been run", fontsize=5.2, color="#b04a00", ha="right", va="bottom")


class _Collect(logging.Handler):
    def __init__(self): super().__init__(level=logging.WARNING); self.msgs = []
    def emit(self, record): self.msgs.append(record.getMessage())


def save(fig, out, name, on_, formats=FORMATS):
    """Write the figure at its exact size in every requested format; returns the files written."""
    notes = []
    for step in (settle_titles, settle_letters):                             # a step that fails is reported with the figure, not passed over
        try: step(fig)
        except Exception as e: notes.append(dict(kind="check", text="%s could not run" % step.__name__, other="", where="", by="%s: %s" % (type(e).__name__, e)))
    if CHECK:
        try: LAYOUT[name] = notes + figcheck.check(fig)
        except Exception as e: LAYOUT[name] = notes + [dict(kind="check", text="the lettering check could not run", other="", where="", by="%s: %s" % (type(e).__name__, e))]
    stamp(fig, on_); os.makedirs(out, exist_ok=True); files = []; h = _Collect(); log = logging.getLogger("matplotlib.backends.backend_ps"); log.addHandler(h)
    for f in formats:
        p = os.path.join(out, name + "." + f); fig.savefig(p, format=f, **({"dpi": 300} if f == "png" else {})); files.append(p)
    log.removeHandler(h); plt.close(fig)
    for m in sorted(set(h.msgs)):                                           # what the PostScript writer had to say (transparency it had to drop, a font it could not embed): reported with the lettering
        print("  ! %s.eps: %s" % (name, m))
        if CHECK: LAYOUT.setdefault(name, []).append(dict(kind="eps", text=m, other="", where="the EPS file", by="message of the PostScript writer"))
    return files


def layout_report(names=None):
    """What the lettering check found in the figures written so far, as lines of text."""
    L = []
    for name in (names or sorted(LAYOUT)): L += figcheck.report(LAYOUT.get(name, []), name)
    n = sum(len(LAYOUT.get(k, [])) for k in (names or LAYOUT)); L.append("lettering check: %d figures, %d places to look at" % (len(names or LAYOUT), n)); return L


def check_eps(path):
    """Structural check of an EPS file: header, bounding box in mm, embedded TrueType fonts, no bitmap fonts."""
    with open(path, "rb") as f: s = f.read().decode("latin-1")
    head = s.splitlines()[:40]; bb = [l for l in head if l.startswith("%%HiResBoundingBox:")] or [l for l in head if l.startswith("%%BoundingBox:")]
    x0, y0, x1, y1 = [float(v) for v in bb[0].split()[1:5]] if bb else (0, 0, 0, 0)
    return dict(eps=s.startswith("%!PS-Adobe-3.0 EPSF-3.0"), width_mm=round((x1 - x0) * 25.4 / 72, 1), height_mm=round((y1 - y0) * 25.4 / 72, 1),
                type42=s.count("/FontType 42"), type3=s.count("/FontType 3"), kb=round(len(s) / 1024))


def fam_handles(S, keys):
    fams = [f for f in FAMILIES if any(pk.fam(S, k) == f for k in keys)]
    return [plt.Line2D([], [], color=FAMILIES[f][1], marker=FAMILIES[f][2], linestyle="none", markersize=3.8) for f in fams], [FAMILIES[f][0] for f in fams]


def name_of(S, k): return pk.lab(S, k) if k in S["learners"] else S["names"][k]
def col_of(S, k): return pk.col(S, k) if k in S["learners"] else FAMILIES["reference"][1]


# ---------------------------------------------------------------------------------------------------- main figures
def fig_transfer(S, out, ph, formats=FORMATS):
    """Fig. 3: do benchmark rankings carry over? a, ranks; b, rank agreement; c, rank change by family; d, accuracy per stream; e, accuracy against energy."""
    X = S.get("extras"); ST = streams_of(S); fig = new_fig(150, extra=66 if X else 0); A0 = pk.admitted(S); L = S["learners"]
    A = [k for k in A0 if isinstance(L[k].get("bench_acc"), (int, float)) and L[k]["bench_acc"] == L[k]["bench_acc"]]
    bench = pk.ranks([L[k]["bench_acc"] for k in A]); clin = pk.ranks([np.mean([pk.m(S, k, s, "ba") for s in ST]) for k in A])
    h, lab = fam_handles(S, A0); fig.legend(h, lab, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 0.999), handletextpad=0.2, columnspacing=1.6)
    g1 = _gs(fig, 1, 3, left=0.055, right=0.985, top=0.925, bottom=0.718, width_ratios=[1.45, 1, 1.1], wspace=0.5)
    g2 = _gs(fig, 1, len(ST), left=0.055, right=0.985, top=0.626, bottom=0.440, wspace=0.16)
    g3 = _gs(fig, 1, len(ST), left=0.055, right=0.985, top=0.236, bottom=0.066, wspace=0.16)     # the long learner names of panel d end above this row

    ax = fig.add_subplot(g1[0, 0]); letter(ax, "a")
    move = np.abs(bench - clin); show = set(np.argsort(-move)[:6]) | ({A.index("rewire")} if "rewire" in A else set())
    for i, k in enumerate(A):
        hot = i in show; c = pk.col(S, k)
        ax.plot([0, 1], [bench[i], clin[i]], color=c if hot else tint(c, 0.38), linewidth=1.0 if hot else 0.5, marker=pk.mk(S, k), markersize=3.2 if hot else 2.4, zorder=3 if hot else 2)
    used = {}
    for i in sorted(show, key=lambda i: clin[i]):   # direct labels, nudged apart
        y = clin[i]
        while any(abs(y - u) < 1.25 for u in used.values()): y += 0.3
        used[i] = y; ax.text(1.06, y, pk.lab(S, A[i]), va="center", fontsize=5.4)
    ax.set_xlim(-0.1, 1.85); ax.set_ylim(len(A) + 0.9, 0.1); ax.set_xticks([0, 1]); ax.set_xticklabels(["Six\nbenchmarks", {1: "One clinical\nstream", 2: "Two clinical\nstreams"}.get(len(ST), "Three clinical\nstreams")])
    ax.set_ylabel("Rank (1 is best)"); ax.set_yticks(sorted(set([1] + [v for v in (5, 10, 15) if v < len(A)] + [len(A)]))); ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)

    ax = fig.add_subplot(g1[0, 1]); letter(ax, "b", dx=-34)
    tk = ST + ["all"]; tn = [pk.sshort(S, k) for k in ST] + ["Pooled"]
    for i, (key, nm) in enumerate(zip(tk, tn)):
        e, lo, hi = S["tau"][key]; ax.plot([lo, hi], [i, i], color=INK, linewidth=0.7); ax.plot(e, i, "o", color=BLUE if key == "all" else INK, markersize=3.8)
    ax.plot([0.5, 0.5], [len(tk) - 0.4, -0.42], color=RED, linestyle=(0, (3, 2)), linewidth=0.6)                      # the line ends below its label
    ax.annotate("threshold set\nin advance", (0.5, -0.42), xytext=(0, 2.2), textcoords="offset points", fontsize=5.0, ha="center", va="bottom", color=RED, linespacing=1.05)
    ax.set_yticks(range(len(tk))); ax.set_yticklabels(tn); ax.set_ylim(len(tk) - 0.4, -1.25); ax.set_xlim(-0.2, 1.05); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Kendall's τ, benchmark rank against clinical rank"); fig.canvas.draw(); rr = fig.canvas.get_renderer(); xl = ax.transData.transform((0.5, 0))[0]; pad = 1.5 * fig.dpi / 72.0
    for i, key in enumerate(tk):                                           # each value at the upper end of its interval, or at the lower end where the threshold line would run through it
        e, lo, hi = S["tau"][key]; t = ax.annotate("%.2f" % e, (hi, i), xytext=(3, 0), textcoords="offset points", va="center", ha="left", fontsize=5.2); b = t.get_window_extent(rr)
        if b.x0 - pad < xl < b.x1 + pad:
            t.xy = (lo, i); t.xyann = (-3, 0); t.set_ha("right"); b = t.get_window_extent(rr)
            if b.x0 < ax.get_window_extent().x0 + 2 * pad:                    # no room at the lower end either: above the interval, to the right of the threshold line
                t.xy = (max(lo, 0.5), i); t.xyann = (2.5, 3.2); t.set_ha("left"); t.set_va("bottom")

    ax = fig.add_subplot(g1[0, 2]); letter(ax, "c", dx=-64)
    fams = [f for f in FAMILIES if any(pk.fam(S, k) == f for k in A)]; mean = {f: float(np.mean([bench[i] - clin[i] for i, k in enumerate(A) if pk.fam(S, k) == f])) for f in fams}
    order = sorted(fams, key=lambda f: -mean[f]); hbars(ax, [mean[f] for f in order], [FAMILIES[f][1] for f in order], [FAMILIES[f][0].replace(" (this work)", "").replace(" and ", "\nand ") for f in order], fmt="%+.1f")
    ax.axvline(0, color=INK, linewidth=0.5); lim = max(abs(v) for v in mean.values()) * 1.45 + 0.5; ax.set_xlim(-lim, lim); ax.set_xlabel("Mean change in rank, benchmarks to clinic\n(positive: ranks higher in the clinic)")

    for j, s in enumerate(ST):
        ax = fig.add_subplot(g2[0, j]); order = sorted(A0, key=lambda k: pk.m(S, k, s, "ba")); vals = [pk.m(S, k, s, "ba") for k in order]; joint = S["refs"]["joint"][s]
        if j == 0: letter(ax, "d"); ax.set_ylabel("Balanced accuracy (%)")
        ax.set_ylim(0, max(joint, max(vals)) * 1.32); vbars(ax, np.arange(len(order)), vals, [pk.col(S, k) for k in order])    # the band above the bars holds two lines of text
        ax.axhline(joint, color=INK2, linestyle=(0, (3, 2)), linewidth=0.6, zorder=1); rw = vals[order.index("rewire")] if "rewire" in order else None   # behind the bars, like the line of REWIRE
        line_key(ax, "joint training", row=1 if rw is not None else 0)
        if "rewire" in order:
            bg = pk.best_grad(S, s); ax.axhline(rw, color=RED, linewidth=0.6, zorder=1)
            ax.text(0.985, 0.99, "REWIRE against the best gradient-trained learner: %+.1f" % (rw - vals[order.index(bg)]), transform=ax.transAxes, ha="right", va="top", fontsize=5.2, color=RED)
        rot_labels(ax, [pk.lab(S, k) for k in order], rot=55 if len(ST) < 3 else 66, size=5.2 if len(ST) < 3 else 5.0); ax.set_xlim(-0.7, len(order) - 0.3); ax.set_title(pk.stitle(S, s))   # three panels: steeper, so that the names stay apart

    for j, s in enumerate(ST):
        ax = fig.add_subplot(g3[0, j])
        if j == 0: letter(ax, "e"); ax.set_ylabel("Balanced accuracy (%)")
        for k in A0: ax.plot(pk.m(S, k, s, "energy"), pk.m(S, k, s, "ba"), linestyle="none", color=pk.col(S, k), marker=pk.mk(S, k), markersize=3.6, markeredgecolor="white", markeredgewidth=0.4, zorder=3)
        ax.axhline(S["refs"]["joint"][s], color=INK2, linestyle=(0, (3, 2)), linewidth=0.6)
        ax.set_xscale("log"); ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g")); ax.xaxis.set_minor_formatter(mticker.NullFormatter()); ax.set_xlabel(pk.sname(S, s, True) + ": lifetime energy (mJ)")
        ax._panel = "e" if j == 0 else None
        if "rewire" in A0:                                                # the name of REWIRE: inside the panel, clear of every point and of the line of joint training
            lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.06 * (hi - lo)); place_label(ax, "REWIRE", (pk.m(S, "rewire", s, "energy"), pk.m(S, "rewire", s, "ba")), color=BLUE)
    if X: _more_fig3(fig, S, X, ST)
    return save(fig, out, "fig3_transfer", ph, formats)


def _pairs(ax, S, data, first, second, ylabel):
    """Two bars per learner: a light one for the first condition, a solid one for the second."""
    fam_of = lambda k: pk.fam(S, k) if k in S["learners"] else "reference"; lead = [k for k in data if k == "rewire"]
    data = {k: v for k, v in data.items() if all(isinstance(x, (int, float)) and x == x for x in v[:2])}       # a learner that ran only one of the two conditions is not drawn
    keys = lead + [k for f in FAMILIES for k in data if fam_of(k) == f and k not in lead]; xs = np.arange(len(keys)); cols = [col_of(S, k) for k in keys]; a = [data[k][0] for k in keys]; b = [data[k][1] for k in keys]
    ax.set_ylim(0, max(a + b) * 1.16); vbars(ax, xs - 0.2, a, [tint(c, 0.42) for c in cols], width=0.38); vbars(ax, xs + 0.2, b, cols, width=0.38)
    rot_labels(ax, [name_of(S, k) for k in keys], rot=35, size=5.4); ax.set_ylabel(ylabel); ax.set_xlim(-0.65, len(keys) - 0.35)
    swatches(ax, [tint(INK2, 0.42), INK2], [first, second], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)


def fig_stressors(S, out, ph, formats=FORMATS):
    """Fig. 4: what each clinical stressor costs. a, family by stressor; b, c, expert disagreement; d, patient leakage; e, natural prevalence."""
    X = S.get("extras"); fig = new_fig(118, extra=97 if X else 0); x = S["stressors"]; fams = [f for f in FAMILIES if f != "reference"]
    g1 = _gs(fig, 1, 3, left=0.125, right=0.985, top=0.915, bottom=0.60, width_ratios=[2.5, 1.2, 0.58], wspace=0.4)
    g2 = _gs(fig, 1, 2, left=0.055, right=0.985, top=0.44, bottom=0.165, width_ratios=[1.18, 1], wspace=0.2)

    ax = fig.add_subplot(g1[0, 0]); letter(ax, "a", dx=-62)
    Z = np.array([[x["matrix"][f][k] for f in fams] for k, _ in STRESSORS]); vmax = float(np.abs(Z).max())
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            c = RDBU(0.5 + 0.5 * Z[i, j] / vmax); ax.add_patch(Rectangle((j - 0.47, i - 0.46), 0.94, 0.92, facecolor=c, edgecolor="none"))
            ax.text(j, i, "%+.1f" % Z[i, j], ha="center", va="center", fontsize=5.8, color=on(c))
    ax.set_xlim(-0.5, len(fams) - 0.5); ax.set_ylim(len(STRESSORS) - 0.5, -0.5); ax.set_xticks(range(len(fams))); ax.xaxis.tick_top()
    ax.set_xticklabels([FAMILIES[f][0].replace(" and ", "\nand ").replace(" (this work)", "\n(this work)") for f in fams]); ax.set_yticks(range(len(STRESSORS))); ax.set_yticklabels([nm for _, nm in STRESSORS])
    ax.tick_params(length=0, pad=2); ax.tick_params(axis="x", labelsize=5.4)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel("Change in balanced accuracy with the stressor switched on (points)", labelpad=5)

    ax = fig.add_subplot(g1[0, 1]); letter(ax, "b", dx=-24); short = {"write": "Write-only", "rehearsal": "Rehearsal", "regular": "Regularization", "structure": "Structure", "analytic": "Analytic"}
    last = {}
    for f, pts in x["disagree_curve"].items():
        v, y = zip(*pts); ax.plot(v, y, color=FAMILIES[f][1], marker=FAMILIES[f][2], markersize=3.2); last[f] = y[-1]
    ax.set_xscale("log"); ax.set_xticks([10, 7, 5, 3, 1]); ax.set_xticklabels(["10", "7", "5", "3", "1"]); ax.minorticks_off(); ax.set_xlim(11.5, 0.2)
    ax.set_ylim(ax.get_ylim()); fig.canvas.draw(); per = abs(ax.transData.transform((1, 1))[1] - ax.transData.transform((1, 0))[1]) * 72.0 / fig.dpi; sep = 6.6 / max(per, 1e-9); y0, y1 = ax.get_ylim()
    order = sorted(last, key=last.get); pos = []                           # end labels kept apart by the height of the lettering (6.6 points), and inside the axis
    for f in order: pos.append(max(last[f], (pos[-1] + sep) if pos else y0 + 0.5 * sep))
    for i in range(len(pos) - 1, -1, -1): pos[i] = min(pos[i], (pos[i + 1] - sep) if i + 1 < len(pos) else y1 - 0.5 * sep)
    for f, y in zip(order, pos): ax.text(0.86, y, short.get(f, f), fontsize=5.3, va="center", ha="left", color=FAMILIES[f][1])
    ax.set_xlabel("Fewest expert votes admitted"); ax.set_ylabel("Balanced accuracy (%)")

    ax = fig.add_subplot(g1[0, 2]); letter(ax, "c", dx=-22); v = [x["kl"]["hard"], x["kl"]["vote"]]; ax.set_ylim(0, max(v) * 1.2)
    vbars(ax, [0, 1], v, [FAMILIES["reference"][1], BLUE], width=0.62, fmt="%.2f", rot=0); ax.set_xticks([0, 1]); ax.set_xticklabels(["majority\nlabel", "vote\nshares"]); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("KL divergence to the votes"); ax.set_xlim(-0.6, 1.6)

    ax = fig.add_subplot(g2[0, 0]); letter(ax, "d"); _pairs(ax, S, {k: (b, a) for k, (a, b) in x["leak"].items()}, "segment-wise split", "patient-wise split", "Final balanced accuracy (%)")
    ax = fig.add_subplot(g2[0, 1]); letter(ax, "e"); _pairs(ax, S, x["prev"], "balanced returns", "natural class mix", "Worst-class sensitivity (%)")
    if X: _more_fig4(fig, S, X)
    return save(fig, out, "fig4_stressors", ph, formats)


def fig_returns(S, out, ph, formats=FORMATS):
    """Fig. 5: what happens when a class returns. a, retention; b, relearning; c, recognition; d, share written; e, energy; f, identities."""
    X = S.get("extras"); ST = streams_of(S); fig = new_fig(132, extra=83 if X else 0); r = S["returns"]; keys = r["shown"]; cols = [pk.col(S, k) for k in keys]
    g1 = _gs(fig, 1, 2, left=0.055, right=0.985, top=0.93, bottom=0.605, width_ratios=[1.9, 1], wspace=0.17)
    g2 = _gs(fig, 1, 4, left=0.055, right=0.985, top=0.385, bottom=0.135, width_ratios=[0.9, 0.78, 2.05, 0.95], wspace=0.5)

    ax = fig.add_subplot(g1[0, 0]); letter(ax, "a"); kinds = [(k_, t_) for k_, t_, s_ in (("new", "New patients, " + ("hospital 1" if not pk.by_content(S) else pk.sname(S, "A")), "A"), ("hosp", "First return at hospital 2", "B"), ("year", "A later chunk, " + pk.sname(S, "C"), "C")) if s_ in ST]; n = len(keys); xs, labs = [], []
    top = max(r["retention"][k][kk][2] for k in keys for kk, _ in kinds); ax.set_ylim(0, top * 1.24)
    for j, (kk, title) in enumerate(kinds):
        x0 = j * (n + 1.2); pos = x0 + np.arange(n); vals = [r["retention"][k][kk][0] for k in keys]; errs = [r["retention"][k][kk][1:] for k in keys]
        vbars(ax, pos, vals, cols, errs=errs); xs += list(pos); labs += [pk.lab(S, k) for k in keys]; ax.text(x0 + (n - 1) / 2, top * 1.2, title, ha="center", va="center", fontsize=6.0)
        if j: ax.axvline(x0 - 1.1, color=RULE, linestyle=(0, (3, 2)), linewidth=0.6)
    ax.set_xticks(xs); ax.set_xticklabels(labs, rotation=55, ha="right", rotation_mode="anchor", fontsize=5.2); ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.9, xs[-1] + 0.9); ax.set_ylabel("Retention at a return (%)")

    ax = fig.add_subplot(g1[0, 1]); letter(ax, "b"); xb = np.arange(n); rel = [r["savings"][k][0] for k in keys]; nov = [r["savings"][k][1] for k in keys]; top_b = max(rel + nov) or 1.0; ax.set_ylim(0, top_b * 1.5)
    vbars(ax, xb - 0.2, rel, cols, width=0.38); vbars(ax, xb + 0.2, nov, [tint(c, 0.42) for c in cols], width=0.38)
    for i, k in enumerate(keys): ax.text(i, top_b * 1.33, "%.2f" % r["savings"][k][2], ha="center", va="center", fontsize=5.2, color=INK2)   # one row, clear of every bar and its value
    ax.text(0.01, 0.985, "savings score of each learner (row below)", transform=ax.transAxes, fontsize=5.2, color=INK2, va="top")
    rot_labels(ax, [pk.lab(S, k) for k in keys]); ax.set_xlim(-0.65, n - 0.35); ax.set_ylabel("Few-shot steps to criterion")
    swatches(ax, [INK2, tint(INK2, 0.42)], ["forgotten class", "class never seen"], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)

    g = S["gate"]; ax = fig.add_subplot(g2[0, 0]); letter(ax, "c"); ax.set_ylim(0, 1.16)
    au = [g["auroc_cos"], g["auroc_maha"], g["auroc_test"]]; ac = [BLUE, NAVY, tint(BLUE, 0.42)]; ax.bar([0, 1, 2], au, 0.62, color=ac, linewidth=0, zorder=2)
    for i, (v, c, (lo, hi)) in enumerate(zip(au, ac, g["auroc_ci"])):       # the value at the foot of its bar: above the bar the chance line would run through it for a value near 0.5
        ax.plot([i, i], [lo, hi], color=INK, linewidth=0.6, zorder=3); ax.text(i, 0.03, "%.2f" % v, ha="center", va="bottom", fontsize=5.0, color=on(c), zorder=4)
    ax.axhline(0.5, color=INK2, linestyle=(0, (3, 2)), linewidth=0.6, zorder=3)
    rot_labels(ax, ["cosine, stream", "Mahalanobis, stream", "cosine, test time"], rot=35, size=5.4); ax.set_xlim(-0.6, 2.6); ax.set_ylabel("Recognition of a return (AUROC)")

    ax = fig.add_subplot(g2[0, 1]); letter(ax, "d"); ax.set_ylim(0, 112); ax.set_ylabel("Returning chunks written (%)")
    wr = ((X or {}).get("returns", {}).get("A", {}).get("rewire_gated", {}) or {}).get("written") if "B" not in ST else None
    if wr:                                                                 # one hospital: the gate's decision at each successive return
        ax.bar(np.arange(1, len(wr) + 1), wr, 0.78, color=SEQ[4], linewidth=0, zorder=2); ax.set_xlim(0.2, len(wr) + 0.8); ax.set_xlabel("Return (in stream order)")
        ax.set_xticks(sorted({1, len(wr)} | {v for v in (8, 16) if v < len(wr) - 2})); ax.text(0.98, 0.985, "all returns: %.0f%%" % g["share_within"], transform=ax.transAxes, ha="right", va="top", fontsize=5.2, color=INK2)
    else:
        nb = 3 if "B" in ST else 1; sh = [g["share_within"], g["share_first"], g["share_later"]][:nb]
        vbars(ax, list(range(nb)), sh, [SEQ[3], RED, SEQ[5]][:nb], width=0.62, fmt="%.0f", rot=0); rot_labels(ax, ["hospital 1", "hospital 2, first", "hospital 2, later"][:nb], rot=35, size=5.4); ax.set_xlim(-0.6, nb - 0.4)

    ax = fig.add_subplot(g2[0, 2]); letter(ax, "e"); c = S["costs"]; ck = c["shown"]; xe = np.arange(len(ck)); cc = [pk.col(S, k) for k in ck]
    for j, a in enumerate((1.0, 0.62, 0.32)):
        v = [c[k][j] for k in ck]; ax.bar(xe + (j - 1) * 0.27, [u if u > 0 else np.nan for u in v], 0.25, color=[tint(u, a) for u in cc], linewidth=0, zorder=2)
        for i, u in enumerate(v):   # a cost of exactly zero has no bar on a logarithmic axis: say so
            if not u > 0: ax.annotate("0", (xe[i] + (j - 1) * 0.27, 0), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=5.2)
    pos = [c[k][j] for k in ck for j in range(3) if c[k][j] > 0]; ax.set_yscale("log"); ax.set_ylim(10 ** math.floor(math.log10(min(pos))), 10 ** math.ceil(math.log10(max(pos)) + 0.05))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter()); rot_labels(ax, [pk.lab(S, k) for k in ck], rot=35, size=5.4); ax.set_xlim(-0.65, len(ck) - 0.35); ax.set_ylabel("Energy per chunk (µJ)")
    swatches(ax, [tint(INK2, a) for a in (1.0, 0.62, 0.32)], ["admission", "maintenance", "return"], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3)

    ax = fig.add_subplot(g2[0, 3]); letter(ax, "f", dx=-30); o = S["ops"]; vals = [o["order"], o["site"], o["delete"]]
    some = [v for v in vals if v > 0]; ax.plot([i for i, v in enumerate(vals) if v > 0], some, "o", color=BLUE, markersize=4); ax.axhline(2.2e-16, color=INK2, linestyle=(0, (3, 2)), linewidth=0.6)
    top = math.log10(max(max(some, default=1e-12) * 3e3, 1e-8)); line = math.log10(2.2e-16); hpt = ax.get_window_extent().height * 72.0 / fig.dpi
    low = min(math.log10(2e-17), math.log10(min(some, default=1.0)) - 0.6, (line * hpt - 9.5 * top) / (hpt - 9.5) if len(some) < len(vals) else 0.0)   # the line, every point below it and, when a difference is exactly zero, room for saying so
    ax.set_yscale("log"); ax.set_ylim(10 ** low, 10 ** top); ax.set_xticks(range(3)); ax.set_xticklabels(["order", "sites", "deletion"], rotation=35, ha="right", rotation_mode="anchor", fontsize=5.4)
    ax.tick_params(axis="x", length=0); ax.set_xlim(-0.5, 2.5); ax.set_ylabel("Largest relative difference")
    for i, v in enumerate(vals):                                             # a difference of exactly zero has no point on a logarithmic axis: say so
        if not v > 0: ax.annotate("0", (i, 0), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=5.2)
    line_key(ax, "64-bit precision", size=5.0)                               # named in the band above the points (three decades and a half are kept free there): a name on the line itself meets a point that lies at the precision
    if X: _more_fig5(fig, S, X, ST)
    return save(fig, out, "fig5_returns", ph, formats)


# ---------------------------------------------------------------------------------------------------- added panels of the main figures
# Drawn from S["extras"] (report.build_extras): means over the seeds that finished. Every panel says so when it has no records.
SEQMAP = LinearSegmentedColormap.from_list("seq", ["#ffffff"] + SEQ)
LINES = [("-", "o"), ((0, (4, 1.5)), "s"), ((0, (1, 1)), "^"), ((0, (5, 1, 1, 1)), "D"), ((0, (2, 2)), "v"), ("-", "X")]
DERIV = ["Fp1-F7", "F7-T3", "T3-T5", "T5-O1", "Fp2-F8", "F8-T4", "T4-T6", "T6-O2", "Fp1-F3", "F3-C3", "C3-P3", "P3-O1", "Fp2-F4", "F4-C4", "C4-P4", "P4-O2"]
CHAINS = ["left temporal", "right temporal", "left parasagittal", "right parasagittal"]
BANDS = ["0.5 to 4 Hz", "4 to 8 Hz", "8 to 13 Hz", "13 to 30 Hz"]
MORE_NAMES = dict(joint="Joint training", best_gradient="Best gradient baseline")


def _nm(S, k): return pk.lab(S, k) if k in S["learners"] else S["names"].get(k, MORE_NAMES.get(k, k))


def _picks(S, have, s, first=("rewire",), n=5):
    """Learners drawn as lines: REWIRE, the best gradient-trained learner of the stream, rehearsal, fine-tuning, joint training."""
    out = []; grads = [k for k in pk.grads(S) if k in have]
    for k in list(first) + ([max(grads, key=lambda k: pk.m(S, k, s, "ba"))] if grads else []) + ["replay", "naive", "joint"]:
        if k in have and k not in out: out.append(k)
    return out[:n]


def _heat(ax, Z, rows, cols, cmap=SEQMAP, lo=None, hi=None, fmt="%.0f", size=4.6, text=True, rot=0, col_size=5.0, row_size=5.0):
    """A matrix as coloured cells (vector, no image), with the value written in each cell when `text`."""
    Z = np.asarray(Z, float); lo = np.nanmin(Z) if lo is None else lo; hi = np.nanmax(Z) if hi is None else hi; span = (hi - lo) or 1.0; cells = []
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if Z[i, j] != Z[i, j]: continue
            c = cmap(min(1.0, max(0.0, (Z[i, j] - lo) / span))); ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=c, edgecolor="white", linewidth=0.3))
            if text: v = fmt % Z[i, j]; cells.append(ax.text(j, i, v[1:] if v.startswith("-") and float(v) == 0 else v, ha="center", va="center", fontsize=size, color=on(c)))   # a rounded zero carries no sign
    ax.set_xlim(-0.5, Z.shape[1] - 0.5); ax.set_ylim(Z.shape[0] - 0.5, -0.5); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=row_size); ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=col_size, rotation=rot, ha="right" if rot else "center", rotation_mode="anchor"); ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values(): sp.set_visible(False)
    if cells:                                                                 # a value wider than its cell (four characters in a narrow column) is set smaller, all values of the matrix with it
        fig = ax.figure; fig.canvas.draw(); r = fig.canvas.get_renderer(); cw = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]); wide = max(t.get_window_extent(r).width for t in cells); room = cw - 0.9 * fig.dpi / 72.0
        if wide > room > 0:
            for t in cells: t.set_fontsize(max(3.4, size * room / wide))


def _course(ax, S, X, s, title, xlabel):
    have = X["course"].get(s, {}); keys = _picks(S, have, s)
    if not keys: return _absent(ax, "no records")
    for i, k in enumerate(keys):
        y = np.array(have[k][0], float); ls, mk = LINES[i % len(LINES)]; ax.plot(np.arange(1, len(y) + 1), y, color=col_of(S, k), linestyle=ls, linewidth=0.9 if k == "rewire" else 0.7, label=_nm(S, k), zorder=4 if k == "rewire" else 3)
    ax.set_xlabel(xlabel); ax.set_title(title); ax.set_ylim(0, 100); legend_below(ax, 1, loc="upper center", bbox_to_anchor=(0.5, -0.36), fontsize=4.8, handlelength=2.4, labelspacing=0.25, borderaxespad=0.0)


def _more_fig3(fig, S, X, ST):
    """Added row of Fig. 3. f, recall per class and learner (stream A); g, h, accuracy on the classes seen so far, chunk by chunk;
    i, accuracy at each laboratory of stream C."""
    hasC = "C" in ST and X["course"].get("C"); g = _low(fig, 1, 4 if hasC else 2, left=0.075, right=0.985, top=0.885, bottom=0.42, width_ratios=[2.8, 1.1, 1.1, 0.9] if hasC else [2.8, 1.3], wspace=0.42)
    ax = fig.add_subplot(g[0, 0]); letter(ax, "f", dx=-30); pc = X["per_class"].get("A", {}); order = [k for f in FAMILIES for k in pk.admitted(S) if pk.fam(S, k) == f and k in pc] + (["joint"] if "joint" in pc else [])
    if order:
        cls = [c for c in X["classes"]["A"] if any(c in pc[k] for k in order)]; Z = np.array([[pc[k].get(c, np.nan) for k in order] for c in cls])
        _heat(ax, Z, cls, [_nm(S, k) for k in order], lo=0, hi=100, rot=50, col_size=4.9); ax.set_title(pk.sname(S, "A", True) + ": recall of each class at the end of the stream (%)")
        for j, k in enumerate(order): ax.add_patch(Rectangle((j - 0.5, len(cls) - 0.42), 1.0, 0.16, facecolor=col_of(S, k), edgecolor="white", linewidth=0.3, clip_on=False))
    else: _absent(ax, "no records")
    ax = fig.add_subplot(g[0, 1]); letter(ax, "g", dx=-24); _course(ax, S, X, "A", pk.sname(S, "A", True), "Chunk of the stream"); ax.set_ylabel("Accuracy, classes seen so far (%)")
    if not hasC: return
    ax = fig.add_subplot(g[0, 2]); letter(ax, "h", dx=-18); _course(ax, S, X, "C", pk.sname(S, "C", True), "Chunk (laboratory A, then B, C, D)")
    ax = fig.add_subplot(g[0, 3]); letter(ax, "i", dx=-22); st = X["sites"].get("C", {}); keys = [k for k in _picks(S, X["course"]["C"], "C", n=4) if k in st]
    if keys:
        sites = sorted({k2 for k in keys for k2 in st[k]}); w = 0.8 / len(keys); used = []
        for i, k in enumerate(keys):
            c = col_of(S, k); shade = tint(c, 0.5) if c in used else c; used.append(c)       # two learners of one family: the second in a lighter shade
            ax.bar(np.arange(len(sites)) + (i - (len(keys) - 1) / 2) * w, [st[k].get(q, [np.nan])[0] for q in sites], w * 0.92, color=shade, linewidth=0, label=_nm(S, k))
        ax.set_xticks(range(len(sites))); ax.set_xticklabels(["ABCD"[int(q) - 1] if q.isdigit() and 1 <= int(q) <= 4 else q for q in sites]); ax.set_xlabel("Laboratory"); ax.set_ylim(0, 100); ax.set_title(pk.sshort(S, "C") + ", test cases"); ax.tick_params(axis="x", length=0)
        legend_below(ax, 1, loc="upper center", bbox_to_anchor=(0.5, -0.36), fontsize=4.8, handlelength=1.0, labelspacing=0.25, borderaxespad=0.0)
    else: _absent(ax, "no records")


def _confusion(ax, S, X, s, k, title, ylabel="Expert majority", short=None):
    cf = X["confusion"].get(s, {}).get(k)
    if not cf: return _absent(ax, "no records")
    labels = [short(c) for c in cf["labels"]] if short else cf["labels"]
    _heat(ax, np.array(cf["share"]), labels, labels, lo=0, hi=100, rot=45, size=4.5, col_size=4.9, row_size=4.9); ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel(ylabel)


def _more_fig4(fig, S, X):
    """Added rows of Fig. 4 (stream A). f, g, accuracy by expert agreement and by the number of experts; h, i, confusion with the
    expert majority; j, reliability; k, calibration error; l, divergence from the votes; m, gain of the vote-weighted write per class."""
    ag = X["agreement"].get("A", {}); have = X["course"].get("A", {}); keys = [k for k in _picks(S, have, "A", first=("rewire", "rewire_vote")) if k in ag]; bg = next((k for k in keys if k in pk.grads(S)), None)
    g1 = _low(fig, 1, 4, left=0.07, right=0.985, top=0.945, bottom=0.675, width_ratios=[1.15, 1.15, 1, 1], wspace=0.46)
    for j, (kind, xl, lab) in enumerate((("agree", "Share of the experts behind the majority label", ["<0.5", "0.5 to 0.67", "0.67 to 0.84", "0.84 to 1", "1"]), ("votes", "Experts who scored the window", None))):
        ax = fig.add_subplot(g1[0, j]); letter(ax, "fg"[j], dx=-22)
        if not keys: _absent(ax, "no records"); continue
        for i, k in enumerate(keys):
            rows = ag[k].get(kind, []); ls, mk = LINES[i % len(LINES)]
            if rows: xs = list(range(len(rows))); ax.plot(xs, [np.nan if r[2] is None else r[2] for r in rows], color=col_of(S, k), linestyle=ls, marker=mk, markersize=2.6, linewidth=0.8, label=_nm(S, k))
        rows = ag[keys[0]].get(kind, []); ax.set_xticks(range(len(rows))); ax.set_xticklabels(lab[:len(rows)] if lab and len(lab) >= len(rows) else [r[0] for r in rows], rotation=35, ha="right", rotation_mode="anchor", fontsize=5.0)
        ax.set_xlabel(xl); ax.set_ylim(0, 100)
        if j == 0: ax.set_ylabel("Accuracy on test windows (%)")
        else: legend_below(ax, 3, span=2.35, loc="upper center", bbox_to_anchor=(-0.2, -0.47), fontsize=4.8, handlelength=2.4, labelspacing=0.25, columnspacing=1.2, borderaxespad=0.0)   # under panels f and g, for both
    ax = fig.add_subplot(g1[0, 2]); letter(ax, "h", dx=-26); _confusion(ax, S, X, "A", "rewire", "REWIRE")
    ax = fig.add_subplot(g1[0, 3]); letter(ax, "i", dx=-26); _confusion(ax, S, X, "A", bg, _nm(S, bg) if bg else "")
    g2 = _low(fig, 1, 4, left=0.07, right=0.985, top=0.385, bottom=0.175, width_ratios=[1.0, 1.25, 1.25, 1.1], wspace=0.52); cal = S.get("calibration", {})
    ax = fig.add_subplot(g2[0, 0]); letter(ax, "j", dx=-22); rel = cal.get("reliability", {})
    if rel:
        ax.plot([0, 1], [0, 1], color=RULE, linewidth=0.6, linestyle=(0, (3, 2)))
        for i, (k, pts) in enumerate(rel.items()):
            if pts: ls, mk = LINES[i % len(LINES)]; ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], color=col_of(S, k), linestyle=ls, marker=mk, markersize=2.6, linewidth=0.8, label=_nm(S, k))
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy"); legend_below(ax, 1, loc="upper center", bbox_to_anchor=(0.5, -0.42), fontsize=4.8, handlelength=2.4, labelspacing=0.25, borderaxespad=0.0)
    else: _absent(ax, "no records")
    for j, (key, yl, fmt) in enumerate((("ece", "Expected calibration error", "%.3f"), ("kl", "KL divergence to the votes", "%.2f"))):
        ax = fig.add_subplot(g2[0, 1 + j]); letter(ax, "kl"[j], dx=-28); d = {k: v for k, v in cal.get(key, {}).items() if v == v}
        if d: ks = list(d); ax.set_ylim(0, max(d.values()) * 1.3 or 1); vbars(ax, np.arange(len(ks)), [d[k] for k in ks], [col_of(S, k) for k in ks], fmt=fmt); rot_labels(ax, [_nm(S, k) for k in ks], rot=35, size=5.0); ax.set_xlim(-0.65, len(ks) - 0.35); ax.set_ylabel(yl)
        else: _absent(ax, "no records")
    ax = fig.add_subplot(g2[0, 3]); letter(ax, "m", dx=-28); pc = X["per_class"].get("A", {})
    if "rewire" in pc and "rewire_vote" in pc:
        cls = [c for c in pc["rewire"] if c in pc["rewire_vote"]]; d = [pc["rewire_vote"][c] - pc["rewire"][c] for c in cls]; lim = max(1.0, max(abs(v) for v in d) * 1.35)
        ax.bar(range(len(cls)), d, 0.7, color=[CLASS_COL.get(c, BLUE) for c in cls], linewidth=0); ax.axhline(0, color=INK, linewidth=0.5); ax.set_ylim(-lim, lim)
        up = max(len("%+.1f" % v) for v in d) >= 5; lim = lim * (1.75 if up else 1.0); ax.set_ylim(-lim, lim)             # five characters side by side would meet: they are turned upright
        for i, v in enumerate(d): ax.text(i, v + (0.04 * lim if v >= 0 else -0.04 * lim), "%+.1f" % v, ha="center", va="bottom" if v >= 0 else "top", fontsize=5.0, rotation=90 if up else 0)
        rot_labels(ax, cls, rot=35, size=5.0); ax.set_xlim(-0.65, len(cls) - 0.35); ax.set_ylabel("Recall gained (points)"); ax.set_title("Gain of the vote-weighted write", fontsize=5.6)
    else: _absent(ax, "no records")


def _occlusion(ax, e, key, cols, title, xlabel, rot=0, col_size=4.8):
    """Fall of the probability of the true class (percentage points) when one part of the input is switched off, per class."""
    if not e or key not in e: return _absent(ax, "no records")
    Z = 100 * np.array(e[key], float); hi = max(1e-6, float(np.nanmax(np.abs(Z))))
    _heat(ax, Z, e["labels"], cols[:Z.shape[1]] if cols else [str(i + 1) for i in range(Z.shape[1])], cmap=RDBU, lo=-hi, hi=hi, fmt="%.0f", size=4.3, rot=rot, col_size=col_size, row_size=5.0, text=Z.shape[1] <= 20)
    ax.set_title(title); ax.set_xlabel(xlabel)


def _more_fig5(fig, S, X, ST):
    """Added rows of Fig. 5. g, retention at each successive return; h, familiarity of a chunk before it is written, returning
    against new classes; i, stream C month by month; j, k, what the readout of REWIRE rests on in the EEG (occlusion);
    l, the same along the mass axis of the spectra."""
    g1 = _low(fig, 1, 3, left=0.06, right=0.985, top=0.935, bottom=0.675, width_ratios=[1, 1, 1.5], wspace=0.3)
    ax = fig.add_subplot(g1[0, 0]); letter(ax, "g", dx=-20); rt = X["returns"].get("A", {}); keys = [k for k in _picks(S, X["course"].get("A", {}), "A", first=("rewire", "rewire_gated")) if k in rt and k != "joint"]
    if keys:
        for i, k in enumerate(keys):
            y = rt[k]["retention"]; ls, mk = LINES[i % len(LINES)]; ax.plot(np.arange(1, len(y) + 1), y, color=col_of(S, k), linestyle=ls, marker=mk, markersize=2.2, markevery=max(1, len(y) // 8), linewidth=0.8, label=_nm(S, k))
        ax.set_ylim(0, 100); ax.set_xlabel("Return (in stream order), " + pk.sname(S, "A")); ax.set_ylabel("Retention (%)")
        legend_below(ax, 3, loc="upper center", bbox_to_anchor=(0.5, -0.36), fontsize=4.8, handlelength=2.2, labelspacing=0.25, columnspacing=1.0, borderaxespad=0.0)
    else: _absent(ax, "no records")
    ax = fig.add_subplot(g1[0, 1]); letter(ax, "h", dx=-20); fm = X["familiarity"].get("A", {}); k = next((k for k in ("rewire_gated", "rewire") if fm.get(k, {}).get("returning")), None)
    if k:
        a, b = np.array(fm[k]["returning"], float), np.array(fm[k]["new"], float); lo, hi = float(min(a.min(), b.min() if len(b) else a.min())), float(max(a.max(), b.max() if len(b) else a.max())); bins = np.linspace(lo, hi + 1e-9, 19)
        ax.hist(a, bins=bins, color=BLUE, linewidth=0, label="returning class (%d chunks)" % len(a))
        if len(b): ax.hist(b, bins=bins, histtype="step", color=RED, linewidth=0.9, label="class never seen (%d chunks)" % len(b))
        ax.set_xlabel("Familiarity of the chunk, %s" % _nm(S, k)); ax.set_ylabel("Chunks (all seeds)")
        legend_below(ax, 1, loc="upper center", bbox_to_anchor=(0.5, -0.36), fontsize=4.8, handlelength=1.4, labelspacing=0.25, borderaxespad=0.0)
    else: _absent(ax, "no records")
    ax = fig.add_subplot(g1[0, 2]); letter(ax, "i", dx=-20); mo = X["months"].get("C", {}); keys = [k for k in _picks(S, X["course"].get("C", {}), "C") if k in mo and k != "joint"] if "C" in ST else []
    if keys:
        n = 0
        for i, k in enumerate(keys):
            y = np.array(mo[k]["value"], float); ls, mk = LINES[i % len(LINES)]; n = max(n, len(y)); ax.plot(np.arange(len(y)), y, color=col_of(S, k), linestyle=ls, linewidth=0.8, label=_nm(S, k))
        lab = mo[keys[0]]["label"]; site = mo[keys[0]]["site"]; first_lab = next((i for i, q in enumerate(site) if q != 1), None); tick = [i for i, t in enumerate(lab) if t.endswith("-01") or site[i] != 1]
        if first_lab is not None: ax.axvline(first_lab - 0.5, color=RULE, linestyle=(0, (3, 2)), linewidth=0.6)        # to its right: the laboratories B, C and D, named on the axis
        ax.set_xticks(tick); ax.set_xticklabels([lab[i][:4] if site[i] == 1 else lab[i].replace("lab ", "") for i in tick], fontsize=5.0); ax.set_ylim(0, 100); ax.set_xlabel(pk.sname(S, "C", True) + ": year of acquisition, then laboratories B, C, D")
        ax.set_ylabel("Accuracy (%)"); ax.text(0.01, 0.04, "each chunk scored before it is written", transform=ax.transAxes, fontsize=5.0, color=INK2, va="bottom"); legend_below(ax, 4, span=1.02, loc="upper center", bbox_to_anchor=(0.5, -0.36), fontsize=4.8, handlelength=2.2, labelspacing=0.25, columnspacing=1.0, borderaxespad=0.0)
    else: _absent(ax, "no records")
    g2 = _low(fig, 1, 3, left=0.06, right=0.985, top=0.385, bottom=0.195, width_ratios=[2.0, 1.1, 1.5], wspace=0.34); e = X["explain"].get("A", {}).get("rewire")
    ax = fig.add_subplot(g2[0, 0]); letter(ax, "j", dx=-26); _occlusion(ax, e, "imp_deriv", DERIV, pk.sname(S, "A", True) + ", REWIRE: derivation switched off", "", rot=50)
    if e and "imp_deriv" in e:
        for c, name in enumerate(CHAINS): ax.text(4 * c + 1.5, -0.62, name, ha="center", va="bottom", fontsize=4.8, color=INK2)
        for c in (1, 2, 3): ax.plot([4 * c - 0.5] * 2, [-0.5, len(e["labels"]) - 0.5], color=INK, linewidth=0.5)
        ax.set_title(pk.sname(S, "A", True) + ", REWIRE: derivation silenced", pad=9); ax.text(-0.5, len(e["labels"]) + 2.0, "j, k: fall of the probability of the true class, in points", fontsize=5.0, color=INK2, va="top")
    ax = fig.add_subplot(g2[0, 1]); letter(ax, "k", dx=-24)
    if e and "imp_band" in e: _occlusion(ax, e, "imp_band", BANDS, "Frequency band silenced", "", rot=35)
    else: _occlusion(ax, e, "imp_time", [str(i + 1) for i in range(10)], "Second of the window silenced", "Second")
    ax = fig.add_subplot(g2[0, 2]); letter(ax, "l", dx=-26); ec = X["explain"].get("C", {}).get("rewire") if "C" in ST else None
    if ec and "imp_mz" in ec:
        Z = 100 * np.array(ec["imp_mz"], float); mz = 2.0 + 18.0 * (np.arange(Z.shape[1]) + 0.5) / Z.shape[1]; sp_col = [BLUE, RED, "#bfa01f"]
        for i, name in enumerate(ec["labels"]): ax.plot(mz, Z[i], color=sp_col[(i // 2) % 3], linestyle="-" if name.endswith("R") else (0, (2, 1.5)), linewidth=0.8, label=name)
        ax.axhline(0, color=INK, linewidth=0.5); ax.set_xlabel("Mass range set to the development mean (kDa)"); ax.set_ylabel("Fall of the\nprobability (points)"); ax.set_title(pk.sname(S, "C", True) + ", REWIRE: mass range removed")
        legend_below(ax, 3, span=1.1, loc="upper center", bbox_to_anchor=(0.46, -0.45), fontsize=4.6, handlelength=2.2, labelspacing=0.2, columnspacing=1.0, borderaxespad=0.0)
    else: _absent(ax, "no records")


# ---------------------------------------------------------------------------------------------------- extended data
SHADE = "#fdf0ea"                                                       # chunks of the second site (opaque, EPS has no alpha)


def _schedule_rows(sch):
    """Class rows of a schedule in the order of first admission. A run records its two-class first chunk by position ("m0"),
    not by class: the two classes admitted there are the ones whose first later chunk is a return."""
    names = [c for c, _, _ in sch]; pair = []
    if names and names[0][:1] == "m" and names[0][1:].isdigit():
        later = list(dict.fromkeys(names[1:])); pair = [c for c in later if next(k for n, k, _ in sch[1:] if n == c) == "recur"]
    rows = list(pair)
    for c in (names[1:] if pair else names):
        if c not in rows: rows.append(c)
    return rows, pair


def _single(sch): return len(set(c for c, _, _ in sch)) > 9                # spectra: every chunk holds several classes


def _withheld(S, s, sch):
    """Classes of the EEG census that never enter the stream in this seed (the class withheld to test unseen patterns)."""
    if s != "A" or _single(sch): return []
    rows = _schedule_rows(sch)[0]; return [c for c in S.get("census", {}).get("patients", {}) if c not in rows]


def _lab_a_years(S, sch):
    """Label of every chunk of the spectra stream: the year for the chunks of laboratory A, the letter for each later
    laboratory. The stream takes the last months of laboratory A in calendar order (the earlier ones are development data)
    and then one chunk per further laboratory; the chunk labels of the run are used as a check. None when either is missing
    or they disagree."""
    cal = S.get("counts", {}).get("calendar_C") or {}; months = sorted((cal.get("A") or {}).get("months", {}))
    n_a = sum(1 for _, _, site in sch if site == 1); later = sorted(k for k in cal if k != "A")
    if not months or n_a > len(months) or len(later) != len(sch) - n_a: return None
    run_months = months[len(months) - n_a:]
    got = next(iter(((S.get("extras") or {}).get("months", {}).get("C") or {}).values()), {}).get("label")
    if got is not None and list(got) != run_months[1:] + ["lab " + x for x in later]: return None
    return [m[:4] for m in run_months] + later


def _raster(ax, S, s, sch, title):
    """Schedule as a grid: one row per class (the withheld one in grey), one column per chunk; red, first admission; blue,
    return in new patients; shaded, chunks of the second site."""
    sch = [tuple(e) for e in sch]; single = _single(sch); n = len(sch)
    rows, pair = ([""], []) if single else _schedule_rows(sch); held = _withheld(S, s, sch); allr = rows + held
    s2 = [t for t, (_, _, site) in enumerate(sch) if site != 1]
    if s2: ax.add_patch(Rectangle((min(s2), -0.5), n - min(s2), len(rows), facecolor=SHADE, edgecolor="none", zorder=0))
    for t, (c, kind, site) in enumerate(sch):
        for row in ([0] if single else [rows.index(q) for q in pair] if (pair and t == 0) else [rows.index(c)]):
            ax.add_patch(Rectangle((t + 0.12, row - 0.36), 0.76, 0.72, facecolor=BLUE if kind == "recur" else RED, edgecolor="none", zorder=2))
    for i, c in enumerate(held):
        ax.text(0.12, len(rows) + i, "withheld in this seed", fontsize=5.2, color=INK2, ha="left", va="center")
    ax.set_xlim(0, n); ax.set_ylim(len(allr) - 0.5, -0.5); ax.set_yticks(range(len(allr))); ax.set_yticklabels(allr)
    for lab, c in zip(ax.get_yticklabels(), allr):
        if c in held: lab.set_color(INK2)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
    pad = 3.5
    if single:
        lab = _lab_a_years(S, sch)
        if lab:
            import matplotlib.transforms as mtransforms
            tr = mtransforms.blended_transform_factory(ax.transData, ax.transAxes); line = mtransforms.offset_copy(tr, fig=ax.figure, y=1.6, units="points")
            groups = []
            for t, x in enumerate(lab):
                if groups and groups[-1][0] == x and len(x) == 4: groups[-1][2] = t + 1
                else: groups.append([x, t, t + 1])
            for i, (x, a, b) in enumerate(groups):
                text = x if len(x) != 4 or i else "laboratory A, " + x
                if len(x) == 4 and b - a > 1: ax.plot([a + 0.14, b - 0.14], [1, 1], color=INK2, linewidth=0.5, transform=line, clip_on=False, solid_capstyle="butt")
                ax.annotate(text, xy=((a + b) / 2, 1), xycoords=tr, xytext=(0, 3.0), textcoords="offset points", ha="center", va="bottom", fontsize=5.2, color=INK2, annotation_clip=False)
            pad = 12.5
    ax.set_title(title + " (one seed)", loc="left", pad=pad)


def edfig_census(S, out, ph, formats=FORMATS):
    """Extended Data Fig. 1. a, chunk schedule of one seed for every reported stream; b, patients and windows per class of the
    EEG stream; c, share of windows by the number of expert votes. Laid out in millimetres: a class row is P high whatever
    the number of streams, so the cells keep their shape, and the figure is as tall as the schedules need (at least 75 mm,
    the height panels b and c need)."""
    rs = pk.reported(S); have = streams_of(S); W, X0, X1 = 180.0, 12.0, 108.0
    def nrows(s):
        if s not in have: return 1.6
        sch = [tuple(e) for e in S["schedules"][s]]
        return 1.25 if _single(sch) else len(_schedule_rows(sch)[0]) + len(_withheld(S, s, sch))
    def head(s): return 7.7 if s in have and _single([tuple(e) for e in S["schedules"][s]]) and _lab_a_years(S, [tuple(e) for e in S["schedules"][s]]) else 4.6
    TOP, AXIS, GAP, LAST, BOT = 1.2, 5.0, 4.6, 4.2, 1.2                  # top margin, tick labels, gap between streams, x label, bottom
    fixed = TOP + sum(head(s) + AXIS for s in rs) + GAP * (len(rs) - 1) + LAST + BOT; R = sum(nrows(s) for s in rs)
    H = max(75.0, fixed + 4.2 * R); P = (H - fixed) / R                  # the row height grows to fill a short figure
    fig = new_fig(H); fx = lambda x: x / W; fy = lambda y: y / H
    y = H - TOP
    for i, s in enumerate(rs):
        y -= head(s); h = nrows(s) * P; ax = fig.add_axes([fx(X0), fy(y - h), fx(X1 - X0), fy(h)]); y -= h + AXIS + GAP
        if s not in have: _absent(ax, pk.stitle(S, s) + ": no records yet"); continue
        _raster(ax, S, s, S["schedules"][s], pk.sname(S, s, True) if pk.by_content(S) else pk.stitle(S, s))
        if i == 0: letter(ax, "a", dx=-28, dy=6); swatches(ax, [RED, BLUE, SHADE], ["first admission", "return in new patients", "second site" if "B" in rs else "laboratories B to D"], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3)
        if i == len(rs) - 1: ax.set_xlabel("Chunk")
    c = S["census"]; cls = list(c["patients"])
    XB, XE, GB = 126.0, 177.3, 2.9; wb = (XE - XB - GB) / 2; top_b = H - TOP - head(rs[0]); bot_c = 9.6; between = 13.4   # b level with a
    hb = (top_b - bot_c - between) * 1.25 / 2.25; hc = (top_b - bot_c - between) - hb
    ax = fig.add_axes([fx(XB), fy(top_b - hb), fx(wb), fy(hb)]); letter(ax, "b", dx=-26, dy=6)
    hbars(ax, [c["patients"][k] for k in cls], [SEQ[5]] * len(cls), cls, fmt="%d"); ax.set_xlabel("Patients, " + pk.sname(S, "A")); ax.set_xlim(0, max(c["patients"].values()) * 1.4)
    ax = fig.add_axes([fx(XB + wb + GB), fy(top_b - hb), fx(wb), fy(hb)])
    hbars(ax, [c["windows"][k] / 1000 for k in cls], [SEQ[3]] * len(cls), [""] * len(cls), fmt="%.1f"); ax.set_xlabel("Windows (thousands)"); ax.set_xlim(0, max(c["windows"].values()) / 1000 * 1.4)
    ax = fig.add_axes([fx(XB), fy(bot_c), fx(XE - XB), fy(hc)]); letter(ax, "c", dx=-26, dy=6); v = c["votes"]; ax.set_ylim(0, max(v.values()) * 1.25)
    vbars(ax, np.arange(len(v)), list(v.values()), [SEQ[4]] * len(v), width=0.7, fmt="%.1f", rot=0, inside=False); ax.set_xticks(range(len(v))); ax.set_xticklabels(list(v)); ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Expert votes per window"); ax.set_ylabel("Share of windows (%)")
    return save(fig, out, "edfig1_census", ph, formats)


def _series(S, keys):
    """Colour and marker per learner; a second learner of the same family is drawn lighter with an open marker."""
    seen, out = {}, {}
    for k in keys:
        f = pk.fam(S, k); i = seen.get(f, 0); seen[f] = i + 1; c = pk.col(S, k)
        out[k] = dict(color=c if i == 0 else tint(c, 0.55), marker=pk.mk(S, k), markerfacecolor=(c if i == 0 else "white"), markeredgecolor=c if i == 0 else tint(c, 0.75), markeredgewidth=0.6)
    return out


def edfig_calibration(S, out, ph, formats=FORMATS):
    fig = new_fig(70); cal = S["calibration"]; ga = fig.add_gridspec(1, 1, left=0.065, right=0.305, top=0.90, bottom=0.17)
    gs = fig.add_gridspec(1, 2, left=0.50, right=0.975, top=0.90, bottom=0.17, wspace=0.14, width_ratios=[1.2, 1])
    ax = fig.add_subplot(ga[0, 0]); letter(ax, "a"); ax.plot([0, 1], [0, 1], color=INK2, linestyle=(0, (3, 2)), linewidth=0.6); st = _series(S, list(cal["reliability"]))
    for k, pts in cal["reliability"].items():
        p, a = zip(*pts); ax.plot(p, a, label=pk.lab(S, k), **st[k])
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency"); ax.legend(loc="upper left", handlelength=1.6); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for j, (key, name) in enumerate((("ece", "Expected calibration error"), ("kl", "KL divergence to the expert votes"))):
        ax = fig.add_subplot(gs[0, j]); ks = list(cal[key]); hbars(ax, [cal[key][k] for k in ks], [pk.col(S, k) for k in ks], [pk.lab(S, k) for k in ks] if j == 0 else [""] * len(ks))
        letter(ax, "bc"[j], dx=-84 if j == 0 else -10); ax.set_xlabel(name); ax.set_xlim(0, max(cal[key].values()) * 1.3)
    return save(fig, out, "edfig2_calibration", ph, formats)


def edfig_streamc(S, out, ph, formats=FORMATS):
    """Extended Data Fig. 2: stream C class by class. a, recall of each class per learner at the end of the stream; b, c, confusion
    of REWIRE and of the best gradient-trained learner with the laboratory result. Needs the class records of the main grid
    (S['extras']); a summary without them keeps the earlier figure (calibration), which the composite Fig. 4 has since taken in."""
    X = S.get("extras") or {}; pc = X.get("per_class", {}).get("C", {})
    if not pc: return edfig_calibration(S, out, ph, formats)
    fig = new_fig(80); g = fig.add_gridspec(1, 3, left=0.105, right=0.985, top=0.885, bottom=0.375, width_ratios=[2.7, 1, 1], wspace=0.5)
    order = [k for f in FAMILIES for k in pk.admitted(S) if pk.fam(S, k) == f and k in pc] + (["joint"] if "joint" in pc else [])
    cls = [c for c in X["classes"]["C"] if any(c in pc[k] for k in order)]; short = lambda n: n.replace("E. coli", "Ec").replace("K. pneumoniae", "Kp").replace("S. aureus", "Sa")
    ax = fig.add_subplot(g[0, 0]); letter(ax, "a", dx=-50, dy=6); Z = np.array([[pc[k].get(c, np.nan) for k in order] for c in cls])
    _heat(ax, Z, cls, [_nm(S, k) for k in order], lo=0, hi=100, rot=50, col_size=4.9); ax.set_title(pk.sname(S, "C", True) + ": recall of each class at the end of the stream (%)")
    for j, k in enumerate(order): ax.add_patch(Rectangle((j - 0.5, len(cls) - 0.42), 1.0, 0.16, facecolor=col_of(S, k), edgecolor="white", linewidth=0.3, clip_on=False))
    have = X.get("confusion", {}).get("C", {}); grads = [k for k in pk.grads(S) if k in have]; bg = max(grads, key=lambda k: pk.m(S, k, "C", "ba")) if grads else None
    ax = fig.add_subplot(g[0, 1]); letter(ax, "b", dx=-30, dy=6); _confusion(ax, S, X, "C", "rewire", "REWIRE", ylabel="Laboratory result", short=short)
    ax = fig.add_subplot(g[0, 2]); letter(ax, "c", dx=-30, dy=6); _confusion(ax, S, X, "C", bg, _nm(S, bg) if bg else "", ylabel="Laboratory result", short=short)
    return save(fig, out, "edfig2_streamc", ph, formats)


def edfig_retention(S, out, ph, formats=FORMATS):
    fig = new_fig(74); rc = S["retention_curves"]; n, b = rc["n_chunks"], rc["boundary"]; ends = {}; two = b < n; name = rc.get("stream", "B")     # two: a second hospital follows
    gs = fig.add_gridspec(1, 2, left=0.06, right=0.665, top=0.885, bottom=0.165, wspace=0.14)
    for j, k in enumerate(rc["learners"]):
        ax = fig.add_subplot(gs[0, j]); letter(ax, "ab"[j], dx=-20 if j == 0 else -8); ends[k] = {}
        if two:
            ax.add_patch(Rectangle((b, 0), n - b, 100, facecolor="#fdf0ea", edgecolor="none", zorder=0))
            tr = ax.get_xaxis_transform(); ax.annotate("hospital 2", ((b + n) / 2.0, 1), xycoords=tr, xytext=(0, 1.6), textcoords="offset points", fontsize=5.4, ha="center", va="bottom", color=RED, annotation_clip=False)
            ax.annotate("hospital 1", (b / 2.0, 1), xycoords=tr, xytext=(0, 1.6), textcoords="offset points", fontsize=5.4, ha="center", va="bottom", color=BLUE, annotation_clip=False)   # above the panel: inside it the curves run through them
        for c, y in rc["curves"][k].items():
            ax.plot(range(n), y, color=CLASS_COL.get(c, INK2), linewidth=0.9); ends[k][c] = [v for v in y if v == v][-1]
        order = sorted(ends[k], key=ends[k].get); pos = []
        for c in order: pos.append(max(ends[k][c], (pos[-1] + 5.5) if pos else 2.0))           # direct labels, kept apart ...
        for i in range(len(pos) - 1, -1, -1): pos[i] = min(pos[i], (pos[i + 1] - 5.5) if i + 1 < len(pos) else 98.0)   # ... and inside the axis
        for c, yy in zip(order, pos): ax.text(n + 0.4, yy, c, fontsize=5.3, va="center", color=CLASS_COL.get(c, INK2))
        ax.set_xlim(0, n + max(5.5, 0.13 * n)); ax.set_ylim(0, 100); ax.set_xlabel("Chunk"); ax.set_title(pk.lab(S, k), loc="left", pad=10.5 if two else None); ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=6, integer=True))
        if j == 0: ax.set_ylabel("Recall per class, both test cohorts (%)" if two else "Recall per class, test cohort (%)")
        else: ax.set_yticklabels([])
    cls = list(ends[rc["learners"][0]]); ang = np.linspace(0, 2 * np.pi, len(cls), endpoint=False); ax = fig.add_axes([0.755, 0.10, 0.205, 0.205 * 180 / 74], projection="polar")
    ax.annotate("c", xy=(0, 1), xycoords="axes fraction", xytext=(-22, 44), textcoords="offset points", fontsize=8, fontweight="bold", annotation_clip=False)
    st = _series(S, rc["learners"])
    for i, k in enumerate(rc["learners"][::-1]):
        v = [ends[k].get(c, 0) for c in cls]; c = pk.col(S, k); ax.fill(np.r_[ang, ang[0]], v + v[:1], facecolor=tint(c, 0.16), edgecolor="none", zorder=1 + i)
    for k in rc["learners"]:
        v = [ends[k].get(c, 0) for c in cls]; ax.plot(np.r_[ang, ang[0]], v + v[:1], color=pk.col(S, k), linewidth=1.0, marker=pk.mk(S, k), markersize=2.6, label=pk.lab(S, k), zorder=5)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1); ax.set_xticks(ang); ax.set_xticklabels(cls, fontsize=5.6); ax.set_ylim(0, 100); ax.set_yticks([25, 50, 75, 100]); ax.set_yticklabels(["", "", "", ""])
    for v in (25, 50, 75):                                                 # the scale on small white plates above the lines, which would otherwise run through the digits
        ax.text(np.deg2rad(36), v, str(v), fontsize=4.8, color=INK2, ha="center", va="center", zorder=9, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.grid(color=RULE, linewidth=0.4); ax.spines["polar"].set_color(RULE); ax.spines["polar"].set_linewidth(0.5); ax.tick_params(axis="x", pad=1.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=2, handlelength=1.4, columnspacing=1.0); ax.set_title("Recall at the end of " + pk.sref(S, name) + " (%)", y=1.34, fontsize=6.0)
    return save(fig, out, "edfig3_retention", ph, formats)


def edfig_gate(S, out, ph, formats=FORMATS):
    rs = pk.reported(S); fig = new_fig(68); gs = fig.add_gridspec(1, len(rs), left=0.065, right=0.985, top=0.90, bottom=0.235, wspace=0.2 if len(rs) > 2 else 0.16); g = S["gate"]["curves"]
    for j, s in enumerate(rs):
        ax = fig.add_subplot(gs[0, j])
        if s not in streams_of(S): _absent(ax, pk.stitle(S, s) + ": no records yet"); continue
        letter(ax, "abc"[j], dx=-20 if j == 0 else -10)
        todo = []
        for name, colr, mkr in (("cos", BLUE, "o"), ("maha", RED, "s")):
            pts = g[s][name]; ax.plot([p[1] for p in pts], [p[2] for p in pts], color=colr, marker=mkr, markersize=3.4, label="cosine familiarity" if name == "cos" else "Mahalanobis familiarity"); same = {}
            for th, e, a in pts: same.setdefault((round(e, 2), round(a, 2)), []).append("%.2f" % th)
            todo += [(", ".join(ths), (e, a), colr) for (e, a), ths in same.items()]
        ax.axhline(0, color=INK, linewidth=0.5); ax.set_xlabel("Lifetime energy saved (%)"); ax.set_title(pk.stitle(S, s), loc="left"); ax.margins(x=0.2, y=0.22)   # room for the threshold labels
        if j == 0: ax.set_ylabel("Change in balanced accuracy (points)")
        ax.set_xlim(ax.get_xlim()); ax.set_ylim(ax.get_ylim()); taken = []                    # the limits are fixed before the labels look for their places
        for text, at, colr in todo: place_label(ax, text, at, taken, fontsize=5.0, color=colr)   # the thresholds of a curve often lie close together: each label where it is clear of curves, markers and the others
        if not fig.legends: fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, handlelength=1.6, columnspacing=1.6)
    return save(fig, out, "edfig4_gate", ph, formats)


HW_PHOTOS = os.environ.get("REWIRE_HW_PHOTOS") or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs", "hardware")


def _photo(ax, path, px=560):
    """A photograph in an axes, reduced to about `px` pixels on its longer side so that the EPS file stays small."""
    from PIL import Image
    im = Image.open(path).convert("RGB"); k = px / float(max(im.size))
    if k < 1: im = im.resize((max(1, int(im.size[0] * k)), max(1, int(im.size[1] * k))), Image.LANCZOS)
    ax.imshow(np.asarray(im), interpolation="none"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(RULE); sp.set_linewidth(0.5)


def _mapping(ax):
    """What runs on the host and what on the chip, as three boxes with the steps written in them."""
    from matplotlib.patches import FancyBboxPatch
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    rows = [(0.70, 0.27, "#f2f2f2", "Host (Raspberry Pi CM4)", ["EEG window, 10 s", "delta modulation into ON and OFF events", "time-averaged event frame, 4 bits"]),
            (0.36, 0.27, SEQ[1], "Chip (AKD1000)", ["expansion: 1,024 units, 4-bit weights", "sketch: 512 units, 4-bit weights", "bounded rectifiers, 4-bit activations"]),
            (0.02, 0.27, "#f2f2f2", "Host", ["dual view h", "sums G, C and n", "readout solved in closed form"])]
    for y, h, face, head, lines in rows:
        ax.add_patch(FancyBboxPatch((0.03, y), 0.94, h, boxstyle="round,pad=0.0,rounding_size=0.03", fc=face, ec=INK2, lw=0.5))
        ax.text(0.07, y + h - 0.045, head, fontsize=5.6, fontweight="bold", va="top", ha="left", color=INK)
        for n, t in enumerate(lines): ax.text(0.07, y + h - 0.105 - 0.058 * n, t, fontsize=5.1, va="top", ha="left", color=INK)
    for y, t in ((0.665, "PCIe"), (0.325, "PCIe")):
        ax.annotate("", xy=(0.5, y - 0.03), xytext=(0.5, y + 0.03), arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK2, shrinkA=0, shrinkB=0)); ax.text(0.54, y, t, fontsize=4.8, va="center", ha="left", color=INK2)


def edfig_hardware(S, out, ph, formats=FORMATS):
    """The neuromorphic node and its measurement. Upper row: photographs of the node (drawn when they are in docs/hardware) and
    what runs where. Lower row: energy, accuracy and power. While the measurement has no record ('hardware' in S['pending'])
    the lower panels are drawn empty and say so: no stand-in value is plotted and the figure is not stamped as stand-in data."""
    pending = "hardware" in S.get("pending", []); hw = S["hardware"]
    photos = [q for q in (os.path.join(HW_PHOTOS, n) for n in ("akida_bench.jpg", "akida_board.jpg")) if os.path.exists(q)]
    H = 116 if photos else 62; fig = new_fig(H); W = 180.0
    def box(x, y, w, h): return fig.add_axes([x / W, y / H, w / W, h / H])                # millimetres from the lower left corner
    if photos:
        top = H - 6.0; ph_h = 56.0; y0 = top - ph_h; x = 6.0; lt = iter("abc")
        for q in photos:
            from PIL import Image
            w_px, h_px = Image.open(q).size; w = ph_h * w_px / float(h_px); ax = box(x, y0, w, ph_h); _photo(ax, q); letter(ax, next(lt), dx=-9, dy=2); x += w + 7.0
        ax = box(x, y0, W - x - 2.0, ph_h); _mapping(ax); letter(ax, next(lt), dx=-7, dy=2); low = iter("def"); y_b, h_b = 11.0, 30.0
    else: low = iter("abc"); y_b, h_b = 12.0, 42.0
    spec = [([hw["model_uJ"], hw["uJ"]], ["operation\ncount", "measured\nabove idle"], "Energy per 10-s window (µJ)", "%.1f"),
            ([hw["acc_float"], hw["acc_4bit"]], ["spiking layer,\nsimulated", "converted,\non chip"], "Balanced accuracy, stream A (%)", "%.1f"),
            ([hw["idle_W"], hw["active_W"]], ["idle", "inference"], "Power of the chip (W)", "%.2f")]
    for n, (vals, labs, yl, fmt) in enumerate(spec):
        ax = box(16.0 + n * 58.0, y_b, 40.0, h_b); letter(ax, next(low)); ax.set_xticks([0, 1]); ax.set_xticklabels(labs); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.7, 1.7); ax.set_ylabel(yl)
        if pending:
            ax.set_ylim(0, 1); ax.set_yticks([]); ax.text(0.5, 0.5, "to be measured", transform=ax.transAxes, ha="center", va="center", fontsize=6.2, color=RED)
        else:
            ax.set_ylim(0, max(vals) * 1.22); vbars(ax, [0, 1], vals, [SEQ[2], BLUE], width=0.56, fmt=fmt, rot=0, inside=False)
    if pending: fig.text(0.995, 0.006, "Measurement pending: the lower panels show no values", fontsize=5.2, color=RED, ha="right", va="bottom")
    return save(fig, out, "edfig5_hardware", ph and not pending, formats)


def edfig_encoder(S, out, ph, formats=FORMATS):
    fig = new_fig(66); gs = fig.add_gridspec(1, 3, left=0.065, right=0.985, top=0.88, bottom=0.18, wspace=0.36); e = S["encoder"]
    spec = [("nrmse", "Reconstruction error (normalized r.m.s.)", "theta", "Threshold θ (robust s.d.)"), ("rate", "Events per channel per second", "theta", "Threshold θ (robust s.d.)"),
            ("probe", "One-against-rest balanced accuracy,\ndevelopment cohort (%)", "T", "Frames per window, T")]
    for j, (key, yl, xk, xl) in enumerate(spec):
        ax = fig.add_subplot(gs[0, j]); letter(ax, "abc"[j])
        for name, colr, mkr in (("delta", BLUE, "o"), ("band", RED, "s")):
            ax.plot(e[xk], e[key][name], color=colr, marker=mkr, markersize=3.4, label="delta modulation" if name == "delta" else "band events")
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_xticks(e[xk])
        if j == 0: ax.legend(loc="upper left", handlelength=1.6)
    return save(fig, out, "edfig6_encoder", ph, formats)


FIGURES = [("fig3", fig_transfer, ("main", "transfer")), ("fig4", fig_stressors, ("stressors",)), ("fig5", fig_returns, ("returns", "gate", "costs", "ops")), ("edfig1", edfig_census, ("census",)),
           ("edfig2", edfig_streamc, ("main",)), ("edfig3", edfig_retention, ("retention_curves",)), ("edfig4", edfig_gate, ("gate",)), ("edfig5", edfig_hardware, ("hardware",)),
           ("edfig6", edfig_encoder, ("encoder",))]


FIGURE_FILES = {"fig3_transfer": ("main", "transfer"), "fig4_stressors": ("stressors",), "fig5_returns": ("returns", "gate", "costs", "ops"), "edfig1_census": ("census",), "edfig2_streamc": ("main",),
                "edfig3_retention": ("retention_curves",), "edfig4_gate": ("gate",), "edfig5_hardware": ("hardware",), "edfig6_encoder": ("encoder",)}


def build_figures(S, out, pending=None, formats=FORMATS, only=None):
    """Draw every data figure (or those named in `only`, e.g. ['fig3', 'edfig2']) into `out`. `pending(*blocks)` tells whether a
    figure still shows stand-in values; such figures are stamped. Returns the list of files written."""
    pending = pending or (lambda *b: False); files = []
    for key, fn, blocks in FIGURES:
        if only and key not in only: continue
        files += fn(S, out, pending(*blocks), formats)
    return files
