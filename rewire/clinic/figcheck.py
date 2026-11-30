"""figcheck: does any lettering of a figure touch other lettering, a line, a marker or the edge of the page?

The check works on the ink itself, so it holds for rotated text and for any font: the figure is drawn once to see which
texts, lines and spines are really drawn; every text is then drawn alone, and its pixels are compared with the pixels
of every other text and of all lines, markers and axis lines. Reported are

  overlap   two texts share ink, or lie closer than `gap` points to each other
  line      a visible line, marker or axis line runs through a text or closer than `gap_line` points to it (a line hidden
            behind a bar does not count; a label on an opaque plate, which interrupts the line on purpose, does not either)
  edge      a text is cut by the edge of the figure, or lies closer than `margin` points to it

Text on a filled area (a value inside its bar, a number in a coloured cell) is as intended and is not reported.
figkit.save() runs the check on every figure it writes and keeps the result in figkit.LAYOUT; nothing is drawn differently."""
import contextlib
import numpy as np


@contextlib.contextmanager
def _recording(classes):
    """While active, every artist of the given classes that is drawn is noted, in drawing order."""
    seen, orig = [], {}
    def wrap(cls):
        def draw(self, renderer, *a, **k):
            seen.append(self); return orig[cls](self, renderer, *a, **k)
        return draw
    for c in classes: orig[c] = c.draw; c.draw = wrap(c)
    try: yield seen, orig
    finally:
        for c in classes: c.draw = orig[c]


def _disc(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]; return (x * x + y * y) <= r * r + 0.5


def _grow(mask, r):
    """Binary dilation of a small mask by a disc of radius r pixels (the mask is returned padded by r on every side)."""
    if r <= 0: return mask
    h, w = mask.shape; out = np.zeros((h + 2 * r, w + 2 * r), bool); d = _disc(r)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            if d[dy, dx]: out[dy:dy + h, dx:dx + w] |= mask
    return out


def _panels(fig):
    """Window box and name of every axes, taken while the figure is at the resolution of the check."""
    out = []
    for ax in fig.axes:
        b = ax.get_window_extent(); tag = getattr(ax, "_panel", None); name = " ".join((ax.get_title() or ax.get_title(loc="left") or ax.get_xlabel() or ax.get_ylabel() or "").split())[:44]
        out.append(((b.x0, b.y0, b.x1, b.y1), " ".join(x for x in (tag, ("'" + name + "'") if name else "") if x)))
    return out


def _where(panels, box, H, dpi):
    """The panel a pixel box lies in or next to (its letter if it carries one, else its title or axis label) and the place in millimetres."""
    cx, cy = (box[2] + box[3]) / 2.0, (box[0] + box[1]) / 2.0; best = None
    for (x0, y0, x1, y1), name in panels:
        d = float(np.hypot(max(x0 - cx, 0, cx - x1), max(y0 - (H - cy), 0, (H - cy) - y1)))
        if best is None or d < best[0]: best = (d, name)
    pos = "%.0f mm from the left, %.0f mm from the top" % (cx * 25.4 / dpi, cy * 25.4 / dpi)
    return ("panel " + best[1] + " (" + pos + ")") if best and best[1] else pos


def check(fig, gap=0.5, gap_line=0.3, margin=0.6, dpi=220, skip=()):
    """Problems of the lettering of a figure, as a list of dictionaries (kind, text, other, where, by). `gap`, `gap_line`
    and `margin` are in points. Texts whose string is in `skip` are left out (the stamp of a stand-in figure)."""
    import matplotlib.text as mtext, matplotlib.lines as mlines, matplotlib.spines as mspines
    from matplotlib.backends.backend_agg import RendererAgg
    old = fig.dpi; fig.set_dpi(dpi)
    try:
        fig.canvas.draw(); W, H = fig.canvas.get_width_height(); px = dpi / 72.0; panels = _panels(fig)
        with _recording((mtext.Text, mlines.Line2D, mspines.Spine)) as (seen, orig):
            fig.canvas.draw(); drawn = list(dict.fromkeys(seen))
            base = {c: orig[c] for c in orig}
            def alone(a, r):
                r.clear(); fn = next(base[c] for c in type(a).__mro__ if c in base); fn(a, r); return np.asarray(r.buffer_rgba())[..., 3] > 24
            r = RendererAgg(W, H, dpi); texts = []
            for a in drawn:
                if not isinstance(a, mtext.Text) or not a.get_visible() or not a.get_text().strip() or a.get_text().strip() in skip: continue
                m = alone(a, r); ys, xs = np.nonzero(m)
                try: e = a.get_window_extent(r)
                except Exception: e = None
                cut = e is not None and (e.x0 < -0.5 or e.y0 < -0.5 or e.x1 > W + 0.5 or e.y1 > H + 0.5)
                if not len(ys):
                    if cut: texts.append(dict(a=a, box=(0, 1, 0, 1), m=np.zeros((1, 1), bool), cut=True))
                    continue
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; texts.append(dict(a=a, box=(y0, y1, x0, x1), m=m[y0:y1, x0:x1].copy(), cut=cut))
            # lines, markers and axis lines as they show: what changes in the picture when they are left out (a line that runs
            # behind a bar or a filled cell changes nothing there, so it is not counted against the text on that bar)
            def picture(hide):
                saved = {c: c.draw for c in hide}
                for c in hide: c.draw = lambda self, renderer, *a, **k: None
                try: fig.canvas.draw(); return np.asarray(fig.canvas.buffer_rgba()).astype(np.int16)[..., :3].copy()
                finally:
                    for c in hide: c.draw = saved[c]
            strokes = np.abs(picture((mtext.Text,)) - picture((mtext.Text, mlines.Line2D, mspines.Spine))).max(-1) > 40
    finally: fig.set_dpi(old)
    out = []; label = lambda t: " ".join(t["a"].get_text().split())[:60]
    # the edge of the figure
    k = max(1, int(round(margin * px)))
    for t in texts:
        y0, y1, x0, x1 = t["box"]
        if t["cut"]: out.append(dict(kind="edge", text=label(t), other="", where=_where(panels, t["box"], H, dpi), by="cut by the edge of the figure"))
        elif min(y0, x0, H - y1, W - x1) < k: out.append(dict(kind="edge", text=label(t), other="", where=_where(panels, t["box"], H, dpi), by="%.1f pt from the edge" % (min(y0, x0, H - y1, W - x1) / px)))
    # text against text: every text writes its grown ink into one map; a pixel claimed twice is a meeting of two texts
    g = max(1, int(np.ceil(gap * px / 2.0))); owner = np.zeros((H + 2 * g, W + 2 * g), np.int32); ink = np.zeros((H + 2 * g, W + 2 * g), np.int32); pairs = {}
    for i, t in enumerate(texts, 1):
        y0, y1, x0, x1 = t["box"]; big = _grow(t["m"], g); sl = (slice(y0, y1 + 2 * g), slice(x0, x1 + 2 * g)); cur = owner[sl]; hit = big & (cur != 0)
        for j in np.unique(cur[hit]):
            both = bool((ink[sl][g:-g, g:-g][t["m"]] == j).any()) if g else True       # the inks themselves overlap
            pairs[(int(j), i)] = "overlap" if both else "closer than %.1f pt" % gap
        cur[big] = i; ink[sl][g:-g, g:-g][t["m"]] = i
    for (j, i), how in pairs.items():
        a, b = texts[j - 1], texts[i - 1]
        if a["a"].get_text() == b["a"].get_text() and a["box"] == b["box"]: continue          # the same string drawn twice in one place
        out.append(dict(kind="overlap", text=label(b), other=label(a), where=_where(panels, b["box"], H, dpi), by=how))
    # text against lines, markers and axis lines
    gl = max(0, int(round(gap_line * px)))
    for t in texts:
        y0, y1, x0, x1 = t["box"]; big = _grow(t["m"], gl); ya, xa = max(0, y0 - gl), max(0, x0 - gl); sub = strokes[ya:y1 + gl, xa:x1 + gl]; big = big[ya - (y0 - gl):, xa - (x0 - gl):][:sub.shape[0], :sub.shape[1]]
        n = int((big & sub).sum())
        if t["a"].get_bbox_patch() is not None: continue                      # a label on an opaque plate interrupts the line under it, as intended
        if n >= 3: out.append(dict(kind="line", text=label(t), other="", where=_where(panels, t["box"], H, dpi), by="a line or marker meets the text (%d px)" % n))
    return out


def report(problems, name=""):
    """The problems of one figure as lines of text."""
    if not problems: return ["%s: no lettering touches other lettering, a line or the edge" % name]
    L = ["%s: %d places to look at" % (name, len(problems))]
    for p in problems: L.append("    %-7s '%s'%s  [%s]  in %s" % (p["kind"], p["text"], (" and '%s'" % p["other"]) if p["other"] else "", p["by"], p["where"]))
    return L
