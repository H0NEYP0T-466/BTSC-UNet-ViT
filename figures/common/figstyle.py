"""Shared figure style + drawing + checks for the BTSC-UNet-ViT paper figures.

Used by figures/fig1_pipeline and figures/fig3_vit_arch so fonts, line widths,
corner radii, arrow heads, the print-size design rule and the automated
text-fit checks are identical across the paper.
"""

import logging
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image

MIN_PT = 6.5                 # smallest allowed effective font size at print size
PAD_IN = 1.2 / 25.4          # 1.2 mm minimum text-to-box-edge padding
BODY_PT = 7.0
TITLE_PT = 8.5
SMALL_PT = 6.5


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gray_square(path, size=None):
    """Real dataset image -> grayscale, centre-cropped square (no stretching)."""
    im = Image.open(path).convert("L")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    if size:
        im = im.resize((size, size), Image.LANCZOS)
    return im


def fit_inside_box(im, box_w, box_h):
    """PIL image scaled to fit inside box_w x box_h (inches), aspect kept."""
    w, h = im.size
    scale = min(box_w / w, box_h / h)
    return max(0.05, w * scale), max(0.05, h * scale)


class Report:
    def __init__(self):
        self.failures = []
        self.notes = []
        self.font_sizes = set()
        self.colors_used = set()

    def fail(self, msg):
        self.failures.append(msg)


class FigCanvas:
    """Data-coordinate canvas in inches + shared drawing helpers + checks."""

    def __init__(self, width_in, height_in, palette, font_family, text_color,
                 hashsalt="btsc-unet-vit-figs"):
        self.W, self.H = width_in, height_in
        self.palette = palette
        self.report = Report()
        plt.rcParams.update({
            "font.family": font_family, "svg.fonttype": "path", "pdf.fonttype": 42,
            "svg.hashsalt": hashsalt,   # deterministic clip-path ids
            "axes.linewidth": 0.8, "text.color": text_color,
        })
        self.fig = plt.figure(figsize=(width_in, height_in), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width_in); self.ax.set_ylim(0, height_in)
        self.ax.set_aspect("equal"); self.ax.axis("off")
        self.ax.add_patch(Rectangle((0, 0), width_in, height_in,
                                    facecolor=palette["page_bg"],
                                    edgecolor="none", zorder=0))
        self._renderer = None
        self.texts = []    # (artist, parent_rect_or_None, tag)
        self.arrows = []   # (FancyArrowPatch, name, p0, p1, target, source)
        self.segs = []     # (Line2D, p0, p1) plain segments for clearance checks
        self.circle_centres = []   # arrows with source="circle" must start here

    # ---------------------------------------------------------------- draw
    def draw(self):
        self.fig.canvas.draw()
        self._renderer = self.fig.canvas.get_renderer()

    def bbox_in(self, artist):
        bb = artist.get_window_extent(renderer=self._renderer)
        return (bb.x0 / 100, bb.y0 / 100, bb.width / 100, bb.height / 100)

    def text(self, x, y, s, size, tag, parent=None, weight="normal", ha="center",
             va="center", rotation=0, color=None, style="normal"):
        self.report.font_sizes.add(round(size, 2))
        t = self.ax.text(x, y, s, fontsize=size, fontweight=weight, ha=ha, va=va,
                         color=color or self.palette["text"], rotation=rotation,
                         rotation_mode="anchor", linespacing=1.2, zorder=6,
                         style=style)
        self.texts.append((t, parent, tag))
        return t

    def fit_text(self, x, y, lines, tag, parent=None, target=BODY_PT,
                 weight="normal", ha="center", va="center", min_pt=MIN_PT,
                 rotation=0, color=None, style="normal"):
        """Draw lines; shrink towards min_pt until it fits its parent box."""
        s = "\n".join(lines)
        size = target
        while True:
            t = self.text(x, y, s, size, tag, parent, weight, ha, va, rotation,
                          color, style)
            self.draw()
            x0, y0, w, h = self.bbox_in(t)
            ok = True
            if parent is not None:
                px0, py0, px1, py1 = parent
                ok = (x0 >= px0 + PAD_IN - 1e-6 and x0 + w <= px1 - PAD_IN + 1e-6 and
                      y0 >= py0 + PAD_IN - 1e-6 and y0 + h <= py1 - PAD_IN + 1e-6)
            if ok or size <= min_pt:
                if not ok:
                    self.report.fail(
                        f"TEXT OVERFLOW [{tag}] '{s[:40]}' at {size:.2f}pt "
                        f"bbox=({x0:.3f},{y0:.3f},{w:.3f},{h:.3f})")
                return t, (x0, y0, w, h), size
            t.remove()
            self.texts.pop()
            size = max(min_pt, round(size - 0.25, 2))

    def rbox(self, x0, y0, x1, y1, fill, edge, lw, z=1, radius=0.047, ls="-"):
        p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                           boxstyle=f"round,pad=0,rounding_size={radius}",
                           facecolor=fill, edgecolor=edge, linewidth=lw,
                           zorder=z, linestyle=ls)
        self.ax.add_patch(p)
        self.report.colors_used.update([fill, edge])
        return p

    def inner_box(self, x0, y0, x1, y1, header, body, tag, fill, edge):
        """Inner box: bold header pinned to the top, body centred below it."""
        self.rbox(x0, y0, x1, y1, fill, edge, 0.8, z=2)
        cx = (x0 + x1) / 2
        if header:
            _, hb, _ = self.fit_text(cx, y1 - PAD_IN, header, tag + "-hdr",
                                     parent=(x0, y0, x1, y1), target=7.0,
                                     weight="bold", va="top")
            body_top = hb[1] - 0.03
        else:
            body_top = y1
        self.fit_text(cx, (y0 + body_top) / 2, body, tag,
                      parent=(x0, y0, x1, body_top), target=BODY_PT)

    def arrow(self, p0, p1, name, fill, edge, lw=1.0, scale=10, z=3,
              target=None, source=None):
        a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=scale,
                            linewidth=lw, facecolor=fill, edgecolor=edge,
                            shrinkA=0, shrinkB=0, zorder=z,
                            joinstyle="miter", capstyle="butt")
        self.ax.add_patch(a)
        self.report.colors_used.update([fill, edge])
        self.arrows.append((a, name, p0, p1, target, source))
        return a

    def line(self, p0, p1, color, lw=1.0, z=2, ls="-"):
        (ln,) = self.ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color,
                             linewidth=lw, zorder=z, solid_capstyle="butt",
                             linestyle=ls)
        self.report.colors_used.add(color)
        self.segs.append((ln, p0, p1))
        return ln

    def inset_image(self, cx, cy, w, h, pil_img, tag, cmap=None):
        fx, fy = (cx - w / 2) / self.W, (cy - h / 2) / self.H
        axi = self.fig.add_axes([fx, fy, w / self.W, h / self.H], zorder=5)
        if cmap is None:
            cmap = "gray" if pil_img.mode == "L" else None
        axi.imshow(pil_img, cmap=cmap, interpolation="lanczos", aspect="auto")
        axi.set_xticks([]); axi.set_yticks([])
        for sp in axi.spines.values():
            sp.set_linewidth(0.5); sp.set_color(self.palette["img_border"])
        return axi

    # -------------------------------------------------------------- checks
    def run_checks(self, min_pt=MIN_PT):
        """Spec-section-8 checks 1-5 (numeric checks are figure-specific)."""
        import math
        rep = self.report
        self.draw()

        # 1+3. text inside parents (enforced while fitting) + min font size
        smallest = min(rep.font_sizes)
        if smallest < min_pt - 1e-9:
            rep.fail(f"FONT SIZE: smallest text {smallest} pt < {min_pt} pt")
        else:
            rep.notes.append(f"min font size {smallest} pt >= {min_pt} pt "
                             f"at print width")

        # 2a. no two text bboxes overlap
        boxes = [(self.bbox_in(t), tag) for t, _, tag in self.texts]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                (ax0, ay0, aw, ah), ta = boxes[i]
                (bx0, by0, bw, bh), tb = boxes[j]
                ox = min(ax0 + aw, bx0 + bw) - max(ax0, bx0)
                oy = min(ay0 + ah, by0 + bh) - max(ay0, by0)
                if ox > 0.015 and oy > 0.015:
                    rep.fail(f"TEXT OVERLAP: [{ta}] and [{tb}] "
                             f"({ox:.3f} x {oy:.3f} in)")

        # 2b. no label overlaps an arrow / plain segment
        def seg_rect_dist(p0, p1, rect):
            x0, y0, w, h = rect
            corners = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]

            def pt_seg(px, py, a, b):
                ax_, ay = a; bx, by = b
                dx, dy = bx - ax_, by - ay
                t = max(0, min(1, ((px - ax_) * dx + (py - ay) * dy) /
                               (dx * dx + dy * dy)))
                return math.hypot(px - (ax_ + t * dx), py - (ay + t * dy))

            best = min(pt_seg(cx_, cy_, p0, p1) for cx_, cy_ in corners)
            if (x0 < max(p0[0], p1[0]) and x0 + w > min(p0[0], p1[0]) and
                    y0 < max(p0[1], p1[1]) and y0 + h > min(p0[1], p1[1])):
                return 0.0
            return best

        for t, _, tag in self.texts:
            rect = self.bbox_in(t)
            for ln, p0, p1 in self.segs:
                d = seg_rect_dist(p0, p1, rect)
                if d < 0.02:
                    rep.fail(f"LABEL/ARROW OVERLAP: [{tag}] touches a line "
                             f"(dist {d:.3f} in)")

        # 4. connector endpoints inside / on their target shapes
        for a, name, p0, p1, target, source in self.arrows:
            if target is None:
                continue
            kind, v, u0, u1 = target
            if kind == "edge_x":
                if abs(p1[0] - v) > 0.02 or not (u0 - 0.02 <= p1[1] <= u1 + 0.02):
                    rep.fail(f"CONNECTOR [{name}] end {p1} not on target edge x={v}")
            elif kind == "edge_y":
                if abs(p1[1] - v) > 0.02 or not (u0 - 0.02 <= p1[0] <= u1 + 0.02):
                    rep.fail(f"CONNECTOR [{name}] end {p1} not on target edge y={v}")
            elif kind == "point":
                if math.hypot(p1[0] - v, p1[1] - u0) > 0.02:
                    rep.fail(f"CONNECTOR [{name}] end {p1} not at target point")
            if source == "circle":
                if not any(math.hypot(p0[0] - cx_, p0[1] - cy_) < 1e-6
                           for cx_, cy_ in self.circle_centres):
                    rep.fail(f"CONNECTOR [{name}] start {p0} not at a circle centre")

        # 5. every colour used is in PALETTE
        unknown = rep.colors_used - set(self.palette.values())
        if unknown:
            rep.fail(f"COLOURS NOT IN PALETTE: {sorted(unknown)}")
        else:
            rep.notes.append(f"all {len(rep.colors_used)} colours used are "
                             f"defined in PALETTE")
        return rep
