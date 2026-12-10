"""Generate fig0_scheme.png: visual schematic of the 4-level hierarchical Mondrian encoding."""

from __future__ import annotations

import os
import sys
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import (
    EXTENDED_PALETTE,
    PAPER_WHITE,
    FRAME_BLACK,
    WHITENING_MASK_127,
    _splits_6x6_from_bits,
    _internal_slopes,
    _line_intersect,
    _quad_leaves,
    _mid,
)
from pollock_codec import bch127_92_encode

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "fig0_scheme.png")


def build_panels():
    raw = b"MathArts!"
    mb = [(len(raw) >> (3 - b)) & 1 for b in range(4)]
    for byte in raw:
        for b in range(7, -1, -1):
            mb.append((byte >> b) & 1)
    mb.extend([0] * (92 - len(mb)))
    cw = bch127_92_encode(mb)
    tx = [b ^ m for b, m in zip(cw, WHITENING_MASK_127)]

    size = 512
    margin = int(round(size * 0.08))
    span = size - 2 * margin
    xs = [margin + f * span for f in _splits_6x6_from_bits(tx[0:3])]
    ys = [margin + f * span for f in _splits_6x6_from_bits(tx[3:6])]
    vx, hy = _internal_slopes(3.5, seed=2026, slope_mode="data", slope_bits=tx[6:16])

    v_lines = [((xs[c] - 0.5 * span * np.tan(np.radians(vx[c])), margin),
                (xs[c] + 0.5 * span * np.tan(np.radians(vx[c])), size - margin)) for c in range(7)]
    h_lines = [((margin, ys[r] - 0.5 * span * np.tan(np.radians(hy[r]))),
                (size - margin, ys[r] + 0.5 * span * np.tan(np.radians(hy[r])))) for r in range(7)]
    pts = [[_line_intersect(v_lines[c][0], v_lines[c][1], h_lines[r][0], h_lines[r][1]) for c in range(7)] for r in range(7)]

    # Panel 1: Coarse 6x6 + Slanted lines (16 bits: 6 prop + 10 slope)
    im1 = Image.new("RGB", (size, size), PAPER_WHITE)
    d1 = ImageDraw.Draw(im1)
    for c in range(1, 6):
        d1.line([v_lines[c][0], v_lines[c][1]], fill=(28, 76, 163), width=6)
    for r in range(1, 6):
        d1.line([h_lines[r][0], h_lines[r][1]], fill=(212, 43, 35), width=6)
    d1.rectangle([margin, margin, size - margin, size - margin], outline=FRAME_BLACK, width=9)

    # Panel 2: Adaptive subdivisions (36 bits -> 56-104 leaves)
    im2 = Image.new("RGB", (size, size), PAPER_WHITE)
    d2 = ImageDraw.Draw(im2)
    sub_types = [(1 if tx[16 + i] == 0 else 2) if i < 20 else (0 if tx[16 + i] == 0 else 3) for i in range(36)]
    for idx in range(36):
        r, c = divmod(idx, 6)
        tl, tr, br, bl = pts[r][c], pts[r][c + 1], pts[r + 1][c + 1], pts[r + 1][c]
        st = sub_types[idx]
        if idx >= 20:
            d2.polygon([tl, tr, br, bl], fill=(235, 240, 248))
        if st in (1, 3):
            d2.line([_mid(tl, tr), _mid(bl, br)], fill=(80, 80, 80), width=4)
        if st in (2, 3):
            d2.line([_mid(tl, bl), _mid(tr, br)], fill=(80, 80, 80), width=4)
    for c in range(1, 6):
        d2.line([v_lines[c][0], v_lines[c][1]], fill=FRAME_BLACK, width=6)
    for r in range(1, 6):
        d2.line([h_lines[r][0], h_lines[r][1]], fill=FRAME_BLACK, width=6)
    d2.rectangle([margin, margin, size - margin, size - margin], outline=FRAME_BLACK, width=9)

    # Panel 3: Color bits (25 data leaves) vs Decorative leaves
    im3 = Image.new("RGB", (size, size), PAPER_WHITE)
    d3 = ImageDraw.Draw(im3)
    color_bits = tx[52:] + [0]
    c_idx = 0
    sub_lines = []
    data_leaves = 0
    deco_leaves = 0
    for idx in range(36):
        r, c = divmod(idx, 6)
        tl, tr, br, bl = pts[r][c], pts[r][c + 1], pts[r + 1][c + 1], pts[r + 1][c]
        st = sub_types[idx]
        leaves = _quad_leaves(tl, tr, br, bl, st)
        for q in leaves:
            if c_idx < 75:
                val = 0
                for k in range(3):
                    bit = color_bits[c_idx + k] if (c_idx + k) < 75 else 0
                    val = (val << 1) | bit
                c_idx += 3
                data_leaves += 1
                is_data = True
            else:
                val = (idx * 3 + len(leaves)) % 8
                deco_leaves += 1
                is_data = False
            col = tuple(int(v) for v in EXTENDED_PALETTE[val][1])
            d3.polygon(q, fill=col)
            if not is_data:
                # Subtle diagonal hatch / dot to indicate decorative fill
                cx = sum(p[0] for p in q) / 4.0
                cy = sum(p[1] for p in q) / 4.0
                d3.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(20, 20, 20))
        if st in (1, 3):
            sub_lines.append((_mid(tl, tr), _mid(bl, br)))
        if st in (2, 3):
            sub_lines.append((_mid(tl, bl), _mid(tr, br)))
    for p0, p1 in sub_lines:
        d3.line([p0, p1], fill=FRAME_BLACK, width=4)
    for c in range(1, 6):
        d3.line([v_lines[c][0], v_lines[c][1]], fill=FRAME_BLACK, width=6)
    for r in range(1, 6):
        d3.line([h_lines[r][0], h_lines[r][1]], fill=FRAME_BLACK, width=6)
    d3.rectangle([margin, margin, size - margin, size - margin], outline=FRAME_BLACK, width=9)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), dpi=220)
    titles = [
        "1–2. Coarse 6x6 + Slopes\n(6 + 10 = 16 bits)",
        f"3. Cell Subdivisions (36 bits)\n({data_leaves + deco_leaves} total leaf quads)",
        f"4. Palette Fills (75 color bits)\n({data_leaves} data leaves; {deco_leaves} dotted decorative)",
    ]
    for ax, im, title in zip(axes, [im1, im2, im3], titles):
        ax.imshow(im)
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.axis("off")
    plt.tight_layout(pad=0.9)
    plt.savefig(OUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PATH} (data={data_leaves}, deco={deco_leaves}, total={data_leaves+deco_leaves})")


if __name__ == "__main__":
    build_panels()
