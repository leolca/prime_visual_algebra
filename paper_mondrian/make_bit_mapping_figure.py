"""Generate fig_bit_mapping.png: explicit 127-bit array with braces and arrows to the Mondrian canvas."""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import encode_message_mondrian

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "fig_bit_mapping.png")


def draw_brace(ax, x0, x1, y, height, color, lw=1.6):
    xm = 0.5 * (x0 + x1)
    xs = [x0, x0, xm - 0.15, xm, xm + 0.15, x1, x1]
    ys = [y, y - height * 0.55, y - height * 0.55, y - height, y - height * 0.55, y - height * 0.55, y]
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round")


def main() -> None:
    img, tx = encode_message_mondrian("MathArts!", size=512, max_slope_deg=3.5, slope_mode="data", palette_mode="extended")

    fig = plt.figure(figsize=(13.0, 6.0), dpi=220)
    # Top: horizontal 127-bit array with braces; Bottom-right: encoded canvas; Bottom-left: callout labels
    ax_arr = fig.add_axes([0.03, 0.56, 0.94, 0.38])
    ax_lbl = fig.add_axes([0.03, 0.04, 0.46, 0.48])
    ax_can = fig.add_axes([0.54, 0.04, 0.43, 0.48])

    ax_arr.set_xlim(-0.5, 42.5)
    ax_arr.set_ylim(-2.4, 2.2)
    ax_arr.axis("off")
    ax_arr.set_title("127-bit Whitened BCH Codeword Array  x[0..126]  (half-open slices; no bit overlap)", fontsize=10.5, fontweight="bold", pad=6)

    # Represent the 127-bit array visually in 42 proportional slots with exact index ranges
    # Groups: (x_start, width, range_str, bit_sample, color, role, target_xy)
    groups = [
        (0.0,  3.0, "0..2",   "".join(str(b) for b in tx[0:3]),   "#1c4ca3", "x[0:3] (3b): Vertical strip weights w0..w5 (x1..x5)", (115, 45)),
        (3.2,  3.0, "3..5",   "".join(str(b) for b in tx[3:6]),   "#22a848", "x[3:6] (3b): Horizontal strip weights h0..h5 (y1..y5)", (45, 132)),
        (6.4,  4.5, "6..10",  "".join(str(b) for b in tx[6:11]),  "#d42b23", "x[6:11] (5b): Vertical line angles θ1..θ5 (±3.5°)", (169, 250)),
        (11.1, 4.5, "11..15", "".join(str(b) for b in tx[11:16]), "#b8255f", "x[11:16] (5b): Horizontal line angles φ1..φ5 (±3.5°)", (280, 175)),
        (15.8, 6.0, "16..35", "".join(str(b) for b in tx[16:22]) + "…", "#9430b0", "x[16:36] (20b): Coarse cells 0..19 (V-split vs H-split)", (240, 110)),
        (22.0, 5.2, "36..51", "".join(str(b) for b in tx[36:42]) + "…", "#6a4c93", "x[36:52] (16b): Coarse cells 20..35 (unsplit vs 2×2)", (325, 310)),
        (27.4, 14.2,"52..126","".join(str(b) for b in tx[52:68]) + "…", "#d98c00", "x[52:127] (75b): 25 data leaves × 3b (8 colors; +46 deco.)", (310, 405)),
    ]

    ax_lbl.set_xlim(0, 10)
    ax_lbl.set_ylim(0, 7.6)
    ax_lbl.axis("off")

    ax_can.imshow(img)
    ax_can.set_title("Encoded Canvas: \"MathArts!\" (8-color Data-Slope)", fontsize=10.0, fontweight="bold", pad=4)
    ax_can.axis("off")

    for idx, (x0, w, rng_str, btxt, col, role, txy) in enumerate(groups):
        # Draw bit-array block
        rect = Rectangle((x0, 0.35), w, 1.0, facecolor="#f4f6f9", edgecolor=col, lw=1.8)
        ax_arr.add_patch(rect)
        ax_arr.text(x0 + w / 2, 1.55, f"x[{rng_str}]", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)
        ax_arr.text(x0 + w / 2, 0.85, btxt, ha="center", va="center", fontsize=7.5, family="monospace", color="#222222")
        draw_brace(ax_arr, x0 + 0.08, x0 + w - 0.08, 0.25, 0.55, col)

        # Label row on bottom-left
        yl = 6.9 - idx * 1.02
        ax_lbl.text(0.2, yl, role, fontsize=8.3, fontweight="bold", color=col, va="center")

        # Arrow from brace tip to role text
        con_top = ConnectionPatch(
            xyA=(x0 + w / 2, -0.35), coordsA=ax_arr.transData,
            xyB=(0.1 + idx * 0.15, yl + 0.22), coordsB=ax_lbl.transData,
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            color=col, lw=1.2, alpha=0.65,
            connectionstyle="arc3,rad=0.05",
        )
        fig.add_artist(con_top)

        # Arrow from role text to canvas feature
        con_can = ConnectionPatch(
            xyA=(9.7, yl), coordsA=ax_lbl.transData,
            xyB=txy, coordsB=ax_can.transData,
            arrowstyle="-|>,head_length=0.55,head_width=0.32",
            color=col, lw=1.6, alpha=0.88,
            connectionstyle="arc3,rad=0.05",
        )
        fig.add_artist(con_can)
        ax_can.plot(txy[0], txy[1], "o", color=col, markersize=5.5, markeredgecolor="white", markeredgewidth=1.1)

    plt.savefig(OUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
