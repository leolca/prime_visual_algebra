"""Generate fig_bit_mapping.png: bit array with descriptions above, braces below, and arrows straight to canvas."""

from __future__ import annotations

import os
import sys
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

    fig = plt.figure(figsize=(12.8, 7.6), dpi=220)
    # Top: descriptions + horizontal 127-bit array + braces; Bottom center: encoded canvas
    ax_arr = fig.add_axes([0.03, 0.56, 0.94, 0.39])
    ax_can = fig.add_axes([0.27, 0.03, 0.46, 0.47])

    ax_arr.set_xlim(-0.8, 43.0)
    ax_arr.set_ylim(-0.9, 4.2)
    ax_arr.axis("off")
    ax_arr.set_title("127-bit Whitened BCH Codeword Array  x[0..126]  (half-open slices; no overlap)", fontsize=10.8, fontweight="bold", pad=6)

    # (x0, width, range_str, bit_sample, color, top_desc, target_xy, rad)
    groups = [
        (0.0,  3.2, "0..2",   "".join(str(b) for b in tx[0:3]),   "#1c4ca3", "V strip weights\n(3b)",        (115, 48),  0.18),
        (3.5,  3.2, "3..5",   "".join(str(b) for b in tx[3:6]),   "#22a848", "H strip weights\n(3b)",        (48, 132),  0.14),
        (7.0,  4.8, "6..10",  "".join(str(b) for b in tx[6:11]),  "#d42b23", "V line slopes\n(5b, ±3.5°)",   (169, 250), 0.08),
        (12.1, 4.8, "11..15", "".join(str(b) for b in tx[11:16]), "#b8255f", "H line slopes\n(5b, ±3.5°)",   (280, 175), 0.03),
        (17.2, 6.2, "16..35", "".join(str(b) for b in tx[16:22]) + "…", "#9430b0", "Cells 0..19 V/H\n(20b)",  (240, 110), -0.04),
        (23.7, 5.4, "36..51", "".join(str(b) for b in tx[36:42]) + "…", "#6a4c93", "Cells 20..35 1/2×2\n(16b)", (325, 310), -0.10),
        (29.4, 12.8,"52..126","".join(str(b) for b in tx[52:67]) + "…", "#d98c00", "25 data leaves × 3b (8 colors)\n(75b; +46 decorative leaves)", (310, 405), -0.16),
    ]

    ax_can.imshow(img)
    ax_can.text(256, 532, "Encoded Canvas: \"MathArts!\" (8-color Data-Slope)", ha="center", va="top", fontsize=9.8, fontweight="bold")
    ax_can.axis("off")

    for idx, (x0, w, rng_str, btxt, col, desc, txy, rad) in enumerate(groups):
        xc = x0 + w / 2.0
        # Alternating vertical height for descriptions above array so nothing crowds
        y_desc = 2.65 if idx % 2 == 0 else 3.55
        ax_arr.text(xc, y_desc, desc, ha="center", va="center", fontsize=8.0, fontweight="bold", color=col)
        ax_arr.plot([xc, xc], [1.62, y_desc - 0.36], color=col, lw=1.0, ls=":", alpha=0.7)

        # Bit-array block
        rect = Rectangle((x0, 0.25), w, 1.0, facecolor="#f4f6f9", edgecolor=col, lw=1.8)
        ax_arr.add_patch(rect)
        ax_arr.text(xc, 1.35, f"x[{rng_str}]", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=col)
        ax_arr.text(xc, 0.75, btxt, ha="center", va="center", fontsize=7.5, family="monospace", color="#222222")

        # Brace directly under the bit-array block
        draw_brace(ax_arr, x0 + 0.08, x0 + w - 0.08, 0.16, 0.55, col)

        # Arrow directly from brace tip straight down to canvas feature
        con = ConnectionPatch(
            xyA=(xc, -0.42), coordsA=ax_arr.transData,
            xyB=txy, coordsB=ax_can.transData,
            arrowstyle="-|>,head_length=0.55,head_width=0.32",
            color=col, lw=1.7, alpha=0.88,
            connectionstyle=f"arc3,rad={rad}",
        )
        fig.add_artist(con)
        ax_can.plot(txy[0], txy[1], "o", color=col, markersize=5.8, markeredgecolor="white", markeredgewidth=1.2)

    plt.savefig(OUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
