"""Generate fig_bit_mapping.png: bitstream-to-canvas schematic with arrows."""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, ConnectionPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import encode_message_mondrian

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "fig_bit_mapping.png")


def main() -> None:
    img, tx = encode_message_mondrian("MathArts!", size=512, max_slope_deg=3.5, slope_mode="data", palette_mode="extended")
    bits_str = "".join(str(b) for b in tx)

    fig = plt.figure(figsize=(12.6, 5.4), dpi=220)
    ax_left = fig.add_axes([0.02, 0.06, 0.46, 0.86])
    ax_right = fig.add_axes([0.55, 0.06, 0.42, 0.86])

    ax_left.set_xlim(0, 10)
    ax_left.set_ylim(0, 10)
    ax_left.axis("off")
    ax_left.set_title("Whitened BCH(127,92) Codeword  x = c ⊕ w  (127 bits)", fontsize=10.5, fontweight="bold", pad=8)

    blocks = [
        (8.2, "x[0:3]  (3 bits)", "Col strip pairs (0,1), (2,3), (4,5)", bits_str[0:3], "#1c4ca3", (95, 42)),
        (6.5, "x[3:6]  (3 bits)", "Row strip pairs (0,1), (2,3), (4,5)", bits_str[3:6], "#22a848", (42, 130)),
        (4.8, "x[6:16] (10 bits)", "5 V + 5 H internal slopes (±3.5°)", bits_str[6:16], "#d42b23", (169, 255)),
        (3.1, "x[16:52] (36 bits)", "Cell subdivisions (36 coarse cells)", bits_str[16:34] + "...", "#9430b0", (265, 290)),
        (1.2, "x[52:127] (75 bits)", "25 data leaves × 3 bits (8 colors)\n(+ 46 decorative palette leaves)", bits_str[52:73] + "...", "#d98c00", (310, 395)),
    ]

    ax_right.imshow(img)
    ax_right.set_title("Encoded Canvas: \"MathArts!\" (8-color Data-Slope)", fontsize=10.5, fontweight="bold", pad=8)
    ax_right.axis("off")

    for y, label, desc, sample, col, target_xy in blocks:
        h = 1.25 if "decorative" not in desc else 1.45
        box = FancyBboxPatch((0.3, y - h / 2), 9.2, h, boxstyle="round,pad=0.12,rounding_size=0.18",
                             facecolor="#f7f8fa", edgecolor=col, linewidth=2.0)
        ax_left.add_patch(box)
        ax_left.text(0.55, y + h * 0.18, f"{label}  —  {desc}", fontsize=8.5, fontweight="bold", color=col, va="center")
        ax_left.text(0.55, y - h * 0.24, f"bits: {sample}", fontsize=8.0, family="monospace", color="#222222", va="center")

        # Arrow from right edge of left box to target feature on canvas
        con = ConnectionPatch(
            xyA=(9.6, y), coordsA=ax_left.transData,
            xyB=target_xy, coordsB=ax_right.transData,
            arrowstyle="-|>,head_length=0.6,head_width=0.35",
            color=col, lw=1.8, alpha=0.88,
            connectionstyle="arc3,rad=0.06",
        )
        fig.add_artist(con)
        ax_right.plot(target_xy[0], target_xy[1], "o", color=col, markersize=6, markeredgecolor="white", markeredgewidth=1.2)

    plt.savefig(OUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
