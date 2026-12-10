"""Generate fig_grid_weights.png: grayed-out canvas highlighting V lines (x[0:3]) and H lines (x[3:6])."""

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
    encode_message_mondrian,
    _splits_6x6_from_bits,
    _internal_slopes,
)

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "fig_grid_weights.png")


def main() -> None:
    img, tx = encode_message_mondrian("MathArts!", size=512, max_slope_deg=3.5, slope_mode="data", palette_mode="extended")
    arr = np.array(img, dtype=np.float32)
    # Grayed-out muted background canvas
    gray_val = np.mean(arr, axis=2, keepdims=True)
    muted = (0.82 * 245.0 + 0.18 * gray_val).repeat(3, axis=2).astype(np.uint8)

    size = 512
    margin = int(round(size * 0.08))
    span = size - 2 * margin
    xs = [margin + f * span for f in _splits_6x6_from_bits(tx[0:3])]
    ys = [margin + f * span for f in _splits_6x6_from_bits(tx[3:6])]
    vx, hy = _internal_slopes(3.5, seed=2026, slope_mode="data", slope_bits=tx[6:16])

    v_weights = []
    for b in tx[0:3]:
        v_weights.extend([0.65, 1.35] if b == 0 else [1.35, 0.65])
    h_weights = []
    for b in tx[3:6]:
        h_weights.extend([0.65, 1.35] if b == 0 else [1.35, 0.65])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2), dpi=220)

    # Left: Vertical lines controlled by x[0:3]
    ax = axes[0]
    ax.imshow(muted)
    for c in range(1, 6):
        dx = 0.5 * span * np.tan(np.radians(vx[c]))
        ax.plot([xs[c] - dx, xs[c] + dx], [margin, size - margin], color="#1c4ca3", lw=3.2)
        ax.plot(xs[c], size / 2, "o", color="#1c4ca3", markersize=6, markeredgecolor="white", markeredgewidth=1.0)
        ax.text(xs[c], size - margin + 18, f"x{c}", ha="center", va="top", fontsize=9, fontweight="bold", color="#1c4ca3")
    # Show strip weights w0..w5 at top
    for j in range(6):
        xm = 0.5 * (xs[j] + xs[j + 1])
        ax.text(xm, margin - 14, f"w{j}={v_weights[j]:.2f}", ha="center", va="bottom", fontsize=7.5, color="#1c4ca3", rotation=22)
    ax.set_title(f"Vertical Lines x1..x5 from x[0:3]={''.join(str(b) for b in tx[0:3])}\n(weights w0..w5 -> cumulative positions)", fontsize=9.8, pad=10)
    ax.axis("off")

    # Right: Horizontal lines controlled by x[3:6]
    ax = axes[1]
    ax.imshow(muted)
    for r in range(1, 6):
        dy = 0.5 * span * np.tan(np.radians(hy[r]))
        ax.plot([margin, size - margin], [ys[r] - dy, ys[r] + dy], color="#d42b23", lw=3.2)
        ax.plot(size / 2, ys[r], "o", color="#d42b23", markersize=6, markeredgecolor="white", markeredgewidth=1.0)
        ax.text(size - margin + 10, ys[r], f"y{r}", ha="left", va="center", fontsize=9, fontweight="bold", color="#d42b23")
    for j in range(6):
        ym = 0.5 * (ys[j] + ys[j + 1])
        ax.text(margin - 8, ym, f"h{j}={h_weights[j]:.2f}", ha="right", va="center", fontsize=7.5, color="#d42b23")
    ax.set_title(f"Horizontal Lines y1..y5 from x[3:6]={''.join(str(b) for b in tx[3:6])}\n(weights h0..h5 -> cumulative positions)", fontsize=9.8, pad=10)
    ax.axis("off")

    plt.tight_layout(pad=1.0)
    plt.savefig(OUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
