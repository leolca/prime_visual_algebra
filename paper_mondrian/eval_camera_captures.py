"""Evaluate all 12 real smartphone screen captures and generate fig5_camera_captures.png."""

from __future__ import annotations

import glob
import json
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import decode_camera_mondrian

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAP_DIR = os.path.join(BASE_DIR, "camera_captures")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main() -> None:
    files = sorted(glob.glob(os.path.join(CAP_DIR, "*.jpg")))
    results = []
    for f in files:
        im = Image.open(f)
        im_ex = ImageOps.exif_transpose(im).convert("RGB")
        rec, errs, quad = decode_camera_mondrian(im, slope_mode="mixed", palette_mode="extended")
        area_frac = 0.0
        if quad is not None:
            x, y = quad[:, 0], quad[:, 1]
            poly_area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
            area_frac = round(100.0 * poly_area / (im_ex.width * im_ex.height), 2)
        results.append({
            "file": os.path.basename(f),
            "size": f"{im_ex.width}x{im_ex.height}",
            "decoded": rec if errs != -1 else None,
            "bch_errs": errs,
            "area_pct": area_frac,
        })
        print(results[-1])

    with open(os.path.join(FIG_DIR, "camera_results.json"), "w") as fp:
        json.dump(results, fp, indent=2)

    # Pick 4 representative photos for Fig 5
    picks = [
        ("IMG_20261204_163147.jpg", "Close-up: 'MathArts!' (0 BCH errs)"),
        ("IMG_20261204_163154.jpg", "Oblique: 'MathArts!' (1 BCH err)"),
        ("IMG_20261204_163545.jpg", "Moire/angle: 'BinaryXOR' (1 BCH err)"),
        ("IMG_20261204_163613.jpg", "Wide desk (1.9% area): Fail"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.1), dpi=200)
    for ax, (fname, title) in zip(axes, picks):
        p = os.path.join(CAP_DIR, fname)
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        _, errs, quad = decode_camera_mondrian(im, slope_mode="mixed", palette_mode="extended")
        vis = im.copy()
        if quad is not None:
            draw = ImageDraw.Draw(vis)
            pts = [tuple(pt) for pt in quad.tolist()] + [tuple(quad[0].tolist())]
            draw.line(pts, fill=(0, 255, 120), width=16)
        vis.thumbnail((800, 800))
        ax.imshow(vis)
        ax.set_title(title, fontsize=8.8, pad=5)
        ax.axis("off")
    plt.tight_layout(pad=0.8)
    plt.savefig(os.path.join(FIG_DIR, "fig5_camera_captures.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
