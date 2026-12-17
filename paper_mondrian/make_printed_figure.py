"""Generate fig6_printed_captures.png showing 4 representative printed A4 smartphone captures."""

from __future__ import annotations

import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_printed_captures import GROUND_TRUTH, find_candidate_quads
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import _decode_bch_to_str, _decode_rectified_bits_mondrian, _solve_homography

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRINT_DIR = os.path.join(BASE_DIR, "printed_captures")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def annotate_photo(path: str) -> Image.Image:
    rgb_im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    uniq = find_candidate_quads(rgb_im)
    target_size = 512
    dst = np.array([[0, 0], [target_size - 1, 0], [target_size - 1, target_size - 1], [0, target_size - 1]], dtype=np.float64)

    decoded_centers = []
    good_quads = []
    fail_quads = []
    for q0 in uniq[:40]:
        ctr = np.mean(q0, axis=0)
        side = float(np.mean([np.linalg.norm(q0[(i + 1) % 4] - q0[i]) for i in range(4)]))
        if any(np.linalg.norm(ctr - c) < 0.45 * side for c in decoded_centers):
            continue
        best = None
        for sc in (1.0, 0.985, 1.015):
            q = ctr + sc * (q0 - ctr)
            Hmat = _solve_homography(q, dst)
            rect = rgb_im.transform(
                (target_size, target_size),
                Image.Transform.PERSPECTIVE,
                tuple(Hmat.flatten()[:8].tolist()),
                resample=Image.Resampling.BILINEAR,
            )
            rect_arr = np.array(rect, dtype=np.float32)
            for rot_k in (0, 1, 2, 3):
                arr_rot = np.rot90(rect_arr, k=rot_k) if rot_k else rect_arr
                rx_bits = _decode_rectified_bits_mondrian(arr_rot, n_bits=127, slope_mode="mixed", palette_mode="extended")
                rec, errs = _decode_bch_to_str(rx_bits)
                if errs != -1 and rec in GROUND_TRUTH and (best is None or errs < best[0]):
                    best = (errs, q)
                    if errs <= 1:
                        break
            if best is not None and best[0] <= 1:
                break
        decoded_centers.append(ctr)
        if best is not None:
            good_quads.append(best[1])
        else:
            fail_quads.append(q0)

    vis = rgb_im.copy()
    draw = ImageDraw.Draw(vis)
    for q in fail_quads:
        pts = [tuple(pt) for pt in q.tolist()] + [tuple(q[0].tolist())]
        draw.line(pts, fill=(235, 70, 50), width=14)
    for q in good_quads:
        pts = [tuple(pt) for pt in q.tolist()] + [tuple(q[0].tolist())]
        draw.line(pts, fill=(0, 235, 110), width=18)
    if vis.width > vis.height:
        vis = vis.rotate(-90, expand=True)
    vis.thumbnail((900, 900))
    return vis


def main() -> None:
    picks = [
        ("IMG_20261217_114918.jpg", "Overhead 70 mm (Page 1): 6/6"),
        ("IMG_20261217_114947.jpg", "Overhead 70 mm (Page 2): 5/6"),
        ("IMG_20261217_114950.jpg", "Oblique + glare (Page 2): 1/6"),
        ("IMG_20261217_115017.jpg", "12-up 48 mm (Page 3): 5/12"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.8), dpi=200)
    for ax, (fname, title) in zip(axes, picks):
        vis = annotate_photo(os.path.join(PRINT_DIR, fname))
        ax.imshow(vis)
        ax.set_title(title, fontsize=9.0, pad=5)
        ax.axis("off")
    plt.tight_layout(pad=0.7)
    out = os.path.join(FIG_DIR, "fig6_printed_captures.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
