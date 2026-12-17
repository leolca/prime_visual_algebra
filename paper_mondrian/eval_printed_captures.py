"""Evaluate all 19 printed-sheet smartphone photos (including multi-painting pages and 90-deg orientations)."""

from __future__ import annotations

import glob
import json
import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import (
    _decode_bch_to_str,
    _decode_rectified_bits_mondrian,
    _solve_homography,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRINT_DIR = os.path.join(BASE_DIR, "printed_captures")
GROUND_TRUTH = {
    "",
    "Math",
    "Mathematics",
    "AAAAAAAAA",
    "Olá!",
    "Olá! ★",
    "MathArts!",
    "Mondrian026",
    "LhOLnd",
    "M5B!o",
    "7q#K9!z2",
    "xP3@vL8*mQ1",
}


def find_candidate_quads(rgb_im: Image.Image) -> list[np.ndarray]:
    arr = np.array(rgb_im, dtype=np.uint8)
    H, W = arr.shape[:2]
    scale = min(1.0, 1200.0 / max(H, W))
    small = cv2.resize(arr, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    sh, sw = gray.shape

    masks = [
        cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 8),
        cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
    ]
    for k in (0.25, 0.35, 0.45, 0.55):
        th = np.percentile(blur, 5) + k * (np.percentile(blur, 95) - np.percentile(blur, 5))
        masks.append((blur < th).astype(np.uint8) * 255)

    cands = []
    for mask in masks:
        cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < 0.005 * sh * sw or area > 0.85 * sh * sw:
                continue
            approx = cv2.approxPolyDP(cnt, 0.025 * cv2.arcLength(cnt, True), True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                pts4 = approx.reshape(4, 2).astype(np.float64)
                s, d = pts4[:, 0] + pts4[:, 1], pts4[:, 0] - pts4[:, 1]
                q = np.array([pts4[np.argmin(s)], pts4[np.argmax(d)], pts4[np.argmax(s)], pts4[np.argmin(d)]], dtype=np.float64)
                lens = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
                if min(lens) < 0.55 * max(lens):
                    continue
                x0, y0 = int(max(0, q[:, 0].min())), int(max(0, q[:, 1].min()))
                x1, y1 = int(min(sw, q[:, 0].max())), int(min(sh, q[:, 1].max()))
                patch = gray[y0:y1, x0:x1]
                if patch.size == 0 or np.percentile(patch, 80) < 90 or np.std(patch) < 25:
                    continue
                ctr = np.mean(q, axis=0)
                q_in = ctr + 0.99 * (q - ctr)
                evals = [
                    gray[int(np.clip(q_in[i][1] + t * (q_in[(i + 1) % 4][1] - q_in[i][1]), 0, sh - 1)),
                         int(np.clip(q_in[i][0] + t * (q_in[(i + 1) % 4][0] - q_in[i][0]), 0, sw - 1))]
                    for i in range(4) for t in np.linspace(0.1, 0.9, 12)
                ]
                cands.append((float(np.median(evals)), -area, q / scale))

    cands.sort(key=lambda x: (x[0], x[1]))
    uniq = []
    for _, _, q in cands:
        if all(np.max(np.abs(q - uq)) > 16 for uq in uniq):
            uniq.append(q)
    return uniq


def decode_all_in_photo(path: str) -> dict:
    im = Image.open(path)
    rgb_im = ImageOps.exif_transpose(im).convert("RGB")
    uniq = find_candidate_quads(rgb_im)

    target_size = 512
    dst = np.array([[0, 0], [target_size - 1, 0], [target_size - 1, target_size - 1], [0, target_size - 1]], dtype=np.float64)

    decoded_regions = []
    for q0 in uniq[:40]:
        ctr = np.mean(q0, axis=0)
        side = float(np.mean([np.linalg.norm(q0[(i + 1) % 4] - q0[i]) for i in range(4)]))
        # Skip if we already decoded a painting at essentially the same center
        if any(np.linalg.norm(ctr - r["center"]) < 0.45 * side for r in decoded_regions):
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
                rx_bits = _decode_rectified_bits_mondrian(
                    arr_rot, n_bits=127, slope_mode="mixed", palette_mode="extended"
                )
                rec, errs = _decode_bch_to_str(rx_bits)
                if errs != -1 and (best is None or errs < best["errs"]):
                    best = {
                        "msg": rec,
                        "valid_gt": rec in GROUND_TRUTH,
                        "errs": errs,
                        "rot_deg": rot_k * 90,
                        "center": ctr,
                        "side_px": round(side, 1),
                    }
                    if errs <= 1 and rec in GROUND_TRUTH:
                        break
            if best is not None and best["errs"] <= 1 and best["valid_gt"]:
                break
        if best is not None:
            decoded_regions.append(best)

    return {
        "file": os.path.basename(path),
        "size": f"{rgb_im.width}x{rgb_im.height}",
        "num_quads": len(uniq),
        "decoded": [
            {k: v for k, v in r.items() if k != "center"}
            for r in decoded_regions
        ],
    }


def main():
    files = sorted(glob.glob(os.path.join(PRINT_DIR, "*.jpg")))
    all_res = []
    for f in files:
        res = decode_all_in_photo(f)
        all_res.append(res)
        msgs = [(d["msg"], d["errs"], d["side_px"]) for d in res["decoded"] if d["valid_gt"]]
        mis = [(d["msg"], d["errs"]) for d in res["decoded"] if not d["valid_gt"]]
        print(f"{res['file']} ({res['size']}): {len(msgs)} valid {msgs}" + (f" | mis={mis}" if mis else ""))

    with open(os.path.join(BASE_DIR, "printed_results.json"), "w", encoding="utf-8") as fp:
        json.dump(all_res, fp, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
