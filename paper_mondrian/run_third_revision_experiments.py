"""Third-revision experiments addressing /tmp/review.md:
1. Exact BCH(127,92,t=5) generator polynomial + hardware/software environment
2. Intermediate resolutions (256, 320, 384, 448, 512) x 50 trials
3. 20 random 92-bit payloads x 10 trials = 200 trials + BCH outcome breakdown
4. Combined 2D stress (noise sigma x perspective p) x 50 trials/cell
5. Geometric reconstruction error metrics (line position px, slope deg)
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import PIL
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import (
    WHITENING_MASK_127,
    encode_bits_mondrian,
    encode_message_mondrian,
    decode_bits_mondrian,
    decode_message_mondrian,
    apply_perspective_rts_distortion,
    _internal_slopes,
    _splits_6x6_from_bits,
    _rectify_mondrian,
    _find_slanted_coarse_lines,
)
from pollock_codec import _build_bch_127_92_gen, bch127_92_encode, bch127_92_decode

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def clopper_pearson_95(k: int, n: int) -> tuple[float, float]:
    # Normal/Wilson-like exact beta quantile via math/scipy-free binary search? Use simple Wilson/exact check or scipy if available
    try:
        from scipy.stats import beta
        lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
        hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
        return round(100 * lo, 1), round(100 * hi, 1)
    except Exception:
        z = 1.96
        p = k / n
        denom = 1 + z * z / n
        ctr = (p + z * z / (2 * n)) / denom
        half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
        return round(100 * max(0.0, ctr - half), 1), round(100 * min(1.0, ctr + half), 1)


def test_intermediate_resolutions() -> list:
    rng = np.random.default_rng(303)
    msg = "MathArts!"
    out = []
    for sz in [256, 320, 384, 448, 512]:
        for pmode in ["classic", "extended"]:
            canvas, _ = encode_message_mondrian(msg, size=sz, max_slope_deg=4.5, slope_mode="mixed", palette_mode=pmode)
            ok = 0
            trials = 50
            for t in range(trials):
                dist = apply_perspective_rts_distortion(
                    canvas,
                    angle_deg=float(rng.uniform(-35, 35)),
                    scale=float(rng.uniform(0.80, 1.20)),
                    perspective=float(rng.uniform(-0.10, 0.10)),
                    noise_std=8.0,
                    jpeg_quality=75,
                    brightness=float(rng.uniform(0.75, 1.05)),
                    seed=t + 3000,
                )
                rec, _ = decode_message_mondrian(dist, slope_mode="mixed", palette_mode=pmode)
                if rec == msg:
                    ok += 1
            ci = clopper_pearson_95(ok, trials)
            out.append({"size": sz, "palette": pmode, "ok": ok, "trials": trials, "pct": round(100 * ok / trials, 1), "ci95": ci})
    return out


def test_random_payloads() -> list:
    rng = np.random.default_rng(404)
    out = []
    for smode, pmode, ang in [("mixed", "extended", 4.5), ("data", "classic", 3.5)]:
        valid_ok = decode_fail = miscorr = 0
        trials_per_payload = 10
        n_payloads = 20
        for p_idx in range(n_payloads):
            mbits = rng.integers(0, 2, size=92).tolist()
            cw = bch127_92_encode(mbits)
            tx = [b ^ m for b, m in zip(cw, WHITENING_MASK_127)]
            canvas = encode_bits_mondrian(tx, size=512, max_slope_deg=ang, slope_mode=smode, palette_mode=pmode)
            for t in range(trials_per_payload):
                dist = apply_perspective_rts_distortion(
                    canvas,
                    angle_deg=float(rng.uniform(-35, 35)),
                    scale=float(rng.uniform(0.80, 1.20)),
                    perspective=float(rng.uniform(-0.10, 0.10)),
                    noise_std=8.0,
                    jpeg_quality=75,
                    brightness=float(rng.uniform(0.75, 1.05)),
                    seed=p_idx * 100 + t,
                )
                rx = decode_bits_mondrian(dist, n_bits=127, slope_mode=smode, palette_mode=pmode)
                rec_m, errs = bch127_92_decode([b ^ m for b, m in zip(rx, WHITENING_MASK_127)])
                if errs == -1:
                    decode_fail += 1
                elif rec_m == mbits:
                    valid_ok += 1
                else:
                    miscorr += 1
        tot = n_payloads * trials_per_payload
        out.append({
            "mode": f"{pmode}/{smode}",
            "valid_ok": valid_ok,
            "decode_fail": decode_fail,
            "miscorrection": miscorr,
            "trials": tot,
            "pct": round(100 * valid_ok / tot, 1),
            "ci95": clopper_pearson_95(valid_ok, tot),
        })
    return out


def test_combined_2d_and_geom_errors() -> dict:
    rng = np.random.default_rng(505)
    msg = "MathArts!"
    canvas, tx = encode_message_mondrian(msg, size=512, max_slope_deg=3.5, slope_mode="data", palette_mode="extended")
    grid_2d = []
    for sig in [0.0, 10.0, 20.0]:
        for persp in [0.00, 0.10, 0.20]:
            ok = 0
            trials = 50
            for t in range(trials):
                dist = apply_perspective_rts_distortion(
                    canvas,
                    angle_deg=float(rng.uniform(-35, 35)),
                    scale=float(rng.uniform(0.80, 1.20)),
                    perspective=persp,
                    noise_std=sig,
                    jpeg_quality=75,
                    brightness=float(rng.uniform(0.75, 1.05)),
                    seed=t + 4000,
                )
                rec, _ = decode_message_mondrian(dist, slope_mode="data", palette_mode="extended")
                if rec == msg:
                    ok += 1
            grid_2d.append({"sigma": sig, "persp": persp, "ok": ok, "trials": trials, "pct": round(100 * ok / trials, 1)})

    # Geometric reconstruction errors (line-position error in px on 512x512, slope error in deg)
    true_xs = [f * 511.0 for f in _splits_6x6_from_bits(tx[0:3])]
    true_ys = [f * 511.0 for f in _splits_6x6_from_bits(tx[3:6])]
    true_vx, true_hy = _internal_slopes(3.5, seed=2026, slope_mode="data", slope_bits=tx[6:16])

    geom_errs = []
    for sig in [8.0, 25.0, 30.0]:
        pos_errs = []
        ang_errs = []
        for t in range(50):
            dist = apply_perspective_rts_distortion(
                canvas,
                angle_deg=float(rng.uniform(-35, 35)),
                scale=float(rng.uniform(0.80, 1.20)),
                perspective=0.08,
                noise_std=sig,
                jpeg_quality=75,
                brightness=float(rng.uniform(0.75, 1.05)),
                seed=t + 5000,
            )
            rect = _rectify_mondrian(dist, target_size=512)
            arr = np.array(rect, dtype=np.float32)
            gray = np.mean(arr, axis=2)
            sat = np.max(arr, axis=2) - np.min(arr, axis=2)
            hi = np.percentile(gray, 90)
            dark = (gray < 0.45 * hi) & (sat < 60.0)
            vl = _find_slanted_coarse_lines(dark, axis=0)
            hl = _find_slanted_coarse_lines(dark, axis=1)
            for c in range(1, 6):
                xm = 0.5 * (vl[c][0][0] + vl[c][1][0])
                ang = math.degrees(math.atan2(vl[c][1][0] - vl[c][0][0], vl[c][1][1] - vl[c][0][1]))
                pos_errs.append(abs(xm - true_xs[c]))
                ang_errs.append(abs(ang - true_vx[c]))
            for r in range(1, 6):
                ym = 0.5 * (hl[r][0][1] + hl[r][1][1])
                ang = math.degrees(math.atan2(hl[r][1][1] - hl[r][0][1], hl[r][1][0] - hl[r][0][0]))
                pos_errs.append(abs(ym - true_ys[r]))
                ang_errs.append(abs(ang - true_hy[r]))
        geom_errs.append({
            "sigma": sig,
            "mae_pos_px": round(float(np.mean(pos_errs)), 2),
            "mae_ang_deg": round(float(np.mean(ang_errs)), 2),
        })
    return {"grid_2d": grid_2d, "geom_errs": geom_errs}


if __name__ == "__main__":
    bch_gen = _build_bch_127_92_gen()
    env = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
        "bch_gen_len": len(bch_gen),
        "bch_gen_hex": hex(int("".join(str(b) for b in bch_gen), 2)),
    }
    print("ENV:", env)
    res_inter = test_intermediate_resolutions()
    print("INTERMEDIATE_RES:", json.dumps(res_inter, indent=2))
    rand_p = test_random_payloads()
    print("RANDOM_PAYLOADS:", json.dumps(rand_p, indent=2))
    comb = test_combined_2d_and_geom_errors()
    print("COMBINED_AND_GEOM:", json.dumps(comb, indent=2))
    with open(os.path.join(OUT_DIR, "third_revision_results.json"), "w") as f:
        json.dump({"env": env, "intermediate_res": res_inter, "random_payloads": rand_p, "combined_geom": comb}, f, indent=2)
