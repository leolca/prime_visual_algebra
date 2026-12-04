"""Comprehensive revision experiments for the Leonardo Mondrian Visual Codec paper:
1. CIELAB Delta-E & Euclidean RGB separation
2. Failure-boundary stress sweeps (noise sigma, perspective, JPEG quality) + QR baseline
3. Edge-case payloads (empty, 1-char, 11-byte max, all-zeros, high-entropy) & multi-resolution (256, 512, 1024)
4. Encode/decode runtime timings & operational envelope checks
"""

from __future__ import annotations

import json
import os
import sys
import time
import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import (
    DE_STIJL_PALETTE,
    EXTENDED_PALETTE,
    PAPER_WHITE,
    encode_bits_mondrian,
    encode_message_mondrian,
    decode_bits_mondrian,
    decode_message_mondrian,
    apply_perspective_rts_distortion,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def compute_palette_metrics() -> dict:
    def pair_stats(pal_list):
        rgbs = np.array([c[1] for c in pal_list], dtype=np.uint8).reshape(1, -1, 3)
        labs = cv2.cvtColor(rgbs, cv2.COLOR_RGB2Lab).reshape(-1, 3).astype(np.float64)
        # Convert OpenCV uint8 Lab to standard CIELAB (L* in [0,100], a*,b* in [-128,127])
        labs[:, 0] *= 100.0 / 255.0
        labs[:, 1] -= 128.0
        labs[:, 2] -= 128.0
        rgb_f = rgbs.reshape(-1, 3).astype(np.float64)

        d_rgb = np.linalg.norm(rgb_f[:, None, :] - rgb_f[None, :, :], axis=2)
        d_lab = np.linalg.norm(labs[:, None, :] - labs[None, :, :], axis=2)
        np.fill_diagonal(d_rgb, 1e9)
        np.fill_diagonal(d_lab, 1e9)
        i_r, j_r = np.unravel_index(np.argmin(d_rgb), d_rgb.shape)
        i_l, j_l = np.unravel_index(np.argmin(d_lab), d_lab.shape)
        return {
            "min_rgb": round(float(d_rgb[i_r, j_r]), 2),
            "min_rgb_pair": f"{pal_list[i_r][0]}-{pal_list[j_r][0]}",
            "min_delta_e": round(float(d_lab[i_l, j_l]), 2),
            "min_delta_e_pair": f"{pal_list[i_l][0]}-{pal_list[j_l][0]}",
        }

    rejected_orange = [("Yellow", np.array([242, 196, 28])), ("Orange", np.array([238, 122, 24]))]
    return {
        "classic": pair_stats(DE_STIJL_PALETTE),
        "extended": pair_stats(EXTENDED_PALETTE),
        "rejected_yellow_orange": pair_stats(rejected_orange),
    }


def make_qr_image(msg: str, size: int = 512) -> Image.Image:
    enc = cv2.QRCodeEncoder_create()
    qr = enc.encode(msg)
    # Pad with white margin matching Mondrian's 8% outer margin
    margin = int(round(size * 0.08))
    inner = size - 2 * margin
    qr_resized = cv2.resize(qr, (inner, inner), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((size, size, 3), PAPER_WHITE, dtype=np.uint8)
    qr_rgb = cv2.cvtColor(qr_resized, cv2.COLOR_GRAY2RGB)
    canvas[margin:margin + inner, margin:margin + inner] = qr_rgb
    return Image.fromarray(canvas)


def decode_qr_image(img: Image.Image) -> str:
    det = cv2.QRCodeDetector()
    arr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    val, _, _ = det.detectAndDecode(arr)
    return val or ""


def run_stress_sweeps() -> dict:
    msg = "MathArts!"
    trials = 30
    rng = np.random.default_rng(123)

    m_ext, _ = encode_message_mondrian(msg, size=512, max_slope_deg=4.5, slope_mode="mixed", palette_mode="extended")
    m_cls, _ = encode_message_mondrian(msg, size=512, max_slope_deg=4.5, slope_mode="mixed", palette_mode="classic")
    m_dat, cw_dat = encode_message_mondrian(msg, size=512, max_slope_deg=3.5, slope_mode="data", palette_mode="extended")
    qr_img = make_qr_image(msg, size=512)

    def eval_sweep(param_name: str, values: list):
        out = []
        for v in values:
            ok_cls = ok_ext = ok_dat = ok_qr = 0
            slope_bits_ok = 0
            for t in range(trials):
                kw = dict(
                    angle_deg=float(rng.uniform(-35, 35)),
                    scale=float(rng.uniform(0.80, 1.20)),
                    perspective=0.08 if param_name != "perspective" else float(v),
                    noise_std=8.0 if param_name != "noise_std" else float(v),
                    jpeg_quality=75 if param_name != "jpeg_quality" else int(v),
                    brightness=float(rng.uniform(0.75, 1.05)),
                    seed=t + 1000,
                )
                if decode_message_mondrian(apply_perspective_rts_distortion(m_cls, **kw), slope_mode="mixed", palette_mode="classic")[0] == msg:
                    ok_cls += 1
                if decode_message_mondrian(apply_perspective_rts_distortion(m_ext, **kw), slope_mode="mixed", palette_mode="extended")[0] == msg:
                    ok_ext += 1
                d_dat = apply_perspective_rts_distortion(m_dat, **kw)
                if decode_message_mondrian(d_dat, slope_mode="data", palette_mode="extended")[0] == msg:
                    ok_dat += 1
                rx_dat = decode_bits_mondrian(d_dat, n_bits=127, slope_mode="data", palette_mode="extended")
                slope_bits_ok += sum(int(a == b) for a, b in zip(cw_dat[6:16], rx_dat[6:16]))
                if decode_qr_image(apply_perspective_rts_distortion(qr_img, **kw)) == msg:
                    ok_qr += 1
            out.append({
                "val": v,
                "classic_pct": round(100.0 * ok_cls / trials, 1),
                "extended_pct": round(100.0 * ok_ext / trials, 1),
                "data_pct": round(100.0 * ok_dat / trials, 1),
                "slope_bit_pct": round(100.0 * slope_bits_ok / (10 * trials), 2),
                "qr_pct": round(100.0 * ok_qr / trials, 1),
            })
        return out

    sweeps = {
        "noise_std": eval_sweep("noise_std", [0, 5, 10, 15, 20, 25, 30, 35]),
        "perspective": eval_sweep("perspective", [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]),
        "jpeg_quality": eval_sweep("jpeg_quality", [90, 75, 60, 45, 30, 20, 10]),
    }

    # Plot Fig 4: 3 stress sweeps comparing Classic, Extended, Data-Slope, and QR baseline
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=220)
    specs = [
        ("noise_std", "Gaussian Noise σ", False),
        ("perspective", "Perspective Skew", False),
        ("jpeg_quality", "JPEG Quality (higher = cleaner)", True),
    ]
    for ax, (key, xlabel, invert_x) in zip(axes, specs):
        rows = sweeps[key]
        xs = [r["val"] for r in rows]
        ax.plot(xs, [r["classic_pct"] for r in rows], "o-", label="Mondrian Classic (4c)", color="#1c4ca3", lw=2)
        ax.plot(xs, [r["extended_pct"] for r in rows], "s-", label="Mondrian Extended (8c)", color="#22a848", lw=2)
        ax.plot(xs, [r["data_pct"] for r in rows], "^--", label="Mondrian Data-Slope", color="#d42b23", lw=1.8)
        ax.plot(xs, [r["qr_pct"] for r in rows], "d:", label="QR Baseline (OpenCV)", color="#444444", lw=1.8)
        ax.axhline(95, color="#999999", ls="--", lw=0.9)
        ax.axhline(50, color="#bbbbbb", ls=":", lw=0.9)
        if invert_x:
            ax.invert_xaxis()
        ax.set_ylim(-5, 106)
        ax.set_xlabel(xlabel, fontsize=9.2)
        ax.set_ylabel("Exact Recovery (%)", fontsize=9.2)
        ax.grid(alpha=0.35, ls="--")
    axes[0].legend(loc="lower left", fontsize=7.6)
    plt.tight_layout(pad=0.9)
    plt.savefig(os.path.join(OUT_DIR, "fig4_stress_and_qr.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    return sweeps


def run_edge_cases_and_resolutions() -> dict:
    rng = np.random.default_rng(99)
    payload_cases = [
        ("Empty ('')", ""),
        ("1-char ('A')", "A"),
        ("9-byte ('MathArts!')", "MathArts!"),
        ("11-byte max ('Mondrian026')", "Mondrian026"),
    ]
    payload_res = []
    for label, msg in payload_cases:
        canvas, _ = encode_message_mondrian(msg, size=512, max_slope_deg=4.5, slope_mode="mixed", palette_mode="extended")
        ok = 0
        trials = 30
        for t in range(trials):
            dist = apply_perspective_rts_distortion(
                canvas,
                angle_deg=float(rng.uniform(-35, 35)),
                scale=float(rng.uniform(0.80, 1.20)),
                perspective=float(rng.uniform(-0.10, 0.10)),
                noise_std=8.0,
                jpeg_quality=75,
                brightness=float(rng.uniform(0.75, 1.05)),
                seed=t + 500,
            )
            rec, _ = decode_message_mondrian(dist, slope_mode="mixed", palette_mode="extended")
            if rec == msg:
                ok += 1
        payload_res.append({"label": label, "ok": ok, "trials": trials, "pct": round(100.0 * ok / trials, 1)})

    # Raw bit-level all-zeros and random high-entropy 127-bit payloads
    for label, bits in [("All-zeros (127b)", [0] * 127), ("High-entropy (127b)", rng.integers(0, 2, size=127).tolist())]:
        canvas = encode_bits_mondrian(bits, size=512, max_slope_deg=4.5, slope_mode="mixed", palette_mode="extended")
        bit_ok = 0
        exact_ok = 0
        trials = 30
        for t in range(trials):
            dist = apply_perspective_rts_distortion(
                canvas,
                angle_deg=float(rng.uniform(-35, 35)),
                scale=float(rng.uniform(0.80, 1.20)),
                perspective=float(rng.uniform(-0.10, 0.10)),
                noise_std=8.0,
                jpeg_quality=75,
                brightness=float(rng.uniform(0.75, 1.05)),
                seed=t + 700,
            )
            rx = decode_bits_mondrian(dist, n_bits=127, slope_mode="mixed", palette_mode="extended")
            m = sum(int(a == b) for a, b in zip(bits, rx))
            bit_ok += m
            if m >= 122:  # within BCH(127,92,t=5) radius
                exact_ok += 1
        payload_res.append({
            "label": label,
            "ok": exact_ok,
            "trials": trials,
            "pct": round(100.0 * exact_ok / trials, 1),
            "raw_bit_pct": round(100.0 * bit_ok / (127 * trials), 2),
        })

    # Multi-resolution + runtime timings
    res_results = []
    for sz in [256, 512, 1024]:
        t0 = time.perf_counter()
        canvas, _ = encode_message_mondrian("MathArts!", size=sz, max_slope_deg=4.5, slope_mode="mixed", palette_mode="extended")
        enc_ms = (time.perf_counter() - t0) * 1000.0
        ok = 0
        dec_times = []
        trials = 30
        for t in range(trials):
            dist = apply_perspective_rts_distortion(
                canvas,
                angle_deg=float(rng.uniform(-35, 35)),
                scale=float(rng.uniform(0.80, 1.20)),
                perspective=float(rng.uniform(-0.10, 0.10)),
                noise_std=8.0,
                jpeg_quality=75,
                brightness=float(rng.uniform(0.75, 1.05)),
                seed=t + 900,
            )
            td0 = time.perf_counter()
            rec, _ = decode_message_mondrian(dist, slope_mode="mixed", palette_mode="extended")
            dec_times.append((time.perf_counter() - td0) * 1000.0)
            if rec == "MathArts!":
                ok += 1
        res_results.append({
            "size": sz,
            "ok": ok,
            "trials": trials,
            "pct": round(100.0 * ok / trials, 1),
            "enc_ms": round(enc_ms, 1),
            "dec_ms": round(float(np.mean(dec_times)), 1),
        })

    return {"payloads": payload_res, "resolutions": res_results}


if __name__ == "__main__":
    pal_metrics = compute_palette_metrics()
    print("PALETTE:", pal_metrics)
    sweeps = run_stress_sweeps()
    print("SWEEPS:", json.dumps(sweeps, indent=2))
    edge = run_edge_cases_and_resolutions()
    print("EDGE_AND_RES:", json.dumps(edge, indent=2))
    with open(os.path.join(OUT_DIR, "revision_results.json"), "w") as f:
        json.dump({"palette": pal_metrics, "sweeps": sweeps, "edge": edge}, f, indent=2)
