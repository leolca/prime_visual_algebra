"""Generate publication figures and exact 100-trial benchmarks for the Mondrian Leonardo paper."""

from __future__ import annotations

import json
import os
import sys
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import (
    encode_bits_mondrian,
    encode_message_mondrian,
    decode_bits_mondrian,
    decode_message_mondrian,
    apply_perspective_rts_distortion,
    _rectify_mondrian,
    _find_slanted_coarse_lines,
    _line_intersect,
)
from pollock_codec import bch127_92_encode

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def make_fig1_modes() -> None:
    msg = "MathArts!"
    configs = [
        ("Orthogonal (0°, 4 colors)", dict(max_slope_deg=0.0, slope_mode="continuous", palette_mode="classic")),
        ("Mixed (0°/±3°/±4.5°, 4 colors)", dict(max_slope_deg=4.5, slope_mode="mixed", palette_mode="classic")),
        ("Data Slopes (±3.5°, 4 colors)", dict(max_slope_deg=3.5, slope_mode="data", palette_mode="classic")),
        ("Extended (Mixed, 8 colors)", dict(max_slope_deg=4.5, slope_mode="mixed", palette_mode="extended")),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.5), dpi=220)
    for ax, (title, kw) in zip(axes, configs):
        img, _ = encode_message_mondrian(msg, size=512, **kw)
        ax.imshow(img)
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.axis("off")
    plt.tight_layout(pad=0.8)
    plt.savefig(os.path.join(OUT_DIR, "fig1_modes.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig2_pipeline() -> None:
    # Panel A: Unwhitened "Hi" vs Whitened "Hi"
    raw = b"Hi"
    m_bits = [(len(raw) >> (3 - b)) & 1 for b in range(4)]
    for byte in raw:
        for b in range(7, -1, -1):
            m_bits.append((byte >> b) & 1)
    m_bits.extend([0] * (92 - len(m_bits)))
    cw = bch127_92_encode(m_bits)
    unwhitened = encode_bits_mondrian(cw, size=512, max_slope_deg=4.5, slope_mode="mixed", palette_mode="classic")
    whitened, _ = encode_message_mondrian("Hi", size=512, max_slope_deg=4.5, slope_mode="mixed", palette_mode="classic")

    # Panel B: Distorted & Radon-tracked overlay for "MathArts!"
    canvas, _ = encode_message_mondrian("MathArts!", size=512, max_slope_deg=4.5, slope_mode="mixed", palette_mode="extended")
    dist = apply_perspective_rts_distortion(
        canvas, angle_deg=23.0, scale=0.85, perspective=0.08, noise_std=8.0, jpeg_quality=75, brightness=0.85, seed=7
    )
    rect = _rectify_mondrian(dist, target_size=512)
    arr = np.array(rect, dtype=np.float32)
    gray = np.mean(arr, axis=2)
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)
    dark = (gray < 0.45 * np.percentile(gray, 90)) & (sat < 60.0)
    v_lines = _find_slanted_coarse_lines(dark, axis=0)
    h_lines = _find_slanted_coarse_lines(dark, axis=1)

    overlay = rect.copy()
    draw = ImageDraw.Draw(overlay)
    for c in range(1, 6):
        draw.line([v_lines[c][0], v_lines[c][1]], fill=(0, 255, 180), width=3)
    for r in range(1, 6):
        draw.line([h_lines[r][0], h_lines[r][1]], fill=(0, 255, 180), width=3)
    for r in range(1, 6):
        for c in range(1, 6):
            px, py = _line_intersect(v_lines[c][0], v_lines[c][1], h_lines[r][0], h_lines[r][1])
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 60, 0))

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.5), dpi=220)
    panels = [
        ("Unwhitened 'Hi' (bottom bias)", unwhitened),
        ("Whitened 'Hi' (balanced)", whitened),
        ("Perspective + JPEG q=75 + Noise", dist),
        ("Rectified + Radon Grid Overlay", overlay),
    ]
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=9.2, pad=6)
        ax.axis("off")
    plt.tight_layout(pad=0.8)
    plt.savefig(os.path.join(OUT_DIR, "fig2_pipeline.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_benchmarks_and_fig3() -> dict:
    configs = [
        ("Classic\nCont. 4.5°", "classic", "continuous", 4.5),
        ("Classic\nMixed", "classic", "mixed", 4.5),
        ("Classic\nData ±3.5°", "classic", "data", 3.5),
        ("Extended\nCont. 4.5°", "extended", "continuous", 4.5),
        ("Extended\nMixed", "extended", "mixed", 4.5),
        ("Extended\nData ±3.5°", "extended", "data", 3.5),
    ]
    msg = "MathArts!"
    trials = 100
    results = []
    for label, pmode, smode, ang in configs:
        canvas, cw = encode_message_mondrian(msg, size=512, max_slope_deg=ang, slope_mode=smode, palette_mode=pmode)
        rng = np.random.default_rng(42)
        raw_ok = 0
        raw_msg_ok = 0
        bch_msg_ok = 0
        for t in range(trials):
            dist = apply_perspective_rts_distortion(
                canvas,
                angle_deg=float(rng.uniform(-35, 35)),
                scale=float(rng.uniform(0.80, 1.20)),
                perspective=float(rng.uniform(-0.10, 0.10)),
                noise_std=8.0,
                jpeg_quality=75,
                brightness=float(rng.uniform(0.75, 1.05)),
                seed=t,
            )
            rx_bits = decode_bits_mondrian(dist, n_bits=127, slope_mode=smode, palette_mode=pmode)
            matches = sum(int(a == b) for a, b in zip(cw, rx_bits))
            raw_ok += matches
            if matches == 127:
                raw_msg_ok += 1
            rec, _ = decode_message_mondrian(dist, slope_mode=smode, palette_mode=pmode)
            if rec == msg:
                bch_msg_ok += 1
        results.append({
            "label": label.replace("\n", " "),
            "short": label,
            "palette": pmode,
            "slope_mode": smode,
            "angle": ang,
            "raw_bit_pct": round(100.0 * raw_ok / (127 * trials), 3),
            "raw_msg_pct": raw_msg_ok,
            "bch_msg_pct": bch_msg_ok,
        })

    # Plot Fig 3
    labels = [r["short"] for r in results]
    raw_bit = [r["raw_bit_pct"] for r in results]
    raw_msg = [r["raw_msg_pct"] for r in results]
    bch_msg = [r["bch_msg_pct"] for r in results]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.0), dpi=220)
    b1 = ax.bar(x - w, raw_bit, width=w, label="Raw Bit Accuracy (%)", color="#1c4ca3")
    b2 = ax.bar(x, raw_msg, width=w, label="Uncoded Exact Msgs (%)", color="#f2c41c")
    b3 = ax.bar(x + w, bch_msg, width=w, label="BCH(127,92) Recovery (%)", color="#d42b23")
    ax.set_ylim(60, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Accuracy / Recovery (%)", fontsize=9.5)
    ax.set_title("100-Trial Perspective + Rotation (±35°) + JPEG q=75 + Noise (σ=8) Benchmark", fontsize=10.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.8)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}" if h % 1 else f"{int(h)}", ha="center", va="bottom", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_benchmark.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "benchmark_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    make_fig1_modes()
    make_fig2_pipeline()
    res = run_benchmarks_and_fig3()
    for r in res:
        print(r)
