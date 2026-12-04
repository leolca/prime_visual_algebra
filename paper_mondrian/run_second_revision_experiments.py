"""Second-revision experiments for the Leonardo Mondrian Visual Codec paper:
1. Exact sRGB/D65 CIELAB Delta-E76
2. Multi-payload (4 diverse payloads x 6 configs x 100 trials) + per-channel error attribution
3. 100-trial failure-boundary stress sweeps + HCCB-style 8-color baseline + QR latency + failure attribution
4. Decoder threshold sensitivity ablation + 256x256 failure attribution
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import (
    DE_STIJL_PALETTE,
    EXTENDED_PALETTE,
    FRAME_BLACK,
    PAPER_WHITE,
    WHITENING_MASK_127,
    encode_bits_mondrian,
    encode_message_mondrian,
    decode_bits_mondrian,
    decode_message_mondrian,
    apply_perspective_rts_distortion,
    _rectify_mondrian,
    _find_quad_corners,
    _find_slanted_coarse_lines,
    _line_intersect,
    _mid,
    _line_dark_score,
    _quad_leaves,
    _sample_quad_rgb,
)
from pollock_codec import bch127_92_encode, bch127_92_decode

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def srgb_to_lab_d65(rgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB -> D65 CIELAB."""
    c = rgb.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ M.T
    xn, yn, zn = 0.95047, 1.00000, 1.08883
    t = xyz / np.array([xn, yn, zn])
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def compute_palette_srgb_d65() -> dict:
    def stats(pal):
        rgbs = np.array([c[1] for c in pal], dtype=np.float64)
        labs = srgb_to_lab_d65(rgbs)
        d_rgb = np.linalg.norm(rgbs[:, None, :] - rgbs[None, :, :], axis=2)
        d_lab = np.linalg.norm(labs[:, None, :] - labs[None, :, :], axis=2)
        np.fill_diagonal(d_rgb, 1e9)
        np.fill_diagonal(d_lab, 1e9)
        ir, jr = np.unravel_index(np.argmin(d_rgb), d_rgb.shape)
        il, jl = np.unravel_index(np.argmin(d_lab), d_lab.shape)
        return {
            "min_rgb": round(float(d_rgb[ir, jr]), 2),
            "min_rgb_pair": f"{pal[ir][0]}-{pal[jr][0]}",
            "min_de76": round(float(d_lab[il, jl]), 2),
            "min_de76_pair": f"{pal[il][0]}-{pal[jl][0]}",
        }
    rej = [("Yellow", np.array([242, 196, 28])), ("Orange", np.array([238, 122, 24]))]
    return {"classic": stats(DE_STIJL_PALETTE), "extended": stats(EXTENDED_PALETTE), "rejected": stats(rej)}


# --- HCCB-style rigid 8-color grid baseline (7x7 cells = 49 cells x 3b = 147b capacity, 127b used) ---
def encode_hccb_baseline(msg: str, size: int = 512) -> Tuple[Image.Image, list]:
    raw = msg.encode("utf-8")
    m_bits = [(len(raw) >> (3 - b)) & 1 for b in range(4)]
    for byte in raw:
        for b in range(7, -1, -1):
            m_bits.append((byte >> b) & 1)
    m_bits.extend([0] * (92 - len(m_bits)))
    cw = bch127_92_encode(m_bits)
    tx = [b ^ m for b, m in zip(cw, WHITENING_MASK_127)]
    padded = tx + [0] * (49 * 3 - len(tx))

    img = Image.new("RGB", (size, size), PAPER_WHITE)
    draw = ImageDraw.Draw(img)
    margin = int(round(size * 0.08))
    span = size - 2 * margin
    cell = span / 7.0
    for idx in range(49):
        r, c = divmod(idx, 7)
        val = (padded[3 * idx] << 2) | (padded[3 * idx + 1] << 1) | padded[3 * idx + 2]
        col = tuple(int(v) for v in EXTENDED_PALETTE[val][1])
        x0, y0 = margin + c * cell, margin + r * cell
        draw.rectangle([x0, y0, x0 + cell, y0 + cell], fill=col)
    lw_outer = max(6, int(round(size * 0.018)))
    draw.rectangle([margin, margin, size - margin, size - margin], outline=FRAME_BLACK, width=lw_outer)
    return img, tx


def decode_hccb_baseline(img: Image.Image, target_size: int = 512) -> str:
    rect = _rectify_mondrian(img, target_size=target_size)
    arr = np.array(rect, dtype=np.float32)
    cell = (target_size - 1) / 7.0
    rgbs = []
    for idx in range(49):
        r, c = divmod(idx, 7)
        x0, y0 = int(round((c + 0.25) * cell)), int(round((r + 0.25) * cell))
        x1, y1 = int(round((c + 0.75) * cell)), int(round((r + 0.75) * cell))
        rgbs.append(np.median(arr[y0:y1, x0:x1].reshape(-1, 3), axis=0))
    rgbs = np.array(rgbs, dtype=np.float32)
    sat = np.max(rgbs, axis=1) - np.min(rgbs, axis=1)
    bright = np.mean(rgbs, axis=1)
    wc = rgbs[(sat < 45.0) & (bright > np.percentile(bright, 60))]
    if len(wc) > 0:
        wb = np.median(wc, axis=0)
        rgbs = np.clip(rgbs * (EXTENDED_PALETTE[0][1] / np.maximum(wb, 30.0)), 0.0, 255.0)
    pal = np.stack([p[1] for p in EXTENDED_PALETTE], axis=0)
    rx = []
    for rgb in rgbs:
        cls = int(np.argmin(np.linalg.norm(pal - rgb, axis=1)))
        rx.extend([(cls >> 2) & 1, (cls >> 1) & 1, cls & 1])
    unmasked = [b ^ m for b, m in zip(rx[:127], WHITENING_MASK_127)]
    msg_bits, _ = bch127_92_decode(unmasked)
    mlen = 0
    for b in range(4):
        mlen = (mlen << 1) | msg_bits[b]
    mlen = min(11, mlen)
    out = bytearray()
    for i in range(mlen):
        val = 0
        for b in range(8):
            val = (val << 1) | msg_bits[4 + 8 * i + b]
        out.append(val)
    return out.decode("utf-8", errors="replace")


def make_qr_image(msg: str, size: int = 512) -> Image.Image:
    enc = cv2.QRCodeEncoder_create()
    qr = enc.encode(msg)
    margin = int(round(size * 0.08))
    inner = size - 2 * margin
    qr_resized = cv2.resize(qr, (inner, inner), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((size, size, 3), PAPER_WHITE, dtype=np.uint8)
    canvas[margin:margin + inner, margin:margin + inner] = cv2.cvtColor(qr_resized, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(canvas)


def decode_qr_image(img: Image.Image) -> str:
    det = cv2.QRCodeDetector()
    arr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    val, _, _ = det.detectAndDecode(arr)
    return val or ""


def run_multipayload_ablation() -> list:
    payloads = [
        ("Empty", ""),
        ("Multibyte UTF-8", "Olá!"),
        ("9-byte ASCII", "MathArts!"),
        ("11-byte Max", "Mondrian026"),
    ]
    configs = [
        ("Classic Cont.", "classic", "continuous", 4.5),
        ("Classic Mixed", "classic", "mixed", 4.5),
        ("Classic Data", "classic", "data", 3.5),
        ("Extended Cont.", "extended", "continuous", 4.5),
        ("Extended Mixed", "extended", "mixed", 4.5),
        ("Extended Data", "extended", "data", 3.5),
    ]
    trials = 100
    summary = []
    for cname, pmode, smode, ang in configs:
        rng = np.random.default_rng(42)
        tot_bits = 0
        raw_ok = 0
        bch_ok = 0
        ch_errs = {"prop": 0, "slope": 0, "sub": 0, "color": 0}
        ch_tot = {"prop": 0, "slope": 0, "sub": 0, "color": 0}
        for _, msg in payloads:
            canvas, cw = encode_message_mondrian(msg, size=512, max_slope_deg=ang, slope_mode=smode, palette_mode=pmode)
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
                rx = decode_bits_mondrian(dist, n_bits=127, slope_mode=smode, palette_mode=pmode)
                raw_ok += sum(int(a == b) for a, b in zip(cw, rx))
                tot_bits += 127
                # Per-channel attribution
                ch_tot["prop"] += 6
                ch_errs["prop"] += sum(int(cw[i] != rx[i]) for i in range(6))
                if smode == "data":
                    ch_tot["slope"] += 10
                    ch_errs["slope"] += sum(int(cw[i] != rx[i]) for i in range(6, 16))
                    sub_s, col_s = 16, 52
                else:
                    sub_s, col_s = 6, 42
                ch_tot["sub"] += 36
                ch_errs["sub"] += sum(int(cw[i] != rx[i]) for i in range(sub_s, col_s))
                ch_tot["color"] += 127 - col_s
                ch_errs["color"] += sum(int(cw[i] != rx[i]) for i in range(col_s, 127))

                unmasked = [b ^ m for b, m in zip(rx, WHITENING_MASK_127)]
                mbits, errs = bch127_92_decode(unmasked)
                if errs != -1:
                    mlen = min(11, sum(mbits[b] << (3 - b) for b in range(4)))
                    rec = bytes(sum(mbits[4 + 8 * i + b] << (7 - b) for b in range(8)) for i in range(mlen)).decode("utf-8", errors="replace")
                    if rec == msg:
                        bch_ok += 1

        summary.append({
            "config": cname,
            "trials": len(payloads) * trials,
            "raw_bit_pct": round(100.0 * raw_ok / tot_bits, 3),
            "bch_pct": round(100.0 * bch_ok / (len(payloads) * trials), 2),
            "prop_ber_pct": round(100.0 * ch_errs["prop"] / ch_tot["prop"], 3),
            "slope_ber_pct": round(100.0 * ch_errs["slope"] / ch_tot["slope"], 3) if ch_tot["slope"] else None,
            "sub_ber_pct": round(100.0 * ch_errs["sub"] / ch_tot["sub"], 3),
            "color_ber_pct": round(100.0 * ch_errs["color"] / ch_tot["color"], 3),
        })
    return summary


def run_boundary_sweeps_100() -> dict:
    msg = "MathArts!"
    trials = 100
    rng = np.random.default_rng(123)

    m_cls, _ = encode_message_mondrian(msg, size=512, max_slope_deg=4.5, slope_mode="mixed", palette_mode="classic")
    m_ext, cw_ext = encode_message_mondrian(msg, size=512, max_slope_deg=4.5, slope_mode="mixed", palette_mode="extended")
    m_dat, _ = encode_message_mondrian(msg, size=512, max_slope_deg=3.5, slope_mode="data", palette_mode="extended")
    hccb_img, _ = encode_hccb_baseline(msg, size=512)
    qr_img = make_qr_image(msg, size=512)

    # Measure QR decode time across 30 trials
    qr_times = []
    for t in range(30):
        d_qr = apply_perspective_rts_distortion(qr_img, angle_deg=15.0, scale=0.95, perspective=0.08, noise_std=8.0, jpeg_quality=75, brightness=0.9, seed=t)
        t0 = time.perf_counter()
        decode_qr_image(d_qr)
        qr_times.append((time.perf_counter() - t0) * 1000.0)

    def eval_param(pname: str, vals: list):
        rows = []
        for v in vals:
            ok_cls = ok_ext = ok_dat = ok_hccb = ok_qr = 0
            fail_attr = {"bch_overflow": 0, "prop_err": 0, "sub_err": 0, "color_err": 0}
            for t in range(trials):
                kw = dict(
                    angle_deg=float(rng.uniform(-35, 35)),
                    scale=float(rng.uniform(0.80, 1.20)),
                    perspective=0.08 if pname != "perspective" else float(v),
                    noise_std=8.0 if pname != "noise_std" else float(v),
                    jpeg_quality=75 if pname != "jpeg_quality" else int(v),
                    brightness=float(rng.uniform(0.75, 1.05)),
                    seed=t + 2000,
                )
                if decode_message_mondrian(apply_perspective_rts_distortion(m_cls, **kw), slope_mode="mixed", palette_mode="classic")[0] == msg:
                    ok_cls += 1
                d_ext = apply_perspective_rts_distortion(m_ext, **kw)
                rx_ext = decode_bits_mondrian(d_ext, n_bits=127, slope_mode="mixed", palette_mode="extended")
                unmasked = [b ^ m for b, m in zip(rx_ext, WHITENING_MASK_127)]
                mbits, errs = bch127_92_decode(unmasked)
                if errs != -1:
                    mlen = min(11, sum(mbits[b] << (3 - b) for b in range(4)))
                    rec = bytes(sum(mbits[4 + 8 * i + b] << (7 - b) for b in range(8)) for i in range(mlen)).decode("utf-8", errors="replace")
                    if rec == msg:
                        ok_ext += 1
                else:
                    fail_attr["bch_overflow"] += 1
                    fail_attr["prop_err"] += sum(int(cw_ext[i] != rx_ext[i]) for i in range(6))
                    fail_attr["sub_err"] += sum(int(cw_ext[i] != rx_ext[i]) for i in range(6, 42))
                    fail_attr["color_err"] += sum(int(cw_ext[i] != rx_ext[i]) for i in range(42, 127))

                if decode_message_mondrian(apply_perspective_rts_distortion(m_dat, **kw), slope_mode="data", palette_mode="extended")[0] == msg:
                    ok_dat += 1
                if decode_hccb_baseline(apply_perspective_rts_distortion(hccb_img, **kw)) == msg:
                    ok_hccb += 1
                if decode_qr_image(apply_perspective_rts_distortion(qr_img, **kw)) == msg:
                    ok_qr += 1
            rows.append({
                "val": v,
                "classic_pct": ok_cls,
                "extended_pct": ok_ext,
                "data_pct": ok_dat,
                "hccb_pct": ok_hccb,
                "qr_pct": ok_qr,
                "ext_fail_attr": fail_attr,
            })
        return rows

    sweeps = {
        "noise_std": eval_param("noise_std", [15, 25, 30, 35]),
        "perspective": eval_param("perspective", [0.15, 0.20, 0.25]),
        "jpeg_quality": eval_param("jpeg_quality", [45, 30, 20, 10]),
        "qr_decode_ms": round(float(np.mean(qr_times)), 1),
    }

    # Plot Fig 4 with 95% and 50% labels + HCCB baseline
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.9), dpi=220)
    specs = [
        ("noise_std", "Gaussian Noise σ", False),
        ("perspective", "Perspective Skew", False),
        ("jpeg_quality", "JPEG Quality (higher = cleaner)", True),
    ]
    for idx_ax, (ax, (key, xlabel, invert_x)) in enumerate(zip(axes, specs)):
        rows = sweeps[key]
        xs = [r["val"] for r in rows]
        ax.plot(xs, [r["classic_pct"] for r in rows], "o-", label="Mondrian Classic (4c)", color="#1c4ca3", lw=2)
        ax.plot(xs, [r["extended_pct"] for r in rows], "s-", label="Mondrian Extended (8c)", color="#22a848", lw=2)
        ax.plot(xs, [r["data_pct"] for r in rows], "^--", label="Mondrian Data-Slope", color="#d42b23", lw=1.8)
        ax.plot(xs, [r["hccb_pct"] for r in rows], "P-.", label="HCCB-style Rigid (8c)", color="#9430b0", lw=1.8)
        ax.plot(xs, [r["qr_pct"] for r in rows], "d:", label="QR Baseline (OpenCV)", color="#444444", lw=1.8)
        ax.axhline(95, color="#777777", ls="--", lw=1.0)
        ax.axhline(50, color="#999999", ls=":", lw=1.0)
        if invert_x:
            ax.invert_xaxis()
        ax.set_ylim(-5, 107)
        x_lbl = xs[0] if not invert_x else xs[0]
        if idx_ax == 2:
            ax.text(xs[-1] + 1.5, 96.2, "95%", fontsize=7.5, color="#555555")
            ax.text(xs[-1] + 1.5, 51.2, "50%", fontsize=7.5, color="#666666")
        else:
            ax.text(xs[0], 96.2, "95%", fontsize=7.5, color="#555555")
            ax.text(xs[0], 51.2, "50%", fontsize=7.5, color="#666666")
        ax.set_xlabel(xlabel, fontsize=9.2)
        ax.set_ylabel("Exact Recovery (%, n=100)", fontsize=9.0)
        ax.grid(alpha=0.35, ls="--")
    axes[0].legend(loc="lower left", fontsize=7.3)
    plt.tight_layout(pad=0.9)
    plt.savefig(os.path.join(OUT_DIR, "fig4_stress_and_qr.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    return sweeps


def run_threshold_sensitivity_and_256() -> dict:
    # Sensitivity on 100 trials of Extended Mixed under baseline distortion
    msg = "MathArts!"
    canvas, cw = encode_message_mondrian(msg, size=512, max_slope_deg=4.5, slope_mode="mixed", palette_mode="extended")
    rng = np.random.default_rng(77)
    dists = [
        apply_perspective_rts_distortion(
            canvas,
            angle_deg=float(rng.uniform(-35, 35)),
            scale=float(rng.uniform(0.80, 1.20)),
            perspective=float(rng.uniform(-0.10, 0.10)),
            noise_std=8.0,
            jpeg_quality=75,
            brightness=float(rng.uniform(0.75, 1.05)),
            seed=t,
        )
        for t in range(100)
    ]

    sens = []
    for dark_th in [0.35, 0.45, 0.55]:
        for shrink in [0.48, 0.58, 0.68]:
            raw_ok = 0
            bch_ok = 0
            for d in dists:
                rect = _rectify_mondrian(d, target_size=512)
                arr = np.array(rect, dtype=np.float32)
                gray = np.mean(arr, axis=2)
                sat = np.max(arr, axis=2) - np.min(arr, axis=2)
                hi = np.percentile(gray, 90)
                dark = (gray < dark_th * hi) & (sat < 60.0)
                v_lines = _find_slanted_coarse_lines(dark, axis=0)
                h_lines = _find_slanted_coarse_lines(dark, axis=1)
                pts = [[_line_intersect(v_lines[c][0], v_lines[c][1], h_lines[r][0], h_lines[r][1]) for c in range(7)] for r in range(7)]
                x_mids = [0.5 * (v_lines[c][0][0] + v_lines[c][1][0]) for c in range(7)]
                y_mids = [0.5 * (h_lines[r][0][1] + h_lines[r][1][1]) for r in range(7)]
                cw_b = [0 if (x_mids[i + 1] - x_mids[i]) < (x_mids[i + 2] - x_mids[i + 1]) else 1 for i in range(0, 6, 2)]
                rh_b = [0 if (y_mids[i + 1] - y_mids[i]) < (y_mids[i + 2] - y_mids[i + 1]) else 1 for i in range(0, 6, 2)]
                # wait: pair index 2*i and 2*i+1
                cw_b = [0 if (x_mids[2*i+1] - x_mids[2*i]) < (x_mids[2*i+2] - x_mids[2*i+1]) else 1 for i in range(3)]
                rh_b = [0 if (y_mids[2*i+1] - y_mids[2*i]) < (y_mids[2*i+2] - y_mids[2*i+1]) else 1 for i in range(3)]
                sub_b, cell_rgbs = [], []
                for idx in range(36):
                    r, c = divmod(idx, 6)
                    tl, tr, br, bl = pts[r][c], pts[r][c + 1], pts[r + 1][c + 1], pts[r + 1][c]
                    vs = _line_dark_score(dark, _mid(tl, tr), _mid(bl, br))
                    hs = _line_dark_score(dark, _mid(tl, bl), _mid(tr, br))
                    if idx < 20:
                        b = 0 if vs >= hs else 1
                        st = 1 if b == 0 else 2
                    else:
                        b = 1 if min(vs, hs) > 0.55 else 0
                        st = 0 if b == 0 else 3
                    sub_b.append(b)
                    for q in _quad_leaves(tl, tr, br, bl, st):
                        qpts = np.array(q, dtype=np.float32)
                        ctr = np.mean(qpts, axis=0)
                        q_tl, q_tr, q_br, q_bl = [ctr + shrink * (p - ctr) for p in qpts]
                        samps = []
                        for ty in np.linspace(0.0, 1.0, 5):
                            top = (1 - ty) * q_tl + ty * q_bl
                            bot = (1 - ty) * q_tr + ty * q_br
                            for tx in np.linspace(0.0, 1.0, 5):
                                p = (1 - tx) * top + tx * bot
                                samps.append(arr[int(np.clip(round(float(p[1])), 0, 511)), int(np.clip(round(float(p[0])), 0, 511))])
                        cell_rgbs.append(np.median(np.array(samps, dtype=np.float32), axis=0))
                rgbs = np.array(cell_rgbs, dtype=np.float32)
                csat = np.max(rgbs, axis=1) - np.min(rgbs, axis=1)
                cbr = np.mean(rgbs, axis=1)
                wc = rgbs[(csat < 45.0) & (cbr > np.percentile(cbr, 60))]
                if len(wc) > 0:
                    rgbs = np.clip(rgbs * (EXTENDED_PALETTE[0][1] / np.maximum(np.median(wc, axis=0), 30.0)), 0.0, 255.0)
                pal = np.stack([p[1] for p in EXTENDED_PALETTE], axis=0)
                col_b = []
                for rgb in rgbs:
                    cls = int(np.argmin(np.linalg.norm(pal - rgb, axis=1)))
                    col_b.extend([(cls >> 2) & 1, (cls >> 1) & 1, cls & 1])
                rx = (cw_b + rh_b + sub_b + col_b)[:127]
                raw_ok += sum(int(a == b) for a, b in zip(cw, rx))
                mb, errs = bch127_92_decode([b ^ m for b, m in zip(rx, WHITENING_MASK_127)])
                if errs != -1:
                    bch_ok += 1
            sens.append({"dark_th": dark_th, "shrink": shrink, "raw_bit_pct": round(100.0 * raw_ok / 12700, 3), "bch_pct": bch_ok})

    # 256x256 per-channel failure attribution (30 trials)
    c256, cw256 = encode_message_mondrian(msg, size=256, max_slope_deg=4.5, slope_mode="mixed", palette_mode="extended")
    p256 = {"prop": 0, "sub": 0, "color": 0}
    for t in range(30):
        d = apply_perspective_rts_distortion(c256, angle_deg=float(rng.uniform(-35, 35)), scale=float(rng.uniform(0.80, 1.20)), perspective=float(rng.uniform(-0.10, 0.10)), noise_std=8.0, jpeg_quality=75, brightness=float(rng.uniform(0.75, 1.05)), seed=t)
        rx = decode_bits_mondrian(d, n_bits=127, slope_mode="mixed", palette_mode="extended")
        p256["prop"] += sum(int(cw256[i] != rx[i]) for i in range(6))
        p256["sub"] += sum(int(cw256[i] != rx[i]) for i in range(6, 42))
        p256["color"] += sum(int(cw256[i] != rx[i]) for i in range(42, 127))
    attr256 = {
        "prop_ber_pct": round(100.0 * p256["prop"] / (30 * 6), 2),
        "sub_ber_pct": round(100.0 * p256["sub"] / (30 * 36), 2),
        "color_ber_pct": round(100.0 * p256["color"] / (30 * 85), 2),
    }
    return {"sensitivity": sens, "attr256": attr256}


if __name__ == "__main__":
    srgb = compute_palette_srgb_d65()
    print("SRGB_D65:", srgb)
    mp = run_multipayload_ablation()
    print("MULTIPAYLOAD:", json.dumps(mp, indent=2))
    sw = run_boundary_sweeps_100()
    print("SWEEPS_100:", json.dumps(sw, indent=2))
    th = run_threshold_sensitivity_and_256()
    print("SENS_AND_256:", json.dumps(th, indent=2))
    with open(os.path.join(OUT_DIR, "second_revision_results.json"), "w") as f:
        json.dump({"srgb_d65": srgb, "multipayload": mp, "sweeps_100": sw, "sens_256": th}, f, indent=2)
