"""Run expanded 12-payload x 100-trial benchmark across all 6 configurations (7,200 trials total)."""

import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import (
    WHITENING_MASK_127,
    apply_perspective_rts_distortion,
    bch127_92_decode,
    decode_bits_mondrian,
    encode_message_mondrian,
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1)


def main():
    payloads = [
        ("Empty", ""),
        ("Short ASCII", "Math"),
        ("Max ASCII", "Mathematics"),
        ("Repetitive", "AAAAAAAAA"),
        ("UTF-8 (4B)", "Olá!"),
        ("UTF-8 Symbol", "Olá! ★"),
        ("Benchmark 9B", "MathArts!"),
        ("Benchmark 11B", "Mondrian026"),
        ("Dense Std (98L)", "LhOLnd"),
        ("Dense Data (95L)", "M5B!o"),
        ("Random 8B", "7q#K9!z2"),
        ("Random 11B", "xP3@vL8*mQ1"),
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
            canvas, cw = encode_message_mondrian(
                msg, size=512, max_slope_deg=ang, slope_mode=smode, palette_mode=pmode
            )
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
                    rec = bytes(
                        sum(mbits[4 + 8 * i + b] << (7 - b) for b in range(8))
                        for i in range(mlen)
                    ).decode("utf-8", errors="replace")
                    if rec == msg:
                        bch_ok += 1

        n_trials = len(payloads) * trials
        ci_lo, ci_hi = wilson_ci(bch_ok, n_trials)
        row = {
            "config": cname,
            "trials": n_trials,
            "bch_ok": bch_ok,
            "bch_fail": n_trials - bch_ok,
            "raw_bit_pct": round(100.0 * raw_ok / tot_bits, 3),
            "bch_pct": round(100.0 * bch_ok / n_trials, 1),
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "prop_ber_pct": round(100.0 * ch_errs["prop"] / ch_tot["prop"], 3),
            "slope_ber_pct": round(100.0 * ch_errs["slope"] / ch_tot["slope"], 3) if ch_tot["slope"] else None,
            "sub_ber_pct": round(100.0 * ch_errs["sub"] / ch_tot["sub"], 3),
            "color_ber_pct": round(100.0 * ch_errs["color"] / ch_tot["color"], 3),
        }
        summary.append(row)
        print(json.dumps(row), flush=True)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "expanded_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
