"""
Hierarchical Mondrian (De Stijl) Visual Codec with Slanted Internal Grid Lines:
Encodes binary messages and UTF-8 text into genuinely varying Mondrian compositions
where strip proportions, cell subdivisions, region colors, and optional small
internal line slopes (creating skewed quadrilateral cells) vary dynamically:
  1. Coarse 6x6 asymmetric grid: 6 bits in narrow/wide column & row pair ratios.
  2. Adaptive cell subdivisions: 36 coarse cells subdivided into unsplit, V-split,
     H-split, or 2x2 sub-quadrilaterals (36 topology bits).
  3. De Stijl cell colors: each leaf quadrilateral encodes 2 bits via {White, Red, Blue, Yellow}.
  4. Optional internal line slopes (up to +-6 deg): each internal dividing line tilts
     slightly inside the fixed outer black square, forming non-rectangular Mondrian polygons.

Decoding uses outer-frame homography rectification, top/bottom and left/right half
projections to track slanted coarse lines, analytical line intersections for quad
sampling, white-balanced color classification, and BCH(127, 92, t=5).
"""

from __future__ import annotations

import io
import math
from typing import List, Tuple
import numpy as np
from PIL import Image, ImageDraw

from pollock_codec import bch127_92_encode, bch127_92_decode

DE_STIJL_PALETTE = [
    ("White",  np.array([248, 246, 240], dtype=np.float32)),  # 00
    ("Red",    np.array([212,  43,  35], dtype=np.float32)),  # 01
    ("Blue",   np.array([ 28,  76, 163], dtype=np.float32)),  # 10
    ("Yellow", np.array([242, 196,  28], dtype=np.float32)),  # 11
]
EXTENDED_PALETTE = [
    ("White",  np.array([248, 246, 240], dtype=np.float32)),  # 000
    ("Red",    np.array([212,  43,  35], dtype=np.float32)),  # 001
    ("Blue",   np.array([ 28,  76, 163], dtype=np.float32)),  # 010
    ("Yellow", np.array([242, 196,  28], dtype=np.float32)),  # 011
    ("Green",  np.array([ 34, 168,  72], dtype=np.float32)),  # 100
    ("Cyan",   np.array([ 24, 186, 204], dtype=np.float32)),  # 101
    ("Purple", np.array([148,  48, 176], dtype=np.float32)),  # 110
    ("Pink",   np.array([238, 118, 172], dtype=np.float32)),  # 111
]
FRAME_BLACK = (20, 20, 20)
PAPER_WHITE = (248, 246, 240)
WHITENING_MASK_127 = [
    int(c) for c in
    "1010010101011100011111111100101000110001000001111110010011010011"
    "101110011001100100010111000011100100110010101011111011101101001"
]


def _splits_6x6_from_bits(axis_bits: List[int]) -> List[float]:
    weights = []
    for b in axis_bits:
        weights.extend([0.65, 1.35] if b == 0 else [1.35, 0.65])
    cum = np.concatenate([[0.0], np.cumsum(weights) / np.sum(weights)])
    return cum.tolist()


def _line_intersect(p1, p2, p3, p4) -> Tuple[float, float]:
    """Intersection of line (p1, p2) and line (p3, p4)."""
    x1, y1 = p1; x2, y2 = p2
    x3, y3 = p3; x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-8:
        return (0.5 * (x1 + x3), 0.5 * (y1 + y3))
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return (px, py)


def _mid(a: Tuple[float, float], b: Tuple[float, float]) -> Tuple[float, float]:
    return (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))


def _quad_leaves(tl, tr, br, bl, st: int):
    """Subdivide quad (tl, tr, br, bl) into 1, 2, or 4 sub-quads for st in {0,1,2,3}."""
    if st == 0:
        return [(tl, tr, br, bl)]
    mt = _mid(tl, tr); mb = _mid(bl, br)
    ml = _mid(tl, bl); mr = _mid(tr, br)
    if st == 1:
        return [(tl, mt, mb, bl), (mt, tr, br, mb)]
    if st == 2:
        return [(tl, tr, mr, ml), (ml, mr, br, bl)]
    mc = _line_intersect(mt, mb, ml, mr)
    return [(tl, mt, mc, ml), (mt, tr, mr, mc), (ml, mc, mb, bl), (mc, mr, br, mb)]


def _internal_slopes(
    max_slope_deg: float,
    seed: int = 2026,
    slope_mode: str = "continuous",
    slope_bits: List[int] | None = None,
) -> Tuple[List[float], List[float]]:
    """Per-line slopes in deg for 5 internal V and 5 internal H lines (outer frame stays 0 deg).

    slope_mode:
      - "continuous": uniform random in [-max_slope_deg, +max_slope_deg]
      - "mixed": deterministic mix of 0 deg (orthogonal) and +-4.5 / +-6.0 deg lines
      - "data": encodes 10 bits (5 V + 5 H) into {-5.0 deg, +5.0 deg} (or {-max, +max})
    """
    if slope_mode == "data":
        if slope_bits is None or len(slope_bits) < 10:
            raise ValueError("slope_mode='data' requires 10 slope_bits")
        ang = min(abs(max_slope_deg) if abs(max_slope_deg) > 1e-6 else 3.5, 4.0)
        vx = [0.0] + [(-ang if slope_bits[i] == 0 else ang) for i in range(5)] + [0.0]
        hy = [0.0] + [(-ang if slope_bits[5 + i] == 0 else ang) for i in range(5)] + [0.0]
        return vx, hy
    if slope_mode == "mixed":
        palette = [0.0, 0.0, -3.0, 3.0, -4.5, 4.5, 0.0]
        rng = np.random.default_rng(seed)
        vx = [0.0] + [float(palette[int(i)]) for i in rng.integers(0, len(palette), size=5)] + [0.0]
        hy = [0.0] + [float(palette[int(i)]) for i in rng.integers(0, len(palette), size=5)] + [0.0]
        return vx, hy
    if abs(max_slope_deg) < 1e-6:
        return [0.0] * 7, [0.0] * 7
    rng = np.random.default_rng(seed)
    vx = [0.0] + rng.uniform(-max_slope_deg, max_slope_deg, size=5).tolist() + [0.0]
    hy = [0.0] + rng.uniform(-max_slope_deg, max_slope_deg, size=5).tolist() + [0.0]
    return vx, hy


def encode_bits_mondrian(
    bits: List[int],
    size: int = 512,
    max_slope_deg: float = 4.0,
    slope_seed: int = 2026,
    slope_mode: str = "continuous",
    palette_mode: str = "classic",
) -> Image.Image:
    """Encode 127 bits into a hierarchical Mondrian composition with slanted internal grid lines."""
    if len(bits) > 128:
        raise ValueError(f"Expected <= 128 bits, got {len(bits)}")
    padded = list(bits) + [0] * (128 - len(bits))
    palette = EXTENDED_PALETTE if palette_mode == "extended" else DE_STIJL_PALETTE
    bpc = 3 if palette_mode == "extended" else 2

    col_bits = padded[0:3]
    row_bits = padded[3:6]
    if slope_mode == "data":
        slope_bits = padded[6:16]
        sub_offset = 16
        color_offset = 52
    else:
        slope_bits = None
        sub_offset = 6
        color_offset = 42

    sub_types = [
        (1 if padded[sub_offset + i] == 0 else 2) if i < 20 else (0 if padded[sub_offset + i] == 0 else 3)
        for i in range(36)
    ]

    img = Image.new("RGB", (size, size), PAPER_WHITE)
    draw = ImageDraw.Draw(img)

    margin = int(round(size * 0.08))
    span = size - 2 * margin
    xs = [margin + f * span for f in _splits_6x6_from_bits(col_bits)]
    ys = [margin + f * span for f in _splits_6x6_from_bits(row_bits)]

    # Clamp max_slope_deg so adjacent lines never cross (half-span * tan(theta) <= 0.036 * span)
    v_angles, h_angles = _internal_slopes(
        min(abs(max_slope_deg), 6.5),
        seed=slope_seed,
        slope_mode=slope_mode,
        slope_bits=slope_bits,
    )
    v_lines = []
    for c in range(7):
        dx = 0.5 * span * math.tan(math.radians(v_angles[c]))
        v_lines.append(((xs[c] - dx, margin), (xs[c] + dx, size - margin)))
    h_lines = []
    for r in range(7):
        dy = 0.5 * span * math.tan(math.radians(h_angles[r]))
        h_lines.append(((margin, ys[r] - dy), (size - margin, ys[r] + dy)))

    # Grid intersection vertices (7 x 7)
    pts = [[_line_intersect(v_lines[c][0], v_lines[c][1], h_lines[r][0], h_lines[r][1]) for c in range(7)] for r in range(7)]

    color_bits = padded[color_offset:]
    c_idx = 0
    sub_lines = []
    for idx in range(36):
        r, c = divmod(idx, 6)
        tl, tr, br, bl = pts[r][c], pts[r][c + 1], pts[r + 1][c + 1], pts[r + 1][c]
        st = sub_types[idx]
        leaves = _quad_leaves(tl, tr, br, bl, st)
        for q in leaves:
            if c_idx < len(color_bits):
                val = 0
                for k in range(bpc):
                    bit = color_bits[c_idx + k] if (c_idx + k) < len(color_bits) else 0
                    val = (val << 1) | bit
                c_idx += bpc
            else:
                val = (idx * 3 + len(leaves)) % len(palette)
            col = tuple(int(v) for v in palette[val][1])
            draw.polygon(q, fill=col)

        if st in (1, 3):
            sub_lines.append((_mid(tl, tr), _mid(bl, br)))
        if st in (2, 3):
            sub_lines.append((_mid(tl, bl), _mid(tr, br)))

    lw_sub = max(2, int(round(size * 0.007)))
    lw_coarse = max(4, int(round(size * 0.013)))
    lw_outer = max(6, int(round(size * 0.018)))

    for p0, p1 in sub_lines:
        draw.line([p0, p1], fill=FRAME_BLACK, width=lw_sub)
    for c in range(1, 6):
        draw.line([v_lines[c][0], v_lines[c][1]], fill=FRAME_BLACK, width=lw_coarse)
    for r in range(1, 6):
        draw.line([h_lines[r][0], h_lines[r][1]], fill=FRAME_BLACK, width=lw_coarse)
    draw.rectangle([margin, margin, size - margin, size - margin], outline=FRAME_BLACK, width=lw_outer)
    return img


def encode_message_mondrian(
    msg: str,
    size: int = 512,
    max_slope_deg: float = 4.0,
    slope_seed: int = 2026,
    slope_mode: str = "continuous",
    palette_mode: str = "classic",
) -> Tuple[Image.Image, List[int]]:
    raw = msg.encode("utf-8")
    if len(raw) > 11:
        raise ValueError("Message exceeds 11 UTF-8 bytes (88 bits) for BCH(127, 92, t=5)")
    msg_bits = [(len(raw) >> (3 - b)) & 1 for b in range(4)]
    for byte in raw:
        for b in range(7, -1, -1):
            msg_bits.append((byte >> b) & 1)
    msg_bits.extend([0] * (92 - len(msg_bits)))
    cw = bch127_92_encode(msg_bits)
    tx_bits = [b ^ m for b, m in zip(cw, WHITENING_MASK_127)]
    return encode_bits_mondrian(
        tx_bits,
        size=size,
        max_slope_deg=max_slope_deg,
        slope_seed=slope_seed,
        slope_mode=slope_mode,
        palette_mode=palette_mode,
    ), tx_bits


def _find_quad_corners(arr: np.ndarray) -> np.ndarray | None:
    gray = np.mean(arr, axis=2)
    hi = np.percentile(gray, 90)
    lo = np.percentile(gray, 5)
    dark = gray < (lo + 0.30 * (hi - lo))
    ys, xs = np.where(dark)
    if len(ys) < 100:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    s = pts[:, 0] + pts[:, 1]
    d = pts[:, 0] - pts[:, 1]
    return np.array([pts[np.argmin(s)], pts[np.argmax(d)], pts[np.argmax(s)], pts[np.argmin(d)]], dtype=np.float64)


def _solve_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    A = []
    for (x, y), (u, v) in zip(dst_pts, src_pts):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, Vt = np.linalg.svd(np.array(A, dtype=np.float64))
    h = Vt[-1]
    return (h / h[-1]).reshape(3, 3)


def _rectify_mondrian(img: Image.Image, target_size: int = 512) -> Image.Image:
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    corners = _find_quad_corners(arr)
    if corners is None:
        return img.resize((target_size, target_size), Image.Resampling.BILINEAR)
    dst = np.array(
        [[0, 0], [target_size - 1, 0], [target_size - 1, target_size - 1], [0, target_size - 1]],
        dtype=np.float64,
    )
    H = _solve_homography(corners, dst)
    return img.convert("RGB").transform(
        (target_size, target_size), Image.Transform.PERSPECTIVE, tuple(H.flatten()[:8].tolist()),
        resample=Image.Resampling.BILINEAR,
    )


def _find_slanted_coarse_lines(dark: np.ndarray, axis: int) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Track the 5 internal slanted coarse lines via (position, angle) Radon line integration."""
    H, W = dark.shape
    L = W if axis == 0 else H
    S = H if axis == 0 else W
    # 3-px thick dark score favors coarse lines (~7 px) over thinner sub-lines (~4 px)
    df = dark.astype(np.float32)
    if axis == 0:
        thick = (df + np.roll(df, 1, axis=1) + np.roll(df, -1, axis=1) + np.roll(df, 2, axis=1) + np.roll(df, -2, axis=1)) / 5.0
    else:
        thick = (df + np.roll(df, 1, axis=0) + np.roll(df, -1, axis=0) + np.roll(df, 2, axis=0) + np.roll(df, -2, axis=0)) / 5.0
    ts = np.linspace(0.08, 0.92, 43)
    ys = ts * (S - 1)
    y_rel = ys - 0.5 * (S - 1)
    thetas = np.linspace(-7.0, 7.0, 29)
    tans = np.tan(np.radians(thetas))

    windows = [
        (0.06, 0.27),
        (1 / 3 - 0.06, 1 / 3 + 0.06),
        (1 / 3 + 0.06, 1 / 3 + 0.27),
        (2 / 3 - 0.06, 2 / 3 + 0.06),
        (2 / 3 + 0.06, 2 / 3 + 0.27),
    ]
    lines = [((0.0, 0.0), (0.0, float(S - 1)))] if axis == 0 else [((0.0, 0.0), (float(S - 1), 0.0))]
    yi = np.round(ys).astype(int)
    for f_lo, f_hi in windows:
        a = max(1, int(round(f_lo * L)))
        b = min(L - 1, int(round(f_hi * L)))
        best_score = -1.0
        best_xm, best_tan = 0.5 * (a + b), 0.0
        xs_cand = np.arange(a, b, dtype=np.float64)
        # Vectorized Radon score over (x_mid, theta)
        for tn in tans:
            # coords shape: (len(xs_cand), len(ys))
            coords = np.clip(np.round(xs_cand[:, None] + y_rel[None, :] * tn).astype(int), 0, L - 1)
            scores = np.mean(thick[yi[None, :], coords] if axis == 0 else thick[coords, yi[None, :]], axis=1)
            idx = int(np.argmax(scores))
            if float(scores[idx]) > best_score:
                best_score = float(scores[idx])
                best_xm = float(xs_cand[idx])
                best_tan = float(tn)
        x_top = best_xm - 0.5 * (S - 1) * best_tan
        x_bot = best_xm + 0.5 * (S - 1) * best_tan
        if axis == 0:
            lines.append(((x_top, 0.0), (x_bot, float(S - 1))))
        else:
            lines.append(((0.0, x_top), (float(S - 1), x_bot)))
    lines.append(((float(L - 1), 0.0), (float(L - 1), float(S - 1))) if axis == 0 else ((0.0, float(L - 1)), (float(S - 1), float(L - 1))))
    return lines


def _sample_quad_rgb(arr: np.ndarray, q) -> np.ndarray:
    """Sample median RGB inside quadrilateral q (shrunk toward centroid to avoid border lines)."""
    pts = np.array(q, dtype=np.float32)
    ctr = np.mean(pts, axis=0)
    # Use a 5x5 grid inside the shrunk quad (60% around centroid) -> fast & exact even for slanted quads
    u = np.linspace(-0.45, 0.45, 5)
    # Bilinear interior sampling on shrunk quad
    tl, tr, br, bl = [ctr + 0.58 * (p - ctr) for p in pts]
    samples = []
    H, W = arr.shape[:2]
    for ty in np.linspace(0.0, 1.0, 5):
        top = (1 - ty) * tl + ty * bl
        bot = (1 - ty) * tr + ty * br
        for tx in np.linspace(0.0, 1.0, 5):
            p = (1 - tx) * top + tx * bot
            ix = int(np.clip(round(float(p[0])), 0, W - 1))
            iy = int(np.clip(round(float(p[1])), 0, H - 1))
            samples.append(arr[iy, ix])
    s = np.array(samples, dtype=np.float32)
    br_vals = np.mean(s, axis=1)
    # Reject dark border stroke pixels if bright interior pixels exist
    non_dark = s[br_vals > np.percentile(br_vals, 40)]
    return np.median(non_dark if len(non_dark) > 0 else s, axis=0)


def _line_dark_score(dark: np.ndarray, p0: Tuple[float, float], p1: Tuple[float, float]) -> float:
    """Check whether a dark dividing line exists along segment (p0, p1) within +-4 px."""
    H, W = dark.shape
    ts = np.linspace(0.15, 0.85, 29)
    xs = p0[0] + ts * (p1[0] - p0[0])
    ys = p0[1] + ts * (p1[1] - p0[1])
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    norm = math.hypot(dx, dy) + 1e-6
    nx, ny = -dy / norm, dx / norm  # normal vector
    best = 0.0
    for off in range(-4, 5):
        ix = np.clip(np.round(xs + off * nx).astype(int), 0, W - 1)
        iy = np.clip(np.round(ys + off * ny).astype(int), 0, H - 1)
        val = float(np.mean(dark[iy, ix]))
        if val > best:
            best = val
    return best


def _decode_rectified_bits_mondrian(
    arr: np.ndarray,
    n_bits: int = 127,
    slope_mode: str = "continuous",
    palette_mode: str = "classic",
) -> List[int]:
    """Decode n_bits from an already-rectified canonical square RGB array."""

    gray = np.mean(arr, axis=2)
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)
    hi = np.percentile(gray, 90)
    dark = (gray < 0.45 * hi) & (sat < 60.0)

    v_lines = _find_slanted_coarse_lines(dark, axis=0)
    h_lines = _find_slanted_coarse_lines(dark, axis=1)
    pts = [[_line_intersect(v_lines[c][0], v_lines[c][1], h_lines[r][0], h_lines[r][1]) for c in range(7)] for r in range(7)]

    # 1. Decode 3 column-pair + 3 row-pair proportion bits from mid-canvas line positions
    x_mids = [0.5 * (v_lines[c][0][0] + v_lines[c][1][0]) for c in range(7)]
    y_mids = [0.5 * (h_lines[r][0][1] + h_lines[r][1][1]) for r in range(7)]
    col_widths = [x_mids[i + 1] - x_mids[i] for i in range(6)]
    row_heights = [y_mids[i + 1] - y_mids[i] for i in range(6)]
    col_bits = [0 if col_widths[2 * i] < col_widths[2 * i + 1] else 1 for i in range(3)]
    row_bits = [0 if row_heights[2 * i] < row_heights[2 * i + 1] else 1 for i in range(3)]

    slope_bits: List[int] = []
    if slope_mode == "data":
        # Recover 5 V + 5 H internal line slope signs (< 0 deg -> 0, >= 0 deg -> 1)
        for c in range(1, 6):
            dx = v_lines[c][1][0] - v_lines[c][0][0]
            slope_bits.append(0 if dx < 0.0 else 1)
        for r in range(1, 6):
            dy = h_lines[r][1][1] - h_lines[r][0][1]
            slope_bits.append(0 if dy < 0.0 else 1)

    # 2. Detect cell subdivisions & sample leaf quad RGBs
    sub_bits: List[int] = []
    cell_rgbs: List[np.ndarray] = []
    for idx in range(36):
        r, c = divmod(idx, 6)
        tl, tr, br, bl = pts[r][c], pts[r][c + 1], pts[r + 1][c + 1], pts[r + 1][c]
        v_score = _line_dark_score(dark, _mid(tl, tr), _mid(bl, br))
        h_score = _line_dark_score(dark, _mid(tl, bl), _mid(tr, br))

        if idx < 20:
            b = 0 if v_score >= h_score else 1
            sub_bits.append(b)
            st = 1 if b == 0 else 2
        else:
            b = 1 if min(v_score, h_score) > 0.55 else 0
            sub_bits.append(b)
            st = 0 if b == 0 else 3

        for q in _quad_leaves(tl, tr, br, bl, st):
            cell_rgbs.append(_sample_quad_rgb(arr, q))

    # 3. White-balance & classify leaf colors
    palette = EXTENDED_PALETTE if palette_mode == "extended" else DE_STIJL_PALETTE
    bpc = 3 if palette_mode == "extended" else 2
    rgbs = np.array(cell_rgbs, dtype=np.float32)
    cell_sat = np.max(rgbs, axis=1) - np.min(rgbs, axis=1)
    cell_bright = np.mean(rgbs, axis=1)
    white_cands = rgbs[(cell_sat < 25.0) & (cell_bright > np.percentile(cell_bright, 60))]
    if len(white_cands) == 0:
        white_cands = rgbs[(cell_sat < 45.0) & (cell_bright > np.percentile(cell_bright, 60))]
    if len(white_cands) > 0:
        wb_ref = np.median(white_cands, axis=0)
        rgbs = np.clip(rgbs * (palette[0][1] / np.maximum(wb_ref, 30.0)), 0.0, 255.0)

    pal = np.stack([p[1] for p in palette], axis=0)
    color_bits: List[int] = []
    for rgb in rgbs:
        cls = int(np.argmin(np.linalg.norm(pal - rgb, axis=1)))
        for k in range(bpc - 1, -1, -1):
            color_bits.append((cls >> k) & 1)

    return (col_bits + row_bits + slope_bits + sub_bits + color_bits)[:n_bits]


def decode_bits_mondrian(
    img: Image.Image,
    n_bits: int = 127,
    target_size: int = 512,
    slope_mode: str = "continuous",
    palette_mode: str = "classic",
) -> List[int]:
    rect = _rectify_mondrian(img, target_size=target_size)
    arr = np.array(rect, dtype=np.float32)
    return _decode_rectified_bits_mondrian(arr, n_bits=n_bits, slope_mode=slope_mode, palette_mode=palette_mode)


def _decode_bch_to_str(rx_bits: List[int]) -> Tuple[str, int]:
    unmasked = [b ^ m for b, m in zip(rx_bits, WHITENING_MASK_127)]
    msg_bits, errs = bch127_92_decode(unmasked)
    msg_len = 0
    for b in range(4):
        msg_len = (msg_len << 1) | msg_bits[b]
    msg_len = min(11, msg_len)
    out = bytearray()
    for i in range(msg_len):
        val = 0
        for b in range(8):
            val = (val << 1) | msg_bits[4 + 8 * i + b]
        out.append(val)
    return out.decode("utf-8", errors="replace"), errs


def decode_message_mondrian(
    img: Image.Image, slope_mode: str = "continuous", palette_mode: str = "classic"
) -> Tuple[str, int]:
    rx_bits = decode_bits_mondrian(img, n_bits=127, slope_mode=slope_mode, palette_mode=palette_mode)
    return _decode_bch_to_str(rx_bits)


def decode_camera_mondrian(
    img: Image.Image,
    slope_mode: str = "mixed",
    palette_mode: str = "extended",
    target_size: int = 512,
) -> Tuple[str, int, np.ndarray | None]:
    """Locate the outer black square in a cluttered camera capture via OpenCV contours and decode."""
    import cv2
    from PIL import ImageOps

    rgb_im = ImageOps.exif_transpose(img).convert("RGB")
    rgb_arr = np.array(rgb_im)
    H, W = rgb_arr.shape[:2]
    scale = min(1.0, 1200.0 / max(H, W))
    small = cv2.resize(rgb_arr, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA)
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
        if all(np.max(np.abs(q - uq)) > 12 for uq in uniq):
            uniq.append(q)

    dst = np.array([[0, 0], [target_size - 1, 0], [target_size - 1, target_size - 1], [0, target_size - 1]], dtype=np.float64)
    best: Tuple[str, int, np.ndarray | None] = ("", -1, uniq[0] if uniq else None)
    for q0 in uniq[:8]:
        ctr = np.mean(q0, axis=0)
        for sc in (1.0, 0.985, 1.015):
            q = ctr + sc * (q0 - ctr)
            Hmat = _solve_homography(q, dst)
            rect = rgb_im.transform(
                (target_size, target_size), Image.Transform.PERSPECTIVE,
                tuple(Hmat.flatten()[:8].tolist()), resample=Image.Resampling.BILINEAR,
            )
            rx_bits = _decode_rectified_bits_mondrian(
                np.array(rect, dtype=np.float32), n_bits=127, slope_mode=slope_mode, palette_mode=palette_mode
            )
            rec, errs = _decode_bch_to_str(rx_bits)
            if errs != -1 and (best[1] == -1 or errs < best[1]):
                best = (rec, errs, q)
            if best[1] != -1 and best[1] <= 2:
                return best
    return best


def apply_perspective_rts_distortion(
    img: Image.Image,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    perspective: float = 0.0,
    noise_std: float = 0.0,
    jpeg_quality: int | None = None,
    brightness: float = 1.0,
    seed: int = 0,
) -> Image.Image:
    w, h = img.size
    pad = int(0.30 * w)
    big = Image.new("RGB", (w + 2 * pad, h + 2 * pad), PAPER_WHITE)
    big.paste(img, (pad, pad))

    nw, nh = int(round(big.width * scale)), int(round(big.height * scale))
    scaled = big.resize((nw, nh), Image.Resampling.BILINEAR)
    rot = scaled.rotate(angle_deg, resample=Image.Resampling.BILINEAR, fillcolor=PAPER_WHITE)

    if abs(perspective) > 1e-4:
        rw, rh = rot.size
        src = np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], dtype=np.float64)
        dx = perspective * rw
        dy = perspective * rh
        dst = np.array([[dx, dy], [rw - 1 - dx, dy * 0.5], [rw - 1, rh - 1], [0, rh - 1 - dy * 0.5]], dtype=np.float64)
        H = _solve_homography(src, dst)
        rot = rot.transform((rw, rh), Image.Transform.PERSPECTIVE, tuple(H.flatten()[:8].tolist()), resample=Image.Resampling.BILINEAR, fillcolor=PAPER_WHITE)

    arr = np.array(rot, dtype=np.float32) * brightness
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        arr += rng.normal(0.0, noise_std, size=arr.shape)
    out = Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8))

    if jpeg_quality is not None:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=jpeg_quality)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
    return out


if __name__ == "__main__":
    msg = "MathArts!"
    canvas, _ = encode_message_mondrian(msg, size=512, max_slope_deg=4.5)
    print(f"Encoded '{msg}' onto slanted-line hierarchical Mondrian composition (max slope +-4.5 deg).")

    cases = [
        ("Clean canonical", dict(angle_deg=0.0, scale=1.0, perspective=0.0, noise_std=0.0, jpeg_quality=None, brightness=1.0)),
        ("Rot 23 deg, 0.85x, persp 0.08, JPEG q=75", dict(angle_deg=23.0, scale=0.85, perspective=0.08, noise_std=0.0, jpeg_quality=75, brightness=0.85)),
        ("Rot -17 deg, 1.15x, persp 0.10, Noise 10", dict(angle_deg=-17.0, scale=1.15, perspective=0.10, noise_std=10.0, jpeg_quality=None, brightness=0.80)),
    ]
    for label, kw in cases:
        dist = apply_perspective_rts_distortion(canvas, **kw)
        rec, errs = decode_message_mondrian(dist)
        print(f"  [{label}] -> '{rec}' (BCH fixed {errs} bit errors)")
