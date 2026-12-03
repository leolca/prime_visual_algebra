"""
Hierarchical Mondrian (De Stijl) Visual Codec:
Encodes binary messages and UTF-8 text into genuinely varying Mondrian compositions
where BOTH the grid geometry and region colors carry information:
  1. Coarse 5x5 asymmetric grid: 8 bits encoded in narrow/wide column & row pair ratios.
  2. Adaptive cell subdivisions: 25 coarse cells subdivided into unsplit, V-split,
     H-split, or 2x2 sub-rectangles (encoding 40-50 topology bits).
  3. De Stijl cell colors: each leaf rectangle encodes 2 bits via {White, Red, Blue, Yellow}.

Decoding uses outer-frame homography rectification, 1D coarse-grid line detection,
subdivision classification, and white-balanced color classification + BCH(127, 92, t=5).
"""

from __future__ import annotations

import io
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
FRAME_BLACK = (20, 20, 20)
PAPER_WHITE = (248, 246, 240)


def _pair_splits_from_bits(pair_bits: List[int]) -> List[float]:
    """Convert 4 pair-ratio bits into 5 normalized column/row weights (sum = 5.0)."""
    # 4 pairs -> 8 weights? For 5 strips: use 4 bits for strips 0..3 as (0.65, 1.35) pairs, strip 4 = 1.0
    weights = []
    for i in range(2):
        if pair_bits[i] == 0:
            weights.extend([0.65, 1.35])
        else:
            weights.extend([1.35, 0.65])
    # 5th strip uses pair_bits[2] vs fixed? Even cleaner: 4 bits control strips 0..3 relative to 1.0,
    # Wait: for 5 strips, 2 pairs (0 vs 1, 2 vs 3) = 2 bits per axis = 4 bits total (or 4 bits per axis with 6x6)!
    # Let's use 6x6 coarse grid -> 3 pairs per axis = 6 strip-ratio bits total!
    raise NotImplementedError


def _splits_6x6_from_bits(axis_bits: List[int]) -> List[float]:
    """Convert 3 pair-ratio bits into 6 normalized cumulative split fractions in [0, 1]."""
    weights = []
    for b in axis_bits:
        weights.extend([0.65, 1.35] if b == 0 else [1.35, 0.65])
    cum = np.concatenate([[0.0], np.cumsum(weights) / np.sum(weights)])
    return cum.tolist()


def _cell_leaves(x0: float, y0: float, x1: float, y1: float, sub_type: int) -> List[Tuple[float, float, float, float]]:
    """Return leaf rectangles for sub_type in {0: unsplit, 1: V-split, 2: H-split, 3: 2x2}."""
    xm = 0.5 * (x0 + x1)
    ym = 0.5 * (y0 + y1)
    if sub_type == 0:
        return [(x0, y0, x1, y1)]
    if sub_type == 1:
        return [(x0, y0, xm, y1), (xm, y0, x1, y1)]
    if sub_type == 2:
        return [(x0, y0, x1, ym), (x0, ym, x1, y1)]
    return [(x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1)]


def encode_bits_mondrian(
    bits: List[int],
    size: int = 512,
    tilt_deg: float = 0.0,
) -> Image.Image:
    """
    Encode 127 bits into a 6x6 hierarchical Mondrian composition:
      - Bits 0..2:   3 column-pair proportion bits (narrow/wide asymmetry)
      - Bits 3..5:   3 row-pair proportion bits (narrow/wide asymmetry)
      - Bits 6..41:  18 two-bit subdivision codes on checkerboard cells (0..17),
                     giving >= 36 leaves total (>= 72 color bits)
      - Bits 42..126: 85 color bits across the resulting leaf rectangles (2 bits/leaf)
    Total capacity >= 6 + 36 + 72 = 114..186 bits; forcing 7+ splits on cells 0..17
    guarantees >= 43 leaves (86 color bits), so 6 + 36 + 86 = 128 >= 127 bits ALWAYS!
    """
    if len(bits) > 128:
        raise ValueError(f"Expected <= 128 bits, got {len(bits)}")
    padded = list(bits) + [0] * (128 - len(bits))

    col_bits = padded[0:3]
    row_bits = padded[3:6]

    # Map bits 6..41 (36 bits) -> 18 two-bit sub_types on checkerboard cells; remaining 18 cells are unsplit
    # Wait: if all 18 checkerboard cells happened to be 0 (unsplit), we'd only have 36 leaves (72 color bits).
    # Instead, map 2-bit codes as: 00 -> V-split (2), 01 -> H-split (2), 10 -> 2x2 (4), 11 -> unsplit (1),
    # and if total leaves < 43, we only use 16 cells (bits 6..37 = 32 bits) + 20 unsplit? No:
    # With 18 cells having {V, H, 2x2, unsplit}, if we encode 1 bit/cell on 36 cells (0=unsplit, 1=split) ->
    # Even simpler & 100% deterministic:
    # Cells 0..19 (20 cells, 1 bit each = 20 bits): 0 = V-split (2 leaves), 1 = H-split (2 leaves) -> ALWAYS 40 leaves!
    # Cells 20..35 (16 cells, 1 bit each = 16 bits): 0 = unsplit (1 leaf), 1 = 2x2 (4 leaves) -> 16..64 leaves!
    # Total leaves: ALWAYS >= 40 + 16 = 56 leaves (>= 112 color bits!), total bits = 6 + 36 + 112 = 154 >= 128!
    # Every single cell's geometry changes with the message, and capacity is ALWAYS >= 154 bits!
    sub_types = []
    for idx in range(36):
        b = padded[6 + idx]
        if idx < 20:
            sub_types.append(1 if b == 0 else 2)  # V-split or H-split (2 leaves each)
        else:
            sub_types.append(0 if b == 0 else 3)  # Unsplit (1 leaf) or 2x2 (4 leaves)

    img = Image.new("RGB", (size, size), PAPER_WHITE)
    draw = ImageDraw.Draw(img)

    margin = int(round(size * 0.08))
    span = size - 2 * margin
    xs = [margin + f * span for f in _splits_6x6_from_bits(col_bits)]
    ys = [margin + f * span for f in _splits_6x6_from_bits(row_bits)]

    color_bits = padded[42:]  # up to 86 bits -> needs <= 43 leaves (out of >= 56 leaves!)
    c_idx = 0
    sub_lines = []
    for idx in range(36):
        r, c = divmod(idx, 6)
        x0, x1 = xs[c], xs[c + 1]
        y0, y1 = ys[r], ys[r + 1]
        st = sub_types[idx]
        leaves = _cell_leaves(x0, y0, x1, y1, st)
        for lx0, ly0, lx1, ly1 in leaves:
            if c_idx + 1 < len(color_bits):
                val = (color_bits[c_idx] << 1) | color_bits[c_idx + 1]
                c_idx += 2
            else:
                # Aesthetic filler for extra leaves beyond 128 bits (deterministic from idx)
                val = (idx * 3 + len(leaves)) % 4
            col = tuple(int(v) for v in DE_STIJL_PALETTE[val][1])
            draw.rectangle([lx0, ly0, lx1, ly1], fill=col)

        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if st in (1, 3):
            sub_lines.append(((xm, y0), (xm, y1)))
        if st in (2, 3):
            sub_lines.append(((x0, ym), (x1, ym)))

    lw_sub = max(2, int(round(size * 0.007)))
    lw_coarse = max(4, int(round(size * 0.013)))
    lw_outer = max(6, int(round(size * 0.018)))

    for p0, p1 in sub_lines:
        draw.line([p0, p1], fill=FRAME_BLACK, width=lw_sub)
    for c in range(1, 6):
        draw.line([(xs[c], margin), (xs[c], size - margin)], fill=FRAME_BLACK, width=lw_coarse)
    for r in range(1, 6):
        draw.line([(margin, ys[r]), (size - margin, ys[r])], fill=FRAME_BLACK, width=lw_coarse)
    draw.rectangle([margin, margin, size - margin, size - margin], outline=FRAME_BLACK, width=lw_outer)

    if abs(tilt_deg) > 1e-3:
        img = img.rotate(tilt_deg, resample=Image.Resampling.BILINEAR, fillcolor=PAPER_WHITE)
    return img


def encode_message_mondrian(msg: str, size: int = 512) -> Tuple[Image.Image, List[int]]:
    """Encode UTF-8 text (up to 11 bytes) using BCH(127, 92, t=5) onto a hierarchical Mondrian grid."""
    raw = msg.encode("utf-8")
    if len(raw) > 11:
        raise ValueError("Message exceeds 11 UTF-8 bytes (88 bits) for BCH(127, 92, t=5)")
    msg_bits = [(len(raw) >> (3 - b)) & 1 for b in range(4)]
    for byte in raw:
        for b in range(7, -1, -1):
            msg_bits.append((byte >> b) & 1)
    msg_bits.extend([0] * (92 - len(msg_bits)))
    cw = bch127_92_encode(msg_bits)
    return encode_bits_mondrian(cw, size=size), cw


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


def _find_coarse_lines_1d(proj: np.ndarray) -> List[int]:
    """Find the 5 continuous coarse grid-line centers using pair-sum geometric windows."""
    L = len(proj)
    # Pair boundaries are always near 1/3 and 2/3 of the rectified frame;
    # odd lines lie in [k/3 + 0.08, k/3 + 0.25] for k in {0, 1, 2}.
    def _peak_in(f_lo: float, f_hi: float) -> int:
        a = max(1, int(round(f_lo * L)))
        b = min(L - 1, int(round(f_hi * L)))
        return a + int(np.argmax(proj[a:b]))

    x2 = _peak_in(1 / 3 - 0.05, 1 / 3 + 0.05)
    x4 = _peak_in(2 / 3 - 0.05, 2 / 3 + 0.05)
    x1 = _peak_in(0.08, 0.25)
    x3 = _peak_in(1 / 3 + 0.08, 1 / 3 + 0.25)
    x5 = _peak_in(2 / 3 + 0.08, 2 / 3 + 0.25)
    return [0, x1, x2, x3, x4, x5, L - 1]


def decode_bits_mondrian(img: Image.Image, n_bits: int = 127, target_size: int = 512) -> List[int]:
    """Decode strip proportions, cell subdivisions, and leaf colors from a Mondrian image."""
    rect = _rectify_mondrian(img, target_size=target_size)
    arr = np.array(rect, dtype=np.float32)

    gray = np.mean(arr, axis=2)
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)
    hi = np.percentile(gray, 90)
    dark = (gray < 0.45 * hi) & (sat < 60.0)

    xs = _find_coarse_lines_1d(np.mean(dark, axis=0))
    ys = _find_coarse_lines_1d(np.mean(dark, axis=1))

    # 1. Decode 3 column-pair + 3 row-pair proportion bits
    col_widths = [xs[i + 1] - xs[i] for i in range(6)]
    row_heights = [ys[i + 1] - ys[i] for i in range(6)]
    col_bits = [0 if col_widths[2 * i] < col_widths[2 * i + 1] else 1 for i in range(3)]
    row_bits = [0 if row_heights[2 * i] < row_heights[2 * i + 1] else 1 for i in range(3)]

    # 2. Detect cell subdivisions & sample leaf RGBs
    sub_bits: List[int] = []
    cell_rgbs: List[np.ndarray] = []
    for idx in range(36):
        r, c = divmod(idx, 6)
        x0, x1 = xs[c], xs[c + 1]
        y0, y1 = ys[r], ys[r + 1]
        mx0 = x0 + max(3, int(0.15 * (x1 - x0)))
        mx1 = x1 - max(3, int(0.15 * (x1 - x0)))
        my0 = y0 + max(3, int(0.15 * (y1 - y0)))
        my1 = y1 - max(3, int(0.15 * (y1 - y0)))
        xm, ym = (x0 + x1) // 2, (y0 + y1) // 2
        band_x = max(2, int(0.08 * (x1 - x0)))
        band_y = max(2, int(0.08 * (y1 - y0)))

        v_score = float(np.max(np.mean(dark[my0:my1, max(0, xm - band_x) : xm + band_x + 1], axis=0)))
        h_score = float(np.max(np.mean(dark[max(0, ym - band_y) : ym + band_y + 1, mx0:mx1], axis=1)))

        if idx < 20:
            # 0 = V-split, 1 = H-split
            b = 0 if v_score >= h_score else 1
            sub_bits.append(b)
            st = 1 if b == 0 else 2
        else:
            # 0 = unsplit, 1 = 2x2
            b = 1 if min(v_score, h_score) > 0.55 else 0
            sub_bits.append(b)
            st = 0 if b == 0 else 3

        for lx0, ly0, lx1, ly1 in _cell_leaves(x0, y0, x1, y1, st):
            lx0i, ly0i, lx1i, ly1i = int(round(lx0)), int(round(ly0)), int(round(lx1)), int(round(ly1))
            dx = max(2, int(0.22 * (lx1i - lx0i)))
            dy = max(2, int(0.22 * (ly1i - ly0i)))
            patch = arr[ly0i + dy : ly1i - dy, lx0i + dx : lx1i - dx]
            if patch.size == 0:
                patch = arr[ly0i:ly1i, lx0i:lx1i]
            cell_rgbs.append(np.median(patch.reshape(-1, 3), axis=0))

    # 3. White-balance & classify leaf colors
    rgbs = np.array(cell_rgbs, dtype=np.float32)
    cell_sat = np.max(rgbs, axis=1) - np.min(rgbs, axis=1)
    cell_bright = np.mean(rgbs, axis=1)
    white_cands = rgbs[(cell_sat < 45.0) & (cell_bright > np.percentile(cell_bright, 50))]
    if len(white_cands) > 0:
        wb_ref = np.median(white_cands, axis=0)
        rgbs = np.clip(rgbs * (DE_STIJL_PALETTE[0][1] / np.maximum(wb_ref, 30.0)), 0.0, 255.0)

    pal = np.stack([p[1] for p in DE_STIJL_PALETTE], axis=0)
    color_bits: List[int] = []
    for rgb in rgbs:
        cls = int(np.argmin(np.linalg.norm(pal - rgb, axis=1)))
        color_bits.append((cls >> 1) & 1)
        color_bits.append(cls & 1)

    all_bits = col_bits + row_bits + sub_bits + color_bits
    return all_bits[:n_bits]


def decode_message_mondrian(img: Image.Image) -> Tuple[str, int]:
    rx_bits = decode_bits_mondrian(img, n_bits=127)
    msg_bits, errs = bch127_92_decode(rx_bits)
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
    canvas, _ = encode_message_mondrian(msg, size=512)
    print(f"Encoded '{msg}' onto hierarchical Mondrian composition (strip ratios + cell splits + colors, BCH 127,92,t=5).")

    cases = [
        ("Clean canonical", dict(angle_deg=0.0, scale=1.0, perspective=0.0, noise_std=0.0, jpeg_quality=None, brightness=1.0)),
        ("Rot 23 deg, 0.85x, persp 0.08, JPEG q=75", dict(angle_deg=23.0, scale=0.85, perspective=0.08, noise_std=0.0, jpeg_quality=75, brightness=0.85)),
        ("Rot -17 deg, 1.15x, persp 0.10, Noise 10", dict(angle_deg=-17.0, scale=1.15, perspective=0.10, noise_std=10.0, jpeg_quality=None, brightness=0.80)),
    ]
    for label, kw in cases:
        dist = apply_perspective_rts_distortion(canvas, **kw)
        rec, errs = decode_message_mondrian(dist)
        print(f"  [{label}] -> '{rec}' (BCH fixed {errs} bit errors)")
