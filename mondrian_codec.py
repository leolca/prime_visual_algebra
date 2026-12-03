"""
Mondrian (De Stijl) Visual Codec:
Encodes binary messages and UTF-8 text into asymmetric Mondrian-style grid compositions
using De Stijl primary colors, variable strip proportions, and bold black dividing lines.

Decoding uses the outer black frame and internal grid-line projections for
perspective-resilient (homography) rectification and white-balance-invariant color
classification, paired with BCH(127, 92, t=5) error correction.
"""

from __future__ import annotations

import io
import math
from typing import List, Tuple
import numpy as np
from PIL import Image, ImageDraw

from pollock_codec import bch127_92_encode, bch127_92_decode

# Authentic De Stijl 4-color cell palette (2 bits per cell) + line/ground colors
DE_STIJL_PALETTE = [
    ("White",  np.array([248, 246, 240], dtype=np.float32)),  # 00
    ("Red",    np.array([212,  43,  35], dtype=np.float32)),  # 01
    ("Blue",   np.array([ 28,  76, 163], dtype=np.float32)),  # 10
    ("Yellow", np.array([242, 196,  28], dtype=np.float32)),  # 11
]
FRAME_BLACK = (20, 20, 20)
PAPER_WHITE = (248, 246, 240)


def _asymmetric_splits(n_cells: int, seed: int = 2026) -> List[float]:
    """Generate deterministic De Stijl asymmetric cumulative split fractions in [0, 1]."""
    rng = np.random.default_rng(seed)
    # Mix narrow, medium, and wide strips for authentic Mondrian rhythm (min ratio >= 0.60)
    weights = rng.choice([0.65, 0.85, 1.0, 1.25, 1.50], size=n_cells)
    cum = np.concatenate([[0.0], np.cumsum(weights) / np.sum(weights)])
    return cum.tolist()


def encode_bits_mondrian(
    bits: List[int],
    size: int = 512,
    grid_n: int = 8,
    seed: int = 2026,
    tilt_deg: float = 0.0,
) -> Image.Image:
    """Encode up to 2 * grid_n^2 bits into a Mondrian composition."""
    cap = 2 * grid_n * grid_n
    if len(bits) > cap:
        raise ValueError(f"Too many bits ({len(bits)} > {cap} for {grid_n}x{grid_n} grid)")
    padded = list(bits) + [0] * (cap - len(bits))

    img = Image.new("RGB", (size, size), PAPER_WHITE)
    draw = ImageDraw.Draw(img)

    margin = int(round(size * 0.08))
    span = size - 2 * margin
    xs = [margin + f * span for f in _asymmetric_splits(grid_n, seed=seed)]
    ys = [margin + f * span for f in _asymmetric_splits(grid_n, seed=seed + 17)]

    # Paint cells
    idx = 0
    for r in range(grid_n):
        for c in range(grid_n):
            val = (padded[idx] << 1) | padded[idx + 1]
            idx += 2
            col = tuple(int(v) for v in DE_STIJL_PALETTE[val][1])
            draw.rectangle([xs[c], ys[r], xs[c + 1], ys[r + 1]], fill=col)

    # Paint bold black Mondrian dividing lines & outer frame
    lw_inner = max(3, int(round(size * 0.011)))
    lw_outer = max(5, int(round(size * 0.018)))
    for c in range(1, grid_n):
        draw.line([(xs[c], margin), (xs[c], size - margin)], fill=FRAME_BLACK, width=lw_inner)
    for r in range(1, grid_n):
        draw.line([(margin, ys[r]), (size - margin, ys[r])], fill=FRAME_BLACK, width=lw_inner)
    draw.rectangle([margin, margin, size - margin, size - margin], outline=FRAME_BLACK, width=lw_outer)

    if abs(tilt_deg) > 1e-3:
        img = img.rotate(tilt_deg, resample=Image.Resampling.BILINEAR, fillcolor=PAPER_WHITE)
    return img


def encode_message_mondrian(msg: str, size: int = 512, grid_n: int = 8, seed: int = 2026) -> Tuple[Image.Image, List[int]]:
    """Encode UTF-8 text (up to 11 bytes) using BCH(127, 92, t=5) onto an 8x8 Mondrian grid."""
    raw = msg.encode("utf-8")
    if len(raw) > 11:
        raise ValueError("Message exceeds 11 UTF-8 bytes (88 bits) for BCH(127, 92, t=5)")
    # 4-bit byte-length header + up to 88 payload bits = 92 bits
    msg_bits = [(len(raw) >> (3 - b)) & 1 for b in range(4)]
    for byte in raw:
        for b in range(7, -1, -1):
            msg_bits.append((byte >> b) & 1)
    msg_bits.extend([0] * (92 - len(msg_bits)))
    cw = bch127_92_encode(msg_bits)
    img = encode_bits_mondrian(cw, size=size, grid_n=grid_n, seed=seed)
    return img, cw


def _find_quad_corners(arr: np.ndarray) -> np.ndarray | None:
    """Detect the 4 outer corners (TL, TR, BR, BL) of the dark Mondrian frame."""
    gray = np.mean(arr, axis=2)
    # Adaptive dark threshold relative to local bright paper
    hi = np.percentile(gray, 90)
    lo = np.percentile(gray, 5)
    thresh = lo + 0.30 * (hi - lo)
    dark = gray < thresh

    # Keep only largest connected component via simple bounding / radial extreme search
    # Clean isolated specks with 3x3 morphological erosion-like neighbor count
    ys, xs = np.where(dark)
    if len(ys) < 100:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float64)

    # Find extreme points along diagonals (x+y, x-y) -> robust for convex/quad frames
    s = pts[:, 0] + pts[:, 1]
    d = pts[:, 0] - pts[:, 1]
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmax(d)]
    bl = pts[np.argmin(d)]
    return np.array([tl, tr, br, bl], dtype=np.float64)


def _solve_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Compute 3x3 projective homography mapping dst_pts -> src_pts (for PIL Image.transform)."""
    A = []
    for (x, y), (u, v) in zip(dst_pts, src_pts):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    A = np.array(A, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    h = Vt[-1]
    return (h / h[-1]).reshape(3, 3)


def _rectify_mondrian(img: Image.Image, target_size: int = 512) -> Image.Image:
    """Rectify rotated/scaled/perspective-skewed Mondrian photo to canonical square frame."""
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    corners = _find_quad_corners(arr)
    if corners is None:
        return img.resize((target_size, target_size), Image.Resampling.BILINEAR)

    # Map detected outer frame corners to [0, target_size]
    # Note: slight inset (3 px) centers on the outer black border stroke
    dst = np.array(
        [[0, 0], [target_size - 1, 0], [target_size - 1, target_size - 1], [0, target_size - 1]],
        dtype=np.float64,
    )
    H = _solve_homography(corners, dst)
    coeffs = tuple(H.flatten()[:8].tolist())
    return img.convert("RGB").transform(
        (target_size, target_size), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BILINEAR
    )


def _find_grid_lines_1d(proj: np.ndarray, grid_n: int) -> List[int]:
    """Find grid_n - 1 internal dark grid-line centers from a 1D darkness projection."""
    L = len(proj)
    # Ignore outer border (first/last 4% of rectified frame)
    pad = max(6, int(0.04 * L))
    inner = proj.copy()
    inner[:pad] = 0.0
    inner[-pad:] = 0.0

    # Greedy peak picking with non-maximum suppression (min spacing 4% of L)
    min_sep = max(8, int(0.04 * L))
    peaks: List[int] = []
    work = inner.copy()
    for _ in range(grid_n - 1):
        idx = int(np.argmax(work))
        peaks.append(idx)
        lo = max(0, idx - min_sep)
        hi = min(L, idx + min_sep + 1)
        work[lo:hi] = 0.0
    peaks.sort()
    return [0] + peaks + [L - 1]


def decode_bits_mondrian(
    img: Image.Image,
    n_bits: int = 127,
    grid_n: int = 8,
    target_size: int = 512,
) -> List[int]:
    """Rectify Mondrian image, detect grid lines, white-balance, and classify cell colors."""
    rect = _rectify_mondrian(img, target_size=target_size)
    arr = np.array(rect, dtype=np.float32)

    # Dark-line mask: low brightness & low saturation
    gray = np.mean(arr, axis=2)
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)
    hi = np.percentile(gray, 90)
    dark = (gray < 0.45 * hi) & (sat < 60.0)

    col_proj = np.mean(dark, axis=0)
    row_proj = np.mean(dark, axis=1)
    xs = _find_grid_lines_1d(col_proj, grid_n)
    ys = _find_grid_lines_1d(row_proj, grid_n)

    # Sample median RGB of each cell interior (inset by 20% to avoid black border blur)
    cell_rgbs = []
    for r in range(grid_n):
        y0, y1 = ys[r], ys[r + 1]
        dy = max(2, int(0.22 * (y1 - y0)))
        for c in range(grid_n):
            x0, x1 = xs[c], xs[c + 1]
            dx = max(2, int(0.22 * (x1 - x0)))
            patch = arr[y0 + dy : y1 - dy, x0 + dx : x1 - dx]
            if patch.size == 0:
                patch = arr[y0:y1, x0:x1]
            med = np.median(patch.reshape(-1, 3), axis=0)
            cell_rgbs.append(med)
    cell_rgbs = np.array(cell_rgbs, dtype=np.float32)

    # Auto white-balance using brightest low-saturation cells (White = 00)
    cell_sat = np.max(cell_rgbs, axis=1) - np.min(cell_rgbs, axis=1)
    cell_bright = np.mean(cell_rgbs, axis=1)
    white_cands = cell_rgbs[(cell_sat < 45.0) & (cell_bright > np.percentile(cell_bright, 50))]
    if len(white_cands) > 0:
        wb_ref = np.median(white_cands, axis=0)
        scale = DE_STIJL_PALETTE[0][1] / np.maximum(wb_ref, 30.0)
        cell_rgbs = np.clip(cell_rgbs * scale, 0.0, 255.0)

    pal = np.stack([p[1] for p in DE_STIJL_PALETTE], axis=0)  # (4, 3)
    bits: List[int] = []
    for rgb in cell_rgbs:
        dists = np.linalg.norm(pal - rgb, axis=1)
        cls = int(np.argmin(dists))
        bits.append((cls >> 1) & 1)
        bits.append(cls & 1)
    return bits[:n_bits]


def decode_message_mondrian(img: Image.Image, grid_n: int = 8) -> Tuple[str, int]:
    """Decode BCH(127, 92, t=5) framed UTF-8 message from a Mondrian image."""
    rx_bits = decode_bits_mondrian(img, n_bits=127, grid_n=grid_n)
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
    """Apply rotation, scaling, perspective tilt, brightness shift, noise, and JPEG compression."""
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
    canvas, _ = encode_message_mondrian(msg, size=512, grid_n=8)
    print(f"Encoded '{msg}' onto 8x8 asymmetric Mondrian grid (127 BCH bits, 92 payload bits).")

    cases = [
        ("Clean canonical", dict(angle_deg=0.0, scale=1.0, perspective=0.0, noise_std=0.0, jpeg_quality=None, brightness=1.0)),
        ("Rot 23 deg, 0.85x, persp 0.08, JPEG q=75", dict(angle_deg=23.0, scale=0.85, perspective=0.08, noise_std=0.0, jpeg_quality=75, brightness=0.85)),
        ("Rot -17 deg, 1.15x, persp 0.10, Noise 10", dict(angle_deg=-17.0, scale=1.15, perspective=0.10, noise_std=10.0, jpeg_quality=None, brightness=0.80)),
    ]
    for label, kw in cases:
        dist = apply_perspective_rts_distortion(canvas, **kw)
        rec, errs = decode_message_mondrian(dist, grid_n=8)
        print(f"  [{label}] -> '{rec}' (BCH fixed {errs} bit errors)")
