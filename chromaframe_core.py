"""
ChromaFrame v1.0 — Core Proprietary Optical Barcode Engine (Python + NumPy)

Bit-exact compatible with pwa/chromaframe_core.js:
  - GF(2^8) Reed-Solomon (poly 0x11D, fcr=0): RS(32,16) header, RS(255,205) body
  - Systematic Luby Transform (LT) Fountain Code using Mulberry32 PRNG
  - CF1 binary image container with SHA-256 verification
  - 3 widescreen 16:9 modes: Balanced (96x54, 8-col), Fast (160x90, 16-col + local anchors),
    Ultra (160x90, 8-col + 4 inner notches)
"""

from __future__ import annotations

import hashlib
import io
import math
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# =============================================================================
# 1. Constants, Modes & Palettes
# =============================================================================

MODE_BALANCED = 1
MODE_FAST = 2
MODE_ULTRA = 3

QUIET_ZONE = 2
FIDUCIAL_SIZE = 6
RS_BODY_NSYM = 50
RS_BODY_N = 255
RS_BODY_K = RS_BODY_N - RS_BODY_NSYM  # 205
RS_HDR_DATA = 16
RS_HDR_NSYM = 16
RS_HDR_TOTAL = 32

# Gray-coded 8-color RGB cube vertices (3 bits/cell)
PALETTE_8 = np.array([
    [0, 0, 0],        # 000 Black
    [0, 0, 255],      # 001 Blue
    [255, 0, 255],    # 010 Magenta
    [255, 0, 0],      # 011 Red
    [255, 255, 255],  # 100 White
    [255, 255, 0],    # 101 Yellow
    [0, 255, 0],      # 110 Green
    [0, 255, 255],    # 111 Cyan
], dtype=np.uint8)

# 16 perceptually separated colors (4 bits/cell)
PALETTE_16 = np.array([
    [0, 0, 0],        # 0  Black
    [0, 0, 255],      # 1  Blue
    [255, 0, 255],    # 2  Magenta
    [255, 0, 0],      # 3  Red
    [255, 255, 255],  # 4  White
    [255, 255, 0],    # 5  Yellow
    [0, 255, 0],      # 6  Green
    [0, 255, 255],    # 7  Cyan
    [85, 85, 85],     # 8  Dark Gray
    [175, 175, 175],  # 9  Light Gray
    [255, 128, 0],    # 10 Orange
    [0, 128, 128],    # 11 Teal
    [128, 0, 255],    # 12 Purple
    [128, 255, 0],    # 13 Lime
    [255, 102, 178],  # 14 Pink
    [102, 178, 255],  # 15 Sky
], dtype=np.uint8)

# Local anchor top-left coordinates for Fast mode (6 x 3 = 18 anchors of 4x4 each)
FAST_ANCHOR_XS = [16, 40, 64, 88, 112, 136]
FAST_ANCHOR_YS = [16, 40, 64]

# Sync parity colors (2 bits -> 4 maximally distinct high-contrast colors)
SYNC_COLORS = np.array([
    [0, 0, 0],        # 00 Black
    [255, 0, 0],      # 01 Red
    [0, 255, 0],      # 10 Green
    [255, 255, 255],  # 11 White
], dtype=np.uint8)


@dataclass(frozen=True)
class ModeConfig:
    mode_id: int
    name: str
    grid_w: int
    grid_h: int
    bits_per_cell: int
    num_colors: int
    has_local_anchors: bool
    has_notches: bool
    default_fps: int
    block_size: int


MODES: Dict[int, ModeConfig] = {
    MODE_BALANCED: ModeConfig(
        mode_id=MODE_BALANCED,
        name="Balanced (8-Color)",
        grid_w=96,
        grid_h=54,
        bits_per_cell=3,
        num_colors=8,
        has_local_anchors=False,
        has_notches=False,
        default_fps=15,
        block_size=1400,
    ),
    MODE_FAST: ModeConfig(
        mode_id=MODE_FAST,
        name="Fast (16-Color + Anchors)",
        grid_w=160,
        grid_h=90,
        bits_per_cell=4,
        num_colors=16,
        has_local_anchors=True,
        has_notches=False,
        default_fps=30,
        block_size=5300,
    ),
    MODE_ULTRA: ModeConfig(
        mode_id=MODE_ULTRA,
        name="Ultra (8-Color + Notches)",
        grid_w=160,
        grid_h=90,
        bits_per_cell=5,
        num_colors=8,
        has_local_anchors=False,
        has_notches=True,
        default_fps=30,
        block_size=6800,
    ),
}


# =============================================================================
# 2. Deterministic PRNG (Mulberry32) & CRC-16/CCITT-FALSE
# =============================================================================

class Mulberry32:
    """32-bit PRNG producing identical sequences in Python and JavaScript."""

    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFF

    def next_u32(self) -> int:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t = (t ^ (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF))) & 0xFFFFFFFF
        return (t ^ (t >> 14)) & 0xFFFFFFFF

    def next_float(self) -> float:
        return self.next_u32() / 4294967296.0


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= (b << 8)
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


# =============================================================================
# 3. GF(2^8) Reed-Solomon Codec (poly = 0x11D, fcr = 0)
# =============================================================================

_GF_EXP = [0] * 512
_GF_LOG = [0] * 256


def _init_gf():
    x = 1
    for i in range(255):
        _GF_EXP[i] = x
        _GF_LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        _GF_EXP[i] = _GF_EXP[i - 255]


_init_gf()


def _gf_mul(x: int, y: int) -> int:
    if x == 0 or y == 0:
        return 0
    return _GF_EXP[_GF_LOG[x] + _GF_LOG[y]]


def _gf_div(x: int, y: int) -> int:
    if y == 0:
        raise ZeroDivisionError()
    if x == 0:
        return 0
    return _GF_EXP[(_GF_LOG[x] + 255 - _GF_LOG[y]) % 255]


def _gf_poly_mul(p: List[int], q: List[int]) -> List[int]:
    r = [0] * (len(p) + len(q) - 1)
    for j, qj in enumerate(q):
        if qj == 0:
            continue
        for i, pi in enumerate(p):
            if pi != 0:
                r[i + j] ^= _GF_EXP[_GF_LOG[pi] + _GF_LOG[qj]]
    return r


def _gf_poly_eval(poly: List[int], x: int) -> int:
    y = poly[0]
    for c in poly[1:]:
        y = _gf_mul(y, x) ^ c
    return y


_RS_GEN_CACHE: Dict[int, List[int]] = {}


def _rs_generator_poly(nsym: int) -> List[int]:
    if nsym not in _RS_GEN_CACHE:
        g = [1]
        for i in range(nsym):
            g = _gf_poly_mul(g, [1, _GF_EXP[i]])
        _RS_GEN_CACHE[nsym] = g
    return _RS_GEN_CACHE[nsym]


def rs_encode_block(data: bytes, nsym: int) -> bytes:
    gen = _rs_generator_poly(nsym)
    msg_out = bytearray(data) + bytearray(nsym)
    gen_tail = gen[1:]
    for i in range(len(data)):
        coef = msg_out[i]
        if coef != 0:
            log_c = _GF_LOG[coef]
            for j in range(nsym):
                g = gen_tail[j]
                if g != 0:
                    msg_out[i + 1 + j] ^= _GF_EXP[log_c + _GF_LOG[g]]
    msg_out[:len(data)] = data
    return bytes(msg_out)


def rs_decode_block(msg_in: bytes, nsym: int) -> Optional[bytes]:
    msg = bytearray(msg_in)
    # 1. Compute syndromes
    synd = [0] * nsym
    has_err = False
    for i in range(nsym):
        s = _gf_poly_eval(msg, _GF_EXP[i])
        synd[i] = s
        if s != 0:
            has_err = True
    if not has_err:
        return bytes(msg[:-nsym])

    # 2. Berlekamp-Massey for error locator polynomial
    err_loc = [1]
    old_loc = [1]
    for i in range(nsym):
        delta = synd[i]
        for j in range(1, len(err_loc)):
            delta ^= _gf_mul(err_loc[len(err_loc) - 1 - j], synd[i - j])
        old_loc.append(0)
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = [_gf_mul(c, delta) for c in old_loc]
                inv_d = _gf_div(1, delta)
                old_loc = [_gf_mul(c, inv_d) for c in err_loc]
                err_loc = new_loc
            # err_loc = err_loc + delta * old_loc
            if len(old_loc) > len(err_loc):
                err_loc = [0] * (len(old_loc) - len(err_loc)) + err_loc
            off = len(err_loc) - len(old_loc)
            for j in range(len(old_loc)):
                err_loc[off + j] ^= _gf_mul(old_loc[j], delta)

    # Strip leading zeros
    while len(err_loc) > 1 and err_loc[0] == 0:
        err_loc.pop(0)
    errs = len(err_loc) - 1
    if errs * 2 > nsym:
        return None

    # 3. Chien search for error positions
    err_pos = []
    n = len(msg)
    for i in range(n):
        if _gf_poly_eval(err_loc, _GF_EXP[i]) == 0:
            err_pos.append(n - 1 - i)
    if len(err_pos) != errs:
        return None

    # 4. Forney algorithm for error magnitudes
    # err_eval = (synd_rev * err_loc) mod x^nsym
    synd_rev = synd[::-1]
    err_eval = _gf_poly_mul(synd_rev, err_loc)
    err_eval = err_eval[len(err_eval) - nsym:]

    # Formal derivative of err_loc (in GF(2^8), even-degree terms vanish)
    X = [_GF_EXP[n - 1 - p] for p in err_pos]
    for i, pos in enumerate(err_pos):
        Xi = X[i]
        Xi_inv = _gf_div(1, Xi)
        # Derivative denominator: product_{j!=i} (1 - Xj * Xi_inv)
        denom = 1
        for j in range(errs):
            if j != i:
                denom = _gf_mul(denom, 1 ^ _gf_mul(X[j], Xi_inv))
        if denom == 0:
            return None
        num = _gf_poly_eval(err_eval, Xi_inv)
        # Since fcr = 0, magnitude = Xi * num / denom
        mag = _gf_mul(Xi, _gf_div(num, denom))
        msg[pos] ^= mag

    # 5. Re-verify syndromes
    for i in range(nsym):
        if _gf_poly_eval(msg, _GF_EXP[i]) != 0:
            return None
    return bytes(msg[:-nsym])


def rs_encode_stream(data: bytes) -> bytes:
    """Encode arbitrary-length body bytes into RS(255, 205) codewords (last may be shortened)."""
    out = bytearray()
    for i in range(0, len(data), RS_BODY_K):
        chunk = data[i:i + RS_BODY_K]
        out.extend(rs_encode_block(chunk, RS_BODY_NSYM))
    return bytes(out)


def rs_decode_stream(encoded: bytes, expected_data_len: int) -> Optional[bytes]:
    out = bytearray()
    pos = 0
    rem = expected_data_len
    while rem > 0:
        dlen = min(RS_BODY_K, rem)
        blen = dlen + RS_BODY_NSYM
        if pos + blen > len(encoded):
            return None
        dec = rs_decode_block(encoded[pos:pos + blen], RS_BODY_NSYM)
        if dec is None:
            return None
        out.extend(dec)
        pos += blen
        rem -= dlen
    return bytes(out)


# =============================================================================
# 4. CF1 Container & Smart Image Optimizer
# =============================================================================

def optimize_image_bytes(
    img: Image.Image,
    profile: str = "auto",
    max_width: int = 1440,
) -> Tuple[bytes, str]:
    """
    Shrinks a screenshot while preserving crisp Korean Gothic text & 1px lines.
    profile: 'auto' | 'color' | 'bw' | 'lossless'
    Returns (png_bytes, profile_used).
    """
    work = img.convert("RGB")
    if profile != "lossless" and work.width > max_width:
        new_h = max(1, int(round(work.height * (max_width / work.width))))
        work = work.resize((max_width, new_h), Image.Resampling.LANCZOS)

    chosen = profile
    if profile == "auto":
        arr = np.asarray(work, dtype=np.int16)
        # Estimate chroma saturation: max(R,G,B) - min(R,G,B)
        sat = arr.max(axis=2) - arr.min(axis=2)
        color_ratio = float(np.mean(sat > 24))
        chosen = "bw" if color_ratio < 0.03 else "color"

    buf = io.BytesIO()
    if chosen == "lossless":
        work.save(buf, format="PNG", optimize=True)
    elif chosen == "bw":
        gray = work.convert("L").quantize(colors=16, method=Image.Quantize.FASTOCTREE)
        gray.save(buf, format="PNG", optimize=True)
    else:
        pal = work.quantize(colors=128, method=Image.Quantize.FASTOCTREE)
        pal.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), chosen


def pack_cf1(files: List[Tuple[str, bytes]]) -> bytes:
    """Pack one or more (filename, bytes) pairs into CF1 container."""
    body = bytearray()
    for fname, fbytes in files:
        name_b = fname.encode("utf-8")[:255]
        body.append(len(name_b))
        body.extend(name_b)
        body.extend(struct.pack(">I", len(fbytes)))
        body.extend(fbytes)
    digest = hashlib.sha256(body).digest()
    header = struct.pack(">2sBBI", b"CF", 1, len(files), len(body)) + digest
    return header + bytes(body)


def unpack_cf1(blob: bytes) -> List[Tuple[str, bytes]]:
    if len(blob) < 40:
        raise ValueError("CF1 blob too short")
    magic, ver, count, body_len = struct.unpack(">2sBBI", blob[:8])
    if magic != b"CF" or ver != 1:
        raise ValueError(f"Invalid CF1 header: {magic!r} v{ver}")
    expected_sha = blob[8:40]
    body = blob[40:40 + body_len]
    if len(body) != body_len:
        raise ValueError("CF1 truncated body")
    if hashlib.sha256(body).digest() != expected_sha:
        raise ValueError("CF1 SHA-256 mismatch")

    files = []
    pos = 0
    for _ in range(count):
        nlen = body[pos]
        pos += 1
        fname = body[pos:pos + nlen].decode("utf-8")
        pos += nlen
        flen = struct.unpack(">I", body[pos:pos + 4])[0]
        pos += 4
        fbytes = body[pos:pos + flen]
        pos += flen
        files.append((fname, fbytes))
    return files


# =============================================================================
# 5. Systematic LT Fountain Code (Shared Deterministic Degree Sampler)
# =============================================================================

def lt_droplet_indices(seed: int, k: int) -> List[int]:
    """Return sorted unique source-block indices XORed into droplet `seed`."""
    if k <= 1:
        return [0]
    if seed < k:
        # Systematic first pass: exact source blocks 0..K-1
        return [seed]

    rng = Mulberry32(((seed * 2654435761) ^ 0x9E3779B9) & 0xFFFFFFFF)
    # Lightweight Robust-Soliton-like degree distribution (identical in JS)
    u = rng.next_float()
    if u < 0.08:
        deg = 1
    elif u < 0.56:
        deg = 2
    elif u < 0.76:
        deg = 3
    elif u < 0.88:
        deg = 4
    elif u < 0.94:
        deg = min(k, 8)
    else:
        deg = min(k, max(2, int(round(math.sqrt(k)))))
    deg = min(deg, k)

    chosen = set()
    while len(chosen) < deg:
        chosen.add(rng.next_u32() % k)
    return sorted(chosen)


class FountainEncoder:
    def __init__(self, payload: bytes, block_size: int):
        self.total_bytes = len(payload)
        self.block_size = block_size
        self.k = max(1, (len(payload) + block_size - 1) // block_size)
        padded_len = self.k * block_size
        padded = payload + bytes(padded_len - len(payload))
        self.blocks = [
            np.frombuffer(padded[i * block_size:(i + 1) * block_size], dtype=np.uint8)
            for i in range(self.k)
        ]

    def get_droplet(self, seed: int) -> bytes:
        idxs = lt_droplet_indices(seed, self.k)
        acc = self.blocks[idxs[0]].copy()
        for idx in idxs[1:]:
            np.bitwise_xor(acc, self.blocks[idx], out=acc)
        return acc.tobytes()


class FountainDecoder:
    def __init__(self, k: int, total_bytes: int, block_size: int):
        self.k = k
        self.total_bytes = total_bytes
        self.block_size = block_size
        self.solved: Dict[int, np.ndarray] = {}
        self.pending: List[Tuple[set, np.ndarray]] = []
        self.seen_seeds: set = set()

    @property
    def progress(self) -> float:
        return len(self.solved) / max(1, self.k)

    @property
    def is_complete(self) -> bool:
        return len(self.solved) == self.k

    def add_droplet(self, seed: int, data: bytes) -> bool:
        if self.is_complete or seed in self.seen_seeds:
            return self.is_complete
        self.seen_seeds.add(seed)
        idxs = set(lt_droplet_indices(seed, self.k))
        vec = np.frombuffer(data, dtype=np.uint8).copy()

        # Substitute already solved blocks
        for s_idx in list(idxs):
            if s_idx in self.solved:
                np.bitwise_xor(vec, self.solved[s_idx], out=vec)
                idxs.remove(s_idx)

        if not idxs:
            return self.is_complete

        if len(idxs) == 1:
            self._solve_block(next(iter(idxs)), vec)
        else:
            self.pending.append((idxs, vec))
        return self.is_complete

    def _solve_block(self, idx: int, vec: np.ndarray):
        queue = [(idx, vec)]
        while queue:
            cur_i, cur_v = queue.pop()
            if cur_i in self.solved:
                continue
            self.solved[cur_i] = cur_v
            next_pending = []
            for p_idxs, p_vec in self.pending:
                if cur_i in p_idxs:
                    np.bitwise_xor(p_vec, cur_v, out=p_vec)
                    p_idxs.remove(cur_i)
                if len(p_idxs) == 1:
                    queue.append((next(iter(p_idxs)), p_vec))
                elif len(p_idxs) > 1:
                    next_pending.append((p_idxs, p_vec))
            self.pending = next_pending

    def reconstruct(self) -> Optional[bytes]:
        if not self.is_complete:
            return None
        out = bytearray()
        for i in range(self.k):
            out.extend(self.solved[i].tobytes())
        return bytes(out[:self.total_bytes])


# =============================================================================
# 6. Frame Layout, Interleaving & Rendering
# =============================================================================

_LAYOUT_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def get_mode_layout(mode_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (data_xs, data_ys, byte_perm) for the given mode.
    Cell occupancy excludes fiducials, S1/S2, global calibration strip,
    border timing strips, and (in Fast mode) local 4x4 anchors.
    """
    if mode_id in _LAYOUT_CACHE:
        return _LAYOUT_CACHE[mode_id]

    cfg = MODES[mode_id]
    W, H = cfg.grid_w, cfg.grid_h
    reserved = np.zeros((H, W), dtype=bool)

    # 4 corner fiducials (6x6)
    reserved[0:6, 0:6] = True
    reserved[0:6, W - 6:W] = True
    reserved[H - 6:H, 0:6] = True
    reserved[H - 6:H, W - 6:W] = True

    # S1 (top-left) and S2 (bottom-right) 2x2 sync blocks
    reserved[0:2, 6:8] = True
    reserved[H - 2:H, W - 8:W - 6] = True

    # Global calibration strip: 2x2 per color along top border starting at x=8
    cal_end_x = 8 + 2 * cfg.num_colors
    reserved[0:2, 8:cal_end_x] = True

    # Border timing strips (1 cell thick along outer perimeter)
    reserved[0, :] = True
    reserved[H - 1, :] = True
    reserved[:, 0] = True
    reserved[:, W - 1] = True

    # Local 4x4 anchors (Fast mode only)
    if cfg.has_local_anchors:
        for ay in FAST_ANCHOR_YS:
            for ax in FAST_ANCHOR_XS:
                reserved[ay:ay + 4, ax:ax + 4] = True

    ys, xs = np.where(~reserved)
    total_raw_bytes = (len(xs) * cfg.bits_per_cell) // 8

    # Deterministic Fisher-Yates byte interleaver (identical in JS)
    perm = list(range(total_raw_bytes))
    rng = Mulberry32(0xCF012026 ^ mode_id)
    for i in range(total_raw_bytes - 1, 0, -1):
        j = rng.next_u32() % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]

    res = (xs.astype(np.int32), ys.astype(np.int32), np.array(perm, dtype=np.int32))
    _LAYOUT_CACHE[mode_id] = res
    return res


def _draw_fiducial(grid: np.ndarray, x0: int, y0: int, inverted_center: bool):
    # 6x6 concentric: outer W, ring B, inner 2x2 (W for TL, B for others)
    grid[y0:y0 + 6, x0:x0 + 6] = 255
    grid[y0 + 1:y0 + 5, x0 + 1:x0 + 5] = 0
    if inverted_center:
        grid[y0 + 2:y0 + 4, x0 + 2:x0 + 4] = 255
    else:
        grid[y0 + 2:y0 + 4, x0 + 2:x0 + 4] = 0


def encode_frame_bytes(
    mode_id: int,
    session_id: int,
    total_blocks: int,
    droplet_seed: int,
    total_bytes: int,
    droplet_data: bytes,
) -> bytes:
    cfg = MODES[mode_id]
    _, _, perm = get_mode_layout(mode_id)
    raw_cap = len(perm)

    # 16-byte header + CRC-16 -> 32-byte RS(32,16)
    hdr_core = struct.pack(
        ">BBHHHIH",
        0xCF,
        mode_id,
        session_id & 0xFFFF,
        total_blocks & 0xFFFF,
        droplet_seed & 0xFFFF,
        total_bytes & 0xFFFFFFFF,
        0,
    )
    hdr_16 = hdr_core + struct.pack(">H", crc16_ccitt(hdr_core))
    hdr_rs = rs_encode_block(hdr_16, RS_HDR_NSYM)

    # RS(255, 205) body
    body_rs = rs_encode_stream(droplet_data)
    frame_plain = hdr_rs + body_rs
    if len(frame_plain) > raw_cap:
        raise ValueError(f"Encoded frame ({len(frame_plain)}B) exceeds capacity ({raw_cap}B)")
    if len(frame_plain) < raw_cap:
        frame_plain = frame_plain + bytes(raw_cap - len(frame_plain))

    # Spatial interleaving
    plain_arr = np.frombuffer(frame_plain, dtype=np.uint8)
    interleaved = np.empty(raw_cap, dtype=np.uint8)
    interleaved[perm] = plain_arr
    return interleaved.tobytes()


def decode_frame_bytes(mode_id: int, interleaved_bytes: bytes) -> Optional[dict]:
    cfg = MODES[mode_id]
    _, _, perm = get_mode_layout(mode_id)
    raw_cap = len(perm)
    if len(interleaved_bytes) < raw_cap:
        return None

    arr = np.frombuffer(interleaved_bytes[:raw_cap], dtype=np.uint8)
    plain = arr[perm].tobytes()

    hdr = rs_decode_block(plain[:RS_HDR_TOTAL], RS_HDR_NSYM)
    if hdr is None:
        return None
    magic, m_id, session_id, total_blocks, droplet_seed, total_bytes, _rsv, crc_rx = struct.unpack(
        ">BBHHHIHH", hdr
    )
    if magic != 0xCF or m_id != mode_id:
        return None
    if crc16_ccitt(hdr[:14]) != crc_rx:
        return None

    body = rs_decode_stream(plain[RS_HDR_TOTAL:], cfg.block_size)
    if body is None:
        return None

    return {
        "mode_id": m_id,
        "session_id": session_id,
        "total_blocks": total_blocks,
        "droplet_seed": droplet_seed,
        "total_bytes": total_bytes,
        "droplet_data": body,
    }


def _unpack_symbols(data_bytes: bytes, n_cells: int, bits_per_cell: int) -> np.ndarray:
    """Unpack MSB-first bitstream into n_cells integers of width bits_per_cell."""
    bits = np.unpackbits(np.frombuffer(data_bytes, dtype=np.uint8))
    needed = n_cells * bits_per_cell
    if len(bits) < needed:
        bits = np.pad(bits, (0, needed - len(bits)))
    bits = bits[:needed].reshape(n_cells, bits_per_cell)
    weights = (1 << np.arange(bits_per_cell - 1, -1, -1, dtype=np.uint8))
    return (bits * weights).sum(axis=1).astype(np.uint8)


def _pack_symbols(symbols: np.ndarray, bits_per_cell: int, out_bytes: int) -> bytes:
    """Pack n_cells integers of width bits_per_cell into MSB-first bytes."""
    shifts = np.arange(bits_per_cell - 1, -1, -1, dtype=np.uint8)
    bits = ((symbols[:, None] >> shifts[None, :]) & 1).reshape(-1)
    needed_bits = out_bytes * 8
    if len(bits) > needed_bits:
        bits = bits[:needed_bits]
    elif len(bits) < needed_bits:
        bits = np.pad(bits, (0, needed_bits - len(bits)))
    return np.packbits(bits).tobytes()


def render_frame_rgb(
    mode_id: int,
    interleaved_bytes: bytes,
    sync_parity: int,
    cell_px: int = 10,
) -> np.ndarray:
    """
    Render a complete ChromaFrame image (including 2-cell dark quiet zone)
    as an RGB uint8 NumPy array of shape ((H + 4)*cell_px, (W + 4)*cell_px, 3).
    """
    cfg = MODES[mode_id]
    W, H = cfg.grid_w, cfg.grid_h
    xs, ys, _ = get_mode_layout(mode_id)
    palette = PALETTE_16 if cfg.num_colors == 16 else PALETTE_8

    # Base cell-level RGB grid
    cell_grid = np.zeros((H, W, 3), dtype=np.uint8)

    # 1. Border timing strips (alternating W/B)
    for x in range(W):
        c = 255 if (x & 1) == 0 else 0
        cell_grid[0, x] = c
        cell_grid[H - 1, x] = c
    for y in range(H):
        c = 255 if (y & 1) == 0 else 0
        cell_grid[y, 0] = c
        cell_grid[y, W - 1] = c

    # 2. Corner fiducials
    _draw_fiducial(cell_grid, 0, 0, inverted_center=True)
    _draw_fiducial(cell_grid, W - 6, 0, inverted_center=False)
    _draw_fiducial(cell_grid, 0, H - 6, inverted_center=False)
    _draw_fiducial(cell_grid, W - 6, H - 6, inverted_center=False)

    # 3. Rolling-shutter sync parity blocks S1 (TL) and S2 (BR)
    sc = SYNC_COLORS[sync_parity & 3]
    cell_grid[0:2, 6:8] = sc
    cell_grid[H - 2:H, W - 8:W - 6] = sc

    # 4. Global calibration strip
    for i in range(cfg.num_colors):
        x0 = 8 + i * 2
        cell_grid[0:2, x0:x0 + 2] = palette[i]

    # 5. Local 4x4 anchors (Fast mode)
    if cfg.has_local_anchors:
        anchor_4x4 = palette.reshape(4, 4, 3)
        for ay in FAST_ANCHOR_YS:
            for ax in FAST_ANCHOR_XS:
                cell_grid[ay:ay + 4, ax:ax + 4] = anchor_4x4

    # 6. Payload cells
    symbols = _unpack_symbols(interleaved_bytes, len(xs), cfg.bits_per_cell)
    if cfg.has_notches:
        color_idx = symbols >> 2
        notch_idx = symbols & 3
        cell_grid[ys, xs] = palette[color_idx]
    else:
        cell_grid[ys, xs] = palette[symbols]
        notch_idx = None

    # Upscale cell grid to pixel image with 2-cell black quiet zone
    full_h = (H + 2 * QUIET_ZONE) * cell_px
    full_w = (W + 2 * QUIET_ZONE) * cell_px
    img = np.zeros((full_h, full_w, 3), dtype=np.uint8)
    y_off = QUIET_ZONE * cell_px
    x_off = QUIET_ZONE * cell_px
    upscaled = np.repeat(np.repeat(cell_grid, cell_px, axis=0), cell_px, axis=1)

    # 7. Draw Ultra-mode inner notches at pixel level
    if cfg.has_notches and notch_idx is not None:
        # Notch size (~40% of cell_px)
        ns = max(2, int(round(cell_px * 0.42)))
        c0 = (cell_px - ns) // 2
        # For dark base colors (color_idx < 4: K, B, M, R -> Y <= 105), notch is white;
        # for bright base colors (color_idx >= 4: W, Y, G, C -> Y >= 150), notch is black.
        # Guarantees >= 150 luminance contrast on every single color!
        use_white_notch = (symbols >> 2) < 4
        for code in (1, 2, 3):
            mask = notch_idx == code
            if not np.any(mask):
                continue
            mxs = xs[mask] * cell_px
            mys = ys[mask] * cell_px
            mw = use_white_notch[mask]
            if code == 1:  # Top-Left notch (inset by 1px so outer border stays clean)
                dy0, dx0 = 1, 1
            elif code == 2:  # Bottom-Right notch
                dy0, dx0 = cell_px - 1 - ns, cell_px - 1 - ns
            else:  # Center dot
                dy0, dx0 = c0, c0
            for px, py, wn in zip(mxs, mys, mw):
                val = 255 if wn else 0
                upscaled[py + dy0:py + dy0 + ns, px + dx0:px + dx0 + ns] = val

    img[y_off:y_off + H * cell_px, x_off:x_off + W * cell_px] = upscaled
    return img


# =============================================================================
# 7. Reference Software Decoder (for Verification & Loopback Testing)
# =============================================================================

def _rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    rgb_f = rgb.astype(np.float32)
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.stack([y, cb, cr], axis=-1)


def decode_frame_rgb(
    img: np.ndarray,
    mode_id: int,
    cell_px: int = 10,
) -> Optional[dict]:
    """
    Decodes an aligned ChromaFrame RGB image (with quiet zone) back into a droplet dict.
    Performs S1/S2 tear check, per-frame global/local color calibration, and notch detection.
    """
    cfg = MODES[mode_id]
    W, H = cfg.grid_w, cfg.grid_h
    xs, ys, perm = get_mode_layout(mode_id)

    y_off = QUIET_ZONE * cell_px
    x_off = QUIET_ZONE * cell_px
    active = img[y_off:y_off + H * cell_px, x_off:x_off + W * cell_px]
    if active.shape[0] != H * cell_px or active.shape[1] != W * cell_px:
        return None

    # Sample cell centers (average inner 50% of each cell)
    m = max(1, cell_px // 4)
    cells = active.reshape(H, cell_px, W, cell_px, 3)
    cell_rgb = cells[:, m:cell_px - m, :, m:cell_px - m, :].mean(axis=(1, 3))
    cell_ycc = _rgb_to_ycbcr(cell_rgb)

    # 1. Rolling-shutter tear check (S1 vs S2)
    sync_ref = _rgb_to_ycbcr(SYNC_COLORS)
    s1_mean = cell_ycc[0:2, 6:8].mean(axis=(0, 1))
    s2_mean = cell_ycc[H - 2:H, W - 8:W - 6].mean(axis=(0, 1))
    s1_code = int(np.argmin(np.sum((sync_ref - s1_mean) ** 2, axis=1)))
    s2_code = int(np.argmin(np.sum((sync_ref - s2_mean) ** 2, axis=1)))
    if s1_code != s2_code:
        return None  # Torn frame rejected

    # 2. Sample Global Color Calibration Strip
    global_ref = np.zeros((cfg.num_colors, 3), dtype=np.float32)
    for i in range(cfg.num_colors):
        x0 = 8 + i * 2
        global_ref[i] = cell_ycc[0:2, x0:x0 + 2].mean(axis=(0, 1))

    # 3. Classify Payload Cells
    if cfg.has_local_anchors:
        # Sample 6x3 local anchor palettes and match each cell to its nearest anchor
        ax_arr = np.array(FAST_ANCHOR_XS, dtype=np.float32) + 1.5
        ay_arr = np.array(FAST_ANCHOR_YS, dtype=np.float32) + 1.5
        local_refs = np.zeros((len(FAST_ANCHOR_YS), len(FAST_ANCHOR_XS), 16, 3), dtype=np.float32)
        for iy, ay in enumerate(FAST_ANCHOR_YS):
            for ix, ax in enumerate(FAST_ANCHOR_XS):
                local_refs[iy, ix] = cell_ycc[ay:ay + 4, ax:ax + 4].reshape(16, 3)

        nearest_ix = np.argmin(np.abs(xs[:, None] - ax_arr[None, :]), axis=1)
        nearest_iy = np.argmin(np.abs(ys[:, None] - ay_arr[None, :]), axis=1)
        cell_refs = local_refs[nearest_iy, nearest_ix]  # (N, 16, 3)
        payload_ycc = cell_ycc[ys, xs][:, None, :]      # (N, 1, 3)
        dists = np.sum((cell_refs - payload_ycc) ** 2, axis=2)
        symbols = np.argmin(dists, axis=1).astype(np.uint8)
    elif cfg.has_notches:
        # In Ultra mode, sample outer ring pixels for color, and 3 inner zones for notch
        ns = max(2, int(round(cell_px * 0.42)))
        c0 = (cell_px - ns) // 2
        # Base color from the top-right + bottom-left clean corners (never notched)
        tr_rgb = cells[:, 1:1 + ns, :, cell_px - 1 - ns:cell_px - 1, :].mean(axis=(1, 3))
        bl_rgb = cells[:, cell_px - 1 - ns:cell_px - 1, :, 1:1 + ns, :].mean(axis=(1, 3))
        base_ycc = _rgb_to_ycbcr(0.5 * (tr_rgb + bl_rgb))[ys, xs]
        dists = np.sum((global_ref[None, :, :] - base_ycc[:, None, :]) ** 2, axis=2)
        color_idx = np.argmin(dists, axis=1).astype(np.uint8)

        # Luminance of clean base vs TL, BR, Center zones
        luma = (
            0.299 * cells[..., 0].astype(np.float32)
            + 0.587 * cells[..., 1].astype(np.float32)
            + 0.114 * cells[..., 2].astype(np.float32)
        )
        base_l = 0.5 * (
            luma[:, 1:1 + ns, :, cell_px - 1 - ns:cell_px - 1].mean(axis=(1, 3))
            + luma[:, cell_px - 1 - ns:cell_px - 1, :, 1:1 + ns].mean(axis=(1, 3))
        )[ys, xs]
        tl_l = luma[:, 1:1 + ns, :, 1:1 + ns].mean(axis=(1, 3))[ys, xs]
        br_l = luma[:, cell_px - 1 - ns:cell_px - 1, :, cell_px - 1 - ns:cell_px - 1].mean(axis=(1, 3))[ys, xs]
        ct_l = luma[:, c0:c0 + ns, :, c0:c0 + ns].mean(axis=(1, 3))[ys, xs]

        d_tl = np.abs(base_l - tl_l)
        d_br = np.abs(base_l - br_l)
        d_ct = np.abs(base_l - ct_l)
        diffs = np.stack([d_tl, d_br, d_ct], axis=1)
        max_d = diffs.max(axis=1)
        best_z = np.argmax(diffs, axis=1) + 1  # 1=TL, 2=BR, 3=Center
        notch_idx = np.where(max_d > 32.0, best_z, 0).astype(np.uint8)
        symbols = ((color_idx << 2) | notch_idx).astype(np.uint8)
    else:
        payload_ycc = cell_ycc[ys, xs]
        dists = np.sum((global_ref[None, :, :] - payload_ycc[:, None, :]) ** 2, axis=2)
        symbols = np.argmin(dists, axis=1).astype(np.uint8)

    interleaved = _pack_symbols(symbols, cfg.bits_per_cell, len(perm))
    return decode_frame_bytes(mode_id, interleaved)
