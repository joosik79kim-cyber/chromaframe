"""
ChromaFrame v1.0 — End-to-End Round-Trip Verification Suite

Tests all 3 modes (Balanced, Fast, Ultra) through the full pixel pipeline:
  Image -> Smart PNG-8 Shrink -> CF1 -> LT Fountain -> RS(32,16)+RS(255,205)
  -> RGB Frame Render -> Simulated Camera Impairments (Warm Color Cast, Noise,
     Rolling-Shutter Tear, 30% Random Frame Drops) -> RGB Decode -> CF1 Unpack
  -> Bit-Exact SHA-256 Verification
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

from chromaframe_core import (
    MODES,
    MODE_BALANCED,
    MODE_FAST,
    MODE_ULTRA,
    FountainDecoder,
    FountainEncoder,
    decode_frame_rgb,
    encode_frame_bytes,
    optimize_image_bytes,
    pack_cf1,
    render_frame_rgb,
    unpack_cf1,
)
from pc_player import generate_demo_news_image


def simulate_camera_impairment(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply warm Night-Light color cast + subtle brightness shift + camera sensor noise."""
    f = rgb.astype(np.float32)
    # Warm color cast (e.g., Windows Night Light + phone AWB shift)
    f[..., 0] = f[..., 0] * 1.06 + 8.0
    f[..., 1] = f[..., 1] * 0.96 + 6.0
    f[..., 2] = f[..., 2] * 0.82 + 10.0
    # Gaussian camera noise
    f += rng.normal(0.0, 6.0, size=f.shape).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8)


def run_mode_test(mode_id: int, png_bytes: bytes):
    cfg = MODES[mode_id]
    rng = np.random.default_rng(1000 + mode_id)
    cf1 = pack_cf1([("demo_news_capture.png", png_bytes)])
    fountain_enc = FountainEncoder(cf1, cfg.block_size)
    session_id = 4200 + mode_id
    cell_px = 10

    fountain_dec = None
    torn_rejected = 0
    dropped = 0
    decoded_ok = 0
    seed = 0
    prev_rgb = None
    t0 = time.perf_counter()

    while True:
        droplet = fountain_enc.get_droplet(seed)
        interleaved = encode_frame_bytes(
            mode_id, session_id, fountain_enc.k, seed, fountain_enc.total_bytes, droplet
        )
        rgb = render_frame_rgb(mode_id, interleaved, sync_parity=seed & 3, cell_px=cell_px)

        # Inject a rolling-shutter torn frame every 5th frame
        if prev_rgb is not None and seed % 5 == 0:
            torn = rgb.copy()
            mid = torn.shape[0] // 2
            torn[:mid] = prev_rgb[:mid]
            res_torn = decode_frame_rgb(torn, mode_id, cell_px=cell_px)
            assert res_torn is None, f"[{cfg.name}] Torn frame was NOT rejected!"
            torn_rejected += 1

        prev_rgb = rgb

        # Simulate 30% random hand-shake dropped frames
        if rng.random() < 0.30:
            dropped += 1
            seed += 1
            continue

        # Simulate camera color cast + noise
        noisy = simulate_camera_impairment(rgb, rng)
        res = decode_frame_rgb(noisy, mode_id, cell_px=cell_px)
        assert res is not None, f"[{cfg.name}] Clean noisy frame failed to decode at seed={seed}!"

        if fountain_dec is None:
            fountain_dec = FountainDecoder(res["total_blocks"], res["total_bytes"], cfg.block_size)
        decoded_ok += 1
        if fountain_dec.add_droplet(res["droplet_seed"], res["droplet_data"]):
            break
        seed += 1
        assert seed < fountain_enc.k * 4 + 30, f"[{cfg.name}] Failed to converge!"

    elapsed = time.perf_counter() - t0
    recovered_cf1 = fountain_dec.reconstruct()
    files = unpack_cf1(recovered_cf1)
    assert len(files) == 1
    fname, rec_bytes = files[0]
    assert fname == "demo_news_capture.png"
    assert hashlib.sha256(rec_bytes).digest() == hashlib.sha256(png_bytes).digest()

    overhead_pct = (decoded_ok / fountain_enc.k - 1.0) * 100.0
    print(
        f"[PASS] Mode {mode_id} ({cfg.name}): "
        f"K={fountain_enc.k} blocks, decoded={decoded_ok} (+{overhead_pct:.1f}% fountain), "
        f"dropped={dropped}, torn_rejected={torn_rejected}, SHA-256 EXACT MATCH ({elapsed:.2f}s sim)"
    )


def main():
    img = generate_demo_news_image()
    raw_bytes, _ = optimize_image_bytes(img, profile="lossless")
    opt_bytes, prof = optimize_image_bytes(img, profile="auto")
    print(
        f"Demo news image: lossless={len(raw_bytes)/1024:.1f} KB -> "
        f"optimized={len(opt_bytes)/1024:.1f} KB (profile={prof})"
    )

    for m in (MODE_BALANCED, MODE_FAST, MODE_ULTRA):
        run_mode_test(m, opt_bytes)

    print("\nAll 3 proprietary ChromaFrame modes passed bit-exact round-trip verification!")


if __name__ == "__main__":
    main()
