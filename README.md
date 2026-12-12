# ChromaFrame v1.0 — Phase 1 Prototype

Proprietary `16:9` widescreen animated optical barcode prototype for offline PC-to-phone image transfer.

## Files
* `chromaframe_core.py` — Core Python + NumPy engine (`CF1` container, smart PNG-8/Grayscale shrinker, `RS(32,16)` + `RS(255,205)` over $GF(2^8)$, systematic LT fountain code, Balanced/Fast/Ultra renderers & software decoder).
* `pc_player.py` — Windows desktop fullscreen optical transmitter (`tkinter` + `Pillow`).
* `pwa/` — Zero-install offline mobile receiver (`index.html`, `chromaframe_core.js`, `manifest.json`, `sw.js`).
* `test_roundtrip.py` — End-to-end verification suite simulating warm color cast, sensor noise, rolling-shutter torn frames, and 30% random frame drops.

## Quick Start

### 1. Run the PC Transmitter
```powershell
python pc_player.py --demo
# Or pass any screenshot:
python pc_player.py "C:\path\to\screenshot.png"
```
**Hotkeys:**
* `1` / `2` / `3` — Switch between **Balanced** (8-Color), **Fast** (16-Color + local anchors), and **Ultra** (8-Color + 4 notches)
* `L` — Toggle Lossless vs. Auto PNG-8 / Grayscale shrink
* `F` — Fullscreen
* `Space` — Pause / Resume
* `O` — Open another image
* `Esc` — Quit

### 2. Run the Offline Mobile Receiver (PWA)
Mobile browsers require **HTTPS** (or `localhost`) to access the rear camera via `getUserMedia`.
* Host the `pwa/` folder on any static HTTPS host (e.g., GitHub Pages, Cloudflare Pages, or a local self-signed HTTPS server), open it **once** in Chrome (Android) or Safari (iOS), and tap **Add to Home Screen**.
* Once installed, the Service Worker caches all files so it works **100% offline in Airplane Mode**.
* Point the phone camera in landscape at the PC screen, align the 4 corner targets inside the guide frame, and tap **Share to Knox Teams** (or **Save PNG**) when the scan finishes.

### 3. Run Automated Verification
```powershell
python test_roundtrip.py
```
