"""
ChromaFrame v1.0 (Phase 2) — Layman-Friendly News Capture, Korean OCR & Optical Transmitter

Zero command-line needed: double-click Start_ChromaFrame.bat.
Features:
  - 1-click Snip & Send (Barcode) or Text-Only Snip (DPI-aware mss drag-select overlay)
  - 1-click Paste Screenshot (Win+Shift+S -> Ctrl+V) or Open Image
  - Automatic offline Korean Header OCR (RapidOCR) -> extracts [네이버/비네이버] 매체명 / 기사 제목
  - Auto-copies formatted report line to Windows clipboard for direct Ctrl+V into Knox Teams PC
  - 1-click [네이버] / [비네이버] toggle + editable report bar
  - Clickable Speed Modes (Safe / Fast / Ultra), Auto-Shrink toggle, Pause, Fullscreen
"""

from __future__ import annotations

import argparse
import ctypes
import os
import random
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import List, Optional

from PIL import Image, ImageDraw, ImageGrab, ImageTk

from chromaframe_core import (
    MODES,
    MODE_BALANCED,
    MODE_FAST,
    MODE_ULTRA,
    FountainEncoder,
    encode_frame_bytes,
    optimize_image_bytes,
    pack_cf1,
    render_frame_rgb,
)
from news_ocr import KoreanNewsOCR, NewsMetadata
from snip_overlay import launch_snip_overlay

# Enable Per-Monitor DPI awareness on Windows
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


def generate_demo_news_image() -> Image.Image:
    """Create a realistic synthetic news article + chart screenshot for testing."""
    w, h = 1100, 1400
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, w, 72], fill=(24, 38, 66))
    draw.text((28, 22), "CHROMAFRAME TEST NEWS  |  OPTICAL TRANSFER BENCHMARK", fill=(255, 255, 255))
    draw.text((36, 105), "[DEMO] High-Speed Widescreen Optical Barcode Prototype Test", fill=(15, 15, 15))
    draw.line([(36, 145), (w - 36, 145)], fill=(210, 210, 210), width=2)

    y = 170
    for i in range(18):
        draw.text(
            (36, y),
            f"Line {i+1:02d}: Fine 12px article text legibility check — 0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            fill=(30, 30, 30),
        )
        y += 26

    cx0, cy0, cx1, cy1 = 60, 680, w - 60, 1260
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(248, 250, 252), outline=(180, 190, 200), width=2)
    draw.text((cx0 + 20, cy0 + 18), "Throughput Comparison (KB/s) — Sharp 1px Chart Lines", fill=(20, 40, 80))

    bars = [
        ("QR (Static)", 25, (148, 163, 184)),
        ("Safe (8-Col)", 20, (59, 130, 246)),
        ("Fast (16-Col)", 120, (16, 185, 129)),
        ("Ultra (Notch)", 150, (239, 68, 68)),
    ]
    bx = cx0 + 90
    for label, val, col in bars:
        bh = int(val * 2.6)
        draw.rectangle([bx, cy1 - 70 - bh, bx + 130, cy1 - 70], fill=col, outline=(30, 30, 30))
        draw.text((bx + 10, cy1 - 55), f"{label} ({val})", fill=(20, 20, 20))
        bx += 210

    return img


class ChromaFramePlayer:
    def __init__(
        self,
        root: tk.Tk,
        initial_img: Optional[Image.Image] = None,
        initial_name: str = "screenshot.png",
        mode_id: int = MODE_FAST,
    ):
        self.root = root
        self.root.title("ChromaFrame — News Capture & Optical Sender")
        self.root.configure(bg="#090d16")
        self.root.geometry("1260x820")
        self.root.minsize(880, 560)

        self.ocr = KoreanNewsOCR()
        self.src_img: Optional[Image.Image] = initial_img
        self.filename: str = initial_name
        self.mode_id: int = mode_id
        self.auto_shrink: bool = True
        self.paused: bool = False
        self.fullscreen: bool = False
        self.text_only_view: bool = False

        # OCR metadata state
        self.is_naver: bool = False
        self.ocr_run_id: int = 0

        # Frame cache
        self.lock = threading.Lock()
        self.frames_pil: List[Image.Image] = []
        self.frames_tk: List[Optional[ImageTk.PhotoImage]] = []
        self.build_id = 0
        self.frame_idx = 0
        self.total_blocks = 0
        self.raw_png_size = 0
        self.opt_png_size = 0
        self.opt_profile = "auto"

        self._build_ui()

        # Optional keyboard shortcuts (every action also has a button)
        root.bind("<Control-v>", lambda e: self.paste_from_clipboard())
        root.bind("<Control-V>", lambda e: self.paste_from_clipboard())
        root.bind("<Escape>", lambda e: self._exit_fullscreen_or_quit())

        if self.src_img is not None:
            self._load_new_image(self.src_img, self.filename, text_only=False)
        else:
            self._show_welcome_view()

        self._tick()

    def _make_btn(self, parent, text, command, bg="#1e293b", fg="#f8fafc", padx=11, pady=6):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground="#334155",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=padx,
            pady=pady,
            cursor="hand2",
        )

    def _build_ui(self):
        # --- Top Toolbar ---
        self.toolbar = tk.Frame(self.root, bg="#0f172a", padx=12, pady=8)
        self.toolbar.pack(fill=tk.X, side=tk.TOP)

        left_grp = tk.Frame(self.toolbar, bg="#0f172a")
        left_grp.pack(side=tk.LEFT)
        self._make_btn(left_grp, "Snip & Send", lambda: self.snip_screen(text_only=False), bg="#10b981", fg="#042f2e").pack(side=tk.LEFT, padx=(0, 5))
        self._make_btn(left_grp, "Snip Text Only", lambda: self.snip_screen(text_only=True), bg="#0ea5e9", fg="#082f49").pack(side=tk.LEFT, padx=(0, 5))
        self._make_btn(left_grp, "Paste (Ctrl+V)", self.paste_from_clipboard).pack(side=tk.LEFT, padx=(0, 5))
        self._make_btn(left_grp, "Open...", self.open_file).pack(side=tk.LEFT, padx=(0, 12))

        mode_grp = tk.Frame(self.toolbar, bg="#0f172a")
        mode_grp.pack(side=tk.LEFT)
        tk.Label(mode_grp, text="Speed:", bg="#0f172a", fg="#94a3b8", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 4))
        self.mode_btns = {}
        for mid, label in [(MODE_BALANCED, "Safe"), (MODE_FAST, "Fast"), (MODE_ULTRA, "Ultra")]:
            b = self._make_btn(mode_grp, label, lambda m=mid: self.set_mode(m), padx=9)
            b.pack(side=tk.LEFT, padx=2)
            self.mode_btns[mid] = b

        right_grp = tk.Frame(self.toolbar, bg="#0f172a")
        right_grp.pack(side=tk.RIGHT)
        self.shrink_btn = self._make_btn(right_grp, "Auto-Shrink: ON", self.toggle_shrink)
        self.shrink_btn.pack(side=tk.LEFT, padx=3)
        self.pause_btn = self._make_btn(right_grp, "Pause", self.toggle_pause)
        self.pause_btn.pack(side=tk.LEFT, padx=3)
        self.fs_btn = self._make_btn(right_grp, "Fullscreen", self.toggle_fullscreen)
        self.fs_btn.pack(side=tk.LEFT, padx=(3, 0))

        # --- Korean News OCR Report Bar (Quick-Review HUD) ---
        self.ocr_bar = tk.Frame(self.root, bg="#1e293b", padx=12, pady=7)
        self.ocr_bar.pack(fill=tk.X, side=tk.TOP)

        self.naver_btn = self._make_btn(self.ocr_bar, "[비네이버]", self.toggle_naver, bg="#475569", fg="#f8fafc", padx=10, pady=4)
        self.naver_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.report_var = tk.StringVar(value="")
        self.report_entry = tk.Entry(
            self.ocr_bar,
            textvariable=self.report_var,
            bg="#0f172a",
            fg="#f8fafc",
            insertbackground="#10b981",
            relief=tk.FLAT,
            font=("Malgun Gothic", 10),
        )
        self.report_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5, padx=(0, 8))

        self.copy_btn = self._make_btn(self.ocr_bar, "Copy Report Line", self.copy_report_line, bg="#2563eb", fg="#ffffff", padx=12, pady=4)
        self.copy_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.send_bar_btn = self._make_btn(self.ocr_bar, "Send Image ->", self.switch_to_barcode, bg="#10b981", fg="#042f2e", padx=10, pady=4)
        self.send_bar_btn.pack(side=tk.LEFT)

        # --- Center Container ---
        self.center = tk.Frame(self.root, bg="#000000")
        self.center.pack(expand=True, fill=tk.BOTH)

        # Welcome view
        self.welcome_frame = tk.Frame(self.center, bg="#090d16")
        card = tk.Frame(self.welcome_frame, bg="#111827", padx=42, pady=36)
        card.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(
            card,
            text="ChromaFrame News Capture & Sender",
            bg="#111827",
            fg="#f8fafc",
            font=("Segoe UI", 20, "bold"),
        ).pack(pady=(0, 8))
        tk.Label(
            card,
            text="1. Click 'Snip & Send' to drag-select any Korean news article or chart.\n"
                 "2. The report line ([네이버] 매체명 / 제목) auto-copies to your PC clipboard.\n"
                 "3. Point your phone's ChromaFrame camera at this screen to transfer the image.",
            bg="#111827",
            fg="#94a3b8",
            font=("Segoe UI", 11),
            justify="center",
        ).pack(pady=(0, 24))

        btn_row = tk.Frame(card, bg="#111827")
        btn_row.pack()
        self._make_btn(
            btn_row, "Snip & Send Barcode", lambda: self.snip_screen(text_only=False),
            bg="#10b981", fg="#042f2e", padx=18, pady=12
        ).pack(side=tk.LEFT, padx=6)
        self._make_btn(
            btn_row, "Snip Text Only", lambda: self.snip_screen(text_only=True),
            bg="#0ea5e9", fg="#082f49", padx=18, pady=12
        ).pack(side=tk.LEFT, padx=6)
        self._make_btn(
            btn_row, "Paste (Ctrl+V)", self.paste_from_clipboard,
            bg="#2563eb", fg="#ffffff", padx=16, pady=12
        ).pack(side=tk.LEFT, padx=6)
        self._make_btn(
            btn_row, "Try Demo", self.load_demo,
            bg="#334155", fg="#f8fafc", padx=14, pady=12
        ).pack(side=tk.LEFT, padx=6)

        # Barcode / Preview label
        self.canvas_label = tk.Label(self.center, bg="#000000", bd=0)

        # --- Bottom Status Bar ---
        self.status_var = tk.StringVar(value="Click 'Snip & Send' or 'Snip Text Only' to capture an article.")
        self.status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg="#0f172a",
            fg="#e2e8f0",
            font=("Segoe UI", 10),
            anchor="w",
            padx=14,
            pady=8,
        )
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        self._refresh_button_styles()

    def _show_welcome_view(self):
        self.canvas_label.pack_forget()
        self.welcome_frame.pack(expand=True, fill=tk.BOTH)

    def _show_canvas_view(self):
        self.welcome_frame.pack_forget()
        self.canvas_label.pack(expand=True, fill=tk.BOTH)

    def _refresh_button_styles(self):
        for mid, btn in self.mode_btns.items():
            btn.configure(
                bg="#2563eb" if mid == self.mode_id else "#1e293b",
                fg="#ffffff" if mid == self.mode_id else "#cbd5e1",
            )
        self.shrink_btn.configure(
            text="Auto-Shrink: ON" if self.auto_shrink else "Auto-Shrink: OFF",
            bg="#0f766e" if self.auto_shrink else "#475569",
        )
        self.pause_btn.configure(text="Resume" if self.paused else "Pause")
        self.fs_btn.configure(text="Exit Fullscreen" if self.fullscreen else "Fullscreen")
        self.naver_btn.configure(
            text="[네이버]" if self.is_naver else "[비네이버]",
            bg="#16a34a" if self.is_naver else "#475569",
        )

    # --- Capture & OCR Actions ---

    def snip_screen(self, text_only: bool = False):
        def _on_done(cropped: Optional[Image.Image]):
            if cropped is not None:
                self._load_new_image(cropped, "news_snip.png", text_only=text_only)

        launch_snip_overlay(self.root, _on_done)

    def paste_from_clipboard(self):
        try:
            clip = ImageGrab.grabclipboard()
        except Exception:
            clip = None

        if isinstance(clip, Image.Image):
            self._load_new_image(clip, "clipboard_capture.png", text_only=False)
        elif isinstance(clip, list) and clip and os.path.isfile(clip[0]):
            try:
                self._load_new_image(Image.open(clip[0]), os.path.basename(clip[0]), text_only=False)
                return
            except Exception:
                pass
            messagebox.showinfo("No Image Found", "Clipboard does not contain an image.")
        else:
            messagebox.showinfo("No Image Found", "No screenshot on clipboard. Click 'Snip & Send' or press Win+Shift+S first.")

    def open_file(self):
        path = filedialog.askopenfilename(
            title="Choose a Screenshot or Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All Files", "*.*")],
        )
        if path:
            self._load_new_image(Image.open(path), os.path.basename(path), text_only=False)

    def load_demo(self):
        self._load_new_image(generate_demo_news_image(), "demo_news_capture.png", text_only=False)

    def _load_new_image(self, img: Image.Image, filename: str, text_only: bool):
        self.src_img = img
        self.filename = filename
        self.text_only_view = text_only
        self._show_canvas_view()
        self._run_ocr_async(img)

        if text_only:
            with self.lock:
                self.frames_pil = []
                self.frames_tk = []
            # Display crisp preview of the snipped image
            self._show_static_preview(img)
            self.status_var.set("Text-Only Mode — OCR report line auto-copied to PC clipboard. Click 'Send Image ->' if you also want to scan it.")
        else:
            self.rebuild_stream()

    def _show_static_preview(self, img: Image.Image):
        win_w = max(400, self.center.winfo_width() or 1000)
        win_h = max(300, self.center.winfo_height() or 600)
        scale = min((win_w - 40) / img.width, (win_h - 40) / img.height, 1.0)
        disp = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(disp)
        self.canvas_label.configure(image=tk_img)
        self.canvas_label._preview_ref = tk_img

    def switch_to_barcode(self):
        if self.src_img is None:
            return
        self.text_only_view = False
        self.rebuild_stream()

    def _run_ocr_async(self, img: Image.Image):
        self.ocr_run_id += 1
        my_id = self.ocr_run_id
        self.report_var.set("Reading Korean headline (offline OCR)...")

        def _worker():
            meta: NewsMetadata = self.ocr.extract(img)
            self.root.after(0, lambda: self._apply_ocr_result(my_id, meta))

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_ocr_result(self, my_id: int, meta: NewsMetadata):
        if my_id != self.ocr_run_id:
            return
        self.is_naver = meta.is_naver
        self._refresh_button_styles()
        if meta.error:
            self.report_var.set(f"(OCR note: {meta.error})")
        else:
            self.report_var.set(meta.formatted)
            self.copy_report_line(silent=True)

    def toggle_naver(self):
        self.is_naver = not self.is_naver
        self._refresh_button_styles()
        cur = self.report_var.get().strip()
        for prefix in ("[네이버]", "[비네이버]"):
            if cur.startswith(prefix):
                cur = cur[len(prefix):].strip()
                break
        new_tag = "[네이버]" if self.is_naver else "[비네이버]"
        self.report_var.set(f"{new_tag} {cur}".strip())
        self.copy_report_line(silent=True)

    def copy_report_line(self, silent: bool = False):
        text = self.report_var.get().strip()
        if not text:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update_idletasks()
        self.copy_btn.configure(text="Copied!", bg="#16a34a")
        self.root.after(1200, lambda: self.copy_btn.configure(text="Copy Report Line", bg="#2563eb"))

    # --- Barcode Playback Controls ---

    def set_mode(self, mode_id: int):
        if mode_id != self.mode_id:
            self.mode_id = mode_id
            self._refresh_button_styles()
            if self.src_img is not None and not self.text_only_view:
                self.rebuild_stream()

    def toggle_shrink(self):
        self.auto_shrink = not self.auto_shrink
        self._refresh_button_styles()
        if self.src_img is not None and not self.text_only_view:
            self.rebuild_stream()

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self.root.attributes("-fullscreen", self.fullscreen)
        if self.fullscreen:
            self.toolbar.pack_forget()
            self.ocr_bar.pack_forget()
        else:
            self.toolbar.pack(fill=tk.X, side=tk.TOP, before=self.center)
            self.ocr_bar.pack(fill=tk.X, side=tk.TOP, before=self.center)
        self._refresh_button_styles()

    def _exit_fullscreen_or_quit(self):
        if self.fullscreen:
            self.toggle_fullscreen()
        else:
            self.root.destroy()

    def toggle_pause(self):
        self.paused = not self.paused
        self._refresh_button_styles()
        self._update_status()

    def rebuild_stream(self):
        if self.src_img is None:
            return
        self.build_id += 1
        my_build = self.build_id
        with self.lock:
            self.frames_pil = []
            self.frames_tk = []
            self.frame_idx = 0

        self.status_var.set("Preparing barcode frames...")
        threading.Thread(target=self._encode_worker, args=(my_build,), daemon=True).start()

    def _encode_worker(self, my_build: int):
        cfg = MODES[self.mode_id]

        raw_bytes, _ = optimize_image_bytes(self.src_img, profile="lossless")
        self.raw_png_size = len(raw_bytes)
        if self.auto_shrink:
            payload_img, self.opt_profile = optimize_image_bytes(self.src_img, profile="auto")
        else:
            payload_img = raw_bytes
            self.opt_profile = "original"
        self.opt_png_size = len(payload_img)

        cf1 = pack_cf1([(self.filename, payload_img)])
        fountain = FountainEncoder(cf1, cfg.block_size)
        self.total_blocks = fountain.k
        session_id = random.randint(1, 65534)

        num_frames = max(fountain.k + max(15, fountain.k // 2), 45)
        cell_px = 10 if cfg.grid_w == 160 else 16

        for seed in range(num_frames):
            if my_build != self.build_id:
                return
            droplet = fountain.get_droplet(seed)
            interleaved = encode_frame_bytes(
                self.mode_id,
                session_id,
                fountain.k,
                seed,
                fountain.total_bytes,
                droplet,
            )
            rgb = render_frame_rgb(self.mode_id, interleaved, sync_parity=seed & 3, cell_px=cell_px)
            pil_img = Image.fromarray(rgb, mode="RGB")
            with self.lock:
                if my_build != self.build_id:
                    return
                self.frames_pil.append(pil_img)
                self.frames_tk.append(None)

    def _update_status(self):
        if self.src_img is None or self.text_only_view:
            return
        cfg = MODES[self.mode_id]
        est_sec = (self.total_blocks / max(1, cfg.default_fps * 0.78)) if self.total_blocks else 0.0
        if self.paused:
            prefix = "PAUSED — click Resume to continue"
        elif self.fullscreen:
            prefix = "Point phone camera at screen (Press Esc to exit Fullscreen)"
        else:
            prefix = "Ready! Point your phone camera at this screen (Report line copied to PC clipboard)"
        self.status_var.set(
            f"{prefix}   •   {self.raw_png_size/1024:.0f} KB -> {self.opt_png_size/1024:.0f} KB "
            f"   •   Est. scan: ~{est_sec:.1f} sec   •   {cfg.name}"
        )

    def _tick(self):
        cfg = MODES[self.mode_id]
        delay_ms = max(16, int(round(1000.0 / cfg.default_fps)))

        if self.src_img is not None and not self.text_only_view:
            with self.lock:
                n = len(self.frames_pil)
                if n > 0:
                    idx = self.frame_idx % n
                    if self.frames_tk[idx] is None:
                        pil_img = self.frames_pil[idx]
                        win_w = max(320, self.canvas_label.winfo_width())
                        win_h = max(180, self.canvas_label.winfo_height())
                        scale = min(win_w / pil_img.width, win_h / pil_img.height)
                        if scale < 0.98 or scale > 1.05:
                            nw = max(1, int(pil_img.width * scale))
                            nh = max(1, int(pil_img.height * scale))
                            disp = pil_img.resize((nw, nh), Image.Resampling.NEAREST)
                        else:
                            disp = pil_img
                        self.frames_tk[idx] = ImageTk.PhotoImage(disp)

                    self.canvas_label.configure(image=self.frames_tk[idx])
                    if not self.paused:
                        self.frame_idx = (idx + 1) % n
            self._update_status()

        self.root.after(delay_ms, self._tick)


def main():
    parser = argparse.ArgumentParser(description="ChromaFrame News Capture & Optical Sender")
    parser.add_argument("image", nargs="?", help="Optional image file to transmit immediately")
    parser.add_argument("--demo", action="store_true", help="Load a demo test image immediately")
    parser.add_argument("--mode", type=int, default=MODE_FAST, choices=[1, 2, 3])
    args = parser.parse_args()

    img = None
    fname = "screenshot.png"
    if args.demo:
        img = generate_demo_news_image()
        fname = "demo_news_capture.png"
    elif args.image and os.path.isfile(args.image):
        img = Image.open(args.image)
        fname = os.path.basename(args.image)

    root = tk.Tk()
    ChromaFramePlayer(root, initial_img=img, initial_name=fname, mode_id=args.mode)
    root.mainloop()


if __name__ == "__main__":
    main()
