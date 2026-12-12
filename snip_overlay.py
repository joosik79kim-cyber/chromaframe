"""
ChromaFrame Phase 2 — DPI-Aware Multi-Monitor Drag-Select Snip Overlay

Uses `mss` to capture physical pixels across all monitors (zero DPI scaling mismatch),
shows a dimmed fullscreen overlay so the user can drag a rectangle, and returns
the cropped PIL Image.
"""

from __future__ import annotations

import tkinter as tk
from typing import Callable, Optional

import mss
from PIL import Image, ImageEnhance, ImageTk


def launch_snip_overlay(
    parent: tk.Tk,
    on_captured: Callable[[Optional[Image.Image]], None],
):
    """
    Temporarily hides `parent`, grabs the virtual desktop via `mss`,
    lets the user drag-select a region, then restores `parent` and invokes `on_captured(img)`.
    """
    parent.withdraw()
    parent.update_idletasks()
    # Brief delay so the parent window finishes hiding before capture
    parent.after(160, lambda: _open_overlay(parent, on_captured))


def _open_overlay(parent: tk.Tk, on_captured: Callable[[Optional[Image.Image]], None]):
    with mss.mss() as sct:
        mon = sct.monitors[0]  # Virtual bounding box across all monitors
        raw = sct.grab(mon)
        full_img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    left, top, width, height = mon["left"], mon["top"], mon["width"], mon["height"]

    # Create dimmed backdrop so the selected region pops visually
    dim_img = ImageEnhance.Brightness(full_img).enhance(0.45)

    win = tk.Toplevel(parent)
    win.overrideredirect(True)
    win.attributes("-topmost", True)
    win.geometry(f"{width}x{height}+{left}+{top}")
    win.configure(cursor="crosshair")

    canvas = tk.Canvas(win, width=width, height=height, highlightthickness=0, bd=0)
    canvas.pack(fill=tk.BOTH, expand=True)

    tk_dim = ImageTk.PhotoImage(dim_img)
    canvas.create_image(0, 0, anchor=tk.NW, image=tk_dim)
    canvas._tk_dim = tk_dim  # keep reference

    # Hint banner at top center
    canvas.create_rectangle(width // 2 - 220, 18, width // 2 + 220, 52, fill="#0f172a", outline="#10b981", width=2)
    canvas.create_text(
        width // 2,
        35,
        text="Drag to select news article or chart  •  Right-click or Esc to cancel",
        fill="#f8fafc",
        font=("Segoe UI", 10, "bold"),
    )

    state = {"x0": 0, "y0": 0, "rect": None, "bright_id": None, "bright_tk": None, "label_id": None}

    def finish(cropped: Optional[Image.Image]):
        win.destroy()
        parent.deiconify()
        parent.lift()
        on_captured(cropped)

    def on_down(evt):
        state["x0"], state["y0"] = evt.x, evt.y
        if state["rect"]:
            canvas.delete(state["rect"])
        if state["label_id"]:
            canvas.delete(state["label_id"])
        state["rect"] = canvas.create_rectangle(
            evt.x, evt.y, evt.x, evt.y, outline="#10b981", width=2
        )

    def on_move(evt):
        if not state["rect"]:
            return
        x0, y0, x1, y1 = state["x0"], state["y0"], evt.x, evt.y
        lx, rx = sorted((x0, x1))
        ty, by = sorted((y0, y1))
        canvas.coords(state["rect"], lx, ty, rx, by)
        if state["label_id"]:
            canvas.delete(state["label_id"])
        state["label_id"] = canvas.create_text(
            lx + 6,
            max(14, ty - 14),
            anchor=tk.W,
            text=f"{rx - lx} × {by - ty} px",
            fill="#10b981",
            font=("Segoe UI", 10, "bold"),
        )

    def on_up(evt):
        lx, rx = sorted((state["x0"], evt.x))
        ty, by = sorted((state["y0"], evt.y))
        if (rx - lx) < 12 or (by - ty) < 12:
            finish(None)
            return
        crop = full_img.crop((lx, ty, rx, by))
        finish(crop)

    canvas.bind("<ButtonPress-1>", on_down)
    canvas.bind("<B1-Motion>", on_move)
    canvas.bind("<ButtonRelease-1>", on_up)
    canvas.bind("<ButtonPress-3>", lambda e: finish(None))
    win.bind("<Escape>", lambda e: finish(None))
    win.focus_force()
