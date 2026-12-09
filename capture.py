#!/usr/bin/env python3
"""
Window Capture 0.0.9 for macOS (PyQt6)
================================

Hover over any application window, click, and the app captures the *whole*
window, including content that is below the visible area. It does this by
auto-scrolling the window and stitching the frames together. The result is
shown in a preview and can be deleted or exported as PNG, JPEG or PDF.

Install:
    pip install PyQt6 numpy Pillow pyobjc-framework-Quartz \
                pyobjc-framework-Cocoa pyobjc-framework-ApplicationServices \
                pyobjc-framework-Vision "reportlab<5"

Run:
    python3 window_grabber.py

Permissions (System Settings > Privacy & Security), granted to the app that
runs this script (Terminal, iTerm, VS Code, PyCharm, ...):
    * Screen Recording  - needed to capture other apps' windows
    * Accessibility     - needed to send scroll events for full-page capture

Search: captures are read with Apple's Vision OCR (on-device), so you can
search for any text in the preview (Cmd+F) and see every match highlighted.
PDF exports get an invisible text layer from the same OCR (needs reportlab),
so searching/selecting text in Preview, Acrobat, etc. lands on the right words.
"""

import io
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime

if sys.platform != "darwin":
    sys.exit("This tool only runs on macOS.")

import numpy as np
from PIL import Image
from PyQt6.QtCore import (QBuffer, QByteArray, QIODevice, QMarginsF, QObject,
                          QPoint, QRect, QRectF, QSize, QSizeF, Qt, QThread,
                          QTimer, pyqtSignal)
from PyQt6.QtGui import (QColor, QFont, QGuiApplication, QIcon, QImage,
                         QKeySequence, QPageLayout, QPageSize, QPainter,
                         QPdfWriter, QPen, QPixmap, QShortcut)
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog,
                             QHBoxLayout, QLabel, QLineEdit, QListView,
                             QListWidget,
                             QListWidgetItem, QMainWindow, QMessageBox,
                             QPushButton, QScrollArea, QSpinBox, QSplitter,
                             QVBoxLayout, QWidget)

import Quartz

try:  # Accessibility check (optional)
    from ApplicationServices import (AXIsProcessTrusted,
                                     AXIsProcessTrustedWithOptions,
                                     kAXTrustedCheckOptionPrompt)
except Exception:  # pragma: no cover
    AXIsProcessTrusted = None
    AXIsProcessTrustedWithOptions = None
    kAXTrustedCheckOptionPrompt = None

try:  # Bring target app to front (optional)
    from AppKit import (NSApplicationActivateIgnoringOtherApps,
                        NSRunningApplication)
except Exception:  # pragma: no cover
    NSRunningApplication = None

try:  # On-device OCR (optional, needed for search)
    import objc
    import Vision
    from Foundation import NSData
    VISION_OK = True
except Exception:  # pragma: no cover
    VISION_OK = False

try:  # Searchable PDF export (optional)
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas as rl_canvas
    REPORTLAB_OK, REPORTLAB_ERR = True, ""
except Exception as _exc:  # pragma: no cover
    REPORTLAB_OK = False
    REPORTLAB_ERR = f"{type(_exc).__name__}: {_exc}"

ESC_KEYCODE = 53
SETTLE_SECONDS = 0.45          # wait after each scroll for animations to end


# --------------------------------------------------------------------------
# macOS window helpers
# --------------------------------------------------------------------------
@dataclass
class WinInfo:
    wid: int
    pid: int
    owner: str
    title: str
    x: float
    y: float
    w: float
    h: float

    @property
    def label(self) -> str:
        return f"{self.owner} - {self.title}" if self.title else self.owner

    def rect(self) -> QRect:
        return QRect(int(self.x), int(self.y), int(self.w), int(self.h))


def list_windows() -> list:
    """Visible, normal-layer windows (front to back), excluding our own."""
    opts = (Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements)
    info = Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []
    me = os.getpid()
    out = []
    for d in info:
        if d.get(Quartz.kCGWindowLayer, 0) != 0:
            continue
        pid = d.get(Quartz.kCGWindowOwnerPID)
        if pid == me or d.get(Quartz.kCGWindowAlpha, 1.0) <= 0.01:
            continue
        b = d.get(Quartz.kCGWindowBounds)
        if not b:
            continue
        w, h = float(b["Width"]), float(b["Height"])
        if w < 60 or h < 40:
            continue
        out.append(WinInfo(
            wid=int(d[Quartz.kCGWindowNumber]),
            pid=int(pid),
            owner=str(d.get(Quartz.kCGWindowOwnerName, "") or "Unknown"),
            title=str(d.get(Quartz.kCGWindowName, "") or ""),
            x=float(b["X"]), y=float(b["Y"]), w=w, h=h))
    return out


def cursor_pos():
    loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    return float(loc.x), float(loc.y)


def window_at(x: float, y: float):
    for win in list_windows():
        if win.x <= x < win.x + win.w and win.y <= y < win.y + win.h:
            return win
    return None


def find_window(wid: int):
    for win in list_windows():
        if win.wid == wid:
            return win
    return None


def screen_recording_ok() -> bool:
    fn = getattr(Quartz, "CGPreflightScreenCaptureAccess", None)
    return True if fn is None else bool(fn())


def request_screen_recording():
    fn = getattr(Quartz, "CGRequestScreenCaptureAccess", None)
    if fn:
        fn()


def accessibility_ok(prompt: bool = False) -> bool:
    if prompt and AXIsProcessTrustedWithOptions is not None:
        return bool(AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True}))
    if AXIsProcessTrusted is not None:
        return bool(AXIsProcessTrusted())
    return True  # can't tell, so try anyway


def activate_app(pid: int):
    if NSRunningApplication is None:
        return
    try:
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if app:
            app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
    except Exception:
        pass


# --------------------------------------------------------------------------
# Image alignment / stitching
# --------------------------------------------------------------------------
def to_gray(a: np.ndarray) -> np.ndarray:
    return a[..., :3].astype(np.float32).mean(axis=2)


def images_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    d = np.abs(a[::4, ::4, :3].astype(np.int16) - b[::4, ::4, :3].astype(np.int16))
    return float(d.mean()) < 0.3


def measure_shift(prev: np.ndarray, new: np.ndarray):
    """
    Work out how many pixels the content moved up between two frames.
    Returns (shift, footer_rows, max_measurable_shift) or None.
    Rows that stay identical at the top/bottom (toolbars, sticky footers)
    are detected and excluded from the matching.
    """
    H = prev.shape[0]
    g0, g1 = to_gray(prev), to_gray(new)
    same = np.abs(g0 - g1).mean(axis=1) < 1.0
    if same.all():
        return None
    header = int(np.argmin(same))
    footer = int(np.argmin(same[::-1]))
    if H - header - footer < 0.3 * H:
        return None

    k = 4  # coarse search at 1/4 resolution, then refine
    s0, s1 = g0[::k, ::k], g1[::k, ::k]
    top = -(-header // k)
    bot = (H - footer) // k
    span = bot - top
    if span < 16:
        return None

    bh = max(8, int(0.25 * span))
    step = max(1, int(0.04 * span))
    best_a, best_sd = None, -1.0
    for a in range(top + max(1, int(0.03 * span)), top + int(0.45 * span) + 1, step):
        if a + bh > bot:
            break
        sd = float(s1[a:a + bh].std())
        if sd > best_sd:
            best_a, best_sd = a, sd
    if best_a is None or best_sd < 3.0:       # too blank to match reliably
        return None

    a = best_a
    dmax = bot - a - bh
    if dmax < 2:
        return None
    band = s1[a:a + bh]
    scores = np.array([np.abs(s0[a + d:a + d + bh] - band).mean()
                       for d in range(1, dmax + 1)])
    i = int(scores.argmin())
    best = float(scores[i])
    if best > 8.0 or best > 0.6 * float(np.median(scores)):
        return None

    d0, A, BH = (i + 1) * k, a * k, bh * k
    ref = g1[A:A + BH, ::2]
    best_d, best_s = None, 1e9
    for d in range(max(1, d0 - k - 1), d0 + k + 2):
        if A + d + BH > H:
            break
        s = float(np.abs(g0[A + d:A + d + BH, ::2] - ref).mean())
        if s < best_s:
            best_d, best_s = d, s
    if best_d is None:
        return None
    return best_d, footer, dmax * k


def stitch(frames: list, shifts: list, footers: list) -> np.ndarray:
    H = frames[0].shape[0]
    F = min(footers) if footers else 0
    parts = [frames[0][:H - F]]
    for fr, d in zip(frames[1:], shifts):
        parts.append(fr[H - F - d:H - F])
    if F > 0:
        parts.append(frames[-1][H - F:])
    return np.ascontiguousarray(np.concatenate(parts, axis=0))


# --------------------------------------------------------------------------
# Capture worker (runs off the UI thread)
# --------------------------------------------------------------------------
class Cancelled(Exception):
    pass


class CaptureWorker(QThread):
    progress = pyqtSignal(str)
    done = pyqtSignal(object, str)     # RGBA ndarray, note
    failed = pyqtSignal(str)

    def __init__(self, win: WinInfo, scroll: bool, invert: bool, max_steps: int):
        super().__init__()
        self.win = win
        self.scroll = scroll
        self.direction = 1 if invert else -1     # -1 = scroll content up (page down)
        self.max_steps = max_steps
        self.point = (win.x + win.w * 0.5, win.y + win.h * 0.6)

    # -- low-level helpers -------------------------------------------------
    def _grab(self) -> np.ndarray:
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            r = subprocess.run(
                ["screencapture", "-x", "-o", "-l", str(self.win.wid), path],
                capture_output=True, timeout=20)
            if r.returncode != 0 or not os.path.getsize(path):
                raise RuntimeError(
                    "screencapture failed. Check the Screen Recording permission "
                    "and that the window still exists.")
            with Image.open(path) as im:
                return np.asarray(im.convert("RGBA")).copy()
        finally:
            if os.path.exists(path):
                os.remove(path)

    def _check_cancel(self):
        if Quartz.CGEventSourceKeyState(
                Quartz.kCGEventSourceStateCombinedSessionState, ESC_KEYCODE):
            raise Cancelled()

    def _scroll(self, points: float):
        """Post pixel-based scroll events at the window's scroll point."""
        remaining = int(points)
        step = 50 if remaining > 0 else -50
        while remaining != 0:
            delta = step if abs(remaining) >= 50 else remaining
            ev = Quartz.CGEventCreateScrollWheelEvent(
                None, Quartz.kCGScrollEventUnitPixel, 1, delta)
            Quartz.CGEventSetLocation(ev, Quartz.CGPointMake(*self.point))
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            remaining -= delta
            time.sleep(0.008)
        time.sleep(SETTLE_SECONDS)

    def _down(self, amount: float):
        self._scroll(self.direction * amount)

    def _up(self, amount: float):
        self._scroll(-self.direction * amount)

    # -- main routine ------------------------------------------------------
    def run(self):
        saved = cursor_pos()
        try:
            arr, note = self._capture()
            self.done.emit(arr, note)
        except Cancelled:
            self.failed.emit("Capture cancelled.")
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            try:
                Quartz.CGWarpMouseCursorPosition(Quartz.CGPointMake(*saved))
            except Exception:
                pass

    def _capture(self):
        live = find_window(self.win.wid)
        if live:
            self.win = live
            self.point = (live.x + live.w * 0.5, live.y + live.h * 0.6)

        if not self.scroll:
            self.progress.emit("Capturing visible area...")
            return self._grab(), "Visible area only"

        Quartz.CGWarpMouseCursorPosition(Quartz.CGPointMake(*self.point))
        time.sleep(0.15)

        # 1. Scroll to the top
        self.progress.emit("Scrolling to top... (Esc to cancel)")
        prev = self._grab()
        for _ in range(40):
            self._check_cancel()
            self._up(self.win.h * 0.8)
            cur = self._grab()
            if images_equal(prev, cur):
                break
            prev = cur

        # 2. Capture frame by frame
        frames = [self._grab()]
        shifts, footers = [], []
        amount = max(60.0, 0.22 * self.win.h)
        min_amount = max(20.0, 0.03 * self.win.h)
        note = "Full scroll capture"
        reached_end = False

        for _ in range(self.max_steps):
            self._check_cancel()
            prev = frames[-1]
            result, new, meas = None, None, None

            while amount >= min_amount:
                self._down(amount)
                new = self._grab()
                if new.shape != prev.shape:
                    note, result = "Window was resized during capture", "stop"
                    break
                if images_equal(prev, new):
                    result = "end"
                    break
                meas = measure_shift(prev, new)
                if meas is not None:
                    result = "ok"
                    break
                # Could not align: go back and try a smaller step
                self._up(amount)
                if not images_equal(prev, self._grab()):
                    note, result = "Lost track of scroll position", "stop"
                    break
                amount *= 0.5

            if result is None:
                note = "Could not align frames (blank or animated content)"
                break
            if result == "end":
                reached_end = True
                break
            if result == "stop":
                break

            d, footer, dmax = meas
            if d < 3:
                reached_end = True
                break
            frames.append(new)
            shifts.append(d)
            footers.append(footer)
            self.progress.emit(f"Captured {len(frames)} sections... (Esc to cancel)")
            if d > 0.8 * dmax:
                amount *= 0.75

        if not reached_end and note == "Full scroll capture":
            note = f"Stopped at the {self.max_steps}-step limit"

        self.progress.emit("Stitching...")
        return stitch(frames, shifts, footers), note


# --------------------------------------------------------------------------
# Window selection overlay
# --------------------------------------------------------------------------
class Overlay(QWidget):
    clicked = pyqtSignal()
    cancelled = pyqtSignal()

    def __init__(self, screen):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint
                            | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setGeometry(screen.geometry())
        self._target = None

    def set_target(self, win):
        key = None if win is None else (win.wid, win.x, win.y, win.w, win.h)
        old = None if self._target is None else (
            self._target.wid, self._target.x, self._target.y,
            self._target.w, self._target.h)
        if key != old:
            self._target = win
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(0, 0, 0, 45))
        if self._target is None:
            return
        r = self._target.rect()
        local = QRect(self.mapFromGlobal(r.topLeft()), r.size())
        p.fillRect(local, QColor(10, 132, 255, 70))
        p.setPen(QPen(QColor(10, 132, 255), 3))
        p.drawRect(local)

        text = self._target.label
        font = QFont()
        font.setPointSize(13)
        font.setBold(True)
        p.setFont(font)
        tw = p.fontMetrics().horizontalAdvance(text) + 20
        pill = QRect(local.left() + 10, local.top() + 10,
                     min(tw, max(local.width() - 20, 40)), 28)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(10, 132, 255))
        p.drawRoundedRect(pill, 8, 8)
        p.setPen(QColor("white"))
        p.drawText(pill, Qt.AlignmentFlag.AlignCenter,
                   p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight,
                                              pill.width() - 12))

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        elif e.button() == Qt.MouseButton.RightButton:
            self.cancelled.emit()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()


class SelectionController(QObject):
    selected = pyqtSignal(object)
    cancelled = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.overlays = []
        self.current = None
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._poll)

    def start(self):
        self.current = None
        for screen in QGuiApplication.screens():
            o = Overlay(screen)
            o.clicked.connect(self._clicked)
            o.cancelled.connect(self._cancel)
            self.overlays.append(o)
            o.show()
        if self.overlays:
            self.overlays[0].raise_()
            self.overlays[0].activateWindow()
        self.timer.start()

    def stop(self):
        self.timer.stop()
        for o in self.overlays:
            o.close()
            o.deleteLater()
        self.overlays = []

    def _poll(self):
        x, y = cursor_pos()
        self.current = window_at(x, y)
        for o in self.overlays:
            o.set_target(self.current)

    def _clicked(self):
        if self.current is None:
            return
        win = self.current
        self.stop()
        self.selected.emit(win)

    def _cancel(self):
        self.stop()
        self.cancelled.emit()


class Hud(QLabel):
    """Small click-through status pill shown while capturing."""

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint
                            | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setStyleSheet("background:rgba(28,28,30,230);color:white;"
                           "padding:8px 16px;border-radius:14px;font-size:13px;")

    def show_text(self, text: str):
        self.setText(text)
        self.adjustSize()
        geo = QGuiApplication.primaryScreen().availableGeometry()
        self.move(geo.center().x() - self.width() // 2, geo.top() + 12)
        self.show()


# --------------------------------------------------------------------------
# OCR + text search (Apple Vision, runs fully on-device)
# --------------------------------------------------------------------------
OCR_TILE_H, OCR_OVERLAP = 2200, 160


class OcrLine:
    """One recognised line of text plus what we need to locate words in it."""
    __slots__ = ("text", "cand", "y0", "tw", "th")

    def __init__(self, text, cand, y0, tw, th):
        self.text, self.cand, self.y0, self.tw, self.th = text, cand, y0, tw, th

    def box_for(self, start: int, end: int):
        """Pixel rect (in the full capture) of text[start:end]."""
        def u16(i):
            return len(self.text[:i].encode("utf-16-le")) // 2
        loc = u16(start)
        obs, _err = self.cand.boundingBoxForRange_error_((loc, u16(end) - loc), None)
        if obs is None:
            return None
        bb = obs.boundingBox()
        w = bb.size.width * self.tw
        h = bb.size.height * self.th
        x = bb.origin.x * self.tw
        y = (1.0 - bb.origin.y - bb.size.height) * self.th + self.y0
        return QRectF(x, y, w, h)


def _ocr_tile(png: bytes, y0: int, w: int, h: int) -> list:
    out = []
    with objc.autorelease_pool():
        data = NSData.dataWithBytes_length_(png, len(png))
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(False)      # keep text literal
        try:
            req.setMinimumTextHeight_(0.004)       # don't skip small UI text
        except Exception:
            pass
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        ok, err = handler.performRequests_error_([req], None)
        if not ok:
            raise RuntimeError(f"Vision OCR failed: {err}")
        for obs in req.results() or []:
            cands = obs.topCandidates_(1)
            if cands:
                out.append(OcrLine(str(cands[0].string()), cands[0], y0, w, h))
    return out


def run_ocr(image: QImage) -> list:
    """OCR a (possibly very tall) capture in overlapping horizontal tiles."""
    W, H = image.width(), image.height()
    tile_h, overlap = OCR_TILE_H, OCR_OVERLAP
    lines, y0 = [], 0
    while True:
        h = min(tile_h, H - y0)
        tile = image.copy(0, y0, W, h)
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        tile.save(buf, "PNG")
        buf.close()
        lines.extend(_ocr_tile(bytes(ba), y0, W, h))
        if y0 + h >= H:
            break
        y0 += tile_h - overlap
    return lines


def find_matches(lines: list, query: str, match_case: bool, limit: int = 3000) -> list:
    pat = re.compile(re.escape(query), 0 if match_case else re.IGNORECASE)
    rects = []
    for ln in lines:
        for m in pat.finditer(ln.text):
            r = ln.box_for(m.start(), m.end())
            if r is not None and r.width() > 0:
                rects.append(r)
        if len(rects) > limit * 2:
            break
    # Tiles overlap, so the same hit can be found twice: drop duplicates.
    rects.sort(key=lambda r: (r.y(), r.x()))
    unique = []
    for r in rects:
        dup = False
        for k in reversed(unique[-60:]):
            inter = r.intersected(k)
            if (not inter.isEmpty() and inter.width() * inter.height()
                    > 0.5 * min(r.width() * r.height(), k.width() * k.height())):
                dup = True
                break
        if not dup:
            unique.append(r)
    unique.sort(key=lambda r: (round(r.center().y() / 10), r.x()))
    return unique[:limit]


class OcrWorker(QThread):
    done = pyqtSignal(object, object)     # capture, list[OcrLine]
    failed = pyqtSignal(object, str)

    def __init__(self, cap):
        super().__init__()
        self.cap = cap

    def run(self):
        try:
            self.done.emit(self.cap, run_ocr(self.cap.image))
        except Exception as exc:
            self.failed.emit(self.cap, f"{type(exc).__name__}: {exc}")


def collect_words(lines: list, total_h: int) -> list:
    """
    Turn OCR lines into rows of (word, pixel rect), de-duplicated across the
    overlapping tiles and ignoring words that were sliced by a tile edge.
    """
    tiles, order = {}, []
    for ln in lines:
        if ln.y0 not in tiles:
            tiles[ln.y0] = []
            order.append(ln.y0)
        tiles[ln.y0].append(ln)

    rows, prev_words = [], []
    for y0 in order:
        tl = tiles[y0]
        th = tl[0].th
        has_prev, has_next = y0 > 0, (y0 + th) < total_h
        kept = []
        for ln in tl:
            row = []
            for m in re.finditer(r"\S+", ln.text):
                r = ln.box_for(m.start(), m.end())
                if r is None or r.width() <= 0:
                    continue
                if has_next and r.bottom() > y0 + th - 8:
                    continue
                if has_prev and r.top() < y0 + 8:
                    continue
                dup = False
                for _w, pr in prev_words:
                    inter = r.intersected(pr)
                    if (not inter.isEmpty() and inter.width() * inter.height()
                            > 0.4 * min(r.width() * r.height(), pr.width() * pr.height())):
                        dup = True
                        break
                if not dup:
                    row.append((m.group(), r))
            if row:
                rows.append(row)
                kept.extend(row)
        prev_words = [wr for wr in kept if wr[1].bottom() > y0 + th - OCR_OVERLAP - 30]
    return rows


def _pdf_text_font():
    """A font for the invisible text layer (Unicode-capable if available)."""
    for path in ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                 "/Library/Fonts/Arial Unicode.ttf",
                 "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont("GrabberOCR", path))
                return "GrabberOCR", True
            except Exception:
                continue
    return "Helvetica", False


def export_searchable_pdf(image: QImage, lines: list, path: str, mode: str):
    """Image PDF + invisible OCR text positioned exactly over each word."""
    flat = flatten_on_white(image)
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    flat.save(buf, "PNG")
    buf.close()
    pil = Image.open(io.BytesIO(bytes(ba))).convert("RGB")
    iw, ih = pil.size

    if mode == "single":
        res = max(144, -(-ih // 200))
        scale = 72.0 / res
        page_w, page_h, margin = iw * scale, ih * scale, 0.0
        slices = [(0, ih)]
    else:
        page_w, page_h, margin = 595.276, 841.89, 28.35      # A4, 10mm margins
        scale = (page_w - 2 * margin) / iw
        step = max(1, int((page_h - 2 * margin) / scale))
        slices = [(y, min(step, ih - y)) for y in range(0, ih, step)]

    rows = collect_words(lines, ih)
    font, unicode_ok = _pdf_text_font()
    ascent, descent = (0.905, 0.212) if font != "Helvetica" else (0.718, 0.207)

    c = rl_canvas.Canvas(path, pagesize=(page_w, page_h), pageCompression=1)
    c.setCreator("Window Grabber")
    c.setTitle(os.path.splitext(os.path.basename(path))[0])

    for y, h in slices:
        crop = pil.crop((0, y, iw, y + h))
        c.drawImage(ImageReader(crop), margin, page_h - margin - h * scale,
                    width=iw * scale, height=h * scale)

        t = c.beginText()
        t.setTextRenderMode(3)                     # 3 = invisible
        wrote = False
        for row in rows:
            first = True
            for word, r in row:
                if not (y <= r.center().y() < y + h):
                    continue
                txt = word if unicode_ok else word.encode("latin-1", "replace").decode("latin-1")
                size = max(1.0, r.height() * scale / (ascent + descent))
                natural = pdfmetrics.stringWidth(txt, font, size)
                if natural <= 0:
                    continue
                if not first:                       # zero-width space between words
                    t.setFont(font, 0.1)
                    t.setHorizScale(100)
                    t.textOut(" ")
                first = False
                x_pt = margin + r.x() * scale
                bottom_pt = page_h - margin - (r.bottom() - y) * scale
                t.setFont(font, size)
                t.setHorizScale(min(2000.0, max(5.0, r.width() * scale / natural * 100.0)))
                t.setTextOrigin(x_pt, bottom_pt + descent * size)
                t.textOut(txt)
                wrote = True
            if not first:
                t.setFont(font, 0.1)
                t.setHorizScale(100)
                t.textOut(" ")
        if wrote:
            c.drawText(t)
        c.showPage()
    c.save()


# --------------------------------------------------------------------------
# Main GUI
# --------------------------------------------------------------------------
@dataclass
class Capture:
    title: str
    image: QImage
    note: str
    stamp: datetime
    lines: list = None            # OCR results
    ocr_state: str = "pending"    # pending | running | done | failed
    ocr_error: str = ""

    @property
    def filename_base(self) -> str:
        safe = re.sub(r"[^\w\-. ]+", "_", self.title).strip() or "capture"
        return f"{safe[:60]} {self.stamp:%Y-%m-%d %H.%M.%S}"


class PreviewArea(QScrollArea):
    resized = pyqtSignal()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.resized.emit()


def flatten_on_white(img: QImage) -> QImage:
    out = QImage(img.size(), QImage.Format.Format_RGB32)
    out.fill(Qt.GlobalColor.white)
    p = QPainter(out)
    p.drawImage(0, 0, img)
    p.end()
    return out


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Window Capture (0.0.9)")
        self.resize(1100, 760)
        self.worker = None
        self.ocr_workers = []
        self.matches = []
        self.match_idx = -1
        self._base = None            # cached scaled preview pixmap
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.setInterval(200)
        self.search_timer.timeout.connect(self.run_search)
        self.hud = Hud()
        self.selector = SelectionController()
        self.selector.selected.connect(self.on_selected)
        self.selector.cancelled.connect(self.on_cancelled)
        self._build_ui()
        self._update_buttons()

    # -- UI ----------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        top = QHBoxLayout()
        self.btn_select = QPushButton("  Select Window  ")
        self.btn_select.setStyleSheet(
            "QPushButton{background:#0a84ff;color:white;padding:8px 14px;"
            "border-radius:8px;font-weight:600;}QPushButton:pressed{background:#0066cc;}")
        self.btn_select.clicked.connect(self.start_selection)
        self.chk_scroll = QCheckBox("Capture full scroll")
        self.chk_scroll.setChecked(True)
        self.chk_scroll.setToolTip("Auto-scroll the window and stitch everything together")
        self.chk_invert = QCheckBox("Invert scroll direction")
        self.chk_invert.setToolTip("Enable if the window scrolls the wrong way")
        self.spin_steps = QSpinBox()
        self.spin_steps.setRange(1, 500)
        self.spin_steps.setValue(80)
        top.addWidget(self.btn_select)
        top.addSpacing(12)
        top.addWidget(self.chk_scroll)
        top.addWidget(self.chk_invert)
        top.addWidget(QLabel("Max steps:"))
        top.addWidget(self.spin_steps)
        top.addStretch(1)
        root.addLayout(top)

        split = QSplitter()
        self.list = QListWidget()
        self.list.setViewMode(QListView.ViewMode.ListMode)
        self.list.setIconSize(QSize(200, 120))
        self.list.setSpacing(4)
        self.list.setMinimumWidth(260)
        self.list.currentItemChanged.connect(self._on_selection_changed)
        split.addWidget(self.list)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)

        srow = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search text in this capture  (\u2318F)")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda *_: self.search_timer.start())
        self.search.returnPressed.connect(self._enter_pressed)
        self.chk_case = QCheckBox("Match case")
        self.chk_case.toggled.connect(lambda *_: self.run_search())
        self.btn_prev = QPushButton("\u25B2")
        self.btn_next = QPushButton("\u25BC")
        for b, d in ((self.btn_prev, -1), (self.btn_next, 1)):
            b.setFixedWidth(36)
            b.clicked.connect(lambda _=False, d=d: self.step_match(d))
        self.match_label = QLabel("")
        self.match_label.setMinimumWidth(140)
        srow.addWidget(self.search, 1)
        srow.addWidget(self.chk_case)
        srow.addWidget(self.btn_prev)
        srow.addWidget(self.btn_next)
        srow.addWidget(self.match_label)
        rl.addLayout(srow)
        QShortcut(QKeySequence.StandardKey.Find, self).activated.connect(self._focus_search)
        self.preview = PreviewArea()
        self.preview.setStyleSheet("background:#2b2b2d;")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.preview.resized.connect(self.refresh_preview)
        self.label = QLabel("Click \"Select Window\", hover over a window and click it.")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setStyleSheet("color:#aaa;font-size:14px;padding:30px;")
        self.preview.setWidget(self.label)
        rl.addWidget(self.preview, 1)
        self.info = QLabel("")
        self.info.setStyleSheet("color:#888;")
        rl.addWidget(self.info)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        root.addWidget(split, 1)

        bottom = QHBoxLayout()
        self.chk_fit = QCheckBox("Fit preview to width")
        self.chk_fit.setChecked(True)
        self.chk_fit.toggled.connect(self.refresh_preview)
        self.combo_pdf = QComboBox()
        self.combo_pdf.addItem("PDF: paginated (A4)", "paged")
        self.combo_pdf.addItem("PDF: one long page", "single")
        self.btn_export = QPushButton("Export...")
        self.btn_export.clicked.connect(self.export_capture)
        self.btn_delete = QPushButton("Delete")
        self.btn_delete.clicked.connect(self.delete_capture)
        bottom.addWidget(self.chk_fit)
        bottom.addStretch(1)
        bottom.addWidget(self.combo_pdf)
        bottom.addWidget(self.btn_export)
        bottom.addWidget(self.btn_delete)
        root.addLayout(bottom)

        self.statusBar().showMessage("Ready")

    def _update_buttons(self):
        has = self.list.currentItem() is not None
        self.btn_export.setEnabled(has)
        self.btn_delete.setEnabled(has)
        self.combo_pdf.setEnabled(has)

    # -- selection / capture flow -------------------------------------------
    def start_selection(self):
        if not screen_recording_ok():
            request_screen_recording()
            QMessageBox.warning(
                self, "Screen Recording permission needed",
                "Allow Screen Recording for the app running this script "
                "(System Settings > Privacy & Security > Screen Recording), "
                "then restart the app and try again.")
            return
        if self.chk_scroll.isChecked() and not accessibility_ok(prompt=True):
            ans = QMessageBox.question(
                self, "Accessibility permission needed",
                "Full-scroll capture needs the Accessibility permission "
                "(System Settings > Privacy & Security > Accessibility).\n\n"
                "Capture only the visible area this time?")
            if ans != QMessageBox.StandardButton.Yes:
                return
            self.chk_scroll.setChecked(False)
        self.hide()
        QTimer.singleShot(250, self.selector.start)

    def on_cancelled(self):
        self._restore_window()

    def on_selected(self, win: WinInfo):
        self._pending_title = win.label
        activate_app(win.pid)
        self.hud.show_text(f"Capturing {win.label}...")
        QTimer.singleShot(700, lambda: self._run_worker(win))

    def _run_worker(self, win: WinInfo):
        self.worker = CaptureWorker(win, self.chk_scroll.isChecked(),
                                    self.chk_invert.isChecked(),
                                    self.spin_steps.value())
        self.worker.progress.connect(self.hud.show_text)
        self.worker.done.connect(self.on_capture_done)
        self.worker.failed.connect(self.on_capture_failed)
        self.worker.start()

    def on_capture_done(self, arr, note: str):
        self.hud.hide()
        h, w, _ = arr.shape
        img = QImage(arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        cap = Capture(self._pending_title, img, note, datetime.now())

        thumb = img.copy(0, 0, w, min(h, int(w * 0.62)))
        thumb = thumb.scaledToWidth(200, Qt.TransformationMode.SmoothTransformation)
        self._base = None
        self._start_ocr(cap)
        item = QListWidgetItem(QIcon(QPixmap.fromImage(thumb)),
                               f"{cap.title}\n{w} x {h}px  -  {cap.stamp:%H:%M:%S}")
        item.setData(Qt.ItemDataRole.UserRole, cap)
        self.list.addItem(item)
        self.list.setCurrentItem(item)
        self.statusBar().showMessage(f"{note} ({w} x {h}px)")
        self._restore_window()

    def on_capture_failed(self, msg: str):
        self.hud.hide()
        self._restore_window()
        self.statusBar().showMessage(msg)
        QMessageBox.warning(self, "Capture failed", msg)

    def _restore_window(self):
        self.show()
        self.raise_()
        self.activateWindow()

    # -- preview -------------------------------------------------------------
    def current_capture(self):
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _on_selection_changed(self, *_):
        self._update_buttons()
        self.run_search()

    def refresh_preview(self, *_, scroll=False):
        cap = self.current_capture()
        if cap is None:
            self._base = None
            self.label.setPixmap(QPixmap())
            self.label.setStyleSheet("color:#aaa;font-size:14px;padding:30px;")
            self.label.setText("Click \"Select Window\", hover over a window and click it.")
            self.label.adjustSize()
            self.info.setText("")
            return
        dpr = self.devicePixelRatioF()
        if self.chk_fit.isChecked():
            target = int(max(100, self.preview.viewport().width() - 20) * dpr)
        else:
            target = cap.image.width()
        key = (id(cap), target)
        if self._base is None or self._base[0] != key:
            pix = QPixmap.fromImage(cap.image)
            if target != cap.image.width():
                pix = pix.scaledToWidth(target, Qt.TransformationMode.SmoothTransformation)
            self._base = (key, pix)
        pix = self._base[1].copy()

        # Draw search highlights
        if self.matches:
            scale = pix.width() / cap.image.width()
            p = QPainter(pix)
            for i, r in enumerate(self.matches):
                cur = i == self.match_idx
                rr = QRectF(r.x() * scale - 2, r.y() * scale - 2,
                            r.width() * scale + 4, r.height() * scale + 4)
                p.fillRect(rr, QColor(255, 140, 0, 130) if cur else QColor(255, 225, 0, 110))
                p.setPen(QPen(QColor(255, 80, 0) if cur else QColor(220, 170, 0),
                              3 if cur else 1))
                p.drawRect(rr)
            p.end()

        pix.setDevicePixelRatio(dpr)
        self.label.setStyleSheet("")
        self.label.setPixmap(pix)
        self.label.adjustSize()
        self.info.setText(f"{cap.title}  |  {cap.image.width()} x {cap.image.height()}px  |  {cap.note}")
        if scroll and 0 <= self.match_idx < len(self.matches):
            QTimer.singleShot(0, self._scroll_to_match)

    def _scroll_to_match(self):
        cap = self.current_capture()
        pm = self.label.pixmap()
        if cap is None or pm is None or pm.isNull() or not (0 <= self.match_idx < len(self.matches)):
            return
        ls = (pm.width() / pm.devicePixelRatio()) / cap.image.width()
        c = self.matches[self.match_idx].center()
        self.preview.ensureVisible(int(c.x() * ls), int(c.y() * ls), 50,
                                   max(50, self.preview.viewport().height() // 3))

    # -- search ---------------------------------------------------------------
    def _focus_search(self):
        self.search.setFocus()
        self.search.selectAll()

    def _enter_pressed(self):
        shift = QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier
        self.step_match(-1 if shift else 1)

    def run_search(self, *_):
        cap = self.current_capture()
        query = self.search.text().strip()
        self.matches, self.match_idx = [], -1
        msg = ""
        if cap is not None and query:
            if not VISION_OK:
                msg = "OCR unavailable: pip install pyobjc-framework-Vision"
            elif cap.ocr_state in ("pending", "running"):
                msg = "Reading text..."
            elif cap.ocr_state == "failed":
                msg = "Text recognition failed"
                self.match_label.setToolTip(cap.ocr_error)
            else:
                try:
                    self.matches = find_matches(cap.lines or [], query,
                                                self.chk_case.isChecked())
                except Exception as exc:
                    msg = f"Search error: {exc}"
                if self.matches:
                    self.match_idx = 0
                    msg = self._count_text()
                elif not msg:
                    msg = "No matches"
        self.match_label.setText(msg)
        has = len(self.matches) > 0
        self.btn_prev.setEnabled(has)
        self.btn_next.setEnabled(has)
        self.refresh_preview(scroll=True)

    def _count_text(self) -> str:
        n = len(self.matches)
        plus = "+" if n >= 3000 else ""
        return f"{self.match_idx + 1} of {n}{plus}"

    def step_match(self, delta: int):
        if not self.matches:
            return
        self.match_idx = (self.match_idx + delta) % len(self.matches)
        self.match_label.setText(self._count_text())
        self.refresh_preview(scroll=True)

    # -- OCR lifecycle -----------------------------------------------------------
    def _start_ocr(self, cap: Capture):
        if not VISION_OK:
            cap.ocr_state = "failed"
            cap.ocr_error = "Vision framework not available"
            return
        self.ocr_workers = [w for w in self.ocr_workers if not w.isFinished()]
        cap.ocr_state = "running"
        w = OcrWorker(cap)
        w.done.connect(self._on_ocr_done)
        w.failed.connect(self._on_ocr_failed)
        self.ocr_workers.append(w)
        w.start()

    def _on_ocr_done(self, cap: Capture, lines):
        cap.lines, cap.ocr_state = lines, "done"
        self.statusBar().showMessage(f"Text recognised ({len(lines)} lines) - search is ready")
        if cap is self.current_capture():
            self.run_search()

    def _on_ocr_failed(self, cap: Capture, msg: str):
        cap.ocr_state, cap.ocr_error = "failed", msg
        self.statusBar().showMessage(f"Text recognition failed: {msg}")
        if cap is self.current_capture():
            self.run_search()

    # -- delete / export -------------------------------------------------------
    def delete_capture(self):
        item = self.list.currentItem()
        if not item:
            return
        ans = QMessageBox.question(self, "Delete capture",
                                   "Remove this capture? This can't be undone.")
        if ans != QMessageBox.StandardButton.Yes:
            return
        self.list.takeItem(self.list.row(item))
        self.refresh_preview()
        self._update_buttons()
        self.statusBar().showMessage("Capture deleted")

    def export_capture(self):
        cap = self.current_capture()
        if not cap:
            return
        default = os.path.join(os.path.expanduser("~/Desktop"), cap.filename_base + ".png")
        path, flt = QFileDialog.getSaveFileName(
            self, "Export capture", default,
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;PDF Document (*.pdf)")
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        if ext not in (".png", ".jpg", ".jpeg", ".pdf"):
            ext = ".pdf" if "PDF" in flt else ".jpg" if "JPEG" in flt else ".png"
            path += ext
        try:
            self._export_note = ""
            if ext == ".pdf":
                ok = self._export_pdf_smart(cap, path)
                if ok is None:          # user cancelled
                    return
            elif ext in (".jpg", ".jpeg"):
                ok = flatten_on_white(cap.image).save(path, "JPEG", 92)
            else:
                ok = cap.image.save(path, "PNG")
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))
            return
        if ok:
            self.statusBar().showMessage(f"Exported to {path}{self._export_note}")
        else:
            QMessageBox.warning(self, "Export failed", f"Could not write {path}")

    def _export_pdf_smart(self, cap: Capture, path: str):
        """Searchable PDF when OCR is available, otherwise a plain image PDF."""
        mode = self.combo_pdf.currentData()
        if cap.ocr_state in ("pending", "running"):
            ans = QMessageBox.question(
                self, "Text still being read",
                "Text recognition is still running, so the PDF would not be "
                "searchable yet.\n\nExport without searchable text anyway?")
            if ans != QMessageBox.StandardButton.Yes:
                return None
        elif cap.ocr_state == "done" and REPORTLAB_OK and cap.lines:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                export_searchable_pdf(cap.image, cap.lines, path, mode)
                self._export_note = " (searchable text layer included)"
                return True
            except Exception as exc:
                QMessageBox.warning(
                    self, "Searchable PDF failed",
                    f"{exc}\n\nExporting a plain image PDF instead.")
            finally:
                QApplication.restoreOverrideCursor()
        elif cap.ocr_state == "done" and not REPORTLAB_OK:
            QMessageBox.information(
                self, "reportlab could not be loaded",
                "Searchable PDFs need reportlab, but importing it failed in the "
                "Python running this app:\n\n"
                f"    {sys.executable}\n\n"
                f"Error: {REPORTLAB_ERR}\n\n"
                "Fix: install reportlab 4.x (reportlab 5 needs Python 3.10+) into "
                "that exact Python with:\n\n"
                f"    {sys.executable} -m pip install \"reportlab<5\"\n\n"
                "Exporting a plain image PDF this time.")
        self._export_note = " (image only, no text layer)"
        return self._export_pdf(cap.image, path, mode)

    @staticmethod
    def _export_pdf(image: QImage, path: str, mode: str) -> bool:
        img = flatten_on_white(image)
        iw, ih = img.width(), img.height()
        writer = QPdfWriter(path)
        writer.setCreator("Window Grabber")

        if mode == "single":
            # One tall page. PDF viewers cap pages at 14400pt, so raise the
            # resolution for very tall captures to stay under that.
            res = max(144, -(-ih // 200))
            writer.setResolution(res)
            writer.setPageSize(QPageSize(QSizeF(iw * 72 / res, ih * 72 / res),
                                         QPageSize.Unit.Point, "Capture"))
            writer.setPageMargins(QMarginsF(0, 0, 0, 0), QPageLayout.Unit.Millimeter)
            painter = QPainter(writer)
            painter.drawImage(0, 0, img)
            painter.end()
            return True

        # Paginated: scale to page width, slice into A4 pages
        writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        writer.setPageMargins(QMarginsF(10, 10, 10, 10), QPageLayout.Unit.Millimeter)
        writer.setResolution(200)
        area = writer.pageLayout().paintRectPixels(writer.resolution())
        pw, ph = area.width(), area.height()
        scale = pw / iw
        slice_h = ph / scale
        painter = QPainter(writer)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        y = 0.0
        while y < ih:
            h = min(slice_h, ih - y)
            painter.drawImage(QRectF(0, 0, pw, h * scale), img, QRectF(0, y, iw, h))
            y += h
            if y < ih - 0.5:
                writer.newPage()
        painter.end()
        return True


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Window Grabber")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
