import sys, os, subprocess, tempfile
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QScrollArea,
                             QFileDialog, QMessageBox)
from PyQt6.QtGui import QPixmap, QPainter
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtPrintSupport import QPrinter
import Quartz

def get_cursor_location():
    ev = Quartz.CGEventCreate(None)
    loc = Quartz.CGEventGetLocation(ev)
    h = Quartz.CGDisplayPixelsHigh(Quartz.CGMainDisplayID())
    return int(loc.x), int(h - loc.y)

def list_windows():
    opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    info_list = Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID)
    result = []
    for info in info_list:
        layer = info.get(Quartz.kCGWindowLayer, 0)
        alpha = info.get(Quartz.kCGWindowAlpha, 1.0)
        bounds = info.get(Quartz.kCGWindowBounds)
        if layer != 0 or alpha < 0.05 or not bounds:
            continue
        x, y = int(bounds["X"]), int(bounds["Y"])
        w, h = int(bounds["Width"]), int(bounds["Height"])
        if w < 50 or h < 50:
            continue
        result.append((info.get(Quartz.kCGWindowNumber),
                       info.get(Quartz.kCGWindowOwnerName, ""),
                       info.get(Quartz.kCGWindowName, "") or "",
                       (x, y, w, h)))
    return result

def window_at_cursor():
    cx, cy = get_cursor_location()
    for wid, owner, title, (x, y, w, h) in list_windows():
        if x <= cx <= x + w and y <= cy <= y + h:
            return wid, owner, title, (x, y, w, h)
    return None

class CaptureApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Window Capture (macOS Native)")
        self.resize(900, 700)
        self.current_pixmap = None
        self.capture_mode = False

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        btn_row = QHBoxLayout()
        self.btn_select = QPushButton("Select Window (hover and click)")
        self.btn_select.clicked.connect(self.start_selection)
        btn_row.addWidget(self.btn_select)

        self.btn_png = QPushButton("Export PNG")
        self.btn_png.clicked.connect(self.export_png)
        self.btn_png.setEnabled(False)
        btn_row.addWidget(self.btn_png)

        self.btn_pdf = QPushButton("Export PDF")
        self.btn_pdf.clicked.connect(self.export_pdf)
        self.btn_pdf.setEnabled(False)
        btn_row.addWidget(self.btn_pdf)

        self.btn_del = QPushButton("Delete Preview")
        self.btn_del.clicked.connect(self.delete_preview)
        self.btn_del.setEnabled(False)
        btn_row.addWidget(self.btn_del)
        layout.addLayout(btn_row)

        self.status = QLabel("Click 'Select Window', then hover over target window and click left mouse button.\n"
                             "Requires Screen Recording permission, and terminal/IDE must be restarted after granting.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.preview = QLabel("Preview appears here")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setStyleSheet("border: 1px solid #ccc; background: #f5f5f5;")
        self.scroll.setWidget(self.preview)
        layout.addWidget(self.scroll, 1)

        self.timer = QTimer()
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.check_click)

    def start_selection(self):
        self.capture_mode = True
        self.btn_select.setEnabled(False)
        self.status.setText("Capturing: hover over target window, click left button.")
        self.showMinimized()
        self.timer.start()

    def check_click(self):
        if not self.capture_mode:
            return
        pressed = Quartz.CGEventSourceButtonState(
            Quartz.kCGEventSourceStateCombinedSessionState,
            Quartz.kCGMouseButtonLeft)
        if pressed:
            self.timer.stop()
            self.capture_mode = False
            hit = window_at_cursor()
            self.showNormal()
            self.raise_()
            self.activateWindow()
            self.btn_select.setEnabled(True)
            if not hit:
                self.status.setText("No window found under cursor.")
                return
            wid, owner, title, rect = hit
            self.capture_window(wid, owner, title, rect)

    def capture_window(self, wid, owner, title, rect):
        tmp = os.path.join(tempfile.gettempdir(), "win_capture.png")
        r = subprocess.run(["screencapture", "-x", "-l", str(wid), tmp],
                           capture_output=True)
        if r.returncode != 0 or not os.path.exists(tmp):
            self.status.setText("Capture failed. Check Screen Recording permission and restart terminal/IDE.")
            return
        pixmap = QPixmap(tmp)
        os.remove(tmp)
        if pixmap.isNull():
            self.status.setText("Empty image. Permission likely not effective (must fully restart terminal).")
            return
        self.current_pixmap = pixmap
        self.update_preview()
        self.btn_png.setEnabled(True)
        self.btn_pdf.setEnabled(True)
        self.btn_del.setEnabled(True)
        self.status.setText(f"Captured: {owner} — {title} ({pixmap.width()}×{pixmap.height()})")

    def update_preview(self):
        if not self.current_pixmap:
            return
        mw = max(1, self.scroll.viewport().width() - 20)
        mh = max(1, self.scroll.viewport().height() - 20)
        scaled = self.current_pixmap.scaled(mw, mh,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation)
        self.preview.setPixmap(scaled)
        self.preview.resize(scaled.size())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.update_preview()

    def export_png(self):
        if not self.current_pixmap: return
        path, _ = QFileDialog.getSaveFileName(self, "Save PNG", "capture.png", "PNG (*.png)")
        if path and self.current_pixmap.save(path, "PNG"):
            self.status.setText(f"Saved: {path}")

    def export_pdf(self):
        if not self.current_pixmap: return
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF", "capture.pdf", "PDF (*.pdf)")
        if not path: return
        printer = QPrinter(QPrinter.PrinterMode.HighResolution)
        printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
        printer.setOutputFileName(path)
        printer.setPageSize(QPrinter.PageSize.A4)
        painter = QPainter()
        if not painter.begin(printer): return
        pr = printer.pageRect(QPrinter.Unit.DevicePixel)
        img = self.current_pixmap.toImage()
        s = img.scaled(int(pr.width()), int(pr.height()),
                       Qt.AspectRatioMode.KeepAspectRatio,
                       Qt.TransformationMode.SmoothTransformation)
        painter.drawImage(int((pr.width()-s.width())/2),
                          int((pr.height()-s.height())/2), s)
        painter.end()
        self.status.setText(f"Saved: {path}")

    def delete_preview(self):
        self.current_pixmap = None
        self.preview.clear()
        self.preview.setText("Preview appears here")
        self.btn_png.setEnabled(False)
        self.btn_pdf.setEnabled(False)
        self.btn_del.setEnabled(False)
        self.status.setText("Preview deleted.")

    def closeEvent(self, e):
        self.timer.stop()
        super().closeEvent(e)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = CaptureApp()
    w.show()
    sys.exit(app.exec())
