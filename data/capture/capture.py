"""Native stroke capture for Wacom / stylus input via QTabletEvent.

Exports `stroke_transformer_v1` JSON: one flat sequence [T, 7] per sample for
transformer training (shape-normalized x/y, pressure, tilt, new-stroke flag, dt).
Run: `python capture.py`.
"""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen, QTabletEvent
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from transformer_model.schema import FEATURE_NAMES, FORMAT_TAG
from transformer_model.vocab import VOCAB_CHARS as GUIDED_CHARS, char_to_id


OUTPUT_DIR = Path(__file__).resolve().parent.parent / "captured"


def strokes_to_shape_normalized(strokes: list[Stroke]) -> list[dict]:
    """Map canvas pixels to unitless coords: translation- and scale-invariant.

    Origin at bbox center; divided by max(width, height) of the axis-aligned
    bbox of all points (≈ letter fits in roughly [-0.5, 0.5] per axis).
    """
    pts = [p for s in strokes for p in s.points]
    if not pts:
        return []

    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    w = max_x - min_x
    h = max_y - min_y
    side = max(w, h, 1e-4)

    out: list[dict] = []
    for s in strokes:
        out.append(
            {
                "source": s.source,
                "points": [
                    {
                        "x": (p.x - cx) / side,
                        "y": (p.y - cy) / side,
                        "p": p.p,
                        "tx": p.tx,
                        "ty": p.ty,
                        "t_ms": p.t_ms,
                    }
                    for p in s.points
                ],
            }
        )
    return out


def normalized_strokes_to_sequence(strokes_norm: list[dict]) -> list[list[float]]:
    """Flatten strokes to [T, 7]: x,y,p,tx,ty,new_stroke,dt_ms."""
    rows: list[list[float]] = []
    t_prev: float | None = None
    for st in strokes_norm:
        pts = st["points"]
        for pi, pt in enumerate(pts):
            t_ms = float(pt["t_ms"])
            dt = 0.0 if t_prev is None else max(0.0, t_ms - t_prev)
            t_prev = t_ms
            new_s = 1.0 if pi == 0 else 0.0
            rows.append(
                [
                    float(pt["x"]),
                    float(pt["y"]),
                    float(pt["p"]),
                    float(pt["tx"]),
                    float(pt["ty"]),
                    new_s,
                    dt,
                ]
            )
    return rows


@dataclass
class Point:
    x: float
    y: float
    p: float
    tx: float
    ty: float
    t_ms: float


@dataclass
class Stroke:
    points: list[Point] = field(default_factory=list)
    source: str = "tablet"


class Canvas(QWidget):
    def __init__(self, on_change):
        super().__init__()
        # Do not use WA_StaticContents — it can skew or bit-blit incorrectly on resize.
        self.setAttribute(Qt.WidgetAttribute.WA_TabletTracking, True)
        self.setTabletTracking(True)
        self.setMouseTracking(True)
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(self.backgroundRole(), QColor("#faf9f6"))
        self.setPalette(pal)
        self.setMinimumSize(800, 500)

        self.strokes: list[Stroke] = []
        self.current: Stroke | None = None
        self._t0 = time.perf_counter()
        self._on_change = on_change

    def clear(self):
        self.strokes.clear()
        self.current = None
        self._on_change()
        self.update()

    def _push(self, stroke: Stroke, x: float, y: float, p: float, tx: float, ty: float):
        t_ms = (time.perf_counter() - self._t0) * 1000.0
        stroke.points.append(Point(x, y, p, tx, ty, t_ms))

    def tabletEvent(self, ev: QTabletEvent):
        pos = ev.position()
        pressure = float(ev.pressure()) if ev.pressure() > 0 else 0.5
        tx, ty = float(ev.xTilt()), float(ev.yTilt())
        etype = ev.type()

        if etype == QTabletEvent.Type.TabletPress:
            self.current = Stroke(source="tablet")
            self._push(self.current, pos.x(), pos.y(), pressure, tx, ty)
            ev.accept()
            self.update()
        elif etype == QTabletEvent.Type.TabletMove and self.current is not None:
            self._push(self.current, pos.x(), pos.y(), pressure, tx, ty)
            ev.accept()
            self.update()
        elif etype == QTabletEvent.Type.TabletRelease and self.current is not None:
            self._push(self.current, pos.x(), pos.y(), pressure, tx, ty)
            if len(self.current.points) > 0:
                self.strokes.append(self.current)
            self.current = None
            self._on_change()
            ev.accept()
            self.update()
        else:
            ev.ignore()

    def mousePressEvent(self, ev):
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        self.current = Stroke(source="mouse")
        p = ev.position()
        self._push(self.current, p.x(), p.y(), 0.5, 0.0, 0.0)
        self.update()

    def mouseMoveEvent(self, ev):
        if self.current is None or self.current.source != "mouse":
            return
        p = ev.position()
        self._push(self.current, p.x(), p.y(), 0.5, 0.0, 0.0)
        self.update()

    def mouseReleaseEvent(self, ev):
        if self.current is None or self.current.source != "mouse":
            return
        p = ev.position()
        self._push(self.current, p.x(), p.y(), 0.5, 0.0, 0.0)
        if self.current.points:
            self.strokes.append(self.current)
        self.current = None
        self._on_change()
        self.update()

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor("#111"))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)

        def draw_stroke(stroke: Stroke):
            pts = stroke.points
            if len(pts) < 2:
                return
            # Constant width for display — pressure still saved in JSON. Varying width
            # per segment makes intended straight strokes look slanted or wavy.
            pen.setWidthF(2.4)
            painter.setPen(pen)
            for i in range(1, len(pts)):
                a, b = pts[i - 1], pts[i]
                painter.drawLine(QPointF(a.x, a.y), QPointF(b.x, b.y))

        for s in self.strokes:
            draw_stroke(s)
        if self.current is not None:
            draw_stroke(self.current)

    def point_count(self) -> int:
        n = sum(len(s.points) for s in self.strokes)
        if self.current is not None:
            n += len(self.current.points)
        return n


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Stroke capture — transformer (native)")
        self.resize(1200, 720)

        self._seq_index = 0

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        self.prompt_label = QLabel()
        self.prompt_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pf = QFont()
        pf.setPointSize(52)
        pf.setBold(True)
        self.prompt_label.setFont(pf)

        self.progress_label = QLabel()
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pf2 = QFont()
        pf2.setPointSize(12)
        self.progress_label.setFont(pf2)
        self.progress_label.setStyleSheet("color: #666;")

        bar = QHBoxLayout()
        self.btn_clear = QPushButton("Clear")
        self.btn_save = QPushButton("Save JSON…")
        self.btn_save.setEnabled(False)
        self.btn_next = QPushButton("Next →")
        self.btn_next.setDefault(True)
        bar_btn_style = """
            QPushButton {
                font-size: 17px;
                padding: 14px 32px;
                min-height: 52px;
                min-width: 140px;
            }
        """
        for b in (self.btn_clear, self.btn_save, self.btn_next):
            b.setStyleSheet(bar_btn_style)

        bar.addWidget(self.btn_clear)
        bar.addStretch(1)
        bar.addWidget(self.btn_save)
        bar.addWidget(self.btn_next)
        root.addWidget(self.prompt_label)
        root.addWidget(self.progress_label)
        root.addLayout(bar)

        self.canvas = Canvas(on_change=self._refresh_status)
        root.addWidget(self.canvas, 1)

        self.setStatusBar(QStatusBar())
        self._update_prompt()
        self._refresh_status()

        self.btn_clear.clicked.connect(self._on_clear)
        self.btn_save.clicked.connect(self._on_save)
        self.btn_next.clicked.connect(self._on_next)

    def _current_target(self) -> str:
        return GUIDED_CHARS[self._seq_index]

    def _update_prompt(self) -> None:
        ch = self._current_target()
        self.prompt_label.setText(f"Write:  {ch}")
        self.progress_label.setText(
            f"{self._seq_index + 1} / {len(GUIDED_CHARS)}  ·  A–Z, a–z, then 0–9"
        )

    def _build_payload(self, text: str) -> dict:
        strokes_norm = strokes_to_shape_normalized(self.canvas.strokes)
        seq = normalized_strokes_to_sequence(strokes_norm)
        cid = char_to_id(text)
        if cid is None:
            raise ValueError(f"Label {text!r} must be one of A–Z, a–z, or 0–9.")
        return {
            "format": FORMAT_TAG,
            "label": {"char": text, "class_id": cid},
            "guided": {
                "index": self._seq_index,
                "target": self._current_target(),
                "total": len(GUIDED_CHARS),
            },
            "feature_names": list(FEATURE_NAMES),
            "space": {
                "type": "bbox_center_scale",
                "x_y": "unitless; centered on ink bbox, scaled by max(w,h). Not absolute screen position.",
            },
            "T": len(seq),
            "sequence": seq,
            "exported_at_unix_ms": int(time.time() * 1000),
        }

    def _refresh_status(self):
        n_strokes = len(self.canvas.strokes) + (1 if self.canvas.current else 0)
        self.statusBar().showMessage(f"{n_strokes} stroke(s) · {self.canvas.point_count()} points")
        self.btn_save.setEnabled(len(self.canvas.strokes) > 0)

    def _on_clear(self):
        self.canvas.clear()

    def _on_next(self):
        if self.canvas.strokes:
            self._save_auto(self._current_target())
        self.canvas.clear()
        self._seq_index += 1
        if self._seq_index >= len(GUIDED_CHARS):
            QMessageBox.information(
                self,
                "Sequence complete",
                "You've finished A–Z, a–z, and 0–9. Starting again from A.",
            )
            self._seq_index = 0
        self._update_prompt()

    def _save_auto(self, text: str) -> None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^\w-]", "", text)[:8] or "char"
        path = OUTPUT_DIR / f"guided_{safe}_{int(time.time() * 1000)}.json"
        path.write_text(json.dumps(self._build_payload(text), indent=2))
        self.statusBar().showMessage(f"Saved → {path}", 4000)

    def _on_save(self):
        text = self._current_target()
        if not self.canvas.strokes:
            QMessageBox.warning(self, "Nothing to save", "Draw the character first, or use Next to advance.")
            return
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^\w-]", "", text)[:8] or "char"
        default = OUTPUT_DIR / f"guided_{safe}_{int(time.time() * 1000)}.json"
        path_str, _ = QFileDialog.getSaveFileName(self, "Save capture", str(default), "JSON (*.json)")
        if not path_str:
            return
        Path(path_str).write_text(json.dumps(self._build_payload(text), indent=2))
        self.statusBar().showMessage(f"Saved → {path_str}", 4000)


def main():
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
