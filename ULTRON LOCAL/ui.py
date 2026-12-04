"""
ULTRON — PyQt6 interface.

Public contract (unchanged from the previous ULTRON UI, so main.py and every
tool module that receives the UI as ``player`` keep working):

    UltronUI(face_path, size=None)
        .root.mainloop()
        .set_state(state)            INITIALISING | LISTENING | THINKING | SPEAKING | MUTED
        .write_log(text)             "You: …", "ULTRON: …",
                                     "SYS: …", "ERR: …", "FILE: …"
        .show_startup_panel() / .hide_startup_panel()
        .mark_startup_ready(key, error=False)      key: "stt" | "llm" | "tts"
        .set_startup_status(text)
        .wait_for_api_key()
        .start_speaking() / .stop_speaking()
        .muted (get/set)   .current_file   .on_text_command   .on_reconfigure

``UltronUI`` is the public UI class.
``face_path`` is still accepted but no longer used: the core is drawn procedurally.

All public methods are safe to call from any thread — they only emit Qt signals.
"""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QBrush, QColor, QConicalGradient, QDragEnterEvent, QDropEvent, QFont,
    QFontMetrics, QKeySequence, QLinearGradient, QPainter, QPainterPath,
    QPalette, QPen, QPixmap, QRadialGradient, QShortcut, QTextCharFormat,
    QTextCursor,
)
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QPlainTextEdit, QPushButton, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent


BASE_DIR   = _base_dir()
CONFIG_DIR = BASE_DIR / "config"
API_FILE   = CONFIG_DIR / "api_keys.json"

_DEFAULT_W, _DEFAULT_H = 1280, 800
_MIN_W,     _MIN_H     = 1000, 660
_LEFT_W  = 236
_RIGHT_W = 392

_OS = platform.system()  # "Windows" | "Darwin" | "Linux"


# ─────────────────────────────────────────────────────────────────────────
# Palette — gunmetal and crimson. Red is reserved for ULTRON being active;
# "online" is steel-white, "loading" amber, "fault" hot red.
# ─────────────────────────────────────────────────────────────────────────
class C:
    VOID     = "#050506"
    BG       = "#08090b"
    PANEL    = "#0d0e11"
    PANEL2   = "#121317"
    STEEL    = "#1b1d22"
    EDGE     = "#2a2d34"
    EDGE_HI  = "#3b3f48"
    CRIMSON  = "#d2121f"
    RED      = "#ff2d3a"
    EMBER    = "#7d0c14"
    EMBER_D  = "#2a070b"
    HOT      = "#ffd9d4"
    TEXT     = "#d4d6db"
    TEXT_MED = "#9094a0"
    TEXT_DIM = "#5b5f69"
    AMBER    = "#d9962a"
    ONLINE   = "#dfe2e8"
    COLD     = "#8d93a0"


_DISPLAY_FAMILIES = ["Bahnschrift", "Eurostile", "Segoe UI Semibold",
                     "Helvetica Neue", "Inter", "DejaVu Sans"]
_MONO_FAMILIES    = ["Cascadia Mono", "Consolas", "Menlo",
                     "DejaVu Sans Mono", "Courier New"]
_CSS_DISPLAY = ", ".join(f"'{f}'" for f in _DISPLAY_FAMILIES)
_CSS_MONO    = ", ".join(f"'{f}'" for f in _MONO_FAMILIES)


def qcol(h: str, a: int = 255) -> QColor:
    c = QColor(h)
    c.setAlpha(max(0, min(255, int(a))))
    return c


def _mix(a: str, b: str, t: float) -> QColor:
    ca, cb = QColor(a), QColor(b)
    t = max(0.0, min(1.0, t))
    return QColor(
        int(ca.red()   + (cb.red()   - ca.red())   * t),
        int(ca.green() + (cb.green() - ca.green()) * t),
        int(ca.blue()  + (cb.blue()  - ca.blue())  * t),
    )


def _font(pt: float, weight=QFont.Weight.Normal, mono: bool = False,
          spacing: float = 0.0) -> QFont:
    f = QFont()
    f.setFamilies(_MONO_FAMILIES if mono else _DISPLAY_FAMILIES)
    f.setPointSizeF(pt)
    f.setWeight(weight)
    if spacing:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    return f


def _label(text: str, pt: float = 9, color: str = C.TEXT, *, mono: bool = False,
           weight=QFont.Weight.Normal, spacing: float = 0.0,
           align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter) -> QLabel:
    w = QLabel(text)
    w.setFont(_font(pt, weight, mono, spacing))
    w.setAlignment(align)
    w.setStyleSheet(f"color: {color}; background: transparent; border: none;")
    return w


def _hairline() -> QFrame:
    f = QFrame()
    f.setFixedHeight(1)
    f.setStyleSheet(f"background: {C.EDGE}; border: none;")
    return f


def _read_config() -> dict:
    try:
        return json.loads(API_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _flat_button_qss(fg: str = C.TEXT_MED, hover: str = C.TEXT,
                     border: str = C.EDGE, hover_border: str = C.CRIMSON) -> str:
    return f"""
        QPushButton {{
            background: transparent; color: {fg};
            border: 1px solid {border}; border-radius: 2px; padding: 0 12px;
            font-family: {_CSS_DISPLAY}; font-size: 9pt;
        }}
        QPushButton:hover {{ color: {hover}; border: 1px solid {hover_border}; }}
        QPushButton:pressed {{ background: {C.EMBER_D}; }}
    """


def _style_seg(btn: QPushButton, active: bool) -> None:
    """Segmented selector button (STT / LLM / TTS engine pickers)."""
    if active:
        btn.setStyleSheet(f"""
            QPushButton {{
                background: {C.CRIMSON}; color: #ffffff;
                border: 1px solid {C.RED}; border-radius: 2px; font-weight: bold;
            }}
        """)
    else:
        btn.setStyleSheet(f"""
            QPushButton {{
                background: {C.PANEL2}; color: {C.TEXT_MED};
                border: 1px solid {C.EDGE}; border-radius: 2px;
            }}
            QPushButton:hover {{ color: {C.TEXT}; border: 1px solid {C.EDGE_HI}; }}
        """)


_INPUT_QSS = f"""
    QLineEdit {{
        background: {C.PANEL2}; color: {C.TEXT};
        border: 1px solid {C.EDGE}; border-radius: 0px; padding: 3px 8px;
        font-family: {_CSS_MONO}; font-size: 9pt;
        selection-background-color: {C.EMBER};
    }}
    QLineEdit:focus {{ border: 1px solid {C.CRIMSON}; }}
"""

_COMBO_QSS = f"""
    QComboBox {{
        background: {C.PANEL2}; color: {C.TEXT};
        border: 1px solid {C.EDGE}; border-radius: 0px; padding: 3px 8px;
        font-family: {_CSS_MONO}; font-size: 9pt;
    }}
    QComboBox:focus {{ border: 1px solid {C.CRIMSON}; }}
    QComboBox::drop-down {{ border: none; width: 20px; }}
    QComboBox QAbstractItemView {{
        background: {C.PANEL2}; color: {C.TEXT};
        border: 1px solid {C.EDGE};
        selection-background-color: {C.EMBER};
        font-family: {_CSS_MONO}; font-size: 9pt;
    }}
"""


# ─────────────────────────────────────────────────────────────────────────
# System metrics (unchanged collector — runs in its own daemon thread)
# ─────────────────────────────────────────────────────────────────────────
class _SysMetrics:
    def __init__(self):
        self.cpu  = 0.0
        self.mem  = 0.0
        self.net  = 0.0   
        self.gpu  = -1.0  
        self.tmp  = -1.0  
        self._lock = threading.Lock()
        self._last_net = psutil.net_io_counters()
        self._last_net_t = time.time()
        self._running = True
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()

    def _loop(self):
        while self._running:
            try:
                self._update()
            except Exception:
                pass
            time.sleep(1.5)

    def _update(self):
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory().percent

        nc  = psutil.net_io_counters()
        now = time.time()
        dt  = now - self._last_net_t
        if dt > 0:
            sent = (nc.bytes_sent - self._last_net.bytes_sent) / dt
            recv = (nc.bytes_recv - self._last_net.bytes_recv) / dt
            net  = (sent + recv) / (1024 * 1024)
        else:
            net = 0.0
        self._last_net   = nc
        self._last_net_t = now

        gpu = self._get_gpu()

        tmp = self._get_temp()

        with self._lock:
            self.cpu = cpu
            self.mem = mem
            self.net = net
            self.gpu = gpu
            self.tmp = tmp

    def _get_gpu(self) -> float:
        # NVIDIA
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2
            )
            if r.returncode == 0:
                vals = [float(v.strip()) for v in r.stdout.strip().split("\n") if v.strip()]
                if vals:
                    return sum(vals) / len(vals)
        except Exception:
            pass

        # AMD (Linux)
        if _OS == "Linux":
            try:
                r = subprocess.run(
                    ["rocm-smi", "--showuse", "--csv"],
                    capture_output=True, text=True, timeout=2
                )
                if r.returncode == 0:
                    for line in r.stdout.strip().split("\n"):
                        parts = line.split(",")
                        if len(parts) >= 2:
                            try:
                                return float(parts[1].strip().replace("%", ""))
                            except ValueError:
                                pass
            except Exception:
                pass

            # Intel GPU (Linux)
            try:
                r = subprocess.run(
                    ["intel_gpu_top", "-J", "-s", "500"],
                    capture_output=True, text=True, timeout=1
                )
                if r.returncode == 0 and "Render/3D" in r.stdout:
                    import re
                    m = re.search(r'"busy":\s*([\d.]+)', r.stdout)
                    if m:
                        return float(m.group(1))
            except Exception:
                pass

        # macOS — powermetrics (GPU Engine)
        if _OS == "Darwin":
            try:
                r = subprocess.run(
                    ["sudo", "-n", "powermetrics", "-n", "1", "-i", "500",
                     "--samplers", "gpu_power"],
                    capture_output=True, text=True, timeout=2
                )
                if r.returncode == 0 and "GPU" in r.stdout:
                    import re
                    m = re.search(r'GPU\s+Active:\s+([\d.]+)%', r.stdout)
                    if m:
                        return float(m.group(1))
            except Exception:
                pass

        return -1.0

    def _get_temp(self) -> float:
        try:
            temps = psutil.sensors_temperatures()
            candidates = ["coretemp", "k10temp", "cpu_thermal", "acpitz",
                          "cpu-thermal", "zenpower", "it8688"]
            for name in candidates:
                if name in temps:
                    entries = temps[name]
                    if entries:
                        return entries[0].current
            for entries in temps.values():
                if entries:
                    return entries[0].current
        except Exception:
            pass
        if _OS == "Darwin":
            try:
                r = subprocess.run(
                    ["osx-cpu-temp"], capture_output=True, text=True, timeout=2
                )
                if r.returncode == 0:
                    import re
                    m = re.search(r"([\d.]+)", r.stdout)
                    if m:
                        return float(m.group(1))
            except Exception:
                pass

        if _OS == "Windows":
            try:
                r = subprocess.run(
                    ["powershell", "-Command",
                     "(Get-WmiObject MSAcpi_ThermalZoneTemperature -Namespace root/wmi).CurrentTemperature"],
                    capture_output=True, text=True, timeout=3
                )
                if r.returncode == 0 and r.stdout.strip():
                    raw = float(r.stdout.strip().split("\n")[0])
                    return (raw / 10.0) - 273.15
            except Exception:
                pass

        return -1.0

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "cpu": self.cpu,
                "mem": self.mem,
                "net": self.net,
                "gpu": self.gpu,
                "tmp": self.tmp,
            }


_metrics = _SysMetrics()


# ─────────────────────────────────────────────────────────────────────────
# ULTRON core — procedural, 30 fps, static background cached in a pixmap
# ─────────────────────────────────────────────────────────────────────────
# open  : how far the lens-slit eye is open (0..~0.6)
# glow  : overall illumination (0..1)
# spin  : ring rotation speed, degrees / second
_STATE_PROFILE = {
    "INITIALISING": dict(open=0.10,  glow=0.30, spin=8.0,  label="Initialising",
                         sub="Bringing subsystems online"),
    "LISTENING":    dict(open=0.34,  glow=0.55, spin=14.0, label="Listening",
                         sub="Awaiting voice or text command"),
    "THINKING":     dict(open=0.20,  glow=0.85, spin=95.0, label="Thinking",
                         sub="Processing request"),
    "SPEAKING":     dict(open=0.50,  glow=1.00, spin=36.0, label="Speaking",
                         sub="Transmitting response"),
    "MUTED":        dict(open=0.025, glow=0.10, spin=2.0,  label="Muted",
                         sub="Microphone off · text input active"),
}
# While muted, main.py never sends LISTENING again, so THINKING/SPEAKING would
# stay lit forever. If no state/log activity arrives for this long, fall back.
_MUTED_STALE_SEC = 15.0


class UltronCore(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(340, 340)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

        self.muted    = False
        self.speaking = False
        self.state    = "INITIALISING"

        self._open = 0.10
        self._glow = 0.30
        self._spin = 8.0
        self._cold = 0.0          # 0 = crimson, 1 = cold grey (muted)
        self._amp  = 0.0          # voice envelope while speaking
        self._rot  = 0.0
        self._sweep = 0.0
        self._pings: list[float] = []
        self._next_ping = 0.0

        self._t0 = time.monotonic()
        self._last = self._t0
        self._activity = self._t0
        self._bg: QPixmap | None = None
        self._bg_key = None

        self._tmr = QTimer(self)
        self._tmr.timeout.connect(self._step)
        self._tmr.start(33)

    # ── public ───────────────────────────────────────────────────────────
    def set_state(self, state: str) -> None:
        self.state    = state
        self.speaking = (state == "SPEAKING")
        self._activity = time.monotonic()

    def touch(self) -> None:
        """Mark activity (keeps THINKING/SPEAKING lit while muted)."""
        self._activity = time.monotonic()

    def pulse(self) -> None:
        """One-shot ring — acknowledges a submitted command."""
        self._pings.append(time.monotonic())

    # ── state resolution ────────────────────────────────────────────────
    def _effective_state(self, now: float) -> str:
        st = self.state if self.state in _STATE_PROFILE else "LISTENING"
        if self.muted:
            active = st in ("THINKING", "SPEAKING")
            if not active or (now - self._activity) > _MUTED_STALE_SEC:
                return "MUTED"
        return st

    # ── animation step ──────────────────────────────────────────────────
    def _step(self) -> None:
        win = self.window()
        if not self.isVisible() or (win is not None and win.isMinimized()):
            self._last = time.monotonic()
            return
        now = time.monotonic()
        dt  = min(0.1, now - self._last)
        self._last = now
        t = now - self._t0

        eff  = self._effective_state(now)
        prof = _STATE_PROFILE[eff]
        k = 1.0 - math.exp(-dt * 5.0)
        self._open += (prof["open"] - self._open) * k
        self._glow += (prof["glow"] - self._glow) * k
        self._spin += (prof["spin"] - self._spin) * k
        self._cold += ((1.0 if eff == "MUTED" else 0.0) - self._cold) * k

        self._rot   = (self._rot   + self._spin * dt) % 360.0
        self._sweep = (self._sweep + (150.0 if eff == "THINKING" else 40.0) * dt) % 360.0

        if eff == "SPEAKING":
            env = (0.55 + 0.25 * math.sin(t * 7.3) + 0.15 * math.sin(t * 12.1 + 1.3)
                   + 0.10 * math.sin(t * 3.1))
            tgt = max(0.0, min(1.0, env))
        else:
            tgt = 0.0
        self._amp += (tgt - self._amp) * (1.0 - math.exp(-dt * 12.0))

        if eff == "LISTENING" and now >= self._next_ping:
            self._pings.append(now)
            self._next_ping = now + 2.8
        self._pings = [p for p in self._pings if now - p < 2.4]

        self.update()

    # ── cached static background ────────────────────────────────────────
    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._bg = None

    def _rebuild_bg(self, W: int, H: int, dpr: float) -> None:
        pm = QPixmap(max(1, int(W * dpr)), max(1, int(H * dpr)))
        pm.setDevicePixelRatio(dpr)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        g = QRadialGradient(W / 2, H * 0.42, max(W, H) * 0.72)
        g.setColorAt(0.0, QColor("#170a0c"))
        g.setColorAt(0.5, QColor("#0a0a0c"))
        g.setColorAt(1.0, QColor(C.VOID))
        p.fillRect(QRectF(0, 0, W, H), QBrush(g))

        p.setPen(QPen(qcol("#ffffff", 7), 1))
        for x in range(0, W, 44):
            p.drawLine(x, 0, x, H)
        for y in range(0, H, 44):
            p.drawLine(0, y, W, y)

        p.setPen(QPen(qcol(C.EDGE_HI), 1.2))
        m, L = 16, 18
        for bx, by, dx, dy in [(m, m, 1, 1), (W - m, m, -1, 1),
                               (m, H - m, 1, -1), (W - m, H - m, -1, -1)]:
            p.drawLine(QPointF(bx, by), QPointF(bx + dx * L, by))
            p.drawLine(QPointF(bx, by), QPointF(bx, by + dy * L))
        p.end()
        self._bg, self._bg_key = pm, (W, H, dpr)

    # ── painting ────────────────────────────────────────────────────────
    def paintEvent(self, _):
        W, H = self.width(), self.height()
        dpr = self.devicePixelRatioF()
        if self._bg is None or self._bg_key != (W, H, dpr):
            self._rebuild_bg(W, H, dpr)

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.drawPixmap(0, 0, self._bg)

        now  = time.monotonic()
        t    = now - self._t0
        eff  = self._effective_state(now)
        glow = self._glow * (0.93 + 0.07 * math.sin(t * 1.6))
        acc  = _mix(C.RED, C.COLD, self._cold)

        label_h = 84
        R  = max(60.0, min(W / 2 - 24, (H - label_h - 36) / 2))
        cx = W / 2
        cy = 22 + R
        r0 = R * 0.44

        def A(a: float) -> QColor:
            c = QColor(acc)
            c.setAlpha(max(0, min(255, int(a))))
            return c

        p.setPen(Qt.PenStyle.NoPen)

        # ambient bloom
        g = QRadialGradient(cx, cy, R * 1.08)
        g.setColorAt(0.0, A(80 * glow))
        g.setColorAt(0.45, A(26 * glow))
        g.setColorAt(1.0, A(0))
        p.setBrush(QBrush(g))
        p.drawEllipse(QPointF(cx, cy), R * 1.08, R * 1.08)

        # expanding rings (listening / command acknowledged)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for born in self._pings:
            f = (now - born) / 2.4
            rr = r0 * 1.45 + (R * 0.98 - r0 * 1.45) * f
            p.setPen(QPen(A(150 * (1.0 - f)), 1.4))
            p.drawEllipse(QPointF(cx, cy), rr, rr)

        # outer hairline + rotating tick ring
        p.setPen(QPen(qcol(C.EDGE_HI, 150), 1))
        p.drawEllipse(QPointF(cx, cy), R * 0.985, R * 0.985)
        t_out = R * 0.985
        for i in range(120):
            major = (i % 5 == 0)
            ang = math.radians(i * 3 - self._rot * 0.25)
            t_in = t_out - (R * 0.035 if major else R * 0.018)
            p.setPen(QPen(A(70 + 120 * glow) if major else qcol(C.EDGE_HI, 170), 1))
            p.drawLine(QPointF(cx + t_out * math.cos(ang), cy - t_out * math.sin(ang)),
                       QPointF(cx + t_in * math.cos(ang), cy - t_in * math.sin(ang)))

        # ring A — five heavy segments
        ra = R * 0.90
        rect = QRectF(cx - ra, cy - ra, ra * 2, ra * 2)
        p.setPen(QPen(A(110 + 110 * glow), 2.4))
        for i in range(5):
            p.drawArc(rect, int((self._rot + i * 72) * 16), int(52 * 16))

        # ring B — fine dashes, counter-rotating
        rb = R * 0.80
        rect = QRectF(cx - rb, cy - rb, rb * 2, rb * 2)
        p.setPen(QPen(A(60 + 90 * glow), 1.2))
        for i in range(24):
            p.drawArc(rect, int((-self._rot * 1.4 + i * 15) * 16), int(7 * 16))

        # ring C — hairline with a travelling scanner arc
        rc = R * 0.70
        rect = QRectF(cx - rc, cy - rc, rc * 2, rc * 2)
        p.setPen(QPen(qcol(C.EDGE_HI, 200), 1))
        p.drawEllipse(rect)
        p.setPen(QPen(A(140 + 100 * glow), 2.0))
        p.drawArc(rect, int(self._sweep * 16 * 1.6), int(34 * 16))

        # radar sweep while thinking
        if eff == "THINKING":
            cg = QConicalGradient(cx, cy, self._sweep)
            cg.setColorAt(0.0, A(0))
            cg.setColorAt(0.78, A(0))
            cg.setColorAt(1.0, A(120))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(cg))
            p.drawEllipse(QPointF(cx, cy), R * 0.78, R * 0.78)
            p.setBrush(Qt.BrushStyle.NoBrush)

        # radial voice trace
        rv = r0 * 1.42
        n_bars = 96
        p.setPen(QPen(A(90 + 140 * glow), 2.0))
        for i in range(n_bars):
            ang = math.radians(i * (360.0 / n_bars))
            if eff == "SPEAKING":
                shape = abs(math.sin(i * 0.37 + t * 9.0) * math.sin(i * 0.11 - t * 4.0))
                ln = R * (0.012 + 0.11 * self._amp * (0.35 + 0.65 * shape))
            else:
                ln = R * (0.010 + 0.010 * (0.5 + 0.5 * math.sin(i * 0.5 + t * 2.0))) * (0.4 + glow)
            p.drawLine(QPointF(cx + rv * math.cos(ang), cy - rv * math.sin(ang)),
                       QPointF(cx + (rv + ln) * math.cos(ang), cy - (rv + ln) * math.sin(ang)))

        # iris plates — eight gunmetal blades around the sphere
        ri, ro = r0 * 1.08, r0 * 1.30
        pg = QRadialGradient(cx, cy, ro)
        pg.setColorAt(0.70, QColor("#17181c"))
        pg.setColorAt(1.00, QColor("#2c2f36"))
        p.setBrush(QBrush(pg))
        p.setPen(QPen(qcol(C.EDGE_HI), 1))
        for i in range(8):
            a0 = self._rot * 0.12 + i * 45.0
            hw_i, hw_o = 17.0, 15.0
            path = QPainterPath()
            for j, (rad, da) in enumerate([(ri, -hw_i), (ro, -hw_o), (ro, hw_o), (ri, hw_i)]):
                ang = math.radians(a0 + da)
                pt = QPointF(cx + rad * math.cos(ang), cy - rad * math.sin(ang))
                path.moveTo(pt) if j == 0 else path.lineTo(pt)
            path.closeSubpath()
            p.drawPath(path)
        p.setPen(QPen(A(40 + 120 * glow), 1.2))
        for i in range(8):
            a0 = self._rot * 0.12 + i * 45.0
            a1, a2 = math.radians(a0 - 17.0), math.radians(a0 + 17.0)
            p.drawLine(QPointF(cx + ri * math.cos(a1), cy - ri * math.sin(a1)),
                       QPointF(cx + ri * math.cos(a2), cy - ri * math.sin(a2)))

        # sphere
        sg = QRadialGradient(cx - r0 * 0.30, cy - r0 * 0.38, r0 * 1.25)
        sg.setColorAt(0.0, QColor("#363840"))
        sg.setColorAt(0.45, QColor("#17181c"))
        sg.setColorAt(1.0, QColor("#060607"))
        p.setBrush(QBrush(sg))
        p.setPen(QPen(A(50 + 130 * glow), 1.5))
        p.drawEllipse(QPointF(cx, cy), r0, r0)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(qcol(C.EDGE, 200), 1))
        p.drawEllipse(QPointF(cx, cy), r0 * 0.86, r0 * 0.86)

        # eye — lens-shaped slit
        half_w = r0 * 0.80
        h = max(1.2, r0 * 0.9 * self._open * (1.0 + 0.35 * self._amp))

        def lens(hw: float, hh: float) -> QPainterPath:
            lp = QPainterPath()
            lp.moveTo(cx - hw, cy)
            lp.quadTo(cx, cy - 2 * hh, cx + hw, cy)
            lp.quadTo(cx, cy + 2 * hh, cx - hw, cy)
            lp.closeSubpath()
            return lp

        p.setPen(Qt.PenStyle.NoPen)
        for i in (3, 2, 1):
            p.setBrush(QBrush(A(24 * glow * (4 - i))))
            p.drawPath(lens(half_w * (1 + 0.07 * i), h * (1 + 0.40 * i) + i))

        eg = QRadialGradient(cx, cy, half_w)
        eg.setColorAt(0.00, _mix(C.HOT, C.ONLINE, self._cold))
        eg.setColorAt(0.28, acc)
        eg.setColorAt(0.72, _mix(C.EMBER, "#3a3d46", self._cold))
        eg.setColorAt(1.00, QColor("#1a0508"))
        p.setBrush(QBrush(eg))
        p.drawPath(lens(half_w, h))

        # anamorphic flare
        fw = half_w * 1.7
        fl = QLinearGradient(cx - fw, cy, cx + fw, cy)
        fl.setColorAt(0.0, A(0))
        fl.setColorAt(0.5, A(150 * glow))
        fl.setColorAt(1.0, A(0))
        p.setPen(QPen(QBrush(fl), 1.2))
        p.drawLine(QPointF(cx - fw, cy), QPointF(cx + fw, cy))

        # state readout
        info = _STATE_PROFILE[eff]
        ly = cy + R + 16
        p.setFont(_font(15, QFont.Weight.Bold, spacing=7))
        p.setPen(QPen(acc if eff != "INITIALISING" else QColor(C.TEXT_MED)))
        p.drawText(QRectF(0, ly, W, 28), Qt.AlignmentFlag.AlignCenter, info["label"].upper())
        p.setPen(QPen(A(220), 2))
        p.drawLine(QPointF(cx - 18, ly + 33), QPointF(cx + 18, ly + 33))
        p.setFont(_font(9, mono=True))
        p.setPen(QPen(QColor(C.TEXT_DIM)))
        p.drawText(QRectF(0, ly + 38, W, 18), Qt.AlignmentFlag.AlignCenter, info["sub"])
        p.end()


# ─────────────────────────────────────────────────────────────────────────
# Telemetry row — hairline gauge with optional sparkline
# ─────────────────────────────────────────────────────────────────────────
class TelemetryRow(QWidget):
    def __init__(self, label: str, spark: bool = False, parent=None):
        super().__init__(parent)
        self._label = label
        self._spark = spark
        self._value = 0.0
        self._text  = "--"
        self._hist: list[float] = []
        self.setFixedHeight(30)

    def set_value(self, pct: float, text: str) -> None:
        self._value = max(0.0, min(100.0, pct))
        self._text  = text
        if self._spark:
            self._hist.append(self._value)
            self._hist = self._hist[-32:]
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        na = (self._text in ("--", "N/A"))

        p.setFont(_font(8, mono=True))
        p.setPen(QPen(QColor(C.TEXT_DIM)))
        p.drawText(QRectF(0, 0, 56, H - 8), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._label)

        hot = self._value > 85
        p.setFont(_font(9, QFont.Weight.DemiBold, mono=True))
        p.setPen(QPen(QColor(C.TEXT_DIM if na else (C.RED if hot else C.TEXT))))
        p.drawText(QRectF(W - 70, 0, 70, H - 8), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._text)

        if self._spark and len(self._hist) > 1:
            x0, x1 = 58.0, W - 78.0
            if x1 - x0 > 20:
                step = (x1 - x0) / (len(self._hist) - 1)
                path = QPainterPath()
                for i, v in enumerate(self._hist):
                    pt = QPointF(x0 + i * step, (H - 10) - (v / 100.0) * (H - 18))
                    path.moveTo(pt) if i == 0 else path.lineTo(pt)
                p.setPen(QPen(qcol(C.CRIMSON, 170), 1.2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)

        by = H - 5
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(qcol(C.EDGE)))
        p.drawRect(QRectF(0, by, W, 2))
        fw = W * self._value / 100.0
        if fw > 0 and not na:
            g = QLinearGradient(0, 0, W, 0)
            g.setColorAt(0.0, QColor(C.EMBER))
            g.setColorAt(1.0, QColor(C.RED))
            p.setBrush(QBrush(g))
            p.drawRect(QRectF(0, by, fw, 2))


# ─────────────────────────────────────────────────────────────────────────
# Subsystem row — LLM / STT / TTS status
# ─────────────────────────────────────────────────────────────────────────
class SubsystemRow(QWidget):
    _WORDS = {"idle": "Idle", "loading": "Loading", "ready": "Online", "error": "Fault"}

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._title  = title
        self._detail = "--"
        self._state  = "idle"
        self._blink  = True
        self.setFixedHeight(46)
        self._tmr = QTimer(self)
        self._tmr.timeout.connect(self._on_blink)

    def _on_blink(self):
        self._blink = not self._blink
        self.update()

    def set_detail(self, text: str) -> None:
        self._detail = text or "--"
        self.update()

    def set_state(self, state: str) -> None:
        self._state = state
        if state == "loading":
            if not self._tmr.isActive():
                self._tmr.start(450)
        else:
            self._tmr.stop()
            self._blink = True
        self.update()

    def state(self) -> str:
        return self._state

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        st = self._state

        cy = H / 2 - 1
        p.setPen(Qt.PenStyle.NoPen)
        if st == "ready":
            p.setBrush(QBrush(qcol(C.ONLINE, 40)))
            p.drawEllipse(QPointF(6, cy), 6, 6)
            p.setBrush(QBrush(qcol(C.ONLINE)))
            p.drawEllipse(QPointF(6, cy), 3, 3)
            col = C.ONLINE
        elif st == "loading":
            p.setBrush(QBrush(qcol(C.AMBER, 255 if self._blink else 70)))
            p.drawEllipse(QPointF(6, cy), 3, 3)
            col = C.AMBER
        elif st == "error":
            p.setBrush(QBrush(qcol(C.RED, 50)))
            p.drawEllipse(QPointF(6, cy), 6, 6)
            p.setBrush(QBrush(qcol(C.RED)))
            p.drawEllipse(QPointF(6, cy), 3, 3)
            col = C.RED
        else:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(qcol(C.EDGE_HI), 1))
            p.drawEllipse(QPointF(6, cy), 3, 3)
            col = C.TEXT_DIM

        p.setFont(_font(9.5, QFont.Weight.DemiBold))
        p.setPen(QPen(QColor(C.TEXT)))
        p.drawText(QRectF(22, 5, W - 90, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._title)

        p.setFont(_font(8, QFont.Weight.DemiBold, mono=True))
        p.setPen(QPen(QColor(col)))
        p.drawText(QRectF(W - 70, 5, 70, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._WORDS.get(st, ""))

        f = _font(8, mono=True)
        p.setFont(f)
        p.setPen(QPen(QColor(C.TEXT_DIM)))
        text = QFontMetrics(f).elidedText(self._detail, Qt.TextElideMode.ElideRight, int(W - 24))
        p.drawText(QRectF(22, 24, W - 22, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)

        p.setPen(QPen(qcol(C.EDGE, 120), 1))
        p.drawLine(0, H - 1, W, H - 1)


# ─────────────────────────────────────────────────────────────────────────
# Conversation — user commands and ULTRON responses only
# ─────────────────────────────────────────────────────────────────────────
class _Message(QFrame):
    def __init__(self, who: str, text: str, ultron: bool, parent=None):
        super().__init__(parent)
        self.setObjectName("msg")
        rule = C.CRIMSON if ultron else C.EDGE_HI
        self.setStyleSheet(f"QFrame#msg {{ background: transparent; border: none; "
                           f"border-left: 2px solid {rule}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 1, 0, 1)
        lay.setSpacing(3)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(_label(who, 9, C.RED if ultron else C.TEXT_MED,
                              weight=QFont.Weight.DemiBold, spacing=1.2))
        head.addStretch()
        head.addWidget(_label(time.strftime("%H:%M:%S"), 7.5, C.TEXT_DIM, mono=True))
        lay.addLayout(head)

        self.body = QLabel(text)
        self.body.setTextFormat(Qt.TextFormat.PlainText)   # model output is never parsed as HTML
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.setFont(_font(10.5))
        self.body.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.body.setStyleSheet(f"color: {C.TEXT if ultron else C.TEXT_MED}; "
                                f"background: transparent; border: none;")
        lay.addWidget(self.body)


class ConversationView(QScrollArea):
    _MAX_MESSAGES = 150

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet(f"""
            QScrollArea {{ background: transparent; border: none; }}
            QScrollBar:vertical {{ background: transparent; width: 6px; border: none; }}
            QScrollBar::handle:vertical {{ background: {C.EDGE_HI}; min-height: 24px; }}
            QScrollBar::handle:vertical:hover {{ background: {C.CRIMSON}; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        """)
        host = QWidget()
        host.setStyleSheet("background: transparent;")
        self._lay = QVBoxLayout(host)
        self._lay.setContentsMargins(2, 4, 10, 4)
        self._lay.setSpacing(16)
        self._empty = _label("No conversation yet. Speak, or type a command below.",
                             9.5, C.TEXT_DIM)
        self._empty.setWordWrap(True)
        self._lay.addWidget(self._empty)
        self._lay.addStretch(1)
        self.setWidget(host)

        self._typing: list[list] = []          # [message, full_text, pos]
        self._type_tmr = QTimer(self)
        self._type_tmr.timeout.connect(self._type_step)

    def _at_bottom(self) -> bool:
        bar = self.verticalScrollBar()
        return bar.value() >= bar.maximum() - 28

    def _stick(self) -> None:
        bar = self.verticalScrollBar()
        QTimer.singleShot(0, lambda: bar.setValue(bar.maximum()))

    def add_message(self, who: str, text: str) -> None:
        """who: 'user' | 'ai'."""
        text = text.strip()
        if not text:
            return
        stick = self._at_bottom()
        self._empty.hide()
        ultron = (who == "ai")
        msg = _Message("Ultron" if ultron else "You", "" if ultron else text, ultron)
        self._lay.insertWidget(self._lay.count() - 1, msg)
        if ultron:
            self._typing.append([msg, text, 0])
            if not self._type_tmr.isActive():
                self._type_tmr.start(30)
        while self._lay.count() - 2 > self._MAX_MESSAGES:      # empty label + stretch
            item = self._lay.takeAt(1)
            if item and item.widget():
                item.widget().deleteLater()
        if stick:
            self._stick()

    def _type_step(self) -> None:
        if not self._typing:
            self._type_tmr.stop()
            return
        stick = self._at_bottom()
        still: list[list] = []
        for entry in self._typing:
            msg, full, pos = entry
            pos = min(len(full), pos + max(3, len(full) // 50))
            try:
                msg.body.setText(full[:pos])
            except RuntimeError:          # widget trimmed away while typing
                continue
            if pos < len(full):
                entry[2] = pos
                still.append(entry)
        self._typing = still
        if stick:
            self._stick()


# ─────────────────────────────────────────────────────────────────────────
# System events — tool activity, subsystem messages, faults
# ─────────────────────────────────────────────────────────────────────────
class SystemLog(QPlainTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(600)
        self.setFont(_font(8.5, mono=True))
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet(f"""
            QPlainTextEdit {{
                background: {C.PANEL}; color: {C.TEXT_MED};
                border: 1px solid {C.EDGE}; padding: 6px;
                selection-background-color: {C.EMBER};
            }}
            QScrollBar:vertical {{ background: transparent; width: 6px; border: none; }}
            QScrollBar::handle:vertical {{ background: {C.EDGE_HI}; min-height: 24px; }}
            QScrollBar::handle:vertical:hover {{ background: {C.CRIMSON}; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        """)

    _KIND = {
        "sys":  (C.TEXT_MED, ""),
        "tool": (C.RED,      ""),
        "file": (C.ONLINE,   ""),
        "err":  (C.RED,      "fault  "),
    }

    def add(self, kind: str, text: str) -> None:
        bar = self.verticalScrollBar()
        stick = bar.value() >= bar.maximum() - 20
        color, prefix = self._KIND.get(kind, self._KIND["sys"])
        cur = self.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        if not self.document().isEmpty():
            cur.insertText("\n")
        f_ts = QTextCharFormat(); f_ts.setForeground(QBrush(QColor(C.TEXT_DIM)))
        cur.insertText(time.strftime("%H:%M:%S") + "  ", f_ts)
        f_tx = QTextCharFormat(); f_tx.setForeground(QBrush(QColor(color)))
        if kind == "err":
            f_tx.setFontWeight(QFont.Weight.DemiBold)
        cur.insertText(prefix + text, f_tx)
        if stick:
            bar.setValue(bar.maximum())


# ─────────────────────────────────────────────────────────────────────────
# File input — drag & drop / click to browse
# ─────────────────────────────────────────────────────────────────────────
_FILE_LABELS = {
    "image": "IMG", "video": "VID", "audio": "AUD", "pdf": "PDF", "word": "DOC",
    "excel": "XLS", "code": "SRC", "archive": "ZIP", "pptx": "PPT", "text": "TXT",
    "data": "DAT", "unknown": "FILE",
}
_EXT_TO_CAT = {
    **dict.fromkeys(["jpg","jpeg","png","gif","webp","bmp","tiff","svg","ico"], "image"),
    **dict.fromkeys(["mp4","avi","mov","mkv","wmv","flv","webm","m4v"],         "video"),
    **dict.fromkeys(["mp3","wav","ogg","m4a","aac","flac","wma","opus"],        "audio"),
    **dict.fromkeys(["pdf"],                                                     "pdf"),
    **dict.fromkeys(["doc","docx"],                                              "word"),
    **dict.fromkeys(["xls","xlsx","ods"],                                        "excel"),
    **dict.fromkeys(["ppt","pptx"],                                              "pptx"),
    **dict.fromkeys(["py","js","ts","jsx","tsx","html","css","java","c","cpp",
                     "cs","go","rs","rb","php","swift","kt","sh","sql","lua"],   "code"),
    **dict.fromkeys(["zip","rar","tar","gz","7z","bz2","xz"],                   "archive"),
    **dict.fromkeys(["txt","md","rst","log"],                                    "text"),
    **dict.fromkeys(["csv","tsv","json","xml"],                                  "data"),
}


def _file_category(path: Path) -> str:
    return _EXT_TO_CAT.get(path.suffix.lower().lstrip("."), "unknown")


def _fmt_size(size: int) -> str:
    if   size < 1024:    return f"{size} B"
    elif size < 1024**2: return f"{size/1024:.1f} KB"
    elif size < 1024**3: return f"{size/1024**2:.1f} MB"
    else:                return f"{size/1024**3:.1f} GB"


class FileDropZone(QWidget):
    file_selected = pyqtSignal(str)
    file_cleared  = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(58)
        self._current_file: str | None = None
        self._hovering  = False
        self._drag_over = False
        self._dash_offset = 0.0
        # dash animation runs only while hovered / dragged over
        self._anim_tmr = QTimer(self)
        self._anim_tmr.timeout.connect(self._animate)

    def _animate(self):
        self._dash_offset = (self._dash_offset + 0.6) % 12
        self.update()

    def _sync_anim(self):
        if (self._hovering or self._drag_over) and not self._anim_tmr.isActive():
            self._anim_tmr.start(50)
        elif not (self._hovering or self._drag_over):
            self._anim_tmr.stop()

    def dragEnterEvent(self, e: QDragEnterEvent):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._drag_over = True
            self._sync_anim(); self.update()

    def dragLeaveEvent(self, e):
        self._drag_over = False
        self._sync_anim(); self.update()

    def dropEvent(self, e: QDropEvent):
        self._drag_over = False
        urls = e.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if Path(path).is_file():
                self._set_file(path)
        self._sync_anim(); self.update()

    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        if self._current_file and e.position().x() > self.width() - 34:
            self.clear_file()
        else:
            self._browse()

    def enterEvent(self, e):
        self._hovering = True
        self._sync_anim(); self.update()

    def leaveEvent(self, e):
        self._hovering = False
        self._sync_anim(); self.update()

    def current_file(self) -> str | None:
        return self._current_file

    def clear_file(self):
        self._current_file = None
        self.update()
        self.file_cleared.emit()

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select a file for ULTRON", str(Path.home()),
            "All Files (*.*);;"
            "Images (*.jpg *.jpeg *.png *.gif *.webp *.bmp *.svg);;"
            "Documents (*.pdf *.docx *.txt *.md *.pptx);;"
            "Data (*.csv *.xlsx *.json *.xml);;"
            "Code (*.py *.js *.ts *.html *.css *.java *.cpp *.go);;"
            "Audio (*.mp3 *.wav *.ogg *.m4a *.aac *.flac);;"
            "Video (*.mp4 *.avi *.mov *.mkv *.wmv *.webm);;"
            "Archives (*.zip *.rar *.tar *.gz *.7z)",
        )
        if path:
            self._set_file(path)

    def _set_file(self, path: str):
        self._current_file = path
        self.update()
        self.file_selected.emit(path)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        rect = QRectF(0.5, 0.5, W - 1, H - 1)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(qcol(C.EMBER_D if self._drag_over else
                               (C.PANEL2 if self._hovering else C.PANEL))))
        p.drawRect(rect)

        if self._current_file:   bc = qcol(C.ONLINE, 150)
        elif self._drag_over:    bc = qcol(C.RED, 255)
        elif self._hovering:     bc = qcol(C.CRIMSON, 200)
        else:                    bc = qcol(C.EDGE_HI, 200)
        pen = QPen(bc, 1, Qt.PenStyle.DashLine)
        pen.setDashOffset(self._dash_offset)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(rect)

        if self._current_file:
            self._paint_file(p, W, H)
        elif self._drag_over:
            p.setFont(_font(9.5, QFont.Weight.DemiBold))
            p.setPen(QPen(QColor(C.RED)))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Release to load file")
        else:
            p.setFont(_font(9.5))
            p.setPen(QPen(QColor(C.TEXT if self._hovering else C.TEXT_MED)))
            p.drawText(QRectF(0, 10, W, 20), Qt.AlignmentFlag.AlignCenter,
                       "Drop a file here, or click to browse")
            p.setFont(_font(7.5, mono=True))
            p.setPen(QPen(QColor(C.TEXT_DIM)))
            p.drawText(QRectF(0, 31, W, 16), Qt.AlignmentFlag.AlignCenter,
                       "images · audio · video · pdf · docs · code · data")

    def _paint_file(self, p: QPainter, W: int, H: int) -> None:
        path = Path(self._current_file)
        cat  = _file_category(path)
        try:
            size_str = _fmt_size(path.stat().st_size)
        except OSError:
            size_str = "--"

        badge = QRectF(10, H / 2 - 15, 42, 30)
        p.setPen(QPen(qcol(C.CRIMSON), 1))
        p.setBrush(QBrush(qcol(C.EMBER_D)))
        p.drawRect(badge)
        p.setFont(_font(8.5, QFont.Weight.Bold, mono=True))
        p.setPen(QPen(QColor(C.RED)))
        p.drawText(badge, Qt.AlignmentFlag.AlignCenter, _FILE_LABELS.get(cat, "FILE"))

        tx, tw = 64.0, W - 64.0 - 38.0
        f = _font(9.5, QFont.Weight.DemiBold)
        p.setFont(f)
        p.setPen(QPen(QColor(C.TEXT)))
        name = QFontMetrics(f).elidedText(path.name, Qt.TextElideMode.ElideMiddle, int(tw))
        p.drawText(QRectF(tx, 9, tw, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
        p.setFont(_font(8, mono=True))
        p.setPen(QPen(QColor(C.TEXT_DIM)))
        ext = path.suffix.upper().lstrip(".") or "FILE"
        p.drawText(QRectF(tx, 29, tw, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   f"{ext}  ·  {size_str}")

        p.setFont(_font(10, QFont.Weight.Bold))
        p.setPen(QPen(qcol(C.TEXT_MED)))
        p.drawText(QRectF(W - 34, 0, 28, H), Qt.AlignmentFlag.AlignCenter, "✕")


# ─────────────────────────────────────────────────────────────────────────
# Command input — a QLineEdit that reports focus changes to its frame
# ─────────────────────────────────────────────────────────────────────────
class _CommandEdit(QLineEdit):
    focus_changed = pyqtSignal(bool)

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self.focus_changed.emit(True)

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.focus_changed.emit(False)


# ─────────────────────────────────────────────────────────────────────────
# Setup / configuration overlay — same fields, keys and behaviour as before
# ─────────────────────────────────────────────────────────────────────────
class SetupOverlay(QWidget):
    # Emits a JSON string containing the full config dict
    done = pyqtSignal(str)

    def __init__(self, parent=None, initial: dict | None = None, mode: str = "init"):
        super().__init__(parent)
        self._mode = mode
        _init = initial or {}
        self.setObjectName("setupOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"""
            QWidget#setupOverlay {{
                background: rgba(8, 9, 11, 250);
                border: 1px solid {C.EDGE_HI};
                border-top: 2px solid {C.CRIMSON};
            }}
        """)

        self._sel_stt          = _init.get("stt_engine",    "whisper")
        self._sel_tts          = _init.get("tts_engine",    "edgetts")
        self._sel_llm_provider = _init.get("llm_provider",  "ollama")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 20, 26, 20)
        layout.setSpacing(7)

        def _lbl(txt, sz=8.5, col=C.TEXT_MED, align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter):
            return _label(txt, sz, col, align=align)

        def _caption(txt):
            return _label(txt, 8, C.TEXT_DIM, weight=QFont.Weight.DemiBold, spacing=1.5)

        def _input(placeholder="", pw=False, fixed_h=30):
            w = QLineEdit()
            w.setPlaceholderText(placeholder)
            w.setFixedHeight(fixed_h)
            if pw:
                w.setEchoMode(QLineEdit.EchoMode.Password)
            w.setStyleSheet(_INPUT_QSS)
            return w

        def _toggle_row(keys_labels: list, getter, setter):
            row = QHBoxLayout(); row.setSpacing(6)
            btns: dict[str, QPushButton] = {}

            def _click(k):
                setter(k)
                for bk, b in btns.items():
                    _style_seg(b, bk == k)

            for k, lbl in keys_labels:
                b = QPushButton(lbl)
                b.setFixedHeight(28)
                b.setFont(_font(9, QFont.Weight.DemiBold))
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.clicked.connect(lambda _, kk=k: _click(kk))
                row.addWidget(b)
                btns[k] = b
            _click(getter())
            return row, btns

        # ── Header ─────────────────────────────────────────────────────── #
        if mode == "config":
            layout.addWidget(_label("Configuration", 14, C.TEXT, weight=QFont.Weight.Bold, spacing=3))
            layout.addWidget(_lbl("Update ULTRON settings, then apply."))
        else:
            layout.addWidget(_label("Initialisation required", 14, C.TEXT, weight=QFont.Weight.Bold, spacing=3))
            layout.addWidget(_lbl("Configure ULTRON before first boot."))
        layout.addSpacing(2)
        layout.addWidget(_hairline())

        # ── STT ────────────────────────────────────────────────────────── #
        layout.addWidget(_caption("SPEECH RECOGNITION"))
        stt_row, self._stt_btns = _toggle_row(
            [("whisper", "Whisper"), ("vosk", "Vosk")],
            lambda: self._sel_stt,
            self._set_stt,
        )
        layout.addLayout(stt_row)

        stt_detail = QHBoxLayout(); stt_detail.setSpacing(6)
        stt_detail.addWidget(_lbl("Model", align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))

        self._whisper_combo = QComboBox()
        self._whisper_combo.setFixedHeight(30)
        self._whisper_combo.setStyleSheet(_COMBO_QSS)
        for m in ["tiny", "base", "small", "medium", "large-v3"]:
            self._whisper_combo.addItem(m)
        _cur_model = _init.get("stt_model", "base")
        _idx = self._whisper_combo.findText(_cur_model)
        self._whisper_combo.setCurrentIndex(_idx if _idx >= 0 else 1)
        stt_detail.addWidget(self._whisper_combo)

        self._vosk_model_input = _input("model dir path  (leave empty for auto-download)")
        self._vosk_model_input.setText(_init.get("vosk_model_path", ""))
        stt_detail.addWidget(self._vosk_model_input)
        layout.addLayout(stt_detail)

        self._whisper_combo.setVisible(self._sel_stt == "whisper")
        self._vosk_model_input.setVisible(self._sel_stt == "vosk")

        stt_lang_row = QHBoxLayout(); stt_lang_row.setSpacing(6)
        stt_lang_row.addWidget(_lbl("Language", align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))
        self._stt_lang_input = _input("auto  (or: tr / en / de / fr / es / zh …)")
        self._stt_lang_input.setText(_init.get("stt_language", "auto"))
        stt_lang_row.addWidget(self._stt_lang_input)
        layout.addLayout(stt_lang_row)
        layout.addSpacing(2)
        layout.addWidget(_hairline())

        # ── LLM ────────────────────────────────────────────────────────── #
        layout.addWidget(_caption("LANGUAGE MODEL"))
        llm_prov_row, self._llm_prov_btns = _toggle_row(
            [("ollama", "Ollama"), ("openai", "LM Studio / OpenAI")],
            lambda: self._sel_llm_provider,
            self._set_llm_provider,
        )
        layout.addLayout(llm_prov_row)

        _ollama_hint = "ollama.com  ·  run: ollama pull qwen2.5:3b"
        _openai_hint = "lmstudio.ai  ·  start Local Server first, then pick model"
        self._llm_hint_lbl = _label(
            _openai_hint if self._sel_llm_provider == "openai" else _ollama_hint,
            8, C.TEXT_DIM, mono=True,
        )
        layout.addWidget(self._llm_hint_lbl)

        llm_row = QHBoxLayout(); llm_row.setSpacing(6)
        llm_row.addWidget(_lbl("URL", align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))
        _default_url = _init.get("llm_url",
                                 "http://localhost:1234" if self._sel_llm_provider == "openai"
                                 else "http://localhost:11434")
        self._llm_url_input = _input(
            "http://localhost:1234" if self._sel_llm_provider == "openai"
            else "http://localhost:11434"
        )
        self._llm_url_input.setText(_default_url)
        llm_row.addWidget(self._llm_url_input, stretch=2)
        llm_row.addWidget(_lbl("Model", align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))
        self._llm_model_input = _input("e.g.  qwen2.5:3b  /  llama3.2  /  mistral")
        self._llm_model_input.setText(_init.get("llm_model", ""))
        llm_row.addWidget(self._llm_model_input, stretch=2)
        layout.addLayout(llm_row)
        layout.addSpacing(2)
        layout.addWidget(_hairline())

        # ── TTS ────────────────────────────────────────────────────────── #
        layout.addWidget(_caption("VOICE SYNTHESIS"))
        tts_row, self._tts_btns = _toggle_row(
            [("edgetts", "EdgeTTS"), ("kokoro", "Kokoro"), ("elevenlabs", "ElevenLabs")],
            lambda: self._sel_tts,
            self._set_tts,
        )
        layout.addLayout(tts_row)

        voice_row = QHBoxLayout(); voice_row.setSpacing(6)
        self._voice_lbl = _lbl("Voice", align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        voice_row.addWidget(self._voice_lbl)

        self._tts_voice_input = _input("en-US-GuyNeural")
        self._tts_voice_input.setText(_init.get("tts_voice", "en-US-GuyNeural"))
        voice_row.addWidget(self._tts_voice_input)

        # Kokoro: dropdown with predefined voices (hidden unless Kokoro selected)
        self._kokoro_combo = QComboBox()
        self._kokoro_combo.setFixedHeight(30)
        self._kokoro_combo.setStyleSheet(_COMBO_QSS)
        _KOKORO_VOICES = [
            ("af_heart",    "af_heart  — EN-F warm (recommended)"),
            ("af_sky",      "af_sky  — EN-F clear"),
            ("af_bella",    "af_bella  — EN-F bella"),
            ("af_sarah",    "af_sarah  — EN-F sarah"),
            ("am_adam",     "am_adam  — EN-M adam"),
            ("am_michael",  "am_michael  — EN-M michael"),
            ("bf_emma",     "bf_emma  — UK-F emma"),
            ("bf_isabella", "bf_isabella  — UK-F isabella"),
            ("bm_george",   "bm_george  — UK-M george"),
            ("bm_lewis",    "bm_lewis  — UK-M lewis"),
            ("jf_alpha",    "jf_alpha  — Japanese Female"),
            ("jm_kumo",     "jm_kumo  — Japanese Male"),
        ]
        for val, display in _KOKORO_VOICES:
            self._kokoro_combo.addItem(display, userData=val)
        _cur_voice = _init.get("tts_voice", "af_heart")
        for i in range(self._kokoro_combo.count()):
            if self._kokoro_combo.itemData(i) == _cur_voice:
                self._kokoro_combo.setCurrentIndex(i)
                break
        self._kokoro_combo.setVisible(False)  # shown only when Kokoro active
        voice_row.addWidget(self._kokoro_combo)
        layout.addLayout(voice_row)

        # Kokoro speed — only visible when Kokoro is selected
        self._kokoro_speed_widget = QWidget()
        self._kokoro_speed_widget.setStyleSheet("background: transparent;")
        ks_row = QHBoxLayout(self._kokoro_speed_widget)
        ks_row.setContentsMargins(0, 0, 0, 0)
        ks_row.setSpacing(6)
        ks_row.addWidget(_lbl("Speed", align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))
        self._kokoro_speed_combo = QComboBox()
        self._kokoro_speed_combo.setFixedHeight(30)
        self._kokoro_speed_combo.setStyleSheet(_COMBO_QSS)
        for val, label in [
            ("0.8",  "0.8×  — Slow"),
            ("1.0",  "1.0×  — Normal"),
            ("1.1",  "1.1×  — Slightly fast"),
            ("1.2",  "1.2×  — Fast (recommended)"),
            ("1.3",  "1.3×  — Faster"),
            ("1.5",  "1.5×  — Very fast"),
        ]:
            self._kokoro_speed_combo.addItem(label, userData=val)
        _cur_speed = str(_init.get("tts_speed", "1.2"))
        for i in range(self._kokoro_speed_combo.count()):
            if self._kokoro_speed_combo.itemData(i) == _cur_speed:
                self._kokoro_speed_combo.setCurrentIndex(i)
                break
        ks_row.addWidget(self._kokoro_speed_combo)
        layout.addWidget(self._kokoro_speed_widget)

        # ElevenLabs key — only visible when ElevenLabs is selected
        self._el_key_widget = QWidget()
        self._el_key_widget.setStyleSheet("background: transparent;")
        el_row = QHBoxLayout(self._el_key_widget)
        el_row.setContentsMargins(0, 0, 0, 0)
        el_row.setSpacing(6)
        el_row.addWidget(_lbl("API key", align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))
        self._el_key_input = _input("ElevenLabs API key", pw=True)
        self._el_key_input.setText(_init.get("elevenlabs_api_key", ""))
        el_row.addWidget(self._el_key_input)
        layout.addWidget(self._el_key_widget)

        layout.addSpacing(2)
        layout.addWidget(_hairline())

        # Set correct initial state for TTS UI
        self._update_tts_ui(self._sel_tts)

        # ── Action buttons ─────────────────────────────────────────────── #
        layout.addStretch(1)
        btn_row = QHBoxLayout(); btn_row.setSpacing(8)

        if mode == "config":
            cancel_btn = QPushButton("Cancel")
            cancel_btn.setFixedHeight(36)
            cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            cancel_btn.setStyleSheet(_flat_button_qss(C.TEXT_MED, C.TEXT, C.EDGE, C.EDGE_HI))
            cancel_btn.clicked.connect(self.hide)
            btn_row.addWidget(cancel_btn)

        init_btn = QPushButton("Apply changes" if mode == "config" else "Initialise systems")
        init_btn.setFixedHeight(36)
        init_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        init_btn.setStyleSheet(f"""
            QPushButton {{
                background: {C.CRIMSON}; color: #ffffff;
                border: 1px solid {C.RED}; border-radius: 2px; padding: 0 16px;
                font-family: {_CSS_DISPLAY}; font-size: 10pt; font-weight: bold;
            }}
            QPushButton:hover {{ background: {C.RED}; }}
            QPushButton:pressed {{ background: {C.EMBER}; }}
        """)
        init_btn.clicked.connect(self._submit)
        btn_row.addWidget(init_btn, stretch=1)
        layout.addLayout(btn_row)

    # ------------------------------------------------------------------ #
    def _update_tts_ui(self, key: str) -> None:
        """Show/hide and relabel TTS fields based on selected engine."""
        if not hasattr(self, "_voice_lbl"):
            return

        is_kokoro = (key == "kokoro")

        # Kokoro uses a dropdown; other engines use a text input
        if hasattr(self, "_tts_voice_input"):
            self._tts_voice_input.setVisible(not is_kokoro)
        if hasattr(self, "_kokoro_combo"):
            self._kokoro_combo.setVisible(is_kokoro)

        if key == "elevenlabs":
            self._voice_lbl.setText("Voice ID")
            if hasattr(self, "_tts_voice_input"):
                self._tts_voice_input.setPlaceholderText("ElevenLabs voice ID")
        elif key == "kokoro":
            self._voice_lbl.setText("Voice")
        else:  # edgetts
            self._voice_lbl.setText("Voice")
            if hasattr(self, "_tts_voice_input"):
                self._tts_voice_input.setPlaceholderText(
                    "en-US-GuyNeural  /  en-GB-RyanNeural  /  tr-TR-AhmetNeural  …"
                )

        if hasattr(self, "_kokoro_speed_widget"):
            self._kokoro_speed_widget.setVisible(is_kokoro)
        if hasattr(self, "_el_key_widget"):
            self._el_key_widget.setVisible(key == "elevenlabs")

    def _set_llm_provider(self, key: str):
        self._sel_llm_provider = key
        if not hasattr(self, "_llm_prov_btns"):
            return
        for k, btn in self._llm_prov_btns.items():
            _style_seg(btn, k == key)
        # Update URL placeholder and hint to match selected provider
        if hasattr(self, "_llm_url_input"):
            if key == "openai":
                self._llm_url_input.setPlaceholderText("http://localhost:1234")
                # Only override if it still looks like an Ollama default URL
                cur = self._llm_url_input.text().strip()
                if not cur or cur == "http://localhost:11434":
                    self._llm_url_input.setText("http://localhost:1234")
            else:
                self._llm_url_input.setPlaceholderText("http://localhost:11434")
                cur = self._llm_url_input.text().strip()
                if not cur or cur == "http://localhost:1234":
                    self._llm_url_input.setText("http://localhost:11434")
        if hasattr(self, "_llm_hint_lbl"):
            if key == "openai":
                self._llm_hint_lbl.setText("lmstudio.ai  ·  start Local Server first, then pick model")
            else:
                self._llm_hint_lbl.setText("ollama.com  ·  run: ollama pull qwen2.5:3b")

    def _set_stt(self, key: str):
        self._sel_stt = key
        if not hasattr(self, "_stt_btns"):
            return
        for k, btn in self._stt_btns.items():
            _style_seg(btn, k == key)
        # Toggle model selector widgets
        if hasattr(self, "_whisper_combo"):
            self._whisper_combo.setVisible(key == "whisper")
        if hasattr(self, "_vosk_model_input"):
            self._vosk_model_input.setVisible(key == "vosk")

    def _set_tts(self, key: str):
        self._sel_tts = key
        if not hasattr(self, "_tts_btns"):
            return
        for k, btn in self._tts_btns.items():
            _style_seg(btn, k == key)
        self._update_tts_ui(key)

    def _submit(self):
        llm_model = self._llm_model_input.text().strip()
        if not llm_model:
            self._llm_model_input.setStyleSheet(
                _INPUT_QSS + f" QLineEdit {{ border: 1px solid {C.RED}; }}"
            )
            return

        # STT model: combo for Whisper, text input for Vosk
        if self._sel_stt == "whisper":
            stt_model = self._whisper_combo.currentText()
        else:
            stt_model = self._vosk_model_input.text().strip()

        # Voice: Kokoro uses dropdown, others use text input
        if self._sel_tts == "kokoro":
            tts_voice = self._kokoro_combo.currentData() or "af_heart"
            tts_speed = self._kokoro_speed_combo.currentData() or "1.2"
        else:
            tts_voice = self._tts_voice_input.text().strip() or "en-US-GuyNeural"
            tts_speed = "1.0"

        _provider = getattr(self, "_sel_llm_provider", "ollama")
        _default_url = "http://localhost:1234" if _provider == "openai" else "http://localhost:11434"
        cfg = {
            "stt_engine":         self._sel_stt,
            "stt_model":          stt_model,
            "stt_language":       self._stt_lang_input.text().strip() or "auto",
            "llm_provider":       _provider,
            "llm_url":            self._llm_url_input.text().strip() or _default_url,
            "llm_model":          llm_model,
            "tts_engine":         self._sel_tts,
            "tts_voice":          tts_voice,
            "tts_speed":          tts_speed,
            "elevenlabs_api_key": self._el_key_input.text().strip(),
        }
        if self._sel_stt == "vosk" and stt_model:
            cfg["vosk_model_path"] = stt_model
        self.done.emit(json.dumps(cfg))


# ─────────────────────────────────────────────────────────────────────────
# Startup progress overlay
# ─────────────────────────────────────────────────────────────────────────
class _ScanBar(QWidget):
    """3 px progress hairline: a sweeping segment while loading, solid when done."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(3)
        self._mode = "loading"
        self._pos  = 0.0
        self._tmr  = QTimer(self)
        self._tmr.timeout.connect(self._tick)
        self._tmr.start(30)

    def _tick(self):
        self._pos = (self._pos + 0.018) % 1.3
        self.update()

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self._tmr.stop()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        W, H = self.width(), self.height()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(qcol(C.EDGE)))
        p.drawRect(0, 0, W, H)
        if self._mode == "ready":
            p.setBrush(QBrush(qcol(C.ONLINE)))
            p.drawRect(0, 0, W, H)
        elif self._mode == "error":
            p.setBrush(QBrush(qcol(C.RED)))
            p.drawRect(0, 0, W, H)
        else:
            seg = W * 0.30
            x = (self._pos - 0.3) * W
            g = QLinearGradient(x, 0, x + seg, 0)
            g.setColorAt(0.0, qcol(C.CRIMSON, 0))
            g.setColorAt(1.0, qcol(C.RED))
            p.setBrush(QBrush(g))
            p.drawRect(QRectF(x, 0, seg, H))


class StartupPanel(QWidget):
    """Startup progress overlay — shown while components initialise."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("startupPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"""
            QWidget#startupPanel {{
                background: rgba(8, 9, 11, 244);
                border: 1px solid {C.EDGE_HI};
                border-top: 2px solid {C.CRIMSON};
            }}
        """)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(30, 24, 30, 22)
        lay.setSpacing(12)

        lay.addWidget(_label("Bringing ULTRON online", 13, C.TEXT,
                             weight=QFont.Weight.Bold, spacing=3))
        lay.addWidget(_hairline())

        self._rows: dict[str, dict] = {}
        for key, label in [
            ("stt", "Speech recognition"),
            ("llm", "Language model"),
            ("tts", "Voice synthesis"),
        ]:
            box = QVBoxLayout(); box.setSpacing(6)
            top = QHBoxLayout()
            top.addWidget(_label(label, 9.5, C.TEXT_MED))
            top.addStretch()
            st = _label("Loading", 8.5, C.AMBER, mono=True, weight=QFont.Weight.DemiBold)
            top.addWidget(st)
            box.addLayout(top)
            bar = _ScanBar()
            box.addWidget(bar)
            lay.addLayout(box)
            self._rows[key] = {"bar": bar, "status": st}

        lay.addSpacing(4)
        self._status_lbl = _label("Initialising components…", 9, C.TEXT_DIM, mono=True,
                                  align=Qt.AlignmentFlag.AlignCenter)
        self._status_lbl.setWordWrap(True)
        lay.addWidget(self._status_lbl)
        lay.addWidget(_label("All models run locally. No data leaves this device.",
                             8, C.TEXT_DIM, align=Qt.AlignmentFlag.AlignCenter))

    # Called only from the main thread (via MainWindow._startup_sig)
    def update_component(self, key: str, status: str) -> None:
        if key not in self._rows:
            return
        row = self._rows[key]
        ok = (status == "ready")
        row["bar"].set_mode("ready" if ok else "error")
        row["status"].setText("Online" if ok else "Fault")
        row["status"].setStyleSheet(
            f"color: {C.ONLINE if ok else C.RED}; background: transparent; border: none;")

    def set_status(self, text: str) -> None:
        self._status_lbl.setText(text)
        col = C.ONLINE if "online" in text.lower() else C.TEXT_DIM
        self._status_lbl.setStyleSheet(f"color: {col}; background: transparent; border: none;")


# ─────────────────────────────────────────────────────────────────────────
# Header wordmark
# ─────────────────────────────────────────────────────────────────────────
class _Wordmark(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(310, 56)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy = 34.0, 28.0

        # lens mark — the slit eye, in miniature
        g = QRadialGradient(cx, cy, 22)
        g.setColorAt(0.0, qcol(C.RED, 90))
        g.setColorAt(1.0, qcol(C.RED, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QPointF(cx, cy), 22, 22)
        lens = QPainterPath()
        lens.moveTo(cx - 15, cy)
        lens.quadTo(cx, cy - 13, cx + 15, cy)
        lens.quadTo(cx, cy + 13, cx - 15, cy)
        lens.closeSubpath()
        eg = QRadialGradient(cx, cy, 15)
        eg.setColorAt(0.0, QColor(C.HOT))
        eg.setColorAt(0.35, QColor(C.RED))
        eg.setColorAt(1.0, QColor(C.EMBER))
        p.setBrush(QBrush(eg))
        p.drawPath(lens)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(qcol(C.EDGE_HI), 1))
        p.drawEllipse(QPointF(cx, cy), 20, 20)

        p.setFont(_font(19, QFont.Weight.Bold, spacing=8))
        p.setPen(QPen(QColor(C.TEXT)))
        p.drawText(QRectF(66, 6, 240, 30), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "ULTRON")
        p.setFont(_font(8, mono=True))
        p.setPen(QPen(QColor(C.TEXT_DIM)))
        p.drawText(QRectF(67, 35, 240, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   "Autonomous local intelligence")


class MainWindow(QMainWindow):
    _log_sig     = pyqtSignal(str)
    _state_sig   = pyqtSignal(str)
    _startup_sig = pyqtSignal(str, str)   # action, data — thread-safe startup panel control
    _mute_sig    = pyqtSignal(bool)

    def __init__(self, face_path: str):
        super().__init__()
        self.setWindowTitle("ULTRON")
        self.setMinimumSize(_MIN_W, _MIN_H)

        screen = QApplication.primaryScreen().availableGeometry()
        w = max(_MIN_W, min(_DEFAULT_W, screen.width()  - 40))
        h = max(_MIN_H, min(_DEFAULT_H, screen.height() - 40))
        self.resize(w, h)
        self.move(screen.x() + (screen.width() - w) // 2,
                  screen.y() + (screen.height() - h) // 2)

        self.on_text_command  = None
        self._muted           = False
        self._current_file: str | None = None
        self._overlay: SetupOverlay | None = None
        self._startup_panel: StartupPanel | None = None
        self._on_reconfigure_cb = None

        central = QWidget()
        central.setObjectName("central")
        central.setStyleSheet(f"QWidget#central {{ background: {C.VOID}; }}")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self._left_panel = self._build_left_panel()
        body.addWidget(self._left_panel)
        self.core = UltronCore()
        self.hud  = self.core                 # legacy alias
        body.addWidget(self.core, stretch=1)
        self._right_panel = self._build_right_panel()
        body.addWidget(self._right_panel)
        root.addLayout(body, stretch=1)
        root.addWidget(self._build_footer())

        self._clock_tmr = QTimer(self)
        self._clock_tmr.timeout.connect(self._tick_clock)
        self._clock_tmr.start(1000)
        self._tick_clock()

        self._metric_tmr = QTimer(self)
        self._metric_tmr.timeout.connect(self._update_metrics)
        self._metric_tmr.start(2000)
        self._update_metrics()

        self._log_sig.connect(self._on_log)
        self._state_sig.connect(self._apply_state)
        self._startup_sig.connect(self._on_startup_sig)
        self._mute_sig.connect(self._set_muted)

        self._ready = self._check_config()
        self._refresh_details(_read_config())
        self._refresh_ops()
        if not self._ready:
            self._show_setup()

        sc_mute = QShortcut(QKeySequence("F4"), self)
        sc_mute.activated.connect(self._toggle_mute)
        sc_full = QShortcut(QKeySequence("F11"), self)
        sc_full.activated.connect(self._toggle_fullscreen)

    # ── window ───────────────────────────────────────────────────────────
    def _toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _place(self, widget: QWidget, ow: int, oh: int) -> None:
        """Centre an overlay on the central widget, never larger than the window."""
        cw = self.centralWidget()
        ow = min(ow, max(320, cw.width()  - 24))
        oh = min(oh, max(300, cw.height() - 24))
        oh = max(oh, min(widget.minimumSizeHint().height(), cw.height()))
        widget.setGeometry((cw.width() - ow) // 2, max(0, (cw.height() - oh) // 2), ow, oh)
        widget.raise_()

    _SETUP_SIZE   = (580, 640)
    _STARTUP_SIZE = (440, 330)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._overlay and self._overlay.isVisible():
            self._place(self._overlay, *self._SETUP_SIZE)
        if self._startup_panel and self._startup_panel.isVisible():
            self._place(self._startup_panel, *self._STARTUP_SIZE)

    # ── header ───────────────────────────────────────────────────────────
    def _build_header(self) -> QWidget:
        w = QWidget()
        w.setObjectName("header")
        w.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        w.setFixedHeight(56)
        w.setStyleSheet(f"QWidget#header {{ background: {C.PANEL}; "
                        f"border-bottom: 1px solid {C.EDGE}; }}")
        lay = QHBoxLayout(w)
        lay.setContentsMargins(6, 0, 18, 0)
        lay.setSpacing(10)
        lay.addWidget(_Wordmark())
        lay.addStretch()

        clock = QVBoxLayout(); clock.setSpacing(0)
        self._clock_lbl = _label("00:00:00", 14, C.TEXT, mono=True,
                                 weight=QFont.Weight.DemiBold,
                                 align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._date_lbl = _label("", 8, C.TEXT_DIM, mono=True,
                                align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        clock.addWidget(self._clock_lbl)
        clock.addWidget(self._date_lbl)
        lay.addLayout(clock)
        lay.addSpacing(10)

        cfg_btn = QPushButton("Configure")
        cfg_btn.setFixedHeight(30)
        cfg_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cfg_btn.setStyleSheet(_flat_button_qss())
        cfg_btn.clicked.connect(self._show_config)
        lay.addWidget(cfg_btn)

        fs_btn = QPushButton("Fullscreen")
        fs_btn.setFixedHeight(30)
        fs_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        fs_btn.setStyleSheet(_flat_button_qss())
        fs_btn.clicked.connect(self._toggle_fullscreen)
        lay.addWidget(fs_btn)
        return w

    def _tick_clock(self):
        self._clock_lbl.setText(time.strftime("%H:%M:%S"))
        self._date_lbl.setText(time.strftime("%a %d %b %Y"))

    # ── left rail: status + telemetry ────────────────────────────────────
    def _build_left_panel(self) -> QWidget:
        w = QWidget()
        w.setObjectName("leftPanel")
        w.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        w.setFixedWidth(_LEFT_W)
        w.setStyleSheet(f"QWidget#leftPanel {{ background: {C.PANEL}; "
                        f"border-right: 1px solid {C.EDGE}; }}")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(18, 18, 18, 14)
        lay.setSpacing(6)

        def _cap(txt):
            return _label(txt, 8, C.TEXT_DIM, weight=QFont.Weight.DemiBold, spacing=1.5)

        lay.addWidget(_cap("SYSTEM"))
        self._ops_lbl = _label("Initialising", 16, C.AMBER, weight=QFont.Weight.Bold, spacing=2)
        lay.addWidget(self._ops_lbl)
        self._ops_sub = _label("", 8.5, C.TEXT_DIM, mono=True)
        self._ops_sub.setWordWrap(True)
        lay.addWidget(self._ops_sub)
        lay.addSpacing(10)
        lay.addWidget(_hairline())
        lay.addSpacing(8)

        lay.addWidget(_cap("SUBSYSTEMS"))
        self._sub = {
            "llm": SubsystemRow("Language model"),
            "stt": SubsystemRow("Speech recognition"),
            "tts": SubsystemRow("Voice synthesis"),
        }
        for row in self._sub.values():
            lay.addWidget(row)
        lay.addSpacing(10)

        lay.addWidget(_cap("TELEMETRY"))
        self._bar_cpu = TelemetryRow("CPU", spark=True)
        self._bar_mem = TelemetryRow("RAM", spark=True)
        self._bar_gpu = TelemetryRow("GPU")
        self._bar_net = TelemetryRow("NET")
        self._bar_tmp = TelemetryRow("TEMP")
        for bar in (self._bar_cpu, self._bar_mem, self._bar_gpu, self._bar_net, self._bar_tmp):
            lay.addWidget(bar)

        lay.addStretch(1)
        lay.addWidget(_hairline())
        lay.addSpacing(4)
        self._uptime_lbl = _label("Host up  --:--", 8.5, C.TEXT_MED, mono=True)
        self._proc_lbl   = _label("Processes  --", 8.5, C.TEXT_MED, mono=True)
        os_name = {"Windows": "Windows", "Darwin": "macOS", "Linux": "Linux"}.get(_OS, _OS)
        lay.addWidget(self._uptime_lbl)
        lay.addWidget(self._proc_lbl)
        lay.addWidget(_label(f"Platform  {os_name}", 8.5, C.TEXT_MED, mono=True))
        return w

    def _refresh_details(self, cfg: dict) -> None:
        llm = cfg.get("llm_model") or "--"
        prov = {"openai": "LM Studio", "ollama": "Ollama"}.get(cfg.get("llm_provider", "ollama"), "Ollama")
        self._sub["llm"].set_detail(f"{prov} · {llm}" if cfg.get("llm_model") else "--")
        stt = cfg.get("stt_engine")
        self._sub["stt"].set_detail(
            f"{stt} · {cfg.get('stt_model') or 'auto'}" if stt else "--")
        tts = cfg.get("tts_engine")
        voice = cfg.get("tts_voice")
        self._sub["tts"].set_detail(f"{tts} · {voice}" if tts and voice else (tts or "--"))

    def _refresh_ops(self) -> None:
        states = [r.state() for r in self._sub.values()]
        if not self._ready:
            txt, col, sub = "Awaiting setup", C.AMBER, "Configuration required"
        elif "error" in states:
            txt, col, sub = "Degraded", C.RED, "Subsystem fault — see system events"
        elif all(s == "ready" for s in states):
            txt, col, sub = "Operational", C.ONLINE, "All subsystems online"
        else:
            txt, col, sub = "Initialising", C.AMBER, "Subsystems loading"
        self._ops_lbl.setText(txt)
        self._ops_lbl.setStyleSheet(f"color: {col}; background: transparent; border: none;")
        self._ops_sub.setText(sub)

    def _update_metrics(self):
        snap = _metrics.snapshot()

        cpu = snap["cpu"]
        self._bar_cpu.set_value(cpu, f"{cpu:.0f}%")
        mem = snap["mem"]
        self._bar_mem.set_value(mem, f"{mem:.0f}%")

        gpu = snap["gpu"]
        if gpu >= 0:
            self._bar_gpu.set_value(gpu, f"{gpu:.0f}%")
        else:
            self._bar_gpu.set_value(0, "N/A")

        net = snap["net"]
        net_str = f"{net * 1024:.0f}KB/s" if net < 1.0 else f"{net:.1f}MB/s"
        self._bar_net.set_value(min(100, net * 10), net_str)   # 10 MB/s = full bar

        tmp = snap["tmp"]
        if tmp >= 0:
            self._bar_tmp.set_value(min(100, tmp), f"{tmp:.0f}°C")
        else:
            self._bar_tmp.set_value(0, "N/A")

        try:
            elapsed = time.time() - psutil.boot_time()
            h = int(elapsed // 3600)
            m = int((elapsed % 3600) // 60)
            self._uptime_lbl.setText(f"Host up  {h:02d}:{m:02d}")
        except Exception:
            self._uptime_lbl.setText("Host up  --:--")
        try:
            self._proc_lbl.setText(f"Processes  {len(psutil.pids())}")
        except Exception:
            self._proc_lbl.setText("Processes  --")

    # ── right column: conversation, events, file, command ───────────────
    def _build_right_panel(self) -> QWidget:
        w = QWidget()
        w.setObjectName("rightPanel")
        w.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        w.setFixedWidth(_RIGHT_W)
        w.setStyleSheet(f"QWidget#rightPanel {{ background: {C.PANEL}; "
                        f"border-left: 1px solid {C.EDGE}; }}")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(16, 16, 16, 14)
        lay.setSpacing(8)

        def _cap(txt):
            return _label(txt, 8, C.TEXT_DIM, weight=QFont.Weight.DemiBold, spacing=1.5)

        lay.addWidget(_cap("CONVERSATION"))
        self._conv = ConversationView()
        lay.addWidget(self._conv, stretch=5)

        lay.addSpacing(2)
        lay.addWidget(_cap("SYSTEM EVENTS"))
        self._events = SystemLog()
        self._events.setMinimumHeight(96)
        lay.addWidget(self._events, stretch=3)

        lay.addSpacing(2)
        lay.addWidget(_cap("FILE INPUT"))
        self._drop_zone = FileDropZone()
        self._drop_zone.file_selected.connect(self._on_file_selected)
        self._drop_zone.file_cleared.connect(self._on_file_cleared)
        lay.addWidget(self._drop_zone)
        self._file_hint = _label("No file loaded.", 8, C.TEXT_DIM, mono=True)
        self._file_hint.setWordWrap(True)
        lay.addWidget(self._file_hint)

        lay.addSpacing(2)
        lay.addWidget(_cap("COMMAND"))
        lay.addWidget(self._build_command_row())

        self._mute_btn = QPushButton()
        self._mute_btn.setFixedHeight(32)
        self._mute_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mute_btn.clicked.connect(self._toggle_mute)
        self._style_mute_btn()
        lay.addWidget(self._mute_btn)
        return w

    def _build_command_row(self) -> QWidget:
        self._cmd_frame = QFrame()
        self._cmd_frame.setObjectName("cmd")
        self._cmd_frame.setFixedHeight(40)
        row = QHBoxLayout(self._cmd_frame)
        row.setContentsMargins(10, 0, 4, 0)
        row.setSpacing(8)
        row.addWidget(_label("›", 16, C.RED, weight=QFont.Weight.Bold))

        self._input = _CommandEdit()
        self._input.setPlaceholderText("Type a command or question…")
        self._input.setFont(_font(10.5))
        self._input.setStyleSheet(f"""
            QLineEdit {{
                background: transparent; color: {C.TEXT}; border: none;
                selection-background-color: {C.EMBER};
            }}
        """)
        self._input.returnPressed.connect(self._send)
        self._input.focus_changed.connect(
            lambda f: self._set_cmd_style("focus" if f else "idle"))
        row.addWidget(self._input, stretch=1)

        send = QPushButton("Send")
        send.setFixedSize(60, 30)
        send.setCursor(Qt.CursorShape.PointingHandCursor)
        send.setStyleSheet(_flat_button_qss(C.TEXT, C.TEXT, C.CRIMSON, C.RED))
        send.clicked.connect(self._send)
        row.addWidget(send)
        self._set_cmd_style("idle")
        return self._cmd_frame

    def _set_cmd_style(self, mode: str) -> None:
        border, bg = {
            "idle":  (C.EDGE,    C.PANEL2),
            "focus": (C.CRIMSON, C.PANEL2),
            "flash": (C.RED,     C.EMBER_D),
        }[mode]
        self._cmd_frame.setStyleSheet(
            f"QFrame#cmd {{ background: {bg}; border: 1px solid {border}; }}")

    def _build_footer(self) -> QWidget:
        w = QWidget()
        w.setObjectName("footer")
        w.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        w.setFixedHeight(24)
        w.setStyleSheet(f"QWidget#footer {{ background: {C.VOID}; "
                        f"border-top: 1px solid {C.EDGE}; }}")
        lay = QHBoxLayout(w)
        lay.setContentsMargins(16, 0, 16, 0)
        lay.addWidget(_label("F4  mute microphone      F11  fullscreen      Enter  send",
                             8, C.TEXT_DIM, mono=True))
        lay.addStretch()
        lay.addWidget(_label("ULTRON  ·  local intelligence", 8, C.TEXT_DIM, mono=True))
        return w

    # ── log routing (main thread, via _log_sig) ──────────────────────────
    def _on_log(self, text: str) -> None:
        raw = (text or "").strip()
        if not raw:
            return
        self.core.touch()
        low = raw.lower()

        for prefix, who in (("you:", "user"), ("ultron:", "ai"), ("ultron:", "ai")):
            if low.startswith(prefix):
                self._conv.add_message(who, raw[len(prefix):])
                return

        if low.startswith("sys:"):
            body = raw[4:].strip()
            self._events.add("tool" if body.startswith("▶") else "sys", body)
        elif low.startswith("file:"):
            self._events.add("file", raw[5:].strip())
        elif low.startswith("err:"):
            self._events.add("err", raw[4:].strip())
        elif low.startswith("err") or "error" in low or "failed" in low:
            self._events.add("err", raw)
        else:
            self._events.add("sys", raw)

    def _sys(self, text: str, kind: str = "sys") -> None:
        """Log a UI-originated event (main thread only)."""
        self._events.add(kind, text)

    # ── startup panel (thread-safe via _startup_sig) ─────────────────────
    def _on_startup_sig(self, action: str, data: str) -> None:
        """Runs on the main thread — handles all startup panel state changes."""
        if action == "show":
            for row in self._sub.values():
                row.set_state("loading")
            self._create_startup_panel()
            self._refresh_ops()
        elif action in ("ready", "error"):
            if data in self._sub:
                self._sub[data].set_state("ready" if action == "ready" else "error")
            if self._startup_panel:
                self._startup_panel.update_component(data, action)
            self._refresh_ops()
        elif action == "status":
            if self._startup_panel:
                self._startup_panel.set_status(data)
        elif action == "hide":
            if self._startup_panel:
                # Brief pause so the final "Online" state is visible
                QTimer.singleShot(1200, self._destroy_startup_panel)

    def _create_startup_panel(self) -> None:
        if self._startup_panel and self._startup_panel.isVisible():
            return
        panel = StartupPanel(self.centralWidget())
        self._place(panel, *self._STARTUP_SIZE)
        panel.show()
        panel.raise_()
        self._startup_panel = panel

    def _destroy_startup_panel(self) -> None:
        if self._startup_panel:
            self._startup_panel.hide()
            self._startup_panel.deleteLater()
            self._startup_panel = None

    # ── files, mute, commands, state ─────────────────────────────────────
    def _on_file_selected(self, path: str):
        self._current_file = path
        p    = Path(path)
        size = _fmt_size(p.stat().st_size)
        self._file_hint.setText(f"{p.name}  ·  {size}  ·  Tell ULTRON what to do with it")
        self._sys(f"{p.name} ({size}) loaded", "file")
        if self.on_text_command:
            msg = (
                f"[FILE_UPLOADED] path={path} | name={p.name} | "
                f"type={p.suffix.lstrip('.')} | size={size} | "
                f"Briefly tell the user you can see the file '{p.name}' "
                f"({size}) has been uploaded and ask what they'd like to do with it."
            )
            threading.Thread(target=self.on_text_command, args=(msg,), daemon=True).start()

    def _on_file_cleared(self):
        self._current_file = None
        self._file_hint.setText("No file loaded.")

    def _set_muted(self, value: bool) -> None:
        if value != self._muted:
            self._toggle_mute()

    def _toggle_mute(self):
        self._muted = not self._muted
        self.core.muted = self._muted
        self._style_mute_btn()
        if self._muted:
            self._apply_state("MUTED")
            self._sys("Microphone muted.")
        else:
            self._apply_state("LISTENING")
            self._sys("Microphone active.")

    def _style_mute_btn(self):
        if self._muted:
            self._mute_btn.setText("Microphone muted   ·   F4 to unmute")
            self._mute_btn.setStyleSheet(f"""
                QPushButton {{
                    background: {C.EMBER_D}; color: {C.RED};
                    border: 1px solid {C.CRIMSON}; border-radius: 2px;
                    font-family: {_CSS_DISPLAY}; font-size: 9pt; font-weight: bold;
                }}
                QPushButton:hover {{ border: 1px solid {C.RED}; }}
            """)
        else:
            self._mute_btn.setText("Microphone live   ·   F4 to mute")
            self._mute_btn.setStyleSheet(f"""
                QPushButton {{
                    background: {C.PANEL2}; color: {C.TEXT};
                    border: 1px solid {C.EDGE_HI}; border-radius: 2px;
                    font-family: {_CSS_DISPLAY}; font-size: 9pt;
                }}
                QPushButton:hover {{ border: 1px solid {C.CRIMSON}; }}
            """)

    def _send(self):
        txt = self._input.text().strip()
        if not txt:
            return
        self._input.clear()
        self._set_cmd_style("flash")
        self.core.pulse()
        QTimer.singleShot(260, lambda: self._set_cmd_style(
            "focus" if self._input.hasFocus() else "idle"))
        if self.on_text_command:
            threading.Thread(target=self.on_text_command, args=(txt,), daemon=True).start()
        else:
            self._sys("Command not sent — ULTRON is still initialising.", "err")

    def _apply_state(self, state: str):
        self.core.set_state((state or "").upper())

    # ── configuration ────────────────────────────────────────────────────
    def _check_config(self) -> bool:
        if not API_FILE.exists():
            return False
        try:
            d = json.loads(API_FILE.read_text(encoding="utf-8"))
            return (
                bool(d.get("llm_model")) and
                bool(d.get("stt_engine")) and
                bool(d.get("tts_engine"))
            )
        except Exception:
            return False

    def _show_setup(self):
        ov = SetupOverlay(self.centralWidget())
        self._place(ov, *self._SETUP_SIZE)
        ov.done.connect(self._on_setup_done)
        ov.show()
        self._overlay = ov

    def _on_setup_done(self, config_json: str):
        try:
            cfg = json.loads(config_json)
        except Exception:
            cfg = {}
        os.makedirs(CONFIG_DIR, exist_ok=True)
        API_FILE.write_text(json.dumps(cfg, indent=4), encoding="utf-8")
        self._ready = True
        if self._overlay:
            self._overlay.hide()
            self._overlay.deleteLater()
            self._overlay = None
        self._apply_state("LISTENING")
        self._refresh_details(cfg)
        self._refresh_ops()
        self._sys(f"Initialised. LLM={cfg.get('llm_model', '')} | "
                  f"STT={cfg.get('stt_engine', '')} | TTS={cfg.get('tts_engine', '')}")

    def _show_config(self):
        if self._overlay and self._overlay.isVisible():
            return
        if self._overlay:                       # hidden leftover from a cancelled dialog
            self._overlay.deleteLater()
            self._overlay = None
        ov = SetupOverlay(self.centralWidget(), initial=_read_config(), mode="config")
        self._place(ov, *self._SETUP_SIZE)
        ov.done.connect(self._on_config_done)
        ov.show()
        self._overlay = ov

    def _on_config_done(self, config_json: str):
        try:
            cfg = json.loads(config_json)
        except Exception:
            cfg = {}
        os.makedirs(CONFIG_DIR, exist_ok=True)
        API_FILE.write_text(json.dumps(cfg, indent=4), encoding="utf-8")
        if self._overlay:
            self._overlay.hide()
            self._overlay.deleteLater()
            self._overlay = None
        self._refresh_details(cfg)
        self._sys(f"Config updated. LLM={cfg.get('llm_model', '')} | "
                  f"STT={cfg.get('stt_engine', '')} | TTS={cfg.get('tts_engine', '')}")
        if self._on_reconfigure_cb:
            self._on_reconfigure_cb(cfg)


# ─────────────────────────────────────────────────────────────────────────
# Compatibility layer — the object main.py and the tool modules talk to
# ─────────────────────────────────────────────────────────────────────────
class _RootShim:
    def __init__(self, app: QApplication):
        self._app = app

    def mainloop(self):
        self._app.exec()

    def protocol(self, *_):
        pass


def _apply_dark_palette(app: QApplication) -> None:
    pal = QPalette()
    R = QPalette.ColorRole
    for role, col in [
        (R.Window, C.BG), (R.WindowText, C.TEXT), (R.Base, C.PANEL2),
        (R.AlternateBase, C.PANEL), (R.Text, C.TEXT), (R.Button, C.STEEL),
        (R.ButtonText, C.TEXT), (R.Highlight, C.CRIMSON), (R.HighlightedText, "#ffffff"),
        (R.ToolTipBase, C.STEEL), (R.ToolTipText, C.TEXT), (R.PlaceholderText, C.TEXT_DIM),
    ]:
        pal.setColor(role, QColor(col))
    app.setPalette(pal)


class UltronUI:
    """Name kept for compatibility with main.py; also available as UltronUI."""

    def __init__(self, face_path: str = "", size=None):
        self._app = QApplication.instance() or QApplication(sys.argv)
        self._app.setStyle("Fusion")
        self._app.setApplicationName("ULTRON")
        _apply_dark_palette(self._app)
        self._win = MainWindow(face_path)
        self._win.show()
        self.root = _RootShim(self._app)

    @property
    def muted(self) -> bool:
        return self._win._muted

    @muted.setter
    def muted(self, v: bool):
        self._win._mute_sig.emit(bool(v))       # marshalled to the GUI thread

    @property
    def current_file(self) -> str | None:
        return self._win._drop_zone.current_file()

    @property
    def on_text_command(self):
        return self._win.on_text_command

    @on_text_command.setter
    def on_text_command(self, cb):
        self._win.on_text_command = cb

    @property
    def on_reconfigure(self):
        return self._win._on_reconfigure_cb

    @on_reconfigure.setter
    def on_reconfigure(self, cb):
        self._win._on_reconfigure_cb = cb

    def set_state(self, state: str):
        self._win._state_sig.emit(state)

    def write_log(self, text: str):
        self._win._log_sig.emit(text)

    # ── Startup panel (all thread-safe) ──────────────────────────────────
    def show_startup_panel(self) -> None:
        self._win._startup_sig.emit("show", "")

    def mark_startup_ready(self, key: str, error: bool = False) -> None:
        self._win._startup_sig.emit("error" if error else "ready", key)

    def set_startup_status(self, text: str) -> None:
        self._win._startup_sig.emit("status", text)

    def hide_startup_panel(self) -> None:
        self._win._startup_sig.emit("hide", "")

    def wait_for_api_key(self):
        while not self._win._ready:
            time.sleep(0.1)

    def start_speaking(self):
        self.set_state("SPEAKING")

    def stop_speaking(self):
        if not self.muted:
            self.set_state("LISTENING")
