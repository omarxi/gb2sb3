#!/usr/bin/env python3
"""
GB2SB3 Studio — Modern PySide6 (Qt6) Desktop GUI for the Game Boy / Game Boy Color
to Native Scratch 3.0 Static Recompiler (gb2sb3).

Features:
  - Drag & drop any .gb / .gbc ROM onto the window (or Browse)
  - Instant cartridge header inspector (Title, DMG/GBC, MBC, ROM/RAM size, checksum)
  - Clean tuning controls (Palette, Speed, Static Block Budget, Tile Atlas Cap, Trace Frames)
  - Background QThread recompiler with live streaming log & Scratch 5 MB safety indicator
  - Live 2x pixel-art ROM preview + Open Output Folder button
"""
import io
import os
import subprocess
import sys
import traceback
from contextlib import redirect_stdout

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSpinBox, QTextEdit, QVBoxLayout, QWidget,
)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from sm83_isa import parse_rom_header
from sm83_ref_emu import SM83ReferenceEmu
from gb2sb3 import recompile_gb


STYLESHEET = """
QMainWindow, QWidget {
    background-color: #131722;
    color: #e6eeff;
    font-family: "Noto Sans", "Segoe UI", sans-serif;
    font-size: 13px;
}
QFrame#Card {
    background-color: #1b2131;
    border: 1px solid #2d3854;
    border-radius: 12px;
}
QFrame#DropZone {
    background-color: #171d2c;
    border: 2px dashed #435782;
    border-radius: 12px;
}
QFrame#DropZone:hover {
    border-color: #63c7ff;
    background-color: #1c253a;
}
QLabel#Title {
    font-size: 22px;
    font-weight: 900;
    color: #ffe14d;
    background: transparent;
}
QLabel#Subtitle {
    font-size: 12px;
    color: #8fa6d4;
    background: transparent;
}
QLabel#Section {
    font-size: 12px;
    font-weight: 800;
    color: #63c7ff;
    letter-spacing: 0.6px;
    background: transparent;
}
QLabel#Badge {
    background-color: #253352;
    border: 1px solid #3c5382;
    border-radius: 6px;
    padding: 3px 8px;
    font-weight: 700;
    font-size: 11px;
    color: #d6e6ff;
}
QLabel#BadgeGreen {
    background-color: #183d2b;
    border: 1px solid #2ea365;
    border-radius: 6px;
    padding: 3px 8px;
    font-weight: 800;
    font-size: 11px;
    color: #7dffa8;
}
QLabel#BadgePink {
    background-color: #421c35;
    border: 1px solid #c93e7a;
    border-radius: 6px;
    padding: 3px 8px;
    font-weight: 800;
    font-size: 11px;
    color: #ff9ec9;
}
QLineEdit, QComboBox, QSpinBox {
    background-color: #111622;
    border: 1px solid #324063;
    border-radius: 7px;
    padding: 6px 9px;
    color: #f0f6ff;
    selection-background-color: #3a6be8;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
    border-color: #63c7ff;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QPushButton {
    background-color: #253457;
    border: 1px solid #3f588f;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 700;
    color: #eef4ff;
}
QPushButton:hover {
    background-color: #304575;
    border-color: #63c7ff;
}
QPushButton:disabled {
    background-color: #1c2233;
    border-color: #283045;
    color: #637091;
}
QPushButton#Primary {
    background-color: #25a85a;
    border: 1px solid #63f09b;
    color: #071f10;
    font-size: 14px;
    font-weight: 900;
    padding: 11px 18px;
    border-radius: 9px;
}
QPushButton#Primary:hover {
    background-color: #2ec46a;
}
QPushButton#Primary:disabled {
    background-color: #1d3b2b;
    border-color: #274f39;
    color: #5b826a;
}
QTextEdit {
    background-color: #0d111a;
    border: 1px solid #2a344f;
    border-radius: 8px;
    color: #bfe0ff;
    font-family: "Adwaita Mono", "DejaVu Sans Mono", monospace;
    font-size: 11.5px;
    padding: 6px;
}
QProgressBar {
    background-color: #101521;
    border: 1px solid #2d3b5c;
    border-radius: 7px;
    height: 20px;
    text-align: center;
    font-size: 11px;
    font-weight: 800;
    color: #e6eeff;
}
QProgressBar::chunk {
    background-color: #25a85a;
    border-radius: 6px;
}
"""


class _LogStream(io.TextIOBase):
    def __init__(self, emit_fn):
        self._emit = emit_fn

    def write(self, s: str) -> int:
        if s:
            self._emit(s)
        return len(s)


class RecompileWorker(QThread):
    log_signal = Signal(str)
    done_signal = Signal(bool, str, dict, object, str)  # ok, out_path_or_err, stats, rgb_bytes, hw_diag

    def __init__(self, rom_path: str, out_path: str, opts: dict):
        super().__init__()
        self.rom_path = rom_path
        self.out_path = out_path
        self.opts = opts

    def run(self):
        try:
            stream = _LogStream(self.log_signal.emit)
            with redirect_stdout(stream):
                stats = recompile_gb(
                    rom_path=self.rom_path,
                    out_sb3=self.out_path,
                    max_blocks=self.opts["max_blocks"],
                    max_tiles=self.opts["max_tiles"],
                    trace_frames=self.opts["trace_frames"],
                    palette=self.opts["palette"],
                    speed=self.opts["speed"],
                )
            # Capture a 180-frame preview (past white intro fade-ins!) + live hardware diagnostic!
            rgb = None
            diag = ""
            try:
                with open(self.rom_path, "rb") as f:
                    rom = f.read()
                emu = SM83ReferenceEmu(rom)
                emu.trace_enabled = True
                n_prev = max(180, self.opts["trace_frames"])
                for fr in range(n_prev):
                    emu.joy_btn = 0x07 if fr in (55, 56, 100, 101, 145, 146) else 0x0F
                    emu.run_frame()
                pal_tag = "WHITE(DMG)" if emu.cgb_palette_is_uniform() else ("CGB" if emu.is_cgb else "DMG")
                rgb = bytes(emu.render_rgb(dmg_fallback_on_uniform_pal=True))
                diag = f"PC=${emu.pc:04X} | BK={emu.rom_bank} | LCDC=${emu.io[0x40]:02X} | IE=${emu.ie:02X} | T={len(emu.seen_tiles)} | {pal_tag}"
            except Exception as e:
                diag = f"Preview err: {e}"
            self.done_signal.emit(True, self.out_path, stats, rgb, diag)
        except Exception as e:
            self.log_signal.emit("\n[ERROR]\n" + traceback.format_exc())
            self.done_signal.emit(False, str(e), {}, None, "")


class GB2SB3Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GB2SB3 Studio — Game Boy to Native Scratch 3.0 Static Recompiler")
        self.setMinimumSize(1020, 700)
        self.resize(1050, 720)
        self.setAcceptDrops(True)

        self.rom_path = ""
        self.last_out_path = ""
        self.worker = None

        root = QWidget()
        self.setCentralWidget(root)
        main_lay = QVBoxLayout(root)
        main_lay.setContentsMargins(16, 14, 16, 14)
        main_lay.setSpacing(12)

        # ---- Top Header ----
        hdr = QHBoxLayout()
        hdr_left = QVBoxLayout()
        hdr_left.setSpacing(2)
        lbl_title = QLabel("GB2SB3 STATIC RECOMPILER")
        lbl_title.setObjectName("Title")
        lbl_sub = QLabel("Compile Game Boy (.gb) & Game Boy Color (.gbc) ROMs into Native 30 FPS Scratch 3.0 (.sb3) Projects")
        lbl_sub.setObjectName("Subtitle")
        hdr_left.addWidget(lbl_title)
        hdr_left.addWidget(lbl_sub)
        hdr.addLayout(hdr_left, 1)

        pill_dmg = QLabel("SM83 • MBC0/1/3/5 • GBC")
        pill_dmg.setObjectName("BadgePink")
        pill_dmg.setFixedHeight(28)
        pill_fps = QLabel("1-STAMP 30 FPS PPU")
        pill_fps.setObjectName("BadgeGreen")
        pill_fps.setFixedHeight(28)
        hdr.addWidget(pill_dmg, alignment=Qt.AlignVCenter)
        hdr.addWidget(pill_fps, alignment=Qt.AlignVCenter)
        main_lay.addLayout(hdr)

        # ---- Main 2-Column Content ----
        cols = QHBoxLayout()
        cols.setSpacing(14)
        main_lay.addLayout(cols, 1)

        # LEFT COLUMN: ROM Selector, Cartridge Info, Settings & Compile Button
        left = QVBoxLayout()
        left.setSpacing(11)
        cols.addLayout(left, 11)

        # 1. Drag-and-drop / File picker card
        drop_card = QFrame()
        drop_card.setObjectName("DropZone")
        dl = QVBoxLayout(drop_card)
        dl.setContentsMargins(14, 12, 14, 12)
        dl.setSpacing(8)

        lbl_drop = QLabel("1. SELECT OR DRAG & DROP A .GB / .GBC ROM")
        lbl_drop.setObjectName("Section")
        dl.addWidget(lbl_drop)

        rom_row = QHBoxLayout()
        self.ed_rom = QLineEdit()
        self.ed_rom.setPlaceholderText("Drop a .gb / .gbc file here, or click Browse...")
        self.ed_rom.textChanged.connect(self._on_rom_text_changed)
        btn_browse = QPushButton("Browse ROM...")
        btn_browse.clicked.connect(self._browse_rom)
        btn_demo = QPushButton("Load Demo")
        btn_demo.setToolTip("Load the built-in original Sky Quest GB homebrew demo ROM")
        btn_demo.clicked.connect(self._load_demo_rom)
        rom_row.addWidget(self.ed_rom, 1)
        rom_row.addWidget(btn_browse)
        rom_row.addWidget(btn_demo)
        dl.addLayout(rom_row)

        out_row = QHBoxLayout()
        lbl_out = QLabel("Output .sb3:")
        lbl_out.setStyleSheet("color:#9ab0db; background:transparent;")
        self.ed_out = QLineEdit()
        self.ed_out.setPlaceholderText("Auto-generated next to ROM...")
        btn_save = QPushButton("Save As...")
        btn_save.clicked.connect(self._browse_out)
        out_row.addWidget(lbl_out)
        out_row.addWidget(self.ed_out, 1)
        out_row.addWidget(btn_save)
        dl.addLayout(out_row)

        left.addWidget(drop_card)

        # 2. Cartridge Inspector Card
        info_card = QFrame()
        info_card.setObjectName("Card")
        il = QVBoxLayout(info_card)
        il.setContentsMargins(14, 10, 14, 10)
        il.setSpacing(7)
        lbl_ci = QLabel("2. CARTRIDGE HEADER INSPECTOR")
        lbl_ci.setObjectName("Section")
        il.addWidget(lbl_ci)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(7)
        self.b_title = QLabel("NO ROM LOADED")
        self.b_title.setObjectName("Badge")
        self.b_hw = QLabel("DMG / GBC")
        self.b_hw.setObjectName("Badge")
        self.b_mbc = QLabel("MBC: —")
        self.b_mbc.setObjectName("Badge")
        self.b_size = QLabel("SIZE: —")
        self.b_size.setObjectName("Badge")
        self.b_chk = QLabel("CHK: —")
        self.b_chk.setObjectName("Badge")
        for b in (self.b_title, self.b_hw, self.b_mbc, self.b_size, self.b_chk):
            badge_row.addWidget(b)
        badge_row.addStretch(1)
        il.addLayout(badge_row)
        left.addWidget(info_card)

        # 3. Compiler & Performance Settings Card
        cfg_card = QFrame()
        cfg_card.setObjectName("Card")
        cl = QVBoxLayout(cfg_card)
        cl.setContentsMargins(14, 11, 14, 11)
        cl.setSpacing(9)
        lbl_cfg = QLabel("3. RECOMPILER & 30 FPS TUNING")
        lbl_cfg.setObjectName("Section")
        cl.addWidget(lbl_cfg)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)

        def mk_lbl(txt):
            l = QLabel(txt)
            l.setStyleSheet("color:#b6c8eb; background:transparent;")
            return l

        self.cmb_pal = QComboBox()
        self.cmb_pal.addItems(["DMG Classic Green", "Pocket Cool", "Sunset Amber", "Ice Cyan"])
        self.cmb_spd = QComboBox()
        self.cmb_spd.addItems(["1x (30 Hz)", "2x Real-Time (60 Hz)", "3x Turbo"])
        self.cmb_spd.setCurrentIndex(1)

        self.sp_blocks = QSpinBox()
        self.sp_blocks.setRange(0, 320)
        self.sp_blocks.setValue(180)
        self.sp_blocks.setToolTip("Max hot SM83 basic blocks statically compiled into Scratch warp blocks (auto-capped for 1MB+ ROMs)")

        self.sp_tiles = QSpinBox()
        self.sp_tiles.setRange(16, 2000)
        self.sp_tiles.setValue(850)
        self.sp_tiles.setToolTip("Max unique 8x8 tiles baked as 1-stamp costumes via CHR-bank scanner + live trace")

        self.sp_trace = QSpinBox()
        self.sp_trace.setRange(0, 3600)
        self.sp_trace.setValue(900)
        self.sp_trace.setToolTip("Profile-guided headless trace frames (900 reaches Stage 1 gameplay to bake compressed sprites/tiles!)")

        grid.addWidget(mk_lbl("Screen Palette:"), 0, 0)
        grid.addWidget(self.cmb_pal, 0, 1)
        grid.addWidget(mk_lbl("Default Speed:"), 0, 2)
        grid.addWidget(self.cmb_spd, 0, 3)

        grid.addWidget(mk_lbl("Static Blocks:"), 1, 0)
        grid.addWidget(self.sp_blocks, 1, 1)
        grid.addWidget(mk_lbl("1-Stamp Tiles:"), 1, 2)
        grid.addWidget(self.sp_tiles, 1, 3)

        grid.addWidget(mk_lbl("Trace Frames:"), 2, 0)
        grid.addWidget(self.sp_trace, 2, 1)
        lbl_hint = QLabel("Auto-enforces <5 MB project.json & <200k list caps")
        lbl_hint.setStyleSheet("color:#6ce094; font-size:11px; background:transparent;")
        grid.addWidget(lbl_hint, 2, 2, 1, 2)

        cl.addLayout(grid)
        left.addWidget(cfg_card)

        # 4. Action Buttons + Progress Bar
        act_row = QHBoxLayout()
        self.btn_compile = QPushButton("RECOMPILE ROM TO SCRATCH (.SB3)")
        self.btn_compile.setObjectName("Primary")
        self.btn_compile.setEnabled(False)
        self.btn_compile.clicked.connect(self._start_compile)

        self.btn_open_dir = QPushButton("Open Folder")
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.clicked.connect(self._open_output_dir)

        act_row.addWidget(self.btn_compile, 1)
        act_row.addWidget(self.btn_open_dir)
        left.addLayout(act_row)

        self.prog = QProgressBar()
        self.prog.setRange(0, 100)
        self.prog.setValue(0)
        self.prog.setFormat("Ready — drop or select a .gb / .gbc ROM")
        left.addWidget(self.prog)

        # 5. Live Recompiler Log
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setPlaceholderText("Recompiler output, dead-flag stats, and Scratch 3.0 validation report appear here...")
        left.addWidget(self.txt_log, 1)

        # RIGHT COLUMN: Handheld Live LCD Preview & Stats Card
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_card.setFixedWidth(368)
        rl = QVBoxLayout(right_card)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(10)

        lbl_prev = QLabel("LIVE CARTRIDGE PREVIEW (2X)")
        lbl_prev.setObjectName("Section")
        rl.addWidget(lbl_prev)

        # Simulated Handheld Screen Frame (320x288 exact 2x GB!)
        lcd_wrap = QFrame()
        lcd_wrap.setFixedSize(334, 302)
        lcd_wrap.setStyleSheet("background-color:#11141e; border:3px solid #354161; border-radius:10px;")
        lcd_l = QVBoxLayout(lcd_wrap)
        lcd_l.setContentsMargins(4, 4, 4, 4)
        self.lbl_lcd = QLabel("Load a ROM & click\nRECOMPILE or PREVIEW")
        self.lbl_lcd.setAlignment(Qt.AlignCenter)
        self.lbl_lcd.setFixedSize(320, 288)
        self.lbl_lcd.setStyleSheet("background-color:#263826; color:#9cd989; font-weight:800; border-radius:4px;")
        lcd_l.addWidget(self.lbl_lcd, alignment=Qt.AlignCenter)
        rl.addWidget(lcd_wrap, alignment=Qt.AlignCenter)

        btn_prev = QPushButton("Quick Boot Preview (180 Frames)")
        btn_prev.clicked.connect(self._quick_preview)
        self.btn_prev = btn_prev
        self.btn_prev.setEnabled(False)
        rl.addWidget(btn_prev)

        self.lbl_diag = QLabel("HW: Ready")
        self.lbl_diag.setAlignment(Qt.AlignCenter)
        self.lbl_diag.setStyleSheet("color:#7be0ff; font-family:monospace; font-size:10.5px; background:transparent;")
        rl.addWidget(self.lbl_diag)

        # Stats Summary Grid
        st_lbl = QLabel("LAST BUILD SUMMARY")
        st_lbl.setObjectName("Section")
        rl.addWidget(st_lbl)

        self.st_grid = QGridLayout()
        self.st_grid.setSpacing(6)
        self.st_vals = {}
        for idx, (k, label) in enumerate([
            ("blocks", "Static Blocks"),
            ("flags", "Dead Flags Saved"),
            ("tiles", "1-Stamp Tiles"),
            ("loops", "Self-Loops / VB"),
        ]):
            kl = QLabel(label)
            kl.setStyleSheet("color:#8ea3cc; font-size:11.5px; background:transparent;")
            vl = QLabel("—")
            vl.setObjectName("Badge")
            vl.setAlignment(Qt.AlignCenter)
            self.st_grid.addWidget(kl, idx // 2 * 2, idx % 2)
            self.st_grid.addWidget(vl, idx // 2 * 2 + 1, idx % 2)
            self.st_vals[k] = vl
        rl.addLayout(self.st_grid)

        # In-Scratch Controls Cheatsheet
        ctrl_lbl = QLabel("IN-SCRATCH CONTROLS")
        ctrl_lbl.setObjectName("Section")
        rl.addWidget(ctrl_lbl)
        ctrl_txt = QLabel(
            "D-Pad: Arrows or WASD\n"
            "A / B: Z / X  (or J / K)\n"
            "Start / Select: Enter / Space\n"
            "Bezel Buttons: Palette • Speed • Reset"
        )
        ctrl_txt.setStyleSheet("color:#b6c8eb; font-size:11.5px; line-height:1.4; background:transparent;")
        rl.addWidget(ctrl_txt)
        rl.addStretch(1)

        cols.addWidget(right_card)

        # Auto-load built-in demo ROM if present so user can test immediately!
        demo_path = os.path.join(HERE, "sky_quest_demo.gb")
        if os.path.exists(demo_path):
            self._set_rom(demo_path)

    # ---- Drag & Drop ----
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for u in event.mimeData().urls():
                if u.toLocalFile().lower().endswith((".gb", ".gbc")):
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event):
        for u in event.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith((".gb", ".gbc")) and os.path.isfile(p):
                self._set_rom(p)
                return

    # ---- ROM Selection & Header Inspector ----
    def _browse_rom(self):
        start_dir = os.path.expanduser("~/Downloads") if os.path.isdir(os.path.expanduser("~/Downloads")) else HERE
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Game Boy / Game Boy Color ROM", start_dir,
            "Game Boy ROMs (*.gb *.gbc);;All Files (*)",
        )
        if path:
            self._set_rom(path)

    def _load_demo_rom(self):
        demo = os.path.join(HERE, "sky_quest_demo.gb")
        if os.path.exists(demo):
            self._set_rom(demo)
        else:
            QMessageBox.information(self, "Demo Not Found", f"Run make_demo_rom.py first to create:\n{demo}")

    def _browse_out(self):
        cur = self.ed_out.text().strip() or os.path.join(HERE, "game_recompiled.sb3")
        path, _ = QFileDialog.getSaveFileName(self, "Save Scratch 3.0 Project", cur, "Scratch 3.0 Project (*.sb3)")
        if path:
            if not path.lower().endswith(".sb3"):
                path += ".sb3"
            self.ed_out.setText(path)

    def _set_rom(self, path: str):
        self.ed_rom.setText(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        self.ed_out.setText(os.path.join(os.path.dirname(os.path.abspath(path)), f"{stem}_recompiled.sb3"))

    def _on_rom_text_changed(self, text: str):
        p = text.strip()
        if not os.path.isfile(p):
            self.rom_path = ""
            self.btn_compile.setEnabled(False)
            self.btn_prev.setEnabled(False)
            self.b_title.setText("NO ROM LOADED")
            return
        try:
            with open(p, "rb") as f:
                rom = f.read()
            info = parse_rom_header(rom)
            self.rom_path = p
            self.b_title.setText(f"TITLE: {info.title}")
            self.b_hw.setText("GBC COLOR" if info.is_cgb else "DMG CLASSIC")
            self.b_hw.setObjectName("BadgePink" if info.is_cgb else "BadgeGreen")
            self.b_hw.style().polish(self.b_hw)
            self.b_mbc.setText(f"{info.mbc}")
            self.b_size.setText(f"{info.rom_bytes // 1024} KB ({info.rom_banks} banks)")
            self.b_chk.setText("CHK: OK" if info.header_checksum_ok else "CHK: CUSTOM")
            self.btn_compile.setEnabled(True)
            self.btn_prev.setEnabled(True)
            self.prog.setValue(0)
            self.prog.setFormat(f"Ready to recompile '{info.title}'")
        except Exception as e:
            self.rom_path = ""
            self.btn_compile.setEnabled(False)
            self.btn_prev.setEnabled(False)
            self.b_title.setText(f"INVALID ROM: {e}")

    def _set_preview_rgb(self, rgb: bytes):
        if not rgb or len(rgb) != 160 * 144 * 3:
            return
        img = QImage(rgb, 160, 144, 160 * 3, QImage.Format_RGB888).copy()
        pm = QPixmap.fromImage(img).scaled(320, 288, Qt.KeepAspectRatio, Qt.FastTransformation)
        self.lbl_lcd.setPixmap(pm)

    def _quick_preview(self):
        if not self.rom_path:
            return
        try:
            with open(self.rom_path, "rb") as f:
                rom = f.read()
            emu = SM83ReferenceEmu(rom)
            emu.trace_enabled = True
            for fr in range(180):
                emu.joy_btn = 0x07 if fr in (55, 56, 100, 101, 145, 146) else 0x0F
                emu.run_frame()
            pal_tag = "WHITE(DMG)" if emu.cgb_palette_is_uniform() else ("CGB" if emu.is_cgb else "DMG")
            self._set_preview_rgb(bytes(emu.render_rgb(dmg_fallback_on_uniform_pal=True)))
            self.lbl_diag.setText(f"PC=${emu.pc:04X} | BK={emu.rom_bank} | LCDC=${emu.io[0x40]:02X} | IE=${emu.ie:02X} | T={len(emu.seen_tiles)} | {pal_tag}")
        except Exception as e:
            self.txt_log.append(f"[Preview Error] {e}")

    # ---- Compilation Thread ----
    def _start_compile(self):
        if not self.rom_path:
            return
        out = self.ed_out.text().strip()
        if not out:
            stem = os.path.splitext(os.path.basename(self.rom_path))[0]
            out = os.path.join(os.path.dirname(os.path.abspath(self.rom_path)), f"{stem}_recompiled.sb3")
            self.ed_out.setText(out)

        self.txt_log.clear()
        self.btn_compile.setEnabled(False)
        self.btn_prev.setEnabled(False)
        self.prog.setRange(0, 0)  # Smooth indeterminate pulse while compiling
        self.prog.setFormat("Statically recompiling SM83 -> Scratch 3.0...")

        opts = {
            "max_blocks": self.sp_blocks.value(),
            "max_tiles": self.sp_tiles.value(),
            "trace_frames": self.sp_trace.value(),
            "palette": self.cmb_pal.currentIndex(),
            "speed": self.cmb_spd.currentIndex(),
        }
        self.worker = RecompileWorker(self.rom_path, out, opts)
        self.worker.log_signal.connect(self._append_log)
        self.worker.done_signal.connect(self._on_done)
        self.worker.start()

    def _append_log(self, text: str):
        self.txt_log.moveCursor(self.txt_log.textCursor().MoveOperation.End)
        self.txt_log.insertPlainText(text)
        self.txt_log.ensureCursorVisible()

    def _on_done(self, ok: bool, msg: str, stats: dict, rgb, diag: str = ""):
        self.prog.setRange(0, 100)
        self.btn_compile.setEnabled(True)
        self.btn_prev.setEnabled(True)
        if ok:
            self.last_out_path = msg
            self.btn_open_dir.setEnabled(True)
            self.prog.setValue(100)
            self.prog.setFormat(f"DONE! Saved {os.path.basename(msg)}")
            self.st_vals["blocks"].setText(f"{stats.get('compiled_blocks', 0)} / {stats.get('discovered_blocks', 0)}")
            self.st_vals["flags"].setText(f"{stats.get('dead_flags_elim', 0)}")
            self.st_vals["tiles"].setText(f"{stats.get('tiles_baked', 0)}")
            self.st_vals["loops"].setText(f"{stats.get('self_loops', 0)} / {stats.get('vblank_waits', 0)}")
            if diag:
                self.lbl_diag.setText(diag)
            if rgb:
                self._set_preview_rgb(rgb)
        else:
            self.prog.setValue(0)
            self.prog.setFormat("Compilation failed — see log")
            QMessageBox.critical(self, "Recompilation Error", msg)

    def _open_output_dir(self):
        if not self.last_out_path:
            return
        folder = os.path.dirname(os.path.abspath(self.last_out_path))
        try:
            subprocess.Popen(["xdg-open", folder])
        except Exception as e:
            QMessageBox.information(self, "Output Folder", f"Output saved to:\n{self.last_out_path}\n({e})")


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLESHEET)
    win = GB2SB3Window()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
