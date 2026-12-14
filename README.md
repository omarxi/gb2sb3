# GB2SB3 — Game Boy / Game Boy Color to Native Scratch 3.0 Static Recompiler

**GB2SB3** is a clean-room **SM83 (Game Boy / Game Boy Color) static recompiler** that compiles `.gb` and `.gbc` cartridges directly into **native vanilla Scratch 3.0 (`.sb3`)** projects engineered for smooth **30 FPS** playback — no TurboWarp required, strictly under Scratch's `5 MB` `project.json` and `200,000` list-item limits.

Includes both a zero-dependency **CLI** (`gb2sb3.py`), a modern **PySide6 Desktop Studio GUI** (`gb2sb3_gui.py`), and a 100% original playable homebrew demo ROM (**Sky Quest GB**).

---

## Key Features

- **Hybrid Static Recompiler + All-512-Opcode Fallback CPU**
  - Profile-guided recursive-descent SM83 disassembler (tracks `CALL`, `JP`, `JP (HL)`, `RET`/`RETI` bank trampolines, and hot loops across all ROM banks).
  - Compiles the hottest basic blocks into `warp=True` Scratch custom blocks with **dead-flag elimination**, **tight self-loop inlining**, and **VBlank/STAT/IRQ spin fast-forwarding**.
  - Turbo fallback interpreter covers all 512 SM83 + `0xCB` opcodes with direct `ROM0`/`ROMX`/`HRAM` fetches, `chkBB` straight-line dispatch skipping, and cycle-batched hardware ticking.
- **Zero-Decode `0.001 ms` Bank Switching (32 KB – 2 MB Cartridges)**
  - Full **MBC0 / MBC1 / MBC3 / MBC5** + **DMG & GBC** hardware support (`KEY1+STOP` double speed, `HDMA5` 16-byte-per-tile 48-bit Hex DMA, VRAM/WRAM banking, 4x-unrolled OAM DMA, `STAT` Modes 0–3, `LYC`, `DIV`/`TIMA`, Serial).
  - Zero bank-decode freeze spikes: Bank 0 is flat (`ROM0`), switchable banks swap in 1 single Scratch block via native V8 `0x` Hex (`<= 1 MB`) or direct case-insensitive-safe B64S (`2 MB`).
- **Pixel-Accurate 30 FPS GPU-PNG PPU**
  - Pre-bakes up to 850 traced & CHR-scanned 8×8 tiles as **pre-decoded GPU PNG `BitmapSkin`s** (`bt_*`, `st_*`, `p4_0..255`, `sol_0..3`) — eliminating Scratch 3.0's `SVGSkin` CPU rasterization stutters.
  - **Tri-Path Renderer:** `dirtyMap` + `oldSp` zero-loop fast path for steady frames, row-sliced incremental pattern updates, lean scroll path, full OAM **X-flip**, **Y-flip**, and **`8×16` Y-flip tile swapping**.
  - **Closed-Loop PID Frame Governor:** measures real PPU time every frame and adapts the CPU time budget dynamically to stay inside Scratch's `33.33 ms` 30 FPS VSync window.
- **100% Native Scratch 3.0 Compliant**
  - Automatic `< 4.90 MB` `project.json` auto-trimmer, `< 200,000` list-item enforcement, zero visible monitors, and built-in `.sb3` validator.

---

## Quick Start

### 1. Desktop GUI (Recommended)

```bash
pip install -r requirements.txt
python3 gb2sb3_gui.py
```

Or on Linux/macOS:
```bash
./run_gui.sh
```

Drag and drop any `.gb` or `.gbc` file into the window, adjust tuning if desired, and click **RECOMPILE ROM TO SCRATCH (.SB3)**.

### 2. Command-Line Interface (Zero Dependencies — Python 3.9+ stdlib only)

```bash
# Recompile the included clean-room homebrew demo
python3 gb2sb3.py sky_quest_demo.gb -o Sky_Quest_Recompiled.sb3

# Recompile any .gb / .gbc ROM with custom budgets
python3 gb2sb3.py your_game.gbc --max-blocks 180 --max-tiles 850 --trace-frames 900
```

Then open the generated `.sb3` file in [Scratch 3.0](https://scratch.mit.edu/projects/editor/) (`File → Load from your computer`) and click the Green Flag.

---

## In-Scratch Controls

| Game Boy Input | Keyboard Controls |
|---|---|
| **D-Pad** | `Arrow Keys` or `W A S D` |
| **A / B** | `Z` / `X` (or `J` / `K`) |
| **Start** | `Enter` (or `V`) |
| **Select** | `Space` (or `C`) |
| **Bezel Buttons** | Click **PALETTE**, **SPEED** (`1X` / `2X` / `3X`), or **RESET** on the handheld bezel |

---

## Included Clean-Room Demo

- `make_demo_rom.py` — Pure-Python SM83 macro-assembler that generates `sky_quest_demo.gb` (**Sky Quest GB**), an original playable top-down Game Boy adventure with scrolling overworld, X-flipped sword attacks, patrolling slimes, OAM DMA, VBlank ISR, and a Window HUD.
- `Sky_Quest_Recompiled.sb3` — Ready-to-load Scratch 3.0 build of **Sky Quest GB**.

---

## Project Structure

- `gb2sb3.py` — Main CLI entry point, PGO tracer orchestration, `< 4.90 MB` auto-trimmer, and `.sb3` validator
- `gb2sb3_gui.py` — PySide6 (Qt6) desktop studio GUI with drag-and-drop & live 2× preview
- `recompiler_core.py` — SM83-to-Scratch static compiler, fallback CPU, MMU/MBC, PID governor, and Tri-Path PPU
- `sm83_isa.py` — SM83 instruction decoder, CFG builder, dead-flag elimination, and VBlank/STAT/IRQ loop detector
- `sm83_ref_emu.py` — Clean-room Python SM83/GBC reference emulator used for headless PGO tracing & preview
- `ppu_assets.py` — Pure-Python RGBA PNG tile/strip baker, whole-ROM CHR-bank scanner, handheld bezel & cover art
- `sb3_builder.py` — Pure-Python Scratch 3.0 `.sb3` AST & archive builder
- `ttf_svg.py` — Pure-Python TrueType-to-SVG path outline converter for crisp cover art
- `make_demo_rom.py` — Clean-room SM83 demo ROM generator (`sky_quest_demo.gb`)

---

## Legal Notice

**GB2SB3** is a 100% clean-room tool and contains **no copyrighted commercial ROMs or proprietary Nintendo assets**. Only distribute `.sb3` projects built from your own original or appropriately licensed homebrew ROMs. Do not upload `.sb3` builds containing commercial copyrighted ROMs to Scratch or GitHub.

## License

MIT License — see [LICENSE](LICENSE).
