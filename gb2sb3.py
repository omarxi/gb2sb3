#!/usr/bin/env python3
"""
gb2sb3 — Clean-Room Game Boy / Game Boy Color (.gb / .gbc) to Native Scratch 3.0 Static Recompiler!

Usage:
    python3 gb2sb3.py input.gb -o output.sb3
    python3 gb2sb3.py input.gbc --trace-frames 120 --max-blocks 160 --max-tiles 400
"""
import argparse
import io
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from sm83_isa import parse_rom_header, analyze_rom
from sm83_ref_emu import SM83ReferenceEmu
from ppu_assets import extract_rom_tiles, extract_variants, extract_metatiles
from recompiler_core import compile_rom_to_sb3


def validate_sb3(sb3_path: str) -> None:
    with zipfile.ZipFile(sb3_path, "r") as zf:
        raw_pj = zf.read("project.json")
        pj_bytes = len(raw_pj)
        pj_mb = pj_bytes / (1024 * 1024)
        pj = json.loads(raw_pj.decode("utf-8"))
        names = set(zf.namelist())

        assert len(pj.get("monitors", [])) == 0, "Visible monitors found!"
        bad_svgs = 0
        bad_pngs = 0
        for fn in names:
            if fn.endswith(".svg"):
                try:
                    root = ET.fromstring(zf.read(fn))
                    if not (root.tag == "svg" or root.tag.endswith("}svg")):
                        bad_svgs += 1
                except Exception:
                    bad_svgs += 1
            elif fn.endswith(".png"):
                data = zf.read(fn)
                try:
                    im = Image.open(io.BytesIO(data))
                    im.verify()
                except Exception:
                    bad_pngs += 1
        assert bad_svgs == 0, f"{bad_svgs} invalid SVGs!"
        assert bad_pngs == 0, f"{bad_pngs} invalid PNGs!"

        bool_ops = {
            "operator_equals", "operator_lt", "operator_gt",
            "operator_and", "operator_or", "operator_not",
            "operator_contains", "data_listcontainsitem",
            "sensing_keypressed", "sensing_mousedown",
            "sensing_touchingobject", "sensing_touchingcolor",
            "sensing_coloristouchingcolor",
        }
        total_blocks = 0
        max_list_len = 0
        undef_procs = []
        bool_proc_args = []
        missing_assets = []

        for t in pj["targets"]:
            for cos in t.get("costumes", []):
                md5ext = cos.get("md5ext")
                if md5ext and md5ext not in names:
                    missing_assets.append(md5ext)
            for snd in t.get("sounds", []):
                md5ext = snd.get("md5ext")
                if md5ext and md5ext not in names:
                    missing_assets.append(md5ext)
            blks = t["blocks"]
            total_blocks += len(blks)
            for lval in t["lists"].values():
                max_list_len = max(max_list_len, len(lval[1]))
            defined = set()
            for blk in blks.values():
                if blk.get("opcode") == "procedures_prototype":
                    defined.add(blk["mutation"]["proccode"])
            for blk in blks.values():
                if blk.get("opcode") == "procedures_call":
                    pc = blk["mutation"]["proccode"]
                    if pc not in defined:
                        undef_procs.append(pc)
                    for aname, aval in blk.get("inputs", {}).items():
                        if isinstance(aval, list) and len(aval) >= 2 and isinstance(aval[1], str):
                            child = blks.get(aval[1], {})
                            if child.get("opcode") in bool_ops:
                                bool_proc_args.append((pc, aname, child["opcode"]))

        assert not missing_assets, f"Missing target assets in .sb3: {missing_assets[:5]}"
        assert not undef_procs, f"Undefined procedures: {undef_procs[:5]}"
        assert not bool_proc_args, f"Boolean expr passed to proc arg: {bool_proc_args[:5]}"
        assert max_list_len <= 200000, f"List exceeds Scratch 200,000 cap: {max_list_len}"
        assert pj_bytes < 5_242_880, f"project.json exceeds 5.0 MiB (5,242,880 B): {pj_bytes:,} B ({pj_mb:.2f} MiB)"

        sb3_kb = os.path.getsize(sb3_path) / 1024
        status = "OK (<5MB Scratch upload cap!)"
        print(f"  [VALIDATED] {sb3_path}")
        print(f"    Archive : {sb3_kb:.1f} KB | project.json: {pj_mb:.2f} MB ({status})")
        print(f"    Scratch : {total_blocks} blocks | max list: {max_list_len:,} / 200,000 | 0 monitors | 0 bad SVGs | 0 undef procs")


def recompile_gb(
    rom_path: str,
    out_sb3: str,
    max_blocks: Optional[int] = 180,
    max_tiles: int = 850,
    max_variants: int = 600,
    max_metatiles: int = 350,
    trace_frames: int = 900,
    palette: int = 0,
    speed: int = 1,
) -> dict:
    t0 = time.time()
    if max_blocks is None:
        max_blocks = 180
    with open(rom_path, "rb") as f:
        rom = f.read()

    info = parse_rom_header(rom)
    print(f"=== GB2SB3 STATIC RECOMPILER ===")
    print(f"  ROM     : {os.path.basename(rom_path)} ('{info.title}')")
    print(f"  Hardware: {'GBC (Color)' if info.is_cgb else 'DMG (Classic GB)'} | {info.mbc} | {info.rom_bytes // 1024} KB ({info.rom_banks} banks) | Header chk: {'OK' if info.header_checksum_ok else 'CUSTOM'}")

    # Auto-scale max_blocks for huge ROMs to stay cleanly under Scratch's 5 MB project.json cap!
    if info.rom_bytes >= 2097152:
        if max_blocks > 150:
            max_blocks = 150
            print(f"  [Auto-Budget] Large {info.rom_bytes // 1024} KB ROM -> capping static blocks at {max_blocks} to stay under Scratch's 5 MB JSON limit.")
        max_variants = min(max_variants, 400)
        max_metatiles = min(max_metatiles, 200)
    elif info.rom_bytes >= 1048576:
        if max_blocks > 175:
            max_blocks = 175
            print(f"  [Auto-Budget] Large {info.rom_bytes // 1024} KB ROM -> capping static blocks at {max_blocks} to stay under Scratch's 5 MB JSON limit.")
        max_variants = min(max_variants, 300)
        max_metatiles = min(max_metatiles, 320)

    # Optional Profile-Guided Trace (discovers dynamic jump targets + decompressed VRAM tiles!)
    trace_hits = None
    dyn_leaders = None
    traced_tiles = None
    traced_variants = None
    traced_metatiles = None
    if trace_frames > 0:
        emu = SM83ReferenceEmu(rom)
        emu.trace_enabled = True
        btn_seq = (0x07, 0x0E, 0x0E, 0x0D, 0x0B)  # Start, A, A, B, Select
        dpad_seq = (0x0E, 0x07, 0x0D, 0x0B)       # Right, Down, Left, Up
        for fr in range(trace_frames):
            # Let boot logo settle (60 frames), then cycle Start/A/B/Select taps + 4-way D-pad exploration!
            emu.joy_btn = 0x0F
            emu.joy_dpad = 0x0F
            if fr >= 60 and ((fr - 60) % 24) < 4:
                step_idx = (fr - 60) // 24
                emu.joy_btn = btn_seq[step_idx % len(btn_seq)]
            elif fr >= 180 and ((fr // 20) % 2 == 0):
                dir_idx = ((fr - 180) // 40) % len(dpad_seq)
                emu.joy_dpad = dpad_seq[dir_idx]
            emu.run_frame()
        trace_hits = emu.pc_hits
        dyn_leaders = emu.dynamic_leaders
        traced_tiles = emu.seen_tile_hits
        traced_variants = emu.seen_variant_hits
        traced_metatiles = emu.seen_metatile_hits
        print(
            f"  Trace   : {trace_frames} frames -> {len(trace_hits)} hot PCs, "
            f"{len(dyn_leaders)} dyn targets, {len(traced_tiles)} live VRAM tiles, "
            f"{len(traced_variants)} variants, {len(traced_metatiles)} meta-tiles captured!"
        )

    # Static Disassembly, CFG Construction, Dead-Flag Elim & VBlank Spin Detection
    blocks, stats = analyze_rom(rom, info, trace_hits=trace_hits, dynamic_leaders=dyn_leaders, max_blocks=max_blocks)
    tiles = extract_rom_tiles(rom, traced_tiles=traced_tiles, max_tiles=max_tiles)
    variants = extract_variants(traced_variants, base_tiles=tiles, max_variants=max_variants) if traced_variants else []
    metatiles = extract_metatiles(traced_metatiles, tiles, variants=variants, max_metatiles=max_metatiles) if traced_metatiles else []
    stats["tiles_baked"] = len(tiles)
    stats["variants_baked"] = len(variants)
    stats["metatiles_baked"] = len(metatiles)
    print(
        f"  Static  : {stats['compiled_blocks']}/{stats['discovered_blocks']} basic blocks "
        f"({stats['compiled_instrs']} instrs | {stats['self_loops']} self-loops | "
        f"{stats['vblank_waits']} VBlank fast-fwds | {stats['dead_flags_elim']} dead flags eliminated!)"
    )
    print(
        f"  PPU     : {len(tiles)} unique 8x8 tiles + {len(variants)} color variants + "
        f"{len(metatiles)} 2x2 meta-tiles baked (+ 256 universal 4px strip fallback)"
    )

    compile_rom_to_sb3(
        rom=rom, info=info, blocks=blocks, tiles=tiles, stats=stats,
        out_sb3=out_sb3, default_palette=palette, default_speed=speed,
        variants=variants, metatiles=metatiles, check_size=False,
    )
    # Guarantee project.json stays strictly < 4.90 MB for native Scratch 3.0 upload!
    cur_tiles = tiles
    cur_variants = variants
    cur_metatiles = metatiles
    while True:
        with zipfile.ZipFile(out_sb3, "r") as zf:
            pj_mb = len(zf.read("project.json")) / (1024 * 1024)
        if pj_mb < 4.90:
            break
        if len(cur_metatiles) > 0:
            new_mt = 0 if len(cur_metatiles) <= 20 else max(0, int(len(cur_metatiles) * 0.5))
            print(f"  [Auto-Trim] project.json was {pj_mb:.2f} MB (>4.90 MB cap) -> trimming baked meta-tiles to {new_mt} and re-packing...")
            cur_metatiles = cur_metatiles[:new_mt]
        elif len(cur_variants) > 0:
            new_var = 0 if len(cur_variants) <= 30 else max(0, int(len(cur_variants) * 0.5))
            print(f"  [Auto-Trim] project.json was {pj_mb:.2f} MB (>4.90 MB cap) -> trimming color variants to {new_var} and re-packing...")
            cur_variants = cur_variants[:new_var]
            cur_metatiles = extract_metatiles(traced_metatiles, cur_tiles, variants=cur_variants, max_metatiles=len(cur_metatiles)) if (traced_metatiles and cur_metatiles) else []
        elif len(blocks) > 0:
            new_max = 0 if len(blocks) <= 20 else max(0, int(len(blocks) * 0.65))
            print(f"  [Auto-Trim] project.json was {pj_mb:.2f} MB (>4.90 MB cap) -> trimming static blocks to {new_max} and re-packing...")
            blocks, stats = analyze_rom(rom, info, trace_hits=trace_hits, dynamic_leaders=dyn_leaders, max_blocks=new_max)
        elif len(cur_tiles) > 16:
            new_tiles = max(16, int(len(cur_tiles) * 0.65))
            print(f"  [Auto-Trim] project.json was {pj_mb:.2f} MB (>4.90 MB cap) -> trimming baked tiles to {new_tiles} and re-packing...")
            cur_tiles = cur_tiles[:new_tiles]
            cur_metatiles = extract_metatiles(traced_metatiles, cur_tiles, variants=cur_variants, max_metatiles=len(cur_metatiles)) if (traced_metatiles and cur_metatiles) else []
        else:
            break
        stats["tiles_baked"] = len(cur_tiles)
        stats["variants_baked"] = len(cur_variants)
        stats["metatiles_baked"] = len(cur_metatiles)
        compile_rom_to_sb3(
            rom=rom, info=info, blocks=blocks, tiles=cur_tiles, stats=stats,
            out_sb3=out_sb3, default_palette=palette, default_speed=speed,
            variants=cur_variants, metatiles=cur_metatiles, check_size=False,
        )
    validate_sb3(out_sb3)
    print(f"  Done in {time.time() - t0:.2f}s!")
    return stats


def main():
    ap = argparse.ArgumentParser(description="gb2sb3: Game Boy / GBC (.gb/.gbc) to Native Scratch 3.0 Static Recompiler")
    ap.add_argument("rom", help="Path to input .gb or .gbc ROM file")
    ap.add_argument("-o", "--out", default="", help="Output .sb3 file path")
    ap.add_argument("--max-blocks", type=int, default=180, help="Max hot basic blocks to statically compile (default: 180)")
    ap.add_argument("--max-tiles", type=int, default=850, help="Max unique 8x8 tiles to bake as 1-stamp costumes (default: 850)")
    ap.add_argument("--trace-frames", type=int, default=900, help="Profile-guided trace frames to discover dynamic tiles/blocks (0=off, default: 900)")
    ap.add_argument("--palette", type=int, default=0, choices=[0, 1, 2, 3], help="Default palette: 0=DMG Green, 1=Pocket, 2=Amber, 3=Cyan")
    ap.add_argument("--speed", type=int, default=1, choices=[0, 1, 2], help="Default speed: 0=1x(30Hz), 1=2x(60Hz real-time@30FPS), 2=3x Turbo")
    args = ap.parse_args()

    out = args.out
    if not out:
        stem = os.path.splitext(os.path.basename(args.rom))[0]
        out = os.path.join(os.path.dirname(os.path.abspath(args.rom)), f"{stem}_recompiled.sb3")

    recompile_gb(
        rom_path=args.rom,
        out_sb3=out,
        max_blocks=args.max_blocks,
        max_tiles=args.max_tiles,
        trace_frames=args.trace_frames,
        palette=args.palette,
        speed=args.speed,
    )


if __name__ == "__main__":
    main()
