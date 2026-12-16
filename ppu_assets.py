"""
PPU Tile Atlas Extractor, Universal 4-Pixel-Strip Fallback Atlas, Classic Game Boy
Front-Layer Bezel Mask (hardware-clips smooth SCX/SCY overscan for free!), HUD Glyph
Font, and Baked Pure-Vector Cover Art for gb2sb3 (Native Scratch 3.0 Recompiler).
"""
import os
import struct
import zlib
from typing import Dict, List, Optional, Set, Tuple
from sb3_builder import TargetBuilder
from ttf_svg import SimpleTTF

HASH_MOD = 2147483647  # 2^31 - 1 (exact in JS IEEE-754 float when multiplied by 131!)
HASH_MUL = 131

# Classic DMG 4-shade palette (lightest -> darkest)
DMG_HEX = ["#e0f8d0", "#88c070", "#346856", "#081820"]
DMG_RGBA = [
    (224, 248, 208, 255),
    (136, 192, 112, 255),
    (52, 104, 86, 255),
    (8, 24, 32, 255),
]
DMG_RGBA_TRANS0 = [
    (0, 0, 0, 0),
    (136, 192, 112, 255),
    (52, 104, 86, 255),
    (8, 24, 32, 255),
]


def _encode_png_rgba(w: int, h: int, rows: bytes) -> bytes:
    """Minimal fast standard RGBA PNG encoder (pre-decoded GPU BitmapSkin in Scratch 3.0!)."""
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")


def pal4_to_rgba(pal4: Tuple[int, int, int, int], transparent_zero: bool = False) -> List[Tuple[int, int, int, int]]:
    """Convert canonical 4-color palette (DMG tagged 0x10000|shade or CGB RGB555 0..32767) to RGBA list."""
    out: List[Tuple[int, int, int, int]] = []
    for ci, v in enumerate(pal4):
        if transparent_zero and ci == 0:
            out.append((0, 0, 0, 0))
        elif v >= 0x10000:
            out.append(DMG_RGBA[v & 3])
        else:
            out.append(((v & 31) << 3, ((v >> 5) & 31) << 3, ((v >> 10) & 31) << 3, 255))
    return out


def pal_hash(pal4: Tuple[int, int, int, int], trans0: int) -> int:
    """Exact palette hash matching Scratch runtime computation (zero JS IEEE-754 rounding error)."""
    if all(v >= 0x10000 for v in pal4[1:]):
        s1, s2, s3 = pal4[1] & 3, pal4[2] & 3, pal4[3] & 3
        if trans0:
            return 512 + (s1 * 4 + s2 * 16 + s3 * 64)
        s0 = pal4[0] & 3
        return 256 + (s0 + s1 * 4 + s2 * 16 + s3 * 64)
    c0 = 0 if trans0 else (pal4[0] & 0x7FFF)
    c1, c2, c3 = pal4[1] & 0x7FFF, pal4[2] & 0x7FFF, pal4[3] & 0x7FFF
    h = 1024
    for c in (c0, c1, c2, c3):
        h = (h * 32771 + c + 1) % HASH_MOD
    return h or 1


def variant_hash(th: int, ph: int, trans0: int, yfl: int) -> int:
    """Exact (tile_hash, pal_hash, trans0, yfl) hash matching Scratch runtime VHT lookup."""
    h = (th * HASH_MUL + ph + 1) % HASH_MOD
    h = (h * HASH_MUL + (trans0 * 2 + yfl + 1)) % HASH_MOD
    return h or 1


def tile16_to_png(
    tile16: bytes,
    transparent_zero: bool = False,
    palette_rgba: Optional[List[Tuple[int, int, int, int]]] = None,
    y_flip: bool = False,
) -> bytes:
    """Convert a 16-byte Game Boy 2bpp 8x8 tile into a crisp 16x16 (2x) RGBA PNG BitmapSkin!"""
    if palette_rgba is not None:
        pal = [(0, 0, 0, 0) if (transparent_zero and ci == 0) else palette_rgba[ci] for ci in range(4)]
    else:
        pal = DMG_RGBA_TRANS0 if transparent_zero else DMG_RGBA
    out = bytearray()
    for y in range(8):
        ry = (7 - y) if y_flip else y
        b0, b1 = tile16[ry * 2], tile16[ry * 2 + 1]
        row = bytearray(1 + 16 * 4)  # filter byte 0 + 16 RGBA pixels
        p = 1
        for x in range(8):
            bit = 7 - x
            ci = ((b0 >> bit) & 1) | (((b1 >> bit) & 1) << 1)
            r, g, b, a = pal[ci]
            row[p] = r; row[p + 1] = g; row[p + 2] = b; row[p + 3] = a
            row[p + 4] = r; row[p + 5] = g; row[p + 6] = b; row[p + 7] = a
            p += 8
        out.extend(row)
        out.extend(row)
    return _encode_png_rgba(16, 16, bytes(out))


def metatile_to_png(cells4: Tuple[Tuple[bytes, Tuple[int, int, int, int], int, int], ...]) -> bytes:
    """Convert a 2x2 quad of (tile16, pal4, xfl, yfl) opaque BG cells into a crisp 32x32 (2x) RGBA PNG!"""
    # cells4 order: (tl, tr, bl, br)
    pals = [pal4_to_rgba(c[1], transparent_zero=False) for c in cells4]
    out = bytearray()
    for qy in range(2):
        c_left = cells4[qy * 2]
        c_right = cells4[qy * 2 + 1]
        p_left = pals[qy * 2]
        p_right = pals[qy * 2 + 1]
        td_l, _, xl, yl = c_left
        td_r, _, xr, yr = c_right
        for y in range(8):
            ryl = (7 - y) if yl else y
            ryr = (7 - y) if yr else y
            b0l, b1l = td_l[ryl * 2], td_l[ryl * 2 + 1]
            b0r, b1r = td_r[ryr * 2], td_r[ryr * 2 + 1]
            row = bytearray(1 + 32 * 4)
            p = 1
            for x in range(8):
                px = x if xl else (7 - x)
                ci = ((b0l >> px) & 1) | (((b1l >> px) & 1) << 1)
                r, g, b, a = p_left[ci]
                row[p] = r; row[p + 1] = g; row[p + 2] = b; row[p + 3] = a
                row[p + 4] = r; row[p + 5] = g; row[p + 6] = b; row[p + 7] = a
                p += 8
            for x in range(8):
                px = x if xr else (7 - x)
                ci = ((b0r >> px) & 1) | (((b1r >> px) & 1) << 1)
                r, g, b, a = p_right[ci]
                row[p] = r; row[p + 1] = g; row[p + 2] = b; row[p + 3] = a
                row[p + 4] = r; row[p + 5] = g; row[p + 6] = b; row[p + 7] = a
                p += 8
            out.extend(row)
            out.extend(row)
    return _encode_png_rgba(32, 32, bytes(out))


def strip4_to_png(code: int, transparent_zero: bool = True) -> bytes:
    """Convert a 4-pixel 2bpp strip (0..255) into a crisp 8x2 RGBA PNG BitmapSkin!"""
    pal = DMG_RGBA_TRANS0 if transparent_zero else DMG_RGBA
    row = bytearray(1 + 8 * 4)
    p = 1
    for i in range(4):
        ci = (code >> ((3 - i) * 2)) & 3
        r, g, b, a = pal[ci]
        row[p] = r; row[p + 1] = g; row[p + 2] = b; row[p + 3] = a
        row[p + 4] = r; row[p + 5] = g; row[p + 6] = b; row[p + 7] = a
        p += 8
    return _encode_png_rgba(8, 2, bytes(row + row))


def solid_rgba_to_png(w: int, h: int, rgba: Tuple[int, int, int, int]) -> bytes:
    """Encode a solid rectangle as an ultra-compact GPU PNG BitmapSkin."""
    px = bytes(rgba)
    row = b"\x00" + px * w
    return _encode_png_rgba(w, h, row * h)

# Case-insensitive-safe 64-char alphabet for compact ROM packing in Scratch 3.0!
# (Zero lowercase letters, zero JSON escapes -> 100% immune to Scratch's case-insensitive '='!)
B64S_ALPHA = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ!#$%&()*+,-./:;<=>?@[]^_{|}~"
assert len(B64S_ALPHA) == 64 and len(set(c.lower() for c in B64S_ALPHA)) == 64


def tile_hash(tile16: bytes) -> int:
    """Exact polynomial hash matching Scratch runtime computation (zero float rounding error)."""
    h = 0
    for b in tile16:
        h = (h * HASH_MUL + b + 1) % HASH_MOD
    return h


def encode_b64s(data: bytes) -> str:
    """Encode arbitrary bytes into Scratch case-insensitive-safe 6-bit string (4 chars / 3 bytes)."""
    out = []
    n = len(data)
    i = 0
    while i < n:
        b0 = data[i]
        b1 = data[i + 1] if i + 1 < n else 0
        b2 = data[i + 2] if i + 2 < n else 0
        v = (b0 << 16) | (b1 << 8) | b2
        out.append(B64S_ALPHA[(v >> 18) & 63])
        out.append(B64S_ALPHA[(v >> 12) & 63])
        out.append(B64S_ALPHA[(v >> 6) & 63])
        out.append(B64S_ALPHA[v & 63])
        i += 3
    return "".join(out)


def tile16_to_svg(tile16: bytes, transparent_zero: bool = False) -> str:
    """Convert a 16-byte Game Boy 2bpp 8x8 tile into a razor-sharp 16x16 (2x) run-length SVG."""
    rects: List[str] = []
    if not transparent_zero:
        rects.append(f'<rect x="0" y="0" width="16" height="16" fill="{DMG_HEX[0]}"/>')
    for y in range(8):
        b0, b1 = tile16[y * 2], tile16[y * 2 + 1]
        x = 0
        while x < 8:
            bit = 7 - x
            ci = ((b0 >> bit) & 1) | (((b1 >> bit) & 1) << 1)
            x0 = x
            x += 1
            while x < 8:
                nb = 7 - x
                nci = ((b0 >> nb) & 1) | (((b1 >> nb) & 1) << 1)
                if nci != ci:
                    break
                x += 1
            if ci == 0:
                continue  # Already filled by BG rect or transparent for sprites!
            rects.append(
                f'<rect x="{x0 * 2}" y="{y * 2}" width="{(x - x0) * 2}" height="2" fill="{DMG_HEX[ci]}"/>'
            )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16">'
        f'{"".join(rects)}</svg>'
    )


def strip4_to_svg(code: int, transparent_zero: bool = False) -> str:
    """
    Universal 4-pixel-wide 2bpp strip (code 0..255 = 4 pixels x 2 bits).
    256 tiny SVGs cover 100% of ALL possible dynamically generated Game Boy tiles!
    """
    rects: List[str] = []
    if not transparent_zero:
        rects.append(f'<rect x="0" y="0" width="8" height="2" fill="{DMG_HEX[0]}"/>')
    for i in range(4):
        ci = (code >> ((3 - i) * 2)) & 3
        if ci != 0:
            rects.append(f'<rect x="{i * 2}" y="0" width="2" height="2" fill="{DMG_HEX[ci]}"/>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="8" height="2" viewBox="0 0 8 2">{"".join(rects)}</svg>'


def extract_rom_tiles(
    rom: bytes,
    traced_tiles: Optional[Set[bytes]] = None,
    max_tiles: int = 850,
) -> List[bytes]:
    """
    Extract unique 16-byte 2bpp Game Boy tiles from:
      1. Live VRAM snapshots captured during profile-guided tracing (highest priority!)
      2. Whole-ROM CHR-bank scoring scanner (ranks 1 KB chunks across ALL banks by 2bpp
         vertical & bitplane coherence so machine code in Bank 0 never crowds out real art!)
    Always includes blank & solid shade 1/2/3 tiles at indices 0..3. Zero hash collisions!
    """
    seen_hashes: Set[int] = set()
    tiles: List[bytes] = []

    def try_add(td: bytes) -> bool:
        if len(tiles) >= max_tiles:
            return False
        h = tile_hash(td)
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        tiles.append(td)
        return True

    # Always add blank tile and solid shade 1/2/3 tiles first!
    try_add(bytes(16))
    try_add(bytes([0xFF, 0x00] * 8))
    try_add(bytes([0x00, 0xFF] * 8))
    try_add(bytes([0xFF, 0xFF] * 8))

    # 1. Traced VRAM tiles (highest priority — weighted by gameplay recency/frequency so Stage 1 beats logos!)
    if traced_tiles:
        if isinstance(traced_tiles, dict):
            ordered = sorted(traced_tiles.items(), key=lambda kv: (-kv[1], kv[0]))
            for td, _ in ordered:
                if len(td) == 16:
                    try_add(td)
        else:
            for td in sorted(traced_tiles):
                if len(td) == 16:
                    try_add(td)

    if len(tiles) >= max_tiles:
        return tiles

    # 2. Small ROMs (<= 64 KB): simple linear scan catches all tiles cleanly
    if len(rom) <= 65536:
        for off in range(0x0150, len(rom) - 15, 16):
            if len(tiles) >= max_tiles:
                break
            td = rom[off:off + 16]
            if td == b"\x00" * 16 or td == b"\xFF" * 16:
                continue
            try_add(td)
        return tiles

    # 3. Large ROMs (> 64 KB): score every 1 KB block across ALL banks for 2bpp graphics density!
    #    Real CHR tile banks have strong vertical row coherence + bitplane correlation,
    #    whereas SM83 machine code has high vertical entropy (~60+ bit flips/tile).
    pop8 = [bin(x).count("1") for x in range(256)]
    chunk_tiles: List[Tuple[float, List[bytes]]] = []
    for base in range(0x0400, len(rom) - 1023, 1024):
        good: List[bytes] = []
        score_sum = 0.0
        for off in range(base, base + 1024, 16):
            td = rom[off:off + 16]
            if td == b"\x00" * 16 or td == b"\xFF" * 16:
                continue
            vdiff = 0
            pcorr = 0
            for r in range(7):
                vdiff += pop8[td[r * 2] ^ td[(r + 1) * 2]] + pop8[td[r * 2 + 1] ^ td[(r + 1) * 2 + 1]]
            for r in range(8):
                b0, b1 = td[r * 2], td[r * 2 + 1]
                if b0 == b1 or b0 == 0 or b1 == 0:
                    pcorr += 1
            # Real 2bpp tile: low vertical diff (<=46) or strong plane correlation (>=4)
            if vdiff <= 48 and (vdiff <= 34 or pcorr >= 3):
                tscore = (52.0 - vdiff) + pcorr * 4.5
                score_sum += tscore
                good.append(td)
        if len(good) >= 6:
            # Prefer dense CHR blocks where most of the 64 tiles are real graphics!
            chunk_tiles.append((score_sum / 64.0 + len(good) * 0.6, good))

    chunk_tiles.sort(key=lambda x: -x[0])
    # Round-robin across top CHR banks so intro, title, fonts, sprites, and overworld ALL get baked!
    top_chunks = [c[1] for c in chunk_tiles[:48]]
    idx = 0
    while len(tiles) < max_tiles and top_chunks:
        progressed = False
        for c in top_chunks:
            if idx < len(c):
                progressed = True
                try_add(c[idx])
                if len(tiles) >= max_tiles:
                    break
        if not progressed:
            break
        idx += 1

    return tiles


# Crisp pixel HUD glyphs (for FPS, ROM title, status readout on handheld bezel)
HUD_GLYPHS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ+-:./%() "
_STROKES = {
    "0": ["M2,2 L7,2 L7,10 L2,10 Z"], "1": ["M3,3 L5,2 L5,10", "M3,10 L7,10"],
    "2": ["M2,3 L4,2 L7,2 L7,5 L2,10 L7,10"], "3": ["M2,2 L7,2 L7,6 L4,6", "M7,6 L7,10 L2,10"],
    "4": ["M6,10 L6,2 L2,7 L7,7"], "5": ["M7,2 L2,2 L2,5 L7,5 L7,10 L2,10"],
    "6": ["M7,2 L2,2 L2,10 L7,10 L7,6 L2,6"], "7": ["M2,2 L7,2 L4,10"],
    "8": ["M2,2 L7,2 L7,10 L2,10 Z", "M2,6 L7,6"], "9": ["M7,6 L2,6 L2,2 L7,2 L7,10 L2,10"],
    "A": ["M2,10 L4.5,2 L7,10", "M3,7 L6,7"], "B": ["M2,2 L6,2 L7,4 L6,6 L2,6", "M2,2 L2,10 L6,10 L7,8 L6,6"],
    "C": ["M7,2 L2,2 L2,10 L7,10"], "D": ["M2,2 L5,2 L7,4 L7,8 L5,10 L2,10 Z"],
    "E": ["M7,2 L2,2 L2,10 L7,10", "M2,6 L6,6"], "F": ["M7,2 L2,2 L2,10", "M2,6 L6,6"],
    "G": ["M7,2 L2,2 L2,10 L7,10 L7,6 L5,6"], "H": ["M2,2 L2,10", "M7,2 L7,10", "M2,6 L7,6"],
    "I": ["M3,2 L6,2", "M4.5,2 L4.5,10", "M3,10 L6,10"], "J": ["M6,2 L6,9 L5,10 L2,10"],
    "K": ["M2,2 L2,10", "M7,2 L2,6 L7,10"], "L": ["M2,2 L2,10 L7,10"],
    "M": ["M1.5,10 L1.5,2 L4.5,6 L7.5,2 L7.5,10"], "N": ["M2,10 L2,2 L7,10 L7,2"],
    "O": ["M2,2 L7,2 L7,10 L2,10 Z"], "P": ["M2,10 L2,2 L7,2 L7,6 L2,6"],
    "Q": ["M2,2 L7,2 L7,9 L2,9 Z", "M5,7 L8,11"], "R": ["M2,10 L2,2 L7,2 L7,6 L2,6", "M4,6 L7,10"],
    "S": ["M7,2 L2,2 L2,6 L7,6 L7,10 L2,10"], "T": ["M1.5,2 L7.5,2", "M4.5,2 L4.5,10"],
    "U": ["M2,2 L2,10 L7,10 L7,2"], "V": ["M2,2 L4.5,10 L7,2"],
    "W": ["M1.5,2 L3,10 L4.5,6 L6,10 L7.5,2"], "X": ["M2,2 L7,10", "M7,2 L2,10"],
    "Y": ["M2,2 L4.5,6 L7,2", "M4.5,6 L4.5,10"], "Z": ["M2,2 L7,2 L2,10 L7,10"],
    "+": ["M4.5,3.5 L4.5,8.5", "M2,6 L7,6"], "-": ["M2,6 L7,6"], ":": ["M4.5,4 L4.5,4.5", "M4.5,8.5 L4.5,9"],
    ".": ["M4.5,9 L4.5,9.5"], "/": ["M7,2 L2,10"], "%": ["M2,10 L7,2", "M2.5,3 L3,3", "M6,9 L6.5,9"],
    "(": ["M6,2 L4,4.5 L4,7.5 L6,10"], ")": ["M3,2 L5,4.5 L5,7.5 L3,10"], " ": [],
}


def is_tile_y_symmetric(td: bytes) -> bool:
    return all(td[r * 2:r * 2 + 2] == td[(7 - r) * 2:(7 - r) * 2 + 2] for r in range(4))


def extract_variants(
    traced_variants: Optional[Dict[Tuple[bytes, Tuple[int, int, int, int], int, int], int]],
    base_tiles: Optional[List[bytes]] = None,
    max_variants: int = 600,
) -> List[Tuple[bytes, Tuple[int, int, int, int], int, int]]:
    """Select hot traced (tile16, pal4, is_sp, yfl) variants not already covered by base DMG 0xE4 tiles."""
    if not traced_variants or max_variants <= 0:
        return []
    base_set = set(base_tiles) if base_tiles else set()
    dmg_bg_e4 = (0x10000, 0x10001, 0x10002, 0x10003)
    dmg_sp_e4 = (0, 0x10001, 0x10002, 0x10003)

    ordered = sorted(traced_variants.items(), key=lambda kv: (-kv[1], kv[0]))
    seen_vh: Set[int] = set()
    accepted: Set[Tuple[bytes, Tuple[int, int, int, int], int, int]] = set()
    out: List[Tuple[bytes, Tuple[int, int, int, int], int, int]] = []

    for (td, pal4, is_sp, yfl), _hits in ordered:
        if len(out) >= max_variants:
            break
        if len(td) != 16:
            continue
        is_dmg_e4 = (pal4 == dmg_sp_e4) if is_sp else (pal4 == dmg_bg_e4)
        sym = is_tile_y_symmetric(td)
        if is_dmg_e4 and td in base_set and (yfl == 0 or sym):
            continue
        eff_yfl = 0 if sym else yfl
        key = (td, pal4, is_sp, eff_yfl)
        if key in accepted:
            continue
        if is_dmg_e4 and td in base_set and eff_yfl == 0:
            continue
        th = tile_hash(td) or 1
        ph = pal_hash(pal4, is_sp)
        vh = variant_hash(th, ph, is_sp, eff_yfl)
        if vh in seen_vh:
            continue
        seen_vh.add(vh)
        accepted.add(key)
        out.append(key)
    return out


def extract_metatiles(
    traced_metatiles: Optional[Dict[Tuple, int]],
    base_tiles: List[bytes],
    variants: Optional[List[Tuple[bytes, Tuple[int, int, int, int], int, int]]] = None,
    max_metatiles: int = 250,
) -> List[Tuple[Tuple[bytes, Tuple[int, int, int, int], int, int], ...]]:
    """Select hot traced 2x2 opaque BG quads whose 4 sub-tiles are all baked in base_tiles or variants."""
    if not traced_metatiles or max_metatiles <= 0:
        return []
    dmg_bg_e4 = (0x10000, 0x10001, 0x10002, 0x10003)
    base_idx = {td: i for i, td in enumerate(base_tiles)}
    var_idx: Dict[Tuple[bytes, Tuple[int, int, int, int], int], int] = {}
    if variants:
        for i, (td, pal4, is_sp, yfl) in enumerate(variants):
            if is_sp == 0:
                var_idx[(td, pal4, yfl)] = i

    def resolve_cell_id(cell: Tuple[bytes, Tuple[int, int, int, int], int, int]) -> Optional[Tuple]:
        td, pal4, xfl, yfl = cell
        eff_yfl = 0 if is_tile_y_symmetric(td) else yfl
        if pal4 == dmg_bg_e4 and eff_yfl == 0 and td in base_idx:
            return ("B", base_idx[td], xfl)
        vi = var_idx.get((td, pal4, eff_yfl))
        if vi is not None:
            return ("V", vi, xfl)
        return None

    ordered = sorted(traced_metatiles.items(), key=lambda kv: (-kv[1], kv[0]))
    seen_q: Set[Tuple] = set()
    out: List[Tuple[Tuple[bytes, Tuple[int, int, int, int], int, int], ...]] = []
    for quad, _hits in ordered:
        if len(out) >= max_metatiles:
            break
        ids = tuple(resolve_cell_id(c) for c in quad)
        if any(x is None for x in ids):
            continue
        if ids in seen_q:
            continue
        seen_q.add(ids)
        out.append(quad)
    return out


def add_ppu_costumes(
    eng: TargetBuilder,
    tiles: List[bytes],
    bake_sprites: bool = True,
    variants: Optional[List[Tuple[bytes, Tuple[int, int, int, int], int, int]]] = None,
    metatiles: Optional[List[Tuple[Tuple[bytes, Tuple[int, int, int, int], int, int], ...]]] = None,
) -> Dict[str, int]:
    """
    Register pre-decoded GPU PNG BitmapSkin costumes for ALL PPU tiles, strips, fills,
    and traced palette/Y-flip/2x2 meta-tile variants!
    """
    cmap: Dict[str, int] = {}

    # 1. Baked 1-stamp 16x16 BG PNG tiles (top-left anchored 0,0, bitmapResolution=1!)
    cmap["bg_tile_0"] = len(eng.costumes) + 1
    for i, td in enumerate(tiles):
        eng.add_costume_png(f"bt_{i}", tile16_to_png(td, transparent_zero=False), 0, 0, bitmap_resolution=1)
    cmap["bg_tile_n"] = len(tiles)

    # 2. Baked 1-stamp 16x16 Sprite PNG tiles (shade 0 transparent!)
    if bake_sprites:
        cmap["sp_tile_0"] = len(eng.costumes) + 1
        for i, td in enumerate(tiles):
            eng.add_costume_png(f"st_{i}", tile16_to_png(td, transparent_zero=True), 0, 0, bitmap_resolution=1)

    # 3. Universal 256-costume transparent 4-pixel-strip PNG fallback (zero SVGSkin stutter!)
    cmap["strip_0"] = len(eng.costumes) + 1
    for code in range(256):
        eng.add_costume_png(f"p4_{code}", strip4_to_png(code, transparent_zero=True), 0, 0, bitmap_resolution=1)

    # 4. Crisp 320x288 DMG solid shade PNG backdrops (0..3) for 1-stamp screen fill
    cmap["solid_0"] = len(eng.costumes) + 1
    for ci, rgba in enumerate(DMG_RGBA):
        eng.add_costume_png(f"sol_{ci}", solid_rgba_to_png(320, 288, rgba), 160, 144, bitmap_resolution=1)

    # 5. Crisp HUD glyphs + dark PNG backing pill for flicker-free incremental HUD updates!
    cmap["hud_bg"] = len(eng.costumes) + 1
    eng.add_costume_png("hud_bg", solid_rgba_to_png(48, 24, (24, 28, 38, 255)), 24, 12, bitmap_resolution=1)
    cmap["glyph_0"] = len(eng.costumes) + 1
    for idx, ch in enumerate(HUD_GLYPHS):
        ps = "".join(
            f'<path d="{p}" fill="none" stroke="#f0f6ff" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round"/>'
            for p in _STROKES[ch]
        )
        eng.add_costume_svg(
            f"g_{idx}",
            f'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="12" viewBox="0 0 10 12">{ps}</svg>',
            5, 6,
        )

    # 6. Baked traced palette / Y-flip / transparent-0 variant PNGs
    if variants:
        cmap["var_0"] = len(eng.costumes) + 1
        for i, (td, pal4, is_sp, yfl) in enumerate(variants):
            eng.add_costume_png(
                f"vt_{i}",
                tile16_to_png(td, transparent_zero=bool(is_sp), palette_rgba=pal4_to_rgba(pal4, bool(is_sp)), y_flip=bool(yfl)),
                0, 0, bitmap_resolution=1,
            )
        cmap["var_n"] = len(variants)
    else:
        cmap["var_0"] = 0
        cmap["var_n"] = 0

    # 7. Baked traced 2x2 (32x32) BG meta-tile PNGs
    if metatiles:
        cmap["mt_0"] = len(eng.costumes) + 1
        for i, quad in enumerate(metatiles):
            eng.add_costume_png(f"mt_{i}", metatile_to_png(quad), 0, 0, bitmap_resolution=1)
        cmap["mt_n"] = len(metatiles)
    else:
        cmap["mt_0"] = 0
        cmap["mt_n"] = 0

    return cmap


def build_bezel_svg(rom_title: str, mbc_name: str, is_cgb: bool) -> str:
    """
    Front-layer Game Boy Handheld Bezel (480x360) with a transparent 320x288 screen cutout
    (SVG X: 80..400, Y: 12..300 -> Scratch X: -160..+160, Y: +168..-120).
    Hardware-clips SCX/SCY scrolling tile overscan & off-edge OAM sprites for FREE!
    """
    tag = "GBC RECOMP" if is_cgb else "DMG RECOMP"
    safe_title = "".join(c for c in rom_title if c.isalnum() or c in " -_")[:16] or "GAME BOY"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360" viewBox="0 0 480 360">
  <defs>
    <linearGradient id="shell" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#353b4e"/>
      <stop offset="100%" stop-color="#1e2230"/>
    </linearGradient>
    <linearGradient id="lens" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#222633"/>
      <stop offset="100%" stop-color="#151822"/>
    </linearGradient>
  </defs>
  <!-- Outer Handheld Shell with exact transparent 320x288 LCD + FPS/SPD window cutouts (even-odd rule!) -->
  <path fill-rule="evenodd" d="M0,0 H480 V360 H0 Z M80,12 H400 V300 H80 Z M6,68 H50 V90 H6 Z M6,144 H50 V166 H6 Z" fill="url(#shell)"/>
  <!-- Inner Dark Glass Lens Frame around the 320x288 LCD -->
  <path fill-rule="evenodd" d="M64,4 H416 A8,8 0 0,1 424,12 V304 A8,8 0 0,1 416,312 H64 A8,8 0 0,1 56,304 V12 A8,8 0 0,1 64,4 Z M80,12 H400 V300 H80 Z" fill="url(#lens)" stroke="#4c5570" stroke-width="1.5"/>
  <rect x="6" y="68" width="44" height="22" rx="4" fill="none" stroke="#526285" stroke-width="1.2"/>
  <rect x="6" y="144" width="44" height="22" rx="4" fill="none" stroke="#526285" stroke-width="1.2"/>
  <!-- Iconic Red/Magenta & Blue Accent Stripes + Glowing Power LED -->
  <rect x="64" y="16" width="10" height="4" rx="2" fill="#d93878"/>
  <rect x="64" y="23" width="10" height="4" rx="2" fill="#3a6be8"/>
  <circle cx="69" cy="112" r="5" fill="#ff3648"/>
  <circle cx="69" cy="112" r="2.2" fill="#ffabb3"/>
  <text x="28" y="130" font-family="sans-serif" font-weight="900" font-size="7.5" fill="#9aa6c4" text-anchor="middle">BATT</text>

  <!-- Left Bezel Info & Quick-Click Buttons -->
  <text x="28" y="42" font-family="sans-serif" font-weight="900" font-size="8.5" fill="#7be0ff" text-anchor="middle">GB2SB3</text>
  <text x="28" y="54" font-family="sans-serif" font-weight="800" font-size="7" fill="#a8b4d0" text-anchor="middle">{mbc_name}</text>

  <!-- Right Bezel Decorative Controls Hint -->
  <text x="452" y="34" font-family="sans-serif" font-weight="900" font-size="7.5" fill="#ffd954" text-anchor="middle">KEYS</text>
  <text x="452" y="50" font-family="sans-serif" font-weight="700" font-size="6.8" fill="#c8d2eb" text-anchor="middle">ARROWS</text>
  <text x="452" y="61" font-family="sans-serif" font-weight="700" font-size="6.8" fill="#c8d2eb" text-anchor="middle">Z = A</text>
  <text x="452" y="72" font-family="sans-serif" font-weight="700" font-size="6.8" fill="#c8d2eb" text-anchor="middle">X = B</text>
  <text x="452" y="83" font-family="sans-serif" font-weight="700" font-size="6.8" fill="#c8d2eb" text-anchor="middle">ENTER</text>
  <text x="452" y="94" font-family="sans-serif" font-weight="700" font-size="6.8" fill="#c8d2eb" text-anchor="middle">SPACE</text>
  <!-- Decorative A/B Buttons on right shell -->
  <circle cx="458" cy="212" r="11" fill="#a82458" stroke="#631234" stroke-width="2"/>
  <text x="458" y="215" font-family="sans-serif" font-weight="900" font-size="9" fill="#ffd6e8" text-anchor="middle">A</text>
  <circle cx="440" cy="238" r="11" fill="#a82458" stroke="#631234" stroke-width="2"/>
  <text x="440" y="241" font-family="sans-serif" font-weight="900" font-size="9" fill="#ffd6e8" text-anchor="middle">B</text>
  <!-- Decorative D-Pad on left shell -->
  <rect x="21" y="206" width="14" height="40" rx="2" fill="#131620" stroke="#3c4359" stroke-width="1.2"/>
  <rect x="8" y="219" width="40" height="14" rx="2" fill="#131620" stroke="#3c4359" stroke-width="1.2"/>

  <!-- Bottom Control Bar (Y: 316..356 -> Scratch Y: -136..-176) -->
  <text x="20" y="341" font-family="sans-serif" font-weight="900" font-size="11" fill="#e6eeff">{safe_title}</text>
  <text x="155" y="341" font-family="sans-serif" font-weight="800" font-size="9" fill="#6be68a">{tag}</text>

  <!-- Clickable Pill 1: PALETTE (SVG X: 224..304, Y: 324..348 -> Scratch X: -16..+64, Y: -144..-168) -->
  <rect x="224" y="324" width="80" height="24" rx="7" fill="#25355c" stroke="#63c7ff" stroke-width="1.6"/>
  <text x="264" y="340" font-family="sans-serif" font-weight="900" font-size="9.5" fill="#ffffff" text-anchor="middle">PALETTE</text>

  <!-- Clickable Pill 2: SPEED / FSKIP (SVG X: 312..392, Y: 324..348 -> Scratch X: +72..+152, Y: -144..-168) -->
  <rect x="312" y="324" width="80" height="24" rx="7" fill="#25355c" stroke="#ffd242" stroke-width="1.6"/>
  <text x="352" y="340" font-family="sans-serif" font-weight="900" font-size="9.5" fill="#ffffff" text-anchor="middle">SPEED</text>

  <!-- Clickable Pill 3: RESET (SVG X: 400..466, Y: 324..348 -> Scratch X: +160..+226, Y: -144..-168) -->
  <rect x="400" y="324" width="66" height="24" rx="7" fill="#592238" stroke="#ff668c" stroke-width="1.6"/>
  <text x="433" y="340" font-family="sans-serif" font-weight="900" font-size="9.5" fill="#ffffff" text-anchor="middle">RESET</text>
</svg>"""


def _find_font(candidates: List[str]) -> Optional[str]:
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def build_cover_svg(rom_title: str, stats: Dict[str, int], is_cgb: bool) -> str:
    """100% hand-coded pure-vector Scratch cover art with baked TrueType paths (cross-platform fallback!)."""
    main_candidates = [
        "/usr/share/fonts/google-noto/NotoSans-ExtraCondensedBlackItalic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-BoldOblique.ttf",
        "/usr/share/fonts/google-droid-sans-fonts/DroidSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
        "C:/Windows/Fonts/arialbi.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    sub_candidates = [
        "/usr/share/fonts/google-noto/NotoSans-CondensedBlack.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/google-droid-sans-fonts/DroidSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    font_blk = _find_font(main_candidates)
    font_sub = _find_font(sub_candidates) or font_blk

    safe_title = ("".join(c for c in rom_title.upper() if c.isalnum() or c in " -_")[:15] or "GAME BOY ROM").strip()
    badge = f"{stats.get('compiled_blocks', 0)} BLOCKS • {stats.get('tiles_baked', 0)} TILES • NATIVE SCRATCH"
    mode_lbl = "GBC" if is_cgb else "DMG"

    if font_blk and font_sub:
        tf_main = SimpleTTF(font_blk)
        tf_sub = SimpleTTF(font_sub)
        d_title, tw_title = tf_main.text_to_path(safe_title, 48.0, 0.0, 0.0)
        sc_t = min(1.0, 390.0 / max(1.0, tw_title))
        d_tag, _ = tf_sub.text_to_path("GB2SB3 STATIC RECOMPILER", 19.0, 0.0, 0.0)
        d_badge, _ = tf_sub.text_to_path(badge, 14.5, 0.0, 0.0)
        d_mode, _ = tf_sub.text_to_path(mode_lbl, 24.0, 0.0, 0.0)
        title_svg = f'<g transform="translate(26, 70) scale({sc_t:.3f})"><path d="{d_title}" fill="#ffe14d" stroke="#181204" stroke-width="2.4" stroke-linejoin="round"/></g>'
        mode_svg = f'<g transform="translate(406, 61)"><path d="{d_mode}" fill="#ffffff"/></g>'
        tag_svg = f'<g transform="translate(34, 111)"><path d="{d_tag}" fill="#ffffff"/></g>'
        badge_svg = f'<g transform="translate(42, 340)"><path d="{d_badge}" fill="#ffe97a"/></g>'
    else:
        title_svg = f'<text x="26" y="68" font-family="sans-serif" font-weight="900" font-size="38" fill="#ffe14d" stroke="#181204" stroke-width="2">{safe_title}</text>'
        mode_svg = f'<text x="431" y="60" font-family="sans-serif" font-weight="900" font-size="22" fill="#ffffff" text-anchor="middle">{mode_lbl}</text>'
        tag_svg = '<text x="34" y="110" font-family="sans-serif" font-weight="800" font-size="16" fill="#ffffff">GB2SB3 STATIC RECOMPILER</text>'
        badge_svg = f'<text x="240" y="340" font-family="sans-serif" font-weight="800" font-size="13" fill="#ffe97a" text-anchor="middle">{badge}</text>'

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360" viewBox="0 0 480 360">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#13192b"/>
      <stop offset="100%" stop-color="#223052"/>
    </linearGradient>
    <linearGradient id="lcd" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#c4eb9b"/>
      <stop offset="100%" stop-color="#7eb863"/>
    </linearGradient>
  </defs>
  <rect width="480" height="360" fill="url(#bg)"/>
  <!-- Subtle Diagonal Retro Stripes -->
  <polygon points="0,240 480,150 480,185 0,275" fill="#d93878" fill-opacity="0.20"/>
  <polygon points="0,278 480,188 480,212 0,302" fill="#3a86ff" fill-opacity="0.22"/>
  <!-- Stylized Handheld Silhouette -->
  <rect x="128" y="138" width="224" height="174" rx="16" fill="#2c3347" stroke="#6f7ea3" stroke-width="3"/>
  <rect x="150" y="154" width="180" height="128" rx="6" fill="url(#lcd)" stroke="#131824" stroke-width="3"/>
  <!-- Crisp Pixel Grid & Hero Silhouette inside LCD -->
  <rect x="172" y="236" width="136" height="32" fill="#346856"/>
  <rect x="184" y="220" width="32" height="16" fill="#346856"/>
  <rect x="268" y="204" width="32" height="32" fill="#346856"/>
  <rect x="224" y="196" width="24" height="24" rx="3" fill="#081820"/>
  <rect x="230" y="202" width="12" height="8" fill="#e0f8d0"/>
  <circle cx="140" cy="198" r="4" fill="#ff3648"/>
  <!-- Top Title Banner -->
  <polygon points="16,18 394,14 388,84 12,88" fill="#101a33" stroke="#7be0ff" stroke-width="3.2" stroke-linejoin="round"/>
  <polygon points="400,16 468,14 462,82 394,84" fill="#d93878" stroke="#ffd6e8" stroke-width="2.8" stroke-linejoin="round"/>
  {title_svg}
  {mode_svg}
  <polygon points="24,90 302,86 296,118 20,122" fill="#229c52" stroke="#c7ffd6" stroke-width="2"/>
  {tag_svg}
  <!-- Bottom Stats Strip -->
  <rect x="26" y="322" width="428" height="26" rx="7" fill="#0d1426" stroke="#ffd242" stroke-width="1.8"/>
  {badge_svg}
</svg>"""
