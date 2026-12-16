"""
Core SM83 -> Native Vanilla Scratch 3.0 Static Recompiler, Hybrid Fallback CPU,
MBC0/1/3/5 + DMG/CGB MMU, and 30 FPS 1-Stamp Tile-Atlas + Universal Fallback PPU.
"""
from typing import Dict, List, Optional, Tuple
from sb3_builder import (
    BlockWriter, Expr, ProjectBuilder, TargetBuilder,
    abs_, ensure_expr, floor_, key_pressed, mouse_down, mouse_x, mouse_y,
    op_and, op_join, op_length, op_letter_of, op_not, op_or, op_round, timer_,
)
from sm83_isa import (
    BasicBlock, IRIf, IRSeq, Instr, RomInfo,
    FZ, FN, FH, FC, FALL,
)
from ppu_assets import (
    B64S_ALPHA, HASH_MOD, HASH_MUL, HUD_GLYPHS,
    add_ppu_costumes, build_bezel_svg, build_cover_svg,
    encode_b64s, is_tile_y_symmetric, pal_hash, tile_hash, variant_hash,
)

# Max ROM size stored as flat 1-byte list before switching to zero-decode direct bank reads
FLAT_ROM_MAX = 131072   # 128 KB (strictly < Scratch's 200,000 list-item limit!)
HEX_ROM_MAX = 1048576   # <= 1 MB uses direct native V8 Number("0x...") Hex reads (0.001ms bank switch!)


def _lzss_compress(data: bytes) -> bytes:
    """
    Byte-aligned LZSS compressor (1 flag byte per 8 tokens; LSB-first):
      bit=0 -> 1 literal byte
      bit=1 -> 2 bytes ((mlen - 3) << 12) | (off - 1), mlen in 3..18, off in 1..4096
    """
    n = len(data)
    if n == 0:
        return b""
    out = bytearray()
    pos_map: Dict[bytes, List[int]] = {}
    i = 0
    while i < n:
        flag_pos = len(out)
        out.append(0)
        flags = 0
        for bit in range(8):
            if i >= n:
                break
            best_len = 0
            best_off = 0
            if i + 3 <= n:
                key = data[i:i + 3]
                cands = pos_map.get(key)
                if cands:
                    min_p = i - 4096
                    for p in reversed(cands):
                        if p < min_p:
                            break
                        ml = 3
                        lim = min(18, n - i)
                        while ml < lim and data[p + ml] == data[i + ml]:
                            ml += 1
                        if ml > best_len:
                            best_len = ml
                            best_off = i - p
                            if best_len == 18:
                                break
            if best_len >= 3:
                flags |= (1 << bit)
                tok = ((best_len - 3) << 12) | (best_off - 1)
                out.append((tok >> 8) & 0xFF)
                out.append(tok & 0xFF)
                end_p = min(i + best_len, n - 2)
                for p in range(i, end_p):
                    k3 = data[p:p + 3]
                    lst = pos_map.get(k3)
                    if lst is None:
                        pos_map[k3] = [p]
                    else:
                        lst.append(p)
                        if len(lst) > 16:
                            del lst[:-16]
                i += best_len
            else:
                out.append(data[i])
                if i + 3 <= n:
                    k3 = data[i:i + 3]
                    lst = pos_map.get(k3)
                    if lst is None:
                        pos_map[k3] = [i]
                    else:
                        lst.append(i)
                        if len(lst) > 16:
                            del lst[:-16]
                i += 1
        out[flag_pos] = flags
    return bytes(out)


def _lzss_decompress(comp: bytes, expected_len: int) -> bytes:
    """Reference decoder used at compile time to self-verify compressed ROM chunks."""
    out = bytearray()
    ci = 0
    clen = len(comp)
    while len(out) < expected_len and ci < clen:
        fl = comp[ci]
        ci += 1
        for _ in range(8):
            if len(out) >= expected_len or ci >= clen:
                break
            if (fl & 1) == 0:
                out.append(comp[ci])
                ci += 1
            else:
                hi = comp[ci]
                lo = comp[ci + 1]
                ci += 2
                ml = (hi >> 4) + 3
                off = ((hi & 0x0F) << 8) | lo
                off += 1
                for _ in range(ml):
                    out.append(out[-off])
            fl >>= 1
    return bytes(out)


def _build_nibble_tables() -> Dict[str, List[int]]:
    hi4_s = [(x >> 4) * 16 for x in range(256)]
    hi4_n = [x >> 4 for x in range(256)]
    lo4_s = [(x & 15) * 16 for x in range(256)]
    lo4_n = [x & 15 for x in range(256)]
    n_and, n_and16 = [], []
    n_or, n_or16 = [], []
    n_xor, n_xor16 = [], []
    for a in range(16):
        for b in range(16):
            n_and.append(a & b); n_and16.append((a & b) * 16)
            n_or.append(a | b);  n_or16.append((a | b) * 16)
            n_xor.append(a ^ b); n_xor16.append((a ^ b) * 16)
    inter_lo = []
    inter_hi = []
    for n in range(16):
        lo = 0; hi = 0
        for i in range(4):
            bit = (n >> i) & 1
            lo |= bit << (i * 2)
            hi |= bit << (i * 2 + 1)
        inter_lo.append(lo)
        inter_hi.append(hi)
    flip4 = [
        ((c & 3) << 6) | (((c >> 2) & 3) << 4) | (((c >> 4) & 3) << 2) | ((c >> 6) & 3)
        for c in range(256)
    ]
    # Direct 256-byte nibble interleave LUTs (eliminates nested HI4/LO4 lookups -> 2.2x faster drawDynTile!)
    ihi_lo = [inter_lo[x >> 4] for x in range(256)]
    ihi_hi = [inter_hi[x >> 4] for x in range(256)]
    ilo_lo = [inter_lo[x & 15] for x in range(256)]
    ilo_hi = [inter_hi[x & 15] for x in range(256)]
    # 4-pixel horizontal RLE tables for pixel-exact arbitrary-palette drawDynTile
    rle4_n, rle4_c, rle4_x0, rle4_x1 = [], [], [], []
    for c in range(256):
        px = [(c >> 6) & 3, (c >> 4) & 3, (c >> 2) & 3, c & 3]
        runs = []
        k = 0
        while k < 4:
            x0 = k
            col = px[k]
            k += 1
            while k < 4 and px[k] == col:
                k += 1
            runs.append((col, x0, k - 1))
        rle4_n.append(len(runs))
        for ri in range(4):
            if ri < len(runs):
                rle4_c.append(runs[ri][0])
                rle4_x0.append(runs[ri][1])
                rle4_x1.append(runs[ri][2])
            else:
                rle4_c.append(0)
                rle4_x0.append(0)
                rle4_x1.append(0)
    return {
        "HI4_S": hi4_s, "HI4_N": hi4_n, "LO4_S": lo4_s, "LO4_N": lo4_n,
        "N_AND": n_and, "N_AND16": n_and16,
        "N_OR": n_or, "N_OR16": n_or16,
        "N_XOR": n_xor, "N_XOR16": n_xor16,
        "POW2": [1, 2, 4, 8, 16, 32, 64, 128],
        "IHI_LO": ihi_lo, "IHI_HI": ihi_hi,
        "ILO_LO": ilo_lo, "ILO_HI": ilo_hi,
        "FLIP4": flip4,
        "RLE4_N": rle4_n, "RLE4_C": rle4_c, "RLE4_X0": rle4_x0, "RLE4_X1": rle4_x1,
        "DMG_RGB24": [14743760, 8962160, 3434582, 530464],
        "CELL_TX": [c % 21 for c in range(399)],
        "CELL_TY": [c // 21 for c in range(399)],
    }


def compile_rom_to_sb3(
    rom: bytes,
    info: RomInfo,
    blocks: List[BasicBlock],
    tiles: List[bytes],
    stats: Dict[str, int],
    out_sb3: str,
    default_palette: int = 0,
    default_speed: int = 1,
    variants: Optional[List[Tuple[bytes, Tuple[int, int, int, int], int, int]]] = None,
    metatiles: Optional[List[Tuple]] = None,
    check_size: bool = True,
) -> ProjectBuilder:
    pb = ProjectBuilder()
    pb.stage.add_costume_svg(
        "stage_bg",
        '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360"><rect width="480" height="360" fill="#181c26"/></svg>',
        240, 180,
    )

    eng = pb.add_sprite("GBRecomp")
    eng.visible = False
    cmap = add_ppu_costumes(eng, tiles, bake_sprites=True, variants=variants, metatiles=metatiles)
    stats["tiles_baked"] = len(tiles)

    is_cgb = info.is_cgb
    flat_rom = len(rom) <= FLAT_ROM_MAX
    use_hex = (not flat_rom) and (len(rom) <= HEX_ROM_MAX)
    use_cached = (not flat_rom) and (not use_hex)
    mbc_id = {"ROM": 0, "MBC1": 1, "MBC3": 3, "MBC5": 5}.get(info.mbc, 5)
    rom_banks = info.rom_banks
    mbc1_remap0 = (mbc_id == 1 and rom_banks > 32)
    ht_size = 1 << max(12, (len(tiles) * 2).bit_length())

    # Build VHT (variant hash -> costume index) and MTHT (4-costume quad -> metatile costume index)
    dmg_bg_e4 = (0x10000, 0x10001, 0x10002, 0x10003)
    dmg_sp_e4 = (0, 0x10001, 0x10002, 0x10003)
    vht_pairs: List[Tuple[int, int]] = []
    seen_vh_map: Set[int] = set()
    if variants:
        for vi, (td, pal4, is_sp, yfl) in enumerate(variants):
            cos_id = cmap["var_0"] + vi
            th = tile_hash(td) or 1
            ph = pal_hash(pal4, is_sp)
            vh = variant_hash(th, ph, is_sp, yfl)
            if vh not in seen_vh_map:
                seen_vh_map.add(vh)
                vht_pairs.append((vh, cos_id))
            if yfl == 0 and is_tile_y_symmetric(td):
                vh_y = variant_hash(th, ph, is_sp, 1)
                if vh_y not in seen_vh_map:
                    seen_vh_map.add(vh_y)
                    vht_pairs.append((vh_y, cos_id))
    for bi, td in enumerate(tiles):
        if is_tile_y_symmetric(td):
            th = tile_hash(td) or 1
            vh_bg = variant_hash(th, pal_hash(dmg_bg_e4, 0), 0, 1)
            if vh_bg not in seen_vh_map:
                seen_vh_map.add(vh_bg)
                vht_pairs.append((vh_bg, cmap["bg_tile_0"] + bi))
            vh_sp = variant_hash(th, pal_hash(dmg_sp_e4, 1), 1, 1)
            if vh_sp not in seen_vh_map:
                seen_vh_map.add(vh_sp)
                vht_pairs.append((vh_sp, cmap["sp_tile_0"] + bi))
    has_vht = len(vht_pairs) > 0
    vht_size = (1 << max(11, (len(vht_pairs) * 2).bit_length())) if has_vht else 0

    mt_entries: List[Tuple[int, int, int]] = []
    if metatiles:
        base_idx_map = {td: i for i, td in enumerate(tiles)}
        var_bg_map: Dict[Tuple[bytes, Tuple[int, int, int, int], int], int] = {}
        if variants:
            for vi, (td, pal4, is_sp, yfl) in enumerate(variants):
                if is_sp == 0:
                    var_bg_map[(td, pal4, yfl)] = cmap["var_0"] + vi
        for mi, quad in enumerate(metatiles):
            scos = []
            ok_q = True
            for td, pal4, xfl, yfl in quad:
                eff_yfl = 0 if is_tile_y_symmetric(td) else yfl
                cid = None
                if pal4 == dmg_bg_e4 and eff_yfl == 0 and td in base_idx_map:
                    cid = cmap["bg_tile_0"] + base_idx_map[td]
                elif (td, pal4, eff_yfl) in var_bg_map:
                    cid = var_bg_map[(td, pal4, eff_yfl)]
                if cid is None:
                    ok_q = False
                    break
                scos.append(-cid if xfl else cid)
            if ok_q:
                k1 = (scos[0] + 8192) * 16384 + (scos[1] + 8192)
                k2 = (scos[2] + 8192) * 16384 + (scos[3] + 8192)
                mt_entries.append((k1, k2, cmap["mt_0"] + mi))
    has_mt = len(mt_entries) > 0
    mtht_size = (1 << max(10, (len(mt_entries) * 2).bit_length())) if has_mt else 0

    vram_sz = 16384 if is_cgb else 8192
    wram_sz = 32768 if is_cgb else 8192
    sram_sz = max(8192, min(131072, info.ram_bytes))
    tile_slots = 768 if is_cgb else 384

    # =========================================================================
    # 1. CARTRIDGE ROM (TIERED PACKING + 12-SLOT LRU CACHE FOR >1MB), HASH TABLE & LUTs
    # =========================================================================
    has_b64_chunks = False
    has_hex_chunks = False
    cache_slots = 1
    if flat_rom:
        eng.lst("ROM", list(rom))
    else:
        # Bank 0 (0x0000..0x3FFF) as flat integer list (58 KB JSON -> 1-block O(1) read, 0ms boot!)
        eng.lst("ROM0", list(rom[:0x4000]))
        if use_hex:
            # <= 1 MB ROMs: Deduped Direct native V8 Number("0x...") Hex banks -> ZERO decodeBank spikes EVER!
            hex_map: Dict[bytes, int] = {}
            hex_banks: List[str] = []
            bank_hidx: List[int] = []
            for bk in range(rom_banks):
                raw_bk = rom[bk * 0x4000:(bk + 1) * 0x4000]
                if len(raw_bk) < 0x4000:
                    raw_bk = raw_bk + bytes([0xFF] * (0x4000 - len(raw_bk)))
                uid = hex_map.get(raw_bk)
                if uid is None:
                    uid = len(hex_banks) + 1
                    hex_map[raw_bk] = uid
                    hex_banks.append(raw_bk.hex().upper())
                bank_hidx.append(uid)
            eng.lst("ROM_PAK", hex_banks)
            eng.lst("BANK_HIDX", bank_hidx)
        else:
            # > 1 MB ROMs (2 MB - 4 MB): Dedup + Trailing-Pad Trim + Adaptive LZSS/Raw + 12-slot LRU ROM_CACHE!
            chunk_map: Dict[Tuple[int, bytes], int] = {}
            chunk_raws: List[bytes] = []
            bank_idx: List[int] = []
            bank_pad: List[int] = []
            for bk in range(rom_banks):
                raw_bk = rom[bk * 0x4000:(bk + 1) * 0x4000]
                if len(raw_bk) < 0x4000:
                    raw_bk = raw_bk + bytes([0xFF] * (0x4000 - len(raw_bk)))
                pad = raw_bk[-1]
                tlen = len(raw_bk)
                while tlen > 0 and raw_bk[tlen - 1] == pad:
                    tlen -= 1
                bank_pad.append(pad)
                if tlen == 0:
                    bank_idx.append(0)
                else:
                    payload = raw_bk[:tlen]
                    ckey = (tlen, payload)
                    uid = chunk_map.get(ckey)
                    if uid is None:
                        uid = len(chunk_raws) + 1
                        chunk_map[ckey] = uid
                        chunk_raws.append(payload)
                    bank_idx.append(uid)

            num_unique = len(chunk_raws)
            cache_slots = min(12, max(1, num_unique))
            chunk_best: List[Tuple[bytes, int, int]] = []  # (best_bytes, is_lz, raw_len)
            pak_strs: List[str] = []
            bank_len: List[int] = []
            bank_fmt: List[int] = []
            for payload in chunk_raws:
                lz = _lzss_compress(payload)
                if len(lz) < len(payload):
                    assert _lzss_decompress(lz, len(payload)) == payload
                    best, is_lz = lz, 1
                else:
                    best, is_lz = payload, 0
                b64s = encode_b64s(best)
                chunk_best.append((best, is_lz, len(payload)))
                pak_strs.append(b64s)
                bank_len.append(len(payload))
                bank_fmt.append(is_lz)

            # Estimate non-ROM_PAK project.json bytes; greedily upgrade smallest chunks from B64S -> Hex (0 B64_MAP scans!)
            est_non_pak = (
                3_050_000
                + len(blocks) * 5500
                + len(eng.costumes) * 195
                + ht_size * 16
                + vht_size * 16
                + mtht_size * 24
                + vram_sz * 2
                + wram_sz * 2
                + sram_sz * 2
                + 120_000
            )
            pak_bytes = sum(len(s) + 3 for s in pak_strs)
            order = sorted(range(num_unique), key=lambda ui: len(chunk_best[ui][0]))
            for ui in order:
                best, is_lz, _ = chunk_best[ui]
                delta = len(best) * 2 - len(pak_strs[ui])
                if est_non_pak + pak_bytes + delta < 4_650_000:
                    pak_strs[ui] = best.hex().upper()
                    bank_fmt[ui] = 2 + is_lz
                    pak_bytes += delta

            has_b64_chunks = any(f in (0, 1) for f in bank_fmt)
            has_hex_chunks = any(f in (2, 3) for f in bank_fmt)

            eng.lst("ROM_PAK", pak_strs)
            eng.lst("BANK_IDX", bank_idx)
            eng.lst("BANK_PAD", bank_pad)
            eng.lst("BANK_LEN", bank_len)
            eng.lst("BANK_FMT", bank_fmt)
            eng.lst("UID_SLOT", [0] * num_unique)
            eng.lst("SLOT_UID", [0] * cache_slots)
            eng.lst("SLOT_LRU", [0] * cache_slots)
            eng.lst("ROM_CACHE", [])
            if has_b64_chunks:
                eng.lst("B64_MAP", list(B64S_ALPHA))

    bb_banks = {bb.bank for bb in blocks}
    eng.lst("HAS_BB", [1 if bk in bb_banks else 0 for bk in range(rom_banks)])

    eng.lst("VRAM", [0] * vram_sz)
    eng.lst("WRAM", [0] * wram_sz)
    eng.lst("SRAM", [0] * sram_sz)
    eng.lst("OAM", [0] * 160)
    eng.lst("HRAM", [0] * 127)
    eng.lst("IO", [0] * 128)
    io_sp_r = [0] * 128
    for r in (0x00, 0x0F, 0x41):
        io_sp_r[r] = 1
    if is_cgb:
        for r in (0x4D, 0x4F, 0x68, 0x69, 0x6A, 0x6B, 0x70):
            io_sp_r[r] = 1
    eng.lst("IO_SP_R", io_sp_r)

    # Special-write IO flag table (incl. raster/palette regs 0x42/0x43/0x47..0x4B for mid-screen splitLog!)
    io_sp_w = [0] * 128
    for r in (0x02, 0x04, 0x07, 0x0F, 0x40, 0x41, 0x42, 0x43, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x4B):
        io_sp_w[r] = 1
    if is_cgb:
        for r in (0x4D, 0x4F, 0x55, 0x68, 0x69, 0x6A, 0x6B, 0x70):
            io_sp_w[r] = 1
    eng.lst("IO_SP_W", io_sp_w)

    if mbc_id == 3:
        eng.lst("RTC", [0, 0, 0, 0, 0])
        eng.lst("RTC_LAT", [0, 0, 0, 0, 0])
    init_bg_key = pal_hash((0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF), 0)
    init_t0_key = pal_hash((0, 0x7FFF, 0x7FFF, 0x7FFF), 1)
    if is_cgb:
        eng.lst("BG_CRAM", [255, 127] * 32)
        eng.lst("OBJ_CRAM", [255, 127] * 32)
        eng.lst("CGB_RGB24", [16316664] * 64)
        eng.lst("BG_PAL_KEY", [init_bg_key] * 8)
        eng.lst("BG_T0_PAL_KEY", [init_t0_key] * 8)
        eng.lst("OBJ_PAL_KEY", [init_t0_key] * 8)
        eng.lst("BG_PAL_VER", [1] * 8)
        eng.lst("OBJ_PAL_VER", [1] * 8)
        eng.lst("S0_CRAM", [255, 127] * 64)
        eng.lst("LS0_CRAM", [255, 127] * 64)
        eng.lst("S0_RGB24", [16316664] * 64)
        eng.lst("LS0_RGB24", [16316664] * 64)
        eng.lst("S0_PAL_KEY", [init_bg_key] * 8 + [init_t0_key] * 16)
        eng.lst("LS0_PAL_KEY", [init_bg_key] * 8 + [init_t0_key] * 16)
        eng.lst("SPLIT_CRAM", [])
        eng.lst("SPLIT_RGB24", [])
        eng.lst("SPLIT_PAL_KEY", [])
        eng.lst("LSPLIT_CRAM", [])
        eng.lst("LSPLIT_RGB24", [])
        eng.lst("LSPLIT_PAL_KEY", [])

    # O(1) Direct-Mapped Open-Addressing Tile Hash Table
    ht_key = [0] * ht_size
    ht_val = [0] * ht_size
    for idx, td in enumerate(tiles):
        h = tile_hash(td) or 1
        sl = h & (ht_size - 1)
        while ht_key[sl] != 0:
            sl = (sl + 1) & (ht_size - 1)
        ht_key[sl] = h
        ht_val[sl] = idx + 1
    eng.lst("HT_KEY", ht_key)
    eng.lst("HT_VAL", ht_val)

    if has_vht:
        vht_key = [0] * vht_size
        vht_val = [0] * vht_size
        for vh, cos_id in vht_pairs:
            sl = vh & (vht_size - 1)
            while vht_key[sl] != 0:
                sl = (sl + 1) & (vht_size - 1)
            vht_key[sl] = vh
            vht_val[sl] = cos_id
        eng.lst("VHT_KEY", vht_key)
        eng.lst("VHT_VAL", vht_val)

    if has_mt:
        mt_k1 = [0] * mtht_size
        mt_k2 = [0] * mtht_size
        mt_val = [0] * mtht_size
        for k1, k2, mcos in mt_entries:
            h = ((k1 % HASH_MOD) * HASH_MUL + k2) % HASH_MOD or 1
            sl = h & (mtht_size - 1)
            while mt_val[sl] != 0:
                sl = (sl + 1) & (mtht_size - 1)
            mt_k1[sl] = k1
            mt_k2[sl] = k2
            mt_val[sl] = mcos
        eng.lst("MTHT_K1", mt_k1)
        eng.lst("MTHT_K2", mt_k2)
        eng.lst("MTHT_VAL", mt_val)

    zero_th = tile_hash(bytes(16)) or 1
    eng.lst("tileDirty", [0] * tile_slots)
    eng.lst("dirtyTiles", [])
    eng.lst("tileVer", [1] * tile_slots)
    eng.lst("tileHash", [zero_th] * tile_slots)
    eng.lst("tileCos", [cmap["bg_tile_0"]] * tile_slots)
    eng.lst("tileSpCos", [cmap["sp_tile_0"]] * tile_slots)
    eng.lst("scrSig", [-1] * 399)
    eng.lst("winSig", [-1] * 378)
    eng.lst("MAP_COS", [0] * 2048)
    eng.lst("MAP_COS_EP", [0] * 2048)
    if has_mt:
        eng.lst("MAP_MT", [-2] * 2048)
    eng.lst("oldSp", [])
    eng.lst("oldSpMark", [0] * 400)
    eng.lst("dirtyMap", [])
    eng.lst("dirtyMapMark", [0] * 2048)
    # OAM diffing, 0x80 priority, Window incremental & raster splitLog state lists
    eng.lst("spPrevX", [0] * 40)
    eng.lst("spPrevY", [0] * 40)
    eng.lst("spPrevVis", [0] * 40)
    eng.lst("spPrevS1", [0] * 40)
    eng.lst("spPrevS2", [0] * 40)
    eng.lst("spPrevSh", [8] * 40)
    eng.lst("spPrevFl", [0] * 40)
    eng.lst("dirtySp", [0] * 40)
    eng.lst("spOverMask", [0] * 400)
    eng.lst("spOverList", [])
    eng.lst("prioCells", [])
    eng.lst("prioMark", [0] * 400)
    eng.lst("prioWin", [])
    eng.lst("prioWinMark", [0] * 378)
    eng.lst("prioMinSi", [99] * 400)
    eng.lst("dirtyWin", [])
    eng.lst("dirtyWinMark", [0] * 378)
    eng.lst("curSplit", [])
    eng.lst("lastSplit", [])
    eng.lst("mrgSplit", [])
    eng.lst("bandSig", [-1] * 16)
    eng.lst("bandObp", [-1] * 16)
    eng.lst("spMaxSh", [8] * 40)
    eng.lst("hpSpList", [])
    eng.lst("mixRects", [])
    eng.lst("visSp", [])
    eng.lst("SP_KEY1", [-1] * 40)
    eng.lst("SP_KEY2", [-1] * 40)
    eng.lst("SP_COS1", [0] * 40)
    eng.lst("SP_COS2", [0] * 40)
    eng.lst("SP_EP", [-1] * 40)

    # Precomputed PPU tile-ID (signed/unsigned), X/Y-flip & CGB attribute LUTs (kills inner-loop branches!)
    eng.lst("S_TID", [257 + t if t < 128 else 1 + t for t in range(256)] + [1 + t for t in range(256)])
    eng.lst("B_XFL", [1 if (a & 32) else 0 for a in range(256)])
    eng.lst("B_YFL", [1 if (a & 64) else 0 for a in range(256)])
    if is_cgb:
        eng.lst("B_VBK", [384 if (a & 8) else 0 for a in range(256)])

    # Fast zero-loop bitwise & nibble interleave tables (< 6 KB JSON!)
    for tname, tvals in _build_nibble_tables().items():
        eng.lst(tname, tvals)
    eng.lst("HUD_G", list(HUD_GLYPHS))

    # =========================================================================
    # 2. SCALAR CPU, MMU, PPU & UI VARIABLES
    # =========================================================================
    V = eng.var
    L = lambda n: eng.var(n, 0)

    # SM83 Registers & Flags (exact Pan Docs post-boot DMG/CGB state; scalar vars = 3x faster!)
    rA = V("rA", 0x11 if is_cgb else 0x01)
    rB = V("rB", 0x00); rC = V("rC", 0x00 if is_cgb else 0x13)
    rD = V("rD", 0xFF if is_cgb else 0x00); rE = V("rE", 0x56 if is_cgb else 0xD8)
    rH = V("rH", 0x00 if is_cgb else 0x01); rL = V("rL", 0x0D if is_cgb else 0x4D)
    rSP = V("rSP", 0xFFFE); rPC = V("rPC", 0x0100)
    fZ = V("fZ", 1); fN = V("fN", 0); fH = V("fH", 0 if is_cgb else 1); fC = V("fC", 0 if is_cgb else 1)
    ime = V("ime", 0); imeDly = V("imeDly", 0); halted = V("halted", 0); rIE = V("rIE", 0)

    # MBC & CGB Banking
    romBank = V("romBank", 1); romBankMod = V("romBankMod", 1); romOff = V("romOff", 1)
    curBankStr = V("curBankStr", "")
    ramBank = V("ramBank", 0); ramEn = V("ramEn", 0); mbcMode = V("mbcMode", 0)
    mbc1B2 = V("mbc1B2", 0); rom0Bank = V("rom0Bank", 0)
    if mbc1_remap0:
        curBank0Str = V("curBank0Str", "")
    if use_cached:
        lruClock = V("lruClock", 0); cacheUsed = V("cacheUsed", 0); cacheOff = V("cacheOff", 1)
        curBankLen = V("curBankLen", 0); curBankPad = V("curBankPad", 0); curSlotX = V("curSlotX", 0)
        if mbc1_remap0:
            cache0Off = V("cache0Off", 1); curBank0Len = V("curBank0Len", 0)
            curBank0Pad = V("curBank0Pad", 0); curSlot0 = V("curSlot0", 0)
    if mbc_id == 3:
        rtcPrev = V("rtcPrev", 255); rtcSel = V("rtcSel", 0); rtcFrm = V("rtcFrm", 0)
    vramBank = V("vramBank", 0); vramOff = V("vramOff", -32767)
    wramBank = V("wramBank", 1); wramOff = V("wramOff", -49151)
    bcps = V("bcps", 0); ocps = V("ocps", 0); cgbPalUsed = V("cgbPalUsed", 0)
    cgbPalDirty = V("cgbPalDirty", 1); cramMidDirty = V("cramMidDirty", 0); cgbBgPrioUsed = V("cgbBgPrioUsed", 0)
    s0CramDirty = V("s0CramDirty", 1)
    dblSpd = V("dblSpd", 0)

    # Timing, Interrupts & Closed-Loop PID 30 FPS Frame Governor
    cyc = V("cyc", 0); divCnt = V("divCnt", 0); timaCnt = V("timaCnt", 0); lyCnt = V("lyCnt", 0)
    tacOn = V("tacOn", 0); tacPer = V("tacPer", 1024)
    frameLim = V("frameLim", 70224); frameT0 = V("frameT0", 0); inTick = V("inTick", 0)
    cpuBud = V("cpuBud", 0.015); budEnd = V("budEnd", 0.015); emaPpu = V("emaPpu", 0.005); skippedPpu = V("skippedPpu", 0)
    chkBB = V("chkBB", 1); fbCyc = V("fbCyc", 0); chainD = V("chainD", 0); cycLim = V("cycLim", 239); modeLim = V("modeLim", 0)
    hdmaRem = V("hdmaRem", 0); hdmaSrc = V("hdmaSrc", 0); hdmaDst = V("hdmaDst", 0)

    # Incremental Dirty-Tile PPU State + MAP_COS/MAP_MT + SplitLog + OAM Diffing
    prevScx = V("prevScx", -1); prevScy = V("prevScy", -1); prevLcdc = V("prevLcdc", -1)
    prevPal = V("prevPal", -1); prevWy = V("prevWy", -1); prevWx = V("prevWx", -1)
    prevBgp = V("prevBgp", -1); prevTb = V("prevTb", -1)
    prevObp0 = V("prevObp0", -1); prevObp1 = V("prevObp1", -1)
    prevSplitN = V("prevSplitN", 0)
    lastMapTb = V("lastMapTb", -1); lastMapBp = V("lastMapBp", -1); lastMapCr = V("lastMapCr", -1)
    forceFull = V("forceFull", 1); scrValid = V("scrValid", 0); vramDirty = V("vramDirty", 1); unrefined = V("unrefined", 0)
    oamDirty = V("oamDirty", 1); anySpVis = V("anySpVis", 0)
    scanRow = V("scanRow", 0); splitBand = V("splitBand", 1); splitRow = V("splitRow", 0); curCos = V("curCos", -1); curDir = V("curDir", 90)
    dynCnt = V("dynCnt", 0); winDirty = V("winDirty", 1)
    curPenCol = V("curPenCol", -1); curPenSz = V("curPenSz", 0)
    mapEpoch = V("mapEpoch", 1); mtEpoch = V("mtEpoch", 1); lastMtEpoch = V("lastMtEpoch", 1); vramEpoch = V("vramEpoch", 1); tileEpoch = V("tileEpoch", 0); objPalEpoch = V("objPalEpoch", 0)
    s0_lc = V("s0.lc", 0x91); s0_sx = V("s0.sx", 0); s0_sy = V("s0.sy", 0)
    s0_wx = V("s0.wx", -7); s0_wy = V("s0.wy", 0)
    s0_bp = V("s0.bp", 0xFC); s0_o0 = V("s0.o0", 0xFF); s0_o1 = V("s0.o1", 0xFF)
    ls0_lc = V("ls0.lc", 0x91); ls0_sx = V("ls0.sx", 0); ls0_sy = V("ls0.sy", 0)
    ls0_wx = V("ls0.wx", -7); ls0_wy = V("ls0.wy", 0)
    ls0_bp = V("ls0.bp", 0xFC); ls0_o0 = V("ls0.o0", 0xFF); ls0_o1 = V("ls0.o1", 0xFF)
    retCos = V("retCos", 0)

    # Joypad (active-low bits)
    joyDpad = V("joyDpad", 15); joyBtn = V("joyBtn", 15)

    # Shared Return Registers & Scratch Temps
    retV = V("retV", 0); ret16 = V("ret16", 0); retHi = V("retHi", 0); retLo = V("retLo", 0)
    bKey = V("bKey", 0); hitBB = V("hitBB", 0); irqHit = V("irqHit", 0)

    # UI, Palette, Speed & FPS
    palMode = V("palMode", default_palette)
    spdMode = V("spdMode", default_speed)  # 0=1x(30Hz), 1=2x(60Hz real-time@30FPS!), 2=3x Turbo
    prevClick = V("prevClick", 1)
    lastT = V("lastT", 0); fps = V("fps", 30); fpsAcc = V("fpsAcc", 0); fpsCnt = V("fpsCnt", 0)
    prevFps = V("prevFps", -1); prevSpd = V("prevSpd", -1); needHud = V("needHud", 1)

    # =========================================================================
    # BITWISE EXPRESSION BUILDERS (CONSTANT-FOLDED + ZERO DOUBLE-EVAL!)
    # =========================================================================
    def b_and(x: Expr, y: Expr) -> Expr:
        x = ensure_expr(x); y = ensure_expr(y)
        if y.kind == "lit" and isinstance(y.data, int):
            k = y.data & 255
            if k == 0:
                return Expr("lit", 0)
            if k == 255:
                return x
            if (k & (k + 1)) == 0:
                return x % (k + 1)
            if k == 240:
                return eng.item("HI4_S", x + 1)
            if ((256 - k) & (255 - k)) == 0:
                step = 256 - k
                return floor_(x / step) * step
            if (k & (k - 1)) == 0:
                return (floor_(x / k) % 2) * k
            if (k & 0xF0) == 0:
                return eng.item("N_AND", eng.item("LO4_S", x + 1) + k + 1)
            if (k & 0x0F) == 0:
                return eng.item("N_AND16", eng.item("HI4_S", x + 1) + (k >> 4) + 1)
            assert x.kind != "block", "b_and double-eval guard"
            return (
                eng.item("N_AND16", eng.item("HI4_S", x + 1) + ((k >> 4) + 1))
                + eng.item("N_AND", eng.item("LO4_S", x + 1) + ((k & 15) + 1))
            )
        assert x.kind != "block" and y.kind != "block", "b_and double-eval guard"
        return (
            eng.item("N_AND16", eng.item("HI4_S", x + 1) + eng.item("HI4_N", y + 1) + 1)
            + eng.item("N_AND", eng.item("LO4_S", x + 1) + eng.item("LO4_N", y + 1) + 1)
        )

    def b_or(x: Expr, y: Expr) -> Expr:
        x = ensure_expr(x); y = ensure_expr(y)
        if y.kind == "lit" and isinstance(y.data, int):
            k = y.data & 255
            if k == 0:
                return x
            if k == 255:
                return Expr("lit", 255)
            assert x.kind != "block", "b_or double-eval guard"
            return (
                eng.item("N_OR16", eng.item("HI4_S", x + 1) + ((k >> 4) + 1))
                + eng.item("N_OR", eng.item("LO4_S", x + 1) + ((k & 15) + 1))
            )
        assert x.kind != "block" and y.kind != "block", "b_or double-eval guard"
        return (
            eng.item("N_OR16", eng.item("HI4_S", x + 1) + eng.item("HI4_N", y + 1) + 1)
            + eng.item("N_OR", eng.item("LO4_S", x + 1) + eng.item("LO4_N", y + 1) + 1)
        )

    def b_xor(x: Expr, y: Expr) -> Expr:
        x = ensure_expr(x); y = ensure_expr(y)
        if y.kind == "lit" and isinstance(y.data, int):
            k = y.data & 255
            if k == 0:
                return x
            if k == 255:
                return 255 - x
            assert x.kind != "block", "b_xor double-eval guard"
            return (
                eng.item("N_XOR16", eng.item("HI4_S", x + 1) + ((k >> 4) + 1))
                + eng.item("N_XOR", eng.item("LO4_S", x + 1) + ((k & 15) + 1))
            )
        assert x.kind != "block" and y.kind != "block", "b_xor double-eval guard"
        return (
            eng.item("N_XOR16", eng.item("HI4_S", x + 1) + eng.item("HI4_N", y + 1) + 1)
            + eng.item("N_XOR", eng.item("LO4_S", x + 1) + eng.item("LO4_N", y + 1) + 1)
        )

    # =========================================================================
    # 3. DECLARE ALL PROCEDURES (CORE RUNTIME + STATIC BASIC BLOCKS)
    # =========================================================================
    procs: List[Tuple[str, List[str]]] = [
        ("syncRomOff", []),
        *( [("syncRom0", [])] if mbc1_remap0 else [] ),
        *( ([("lbNextByte", [])] if any(f == 1 for f in (bank_fmt if use_cached else [])) else []) + [("loadBank", ["uid"])] if use_cached else [] ),
        ("read8", ["ad"]),
        ("write8", ["ad", "vl"]),
        ("doHdma", []),
        ("push2", ["hi", "lo"]),
        ("pop2", []),
        ("push16", ["vl"]),
        ("pop16", []),
        ("syncCycLim", []),
        ("hwAdv", ["c"]),
        ("tickHW", ["c"]),
        ("eiStep", ["nxt0", "c0"]),
        ("fastWaitIRQ", []),
        ("getR8", ["ri"]),
        ("setR8", ["ri", "vl"]),
        ("doALU", ["gr", "vl"]),
        ("doDAA", []),
        ("execCB", ["cb"]),
        ("fbPreIO", ["ln"]),
        ("stPreIO", ["pc", "ac"]),
        ("stPostIO", ["pc", "pc_c"]),
        ("slPreIO", ["pc", "ac"]),
        ("slPostIO", ["pc", "pc_c"]),
        ("execFallback", []),
        ("snapLine0", []),
        ("recordSplit", ["isCram"]),
        ("markTileDirty", ["nb"]),
        ("resolveTile", ["ts"]),
        *( [("resolveVar", ["th", "ph", "tr0", "yf"])] if has_vht else [] ),
        ("resBgCell", ["mp", "tb", "bp", "t0"]),
        *( [("resMtCell", ["mp", "mb", "tb", "bp"]), ("clearMapMt", [])] if has_mt else [] ),
        ("drawDynTile", ["ts", "sx", "sy", "tr0", "pk", "xfl", "yfl", "r0", "r1"]),
        ("drawBgCell", ["mp", "sx", "sy", "sb"]),
        ("drawBgTrans0", ["mp", "sx", "sy", "tb", "bp", "cr", "r0", "r1"]),
        ("drawBgCellCols", ["mp", "sx", "sy", "tb", "bp", "cr", "r0", "r1", "c0", "c1"]),
        ("drawBgCellDyn", ["mp", "sx", "sy", "t0", "r0", "r1"]),
        ("splitBgCell", ["mp", "sx", "sy", "v0", "v1", "gt", "gb", "nf"]),
        ("winCellStamp", ["tx", "ty", "r0", "r1", "t0"]),
        ("clearList", ["w"]),
        ("drawPrioCell", ["mp", "sx", "sy", "rx", "ry", "r0", "r1"]),
        ("fixMixRect", ["ix0", "ix1", "iy0", "iy1"]),
        ("markPrioCells", ["rx", "ry", "sh", "ca"]),
        ("collectMixRects", ["si", "rx", "ry", "sh", "y0", "y1", "um"]),
        ("flushPrioLists", ["y0", "y1"]),
        ("appendMrgBand", ["y0", "y1"]),
        ("procDirtyMap", []),
        ("restOldSp", ["us"]),
        ("quadOrCells", []),
        ("markSpBbox", ["rx", "ry", "sh", "mo", "mv", "mw"]),
        ("chkSpMask", ["rx", "ry", "sh", "md"]),
        ("chkSpOver", ["mw"]),
        ("drawOneSp", ["si", "b0", "b1"]),
        ("oamDiff", ["frd"]),
        ("finishOam", ["frd"]),
        ("renderFrame", []),
        ("drawHudTxt", ["txt", "sx", "sy"]),
        ("pollInput", []),
        ("resetGB", []),
        ("runFrame", []),
        ("dispatchStatic", []),
        ("tick", []),
    ]
    for bi in range(len(blocks)):
        procs.append((f"bb_{bi}", []))

    for pname, pargs in procs:
        pb.declare_proc(eng, pname, pargs, warp=True)

    # =========================================================================
    # 4. TIERED BANK SWITCHER + 12-SLOT LRU ROM_CACHE + BALANCED MMU
    # =========================================================================
    rxp = L("rx.p"); rxg = L("rx.g"); rxm = L("rx.m"); rxc0 = L("rx.0"); rxc1 = L("rx.1")
    if use_cached:
        lbl_sl = L("lb.sl"); lbl_s = L("lb.s"); lbl_f = L("lb.f"); lbl_t = L("lb.t")
        lbl_i = L("lb.i"); lbl_o = L("lb.o"); lbl_ds = L("lb.ds")
        lbl_bi = L("lb.bi"); lbl_mn = L("lb.mn"); lbl_ii = L("lb.ii"); lbl_ol = L("lb.ol")
        lbl_bv = L("lb.bv"); lbl_fl = L("lb.fl"); lbl_hi = L("lb.hi"); lbl_lo = L("lb.lo")
        lbl_ml = L("lb.ml"); lbl_of = L("lb.of"); lbl_q = L("lb.q"); lbl_b1 = L("lb.b1"); lbl_b2 = L("lb.b2")
        lbl_v = L("lb.v")
        lbl_c0 = L("lb.c0"); lbl_c1 = L("lb.c1"); lbl_c2 = L("lb.c2"); lbl_c3 = L("lb.c3")

        if any(f == 1 for f in bank_fmt):
            def def_lbNextByte(w: BlockWriter):
                w.if_else(lbl_q.eq(0),
                    lambda w: (
                        w.set_var("lb.c0", eng.item_num_of(op_letter_of(lbl_i, lbl_s), "B64_MAP") - 1),
                        w.set_var("lb.c1", eng.item_num_of(op_letter_of(lbl_i + 1, lbl_s), "B64_MAP") - 1),
                        w.set_var("lb.c2", eng.item_num_of(op_letter_of(lbl_i + 2, lbl_s), "B64_MAP") - 1),
                        w.set_var("lb.c3", eng.item_num_of(op_letter_of(lbl_i + 3, lbl_s), "B64_MAP") - 1),
                        w.change_var("lb.i", 4),
                        w.set_var("lb.v", lbl_c0 * 262144 + lbl_c1 * 4096 + lbl_c2 * 64 + lbl_c3),
                        w.set_var("lb.bv", floor_(lbl_v / 65536)),
                        w.set_var("lb.b1", floor_(lbl_v / 256) % 256),
                        w.set_var("lb.b2", lbl_v % 256),
                        w.set_var("lb.q", 2),
                    ),
                    lambda w: w.if_else(lbl_q.eq(2),
                        lambda w: (w.set_var("lb.bv", lbl_b1), w.set_var("lb.q", 1)),
                        lambda w: (w.set_var("lb.bv", lbl_b2), w.set_var("lb.q", 0))))
            pb.define_proc(eng, "lbNextByte", def_lbNextByte)

        def def_loadBank(w: BlockWriter):
            uid = eng.arg("uid")
            w.if_else(cacheUsed.lt(cache_slots),
                lambda w: (
                    w.change_var("cacheUsed", 1),
                    w.set_var("lb.sl", cacheUsed),
                    w.if_(eng.list_len("ROM_CACHE").lt(lbl_sl * 16384),
                        lambda w: w.repeat(16384, lambda w: w.add_to_list("ROM_CACHE", 0))),
                ),
                lambda w: (
                    w.set_var("lb.bi", 1), w.set_var("lb.mn", lruClock + 1), w.set_var("lb.ii", 1),
                    w.repeat(cache_slots, lambda w: (
                        *(
                            [w.if_(op_and(lbl_ii.ne(curSlot0), lbl_ii.ne(curSlotX)), lambda w:
                                w.if_(eng.item("SLOT_LRU", lbl_ii).lt(lbl_mn),
                                    lambda w: (w.set_var("lb.mn", eng.item("SLOT_LRU", lbl_ii)), w.set_var("lb.bi", lbl_ii))))]
                            if mbc1_remap0 else
                            [w.if_(eng.item("SLOT_LRU", lbl_ii).lt(lbl_mn),
                                lambda w: (w.set_var("lb.mn", eng.item("SLOT_LRU", lbl_ii)), w.set_var("lb.bi", lbl_ii)))]
                        ),
                        w.change_var("lb.ii", 1),
                    )),
                    w.set_var("lb.sl", lbl_bi),
                    w.set_var("lb.ol", eng.item("SLOT_UID", lbl_sl)),
                    w.if_(lbl_ol.gt(0), lambda w: w.replace_item("UID_SLOT", lbl_ol, 0)),
                ))
            w.replace_item("SLOT_UID", lbl_sl, uid)
            w.replace_item("UID_SLOT", uid, lbl_sl)
            w.change_var("lruClock", 1)
            w.replace_item("SLOT_LRU", lbl_sl, lruClock)
            w.set_var("lb.ds", (lbl_sl - 1) * 16384 + 1)
            w.set_var("lb.s", eng.item("ROM_PAK", uid))
            w.set_var("lb.f", eng.item("BANK_FMT", uid))
            w.set_var("lb.t", eng.item("BANK_LEN", uid))
            w.set_var("lb.i", 1); w.set_var("lb.o", 0)

            def emit_fmt0(w_0: BlockWriter):
                w_0.repeat_until(lbl_o.ge(lbl_t), lambda w: (
                    w.set_var("lb.c0", eng.item_num_of(op_letter_of(lbl_i, lbl_s), "B64_MAP") - 1),
                    w.set_var("lb.c1", eng.item_num_of(op_letter_of(lbl_i + 1, lbl_s), "B64_MAP") - 1),
                    w.set_var("lb.c2", eng.item_num_of(op_letter_of(lbl_i + 2, lbl_s), "B64_MAP") - 1),
                    w.set_var("lb.c3", eng.item_num_of(op_letter_of(lbl_i + 3, lbl_s), "B64_MAP") - 1),
                    w.set_var("lb.v", lbl_c0 * 262144 + lbl_c1 * 4096 + lbl_c2 * 64 + lbl_c3),
                    w.replace_item("ROM_CACHE", lbl_ds + lbl_o, floor_(lbl_v / 65536)),
                    w.if_((lbl_o + 1).lt(lbl_t), lambda w: w.replace_item("ROM_CACHE", lbl_ds + lbl_o + 1, floor_(lbl_v / 256) % 256)),
                    w.if_((lbl_o + 2).lt(lbl_t), lambda w: w.replace_item("ROM_CACHE", lbl_ds + lbl_o + 2, lbl_v % 256)),
                    w.change_var("lb.o", 3), w.change_var("lb.i", 4),
                ))

            def emit_fmt2(w_2: BlockWriter):
                w_2.repeat_until((lbl_o + 6).gt(lbl_t), lambda w: (
                    w.set_var("lb.v", op_join("0x", op_join(
                        op_join(op_join(op_letter_of(lbl_i, lbl_s), op_letter_of(lbl_i + 1, lbl_s)),
                                op_join(op_letter_of(lbl_i + 2, lbl_s), op_letter_of(lbl_i + 3, lbl_s))),
                        op_join(op_join(op_join(op_letter_of(lbl_i + 4, lbl_s), op_letter_of(lbl_i + 5, lbl_s)),
                                        op_join(op_letter_of(lbl_i + 6, lbl_s), op_letter_of(lbl_i + 7, lbl_s))),
                                op_join(op_join(op_letter_of(lbl_i + 8, lbl_s), op_letter_of(lbl_i + 9, lbl_s)),
                                        op_join(op_letter_of(lbl_i + 10, lbl_s), op_letter_of(lbl_i + 11, lbl_s)))),
                    )) + 0),
                    w.replace_item("ROM_CACHE", lbl_ds + lbl_o, floor_(lbl_v / 1099511627776)),
                    w.replace_item("ROM_CACHE", lbl_ds + lbl_o + 1, floor_(lbl_v / 4294967296) % 256),
                    w.replace_item("ROM_CACHE", lbl_ds + lbl_o + 2, floor_(lbl_v / 16777216) % 256),
                    w.replace_item("ROM_CACHE", lbl_ds + lbl_o + 3, floor_(lbl_v / 65536) % 256),
                    w.replace_item("ROM_CACHE", lbl_ds + lbl_o + 4, floor_(lbl_v / 256) % 256),
                    w.replace_item("ROM_CACHE", lbl_ds + lbl_o + 5, lbl_v % 256),
                    w.change_var("lb.o", 6), w.change_var("lb.i", 12),
                ))
                w_2.repeat_until(lbl_o.ge(lbl_t), lambda w: (
                    w.replace_item("ROM_CACHE", lbl_ds + lbl_o, op_join("0x", op_join(op_letter_of(lbl_i, lbl_s), op_letter_of(lbl_i + 1, lbl_s))) + 0),
                    w.change_var("lb.o", 1), w.change_var("lb.i", 2),
                ))

            def emit_lzss_b64(w_z: BlockWriter):
                w_z.set_var("lb.q", 0)
                w_z.repeat_until(lbl_o.ge(lbl_t), lambda w: (
                    w.call("lbNextByte"),
                    w.set_var("lb.fl", lbl_bv),
                    w.repeat(8, lambda w: (
                        w.if_(lbl_o.lt(lbl_t), lambda w: (
                            w.if_else((lbl_fl % 2).eq(0),
                                lambda w: (
                                    w.call("lbNextByte"),
                                    w.replace_item("ROM_CACHE", lbl_ds + lbl_o, lbl_bv),
                                    w.change_var("lb.o", 1),
                                ),
                                lambda w: (
                                    w.call("lbNextByte"), w.set_var("lb.hi", lbl_bv),
                                    w.call("lbNextByte"), w.set_var("lb.lo", lbl_bv),
                                    w.set_var("lb.ml", floor_(lbl_hi / 16) + 3),
                                    w.set_var("lb.of", (lbl_hi % 16) * 256 + lbl_lo + 1),
                                    w.repeat(lbl_ml, lambda w: (
                                        w.replace_item("ROM_CACHE", lbl_ds + lbl_o, eng.item("ROM_CACHE", lbl_ds + lbl_o - lbl_of)),
                                        w.change_var("lb.o", 1),
                                    )),
                                )),
                            w.set_var("lb.fl", floor_(lbl_fl / 2)),
                        )),
                    )),
                ))

            def emit_lzss_hex(w_z: BlockWriter):
                def h2(off_e: Expr) -> Expr:
                    return op_join("0x", op_join(op_letter_of(off_e, lbl_s), op_letter_of(off_e + 1, lbl_s))) + 0

                def emit_h4(w4: BlockWriter, d_off: Expr):
                    w4.set_var("lb.v", op_join("0x", op_join(
                        op_join(op_join(op_letter_of(lbl_i, lbl_s), op_letter_of(lbl_i + 1, lbl_s)),
                                op_join(op_letter_of(lbl_i + 2, lbl_s), op_letter_of(lbl_i + 3, lbl_s))),
                        op_join(op_join(op_letter_of(lbl_i + 4, lbl_s), op_letter_of(lbl_i + 5, lbl_s)),
                                op_join(op_letter_of(lbl_i + 6, lbl_s), op_letter_of(lbl_i + 7, lbl_s))),
                    )) + 0)
                    w4.replace_item("ROM_CACHE", d_off, floor_(lbl_v / 16777216))
                    w4.replace_item("ROM_CACHE", d_off + 1, floor_(lbl_v / 65536) % 256)
                    w4.replace_item("ROM_CACHE", d_off + 2, floor_(lbl_v / 256) % 256)
                    w4.replace_item("ROM_CACHE", d_off + 3, lbl_v % 256)

                w_z.repeat_until(lbl_o.ge(lbl_t), lambda w: (
                    w.set_var("lb.fl", h2(lbl_i)),
                    w.change_var("lb.i", 2),
                    w.if_else(op_and(lbl_fl.eq(0), (lbl_o + 8).le(lbl_t)),
                        lambda w: (
                            emit_h4(w, lbl_ds + lbl_o), w.change_var("lb.i", 8),
                            emit_h4(w, lbl_ds + lbl_o + 4), w.change_var("lb.i", 8),
                            w.change_var("lb.o", 8),
                        ),
                        lambda w: w.repeat(8, lambda w: (
                            w.if_(lbl_o.lt(lbl_t), lambda w: (
                                w.if_else((lbl_fl % 2).eq(0),
                                    lambda w: (
                                        w.replace_item("ROM_CACHE", lbl_ds + lbl_o, h2(lbl_i)),
                                        w.change_var("lb.i", 2),
                                        w.change_var("lb.o", 1),
                                    ),
                                    lambda w: (
                                        w.set_var("lb.hi", h2(lbl_i)),
                                        w.set_var("lb.lo", h2(lbl_i + 2)),
                                        w.change_var("lb.i", 4),
                                        w.set_var("lb.ml", floor_(lbl_hi / 16) + 3),
                                        w.set_var("lb.of", (lbl_hi % 16) * 256 + lbl_lo + 1),
                                        w.repeat(lbl_ml, lambda w: (
                                            w.replace_item("ROM_CACHE", lbl_ds + lbl_o, eng.item("ROM_CACHE", lbl_ds + lbl_o - lbl_of)),
                                            w.change_var("lb.o", 1),
                                        )),
                                    )),
                                w.set_var("lb.fl", floor_(lbl_fl / 2)),
                            )),
                        ))),
                ))

            has_f0 = any(f == 0 for f in bank_fmt)
            has_f1 = any(f == 1 for f in bank_fmt)
            has_f2 = any(f == 2 for f in bank_fmt)
            has_f3 = any(f == 3 for f in bank_fmt)
            if (has_f1 or has_f3) and (has_f0 or has_f2):
                w.if_else(op_or(lbl_f.eq(1), lbl_f.eq(3)),
                    lambda w: (
                        w.if_else(lbl_f.eq(3), emit_lzss_hex, emit_lzss_b64)
                        if (has_f1 and has_f3) else (emit_lzss_hex(w) if has_f3 else emit_lzss_b64(w))
                    ),
                    lambda w: (
                        w.if_else(lbl_f.eq(2), emit_fmt2, emit_fmt0)
                        if (has_f0 and has_f2) else (emit_fmt2(w) if has_f2 else emit_fmt0(w))
                    ))
            elif has_f1 and has_f3:
                w.if_else(lbl_f.eq(3), emit_lzss_hex, emit_lzss_b64)
            elif has_f3:
                emit_lzss_hex(w)
            elif has_f1:
                emit_lzss_b64(w)
            elif has_f0 and has_f2:
                w.if_else(lbl_f.eq(2), emit_fmt2, emit_fmt0)
            elif has_f2:
                emit_fmt2(w)
            elif has_f0:
                emit_fmt0(w)
        pb.define_proc(eng, "loadBank", def_loadBank)

    def def_syncRomOff(w: BlockWriter):
        w.set_var("romBankMod", romBank % rom_banks)
        w.if_(chkBB.eq(0), lambda w: w.if_(op_or(rPC.lt(16384), eng.item("HAS_BB", romBankMod + 1).eq(1)), lambda w: w.set_var("chkBB", 1)))
        if flat_rom:
            w.set_var("romOff", romBankMod * 16384 - 16383)
        elif use_hex:
            w.set_var("curBankStr", eng.item("ROM_PAK", eng.item("BANK_HIDX", romBankMod + 1)))
        else:
            sru = L("sr.u"); srsl = L("sr.s")
            w.set_var("curBankPad", eng.item("BANK_PAD", romBankMod + 1))
            w.set_var("sr.u", eng.item("BANK_IDX", romBankMod + 1))
            w.if_else(sru.eq(0),
                lambda w: (w.set_var("curBankLen", 0), w.set_var("cacheOff", 1), w.set_var("curSlotX", 0)),
                lambda w: (
                    w.set_var("curBankLen", eng.item("BANK_LEN", sru)),
                    w.set_var("sr.s", eng.item("UID_SLOT", sru)),
                    w.if_else(srsl.eq(0),
                        lambda w: (w.set_var("curSlotX", 0), w.call("loadBank", sru), w.set_var("sr.s", lbl_sl)),
                        lambda w: (w.change_var("lruClock", 1), w.replace_item("SLOT_LRU", srsl, lruClock))),
                    w.set_var("curSlotX", srsl),
                    w.set_var("cacheOff", (srsl - 1) * 16384 + 1),
                ))
    pb.define_proc(eng, "syncRomOff", def_syncRomOff)

    if mbc1_remap0:
        def def_syncRom0(w: BlockWriter):
            if flat_rom:
                pass
            elif use_hex:
                w.if_(rom0Bank.gt(0), lambda w: w.set_var("curBank0Str", eng.item("ROM_PAK", eng.item("BANK_HIDX", rom0Bank + 1))))
            else:
                sru = L("sr.u"); srsl = L("sr.s")
                w.if_else(rom0Bank.eq(0),
                    lambda w: (w.set_var("curBank0Len", 0), w.set_var("cache0Off", 1), w.set_var("curSlot0", 0)),
                    lambda w: (
                        w.set_var("curBank0Pad", eng.item("BANK_PAD", rom0Bank + 1)),
                        w.set_var("sr.u", eng.item("BANK_IDX", rom0Bank + 1)),
                        w.if_else(sru.eq(0),
                            lambda w: (w.set_var("curBank0Len", 0), w.set_var("cache0Off", 1), w.set_var("curSlot0", 0)),
                            lambda w: (
                                w.set_var("curBank0Len", eng.item("BANK_LEN", sru)),
                                w.set_var("sr.s", eng.item("UID_SLOT", sru)),
                                w.if_else(srsl.eq(0),
                                    lambda w: (w.set_var("curSlot0", 0), w.call("loadBank", sru), w.set_var("sr.s", lbl_sl)),
                                    lambda w: (w.change_var("lruClock", 1), w.replace_item("SLOT_LRU", srsl, lruClock))),
                                w.set_var("curSlot0", srsl),
                                w.set_var("cache0Off", (srsl - 1) * 16384 + 1),
                            )),
                    ))
        pb.define_proc(eng, "syncRom0", def_syncRom0)

    def emit_read_rom0(addr_expr: Expr) -> Expr:
        return eng.item("ROM", addr_expr + 1) if flat_rom else eng.item("ROM0", addr_expr + 1)

    def emit_read_rom0_stmt(w_in: BlockWriter, addr_expr: Expr, dst_var: str = "retV") -> None:
        if not mbc1_remap0:
            w_in.set_var(dst_var, emit_read_rom0(addr_expr))
            return
        if flat_rom:
            w_in.set_var(dst_var, eng.item("ROM", rom0Bank * 16384 + addr_expr + 1))
        elif use_hex:
            w_in.if_else(rom0Bank.eq(0),
                lambda w: w.set_var(dst_var, eng.item("ROM0", addr_expr + 1)),
                lambda w: (
                    w.set_var("rx.p", addr_expr * 2 + 1),
                    w.set_var(dst_var, op_join("0x", op_join(op_letter_of(rxp, curBank0Str), op_letter_of(rxp + 1, curBank0Str))) + 0),
                ))
        else:
            w_in.if_else(rom0Bank.eq(0),
                lambda w: w.set_var(dst_var, eng.item("ROM0", addr_expr + 1)),
                lambda w: (
                    w.set_var("rx.p", addr_expr),
                    w.if_else(rxp.lt(curBank0Len),
                        lambda w: w.set_var(dst_var, eng.item("ROM_CACHE", cache0Off + rxp)),
                        lambda w: w.set_var(dst_var, curBank0Pad)),
                ))

    def emit_read_romx_stmt(w_in: BlockWriter, addr_expr: Expr, dst_var: str = "retV") -> None:
        if flat_rom:
            w_in.set_var(dst_var, eng.item("ROM", romOff + addr_expr))
        elif use_hex:
            w_in.set_var("rx.p", addr_expr * 2 - 32767)
            w_in.set_var(dst_var, op_join("0x", op_join(op_letter_of(rxp, curBankStr), op_letter_of(rxp + 1, curBankStr))) + 0)
        else:
            # 7 AST ops, 0 B64_MAP scans via 12-slot LRU ROM_CACHE!
            w_in.set_var("rx.p", addr_expr - 16384)
            w_in.if_else(rxp.lt(curBankLen),
                lambda w: w.set_var(dst_var, eng.item("ROM_CACHE", cacheOff + rxp)),
                lambda w: w.set_var(dst_var, curBankPad))

    def def_read8(w: BlockWriter):
        ad = eng.arg("ad")
        reg, sel, res = L("r8.rg"), L("r8.sl"), L("r8.rs")

        def emit_io_special_r(w_s: BlockWriter):
            if not is_cgb:
                w_s.if_else(reg.eq(0),
                    lambda w: (
                        w.set_var("r8.sl", eng.item("IO", 1)),
                        w.set_var("r8.rs", 15),
                        w.if_((floor_(sel / 16) % 2).eq(0), lambda w: w.set_var("r8.rs", b_and(res, joyDpad))),
                        w.if_((floor_(sel / 32) % 2).eq(0), lambda w: w.set_var("r8.rs", b_and(res, joyBtn))),
                        w.set_var("retV", 192 + b_and(sel, 48) + res),
                    ),
                    lambda w: w.if_else(reg.eq(0x0F),
                        lambda w: w.set_var("retV", 224 + (eng.item("IO", 16) % 32)),
                        lambda w: (w.set_var("retV", eng.item("IO", 0x42)), w.if_(retV.lt(128), lambda w: w.change_var("retV", 128)))))
            else:
                w_s.if_else(reg.lt(0x4E),
                    lambda w: w.if_else(reg.lt(0x40),
                        lambda w: w.if_else(reg.eq(0),
                            lambda w: (
                                w.set_var("r8.sl", eng.item("IO", 1)),
                                w.set_var("r8.rs", 15),
                                w.if_((floor_(sel / 16) % 2).eq(0), lambda w: w.set_var("r8.rs", b_and(res, joyDpad))),
                                w.if_((floor_(sel / 32) % 2).eq(0), lambda w: w.set_var("r8.rs", b_and(res, joyBtn))),
                                w.set_var("retV", 192 + b_and(sel, 48) + res),
                            ),
                            lambda w: w.set_var("retV", 224 + (eng.item("IO", 16) % 32))),
                        lambda w: w.if_else(reg.eq(0x41),
                            lambda w: (w.set_var("retV", eng.item("IO", 0x42)), w.if_(retV.lt(128), lambda w: w.change_var("retV", 128))),
                            lambda w: (w.set_var("retV", eng.item("IO", 0x4E)), w.set_var("retV", 126 + floor_(retV / 128) * 128 + (retV % 2))))),
                    lambda w: w.if_else(reg.lt(0x6A),
                        lambda w: w.if_else(reg.eq(0x4F),
                            lambda w: w.set_var("retV", 254 + vramBank),
                            lambda w: w.if_else(reg.eq(0x68),
                                lambda w: w.set_var("retV", bcps),
                                lambda w: w.set_var("retV", eng.item("BG_CRAM", (bcps % 64) + 1)))),
                        lambda w: w.if_else(reg.eq(0x6A),
                            lambda w: w.set_var("retV", ocps),
                            lambda w: w.if_else(reg.eq(0x6B),
                                lambda w: w.set_var("retV", eng.item("OBJ_CRAM", (ocps % 64) + 1)),
                                lambda w: w.set_var("retV", 248 + wramBank)))))

        w.if_else(ad.lt(49152),
            lambda w: w.if_else(ad.lt(32768),
                lambda w: w.if_else(ad.lt(16384),
                    lambda w: emit_read_rom0_stmt(w, ad),
                    lambda w: emit_read_romx_stmt(w, ad)),
                lambda w: w.if_else(ad.lt(40960),
                    lambda w: w.set_var("retV", eng.item("VRAM", vramOff + ad)),
                    lambda w: w.if_else(ramEn.eq(1),
                        lambda w: (
                            w.if_else(rtcSel.gt(7),
                                lambda w: w.set_var("retV", eng.item("RTC_LAT", rtcSel - 7)),
                                lambda w: w.set_var("retV", eng.item("SRAM", ((ramBank * 8192 + ad - 40960) % sram_sz) + 1)))
                            if mbc_id == 3 else
                            w.set_var("retV", eng.item("SRAM", ((ramBank * 8192 + ad - 40960) % sram_sz) + 1))
                        ),
                        lambda w: w.set_var("retV", 255)))),
            lambda w: w.if_else(ad.lt(53248),
                lambda w: w.set_var("retV", eng.item("WRAM", ad - 49151)),
                lambda w: w.if_else(ad.lt(65024),
                    lambda w: w.if_else(ad.lt(57344),
                        lambda w: w.set_var("retV", eng.item("WRAM", wramOff + ad)),
                        lambda w: w.if_else(ad.lt(61440),
                            lambda w: w.set_var("retV", eng.item("WRAM", ad - 57343)),
                            lambda w: w.set_var("retV", eng.item("WRAM", wramOff + ad - 8192)))),
                    lambda w: w.if_else(ad.lt(65280),
                        lambda w: w.if_else(ad.lt(65184),
                            lambda w: w.set_var("retV", eng.item("OAM", ad - 65023)),
                            lambda w: w.set_var("retV", 0)),
                        lambda w: w.if_else(ad.lt(65408),
                            lambda w: (
                                w.set_var("r8.rg", ad - 65280),
                                w.if_else(eng.item("IO_SP_R", reg + 1).eq(0),
                                    lambda w: w.set_var("retV", eng.item("IO", reg + 1)),
                                    emit_io_special_r),
                            ),
                            lambda w: w.if_else(ad.lt(65535),
                                lambda w: w.set_var("retV", eng.item("HRAM", ad - 65407)),
                                lambda w: w.set_var("retV", rIE)))))))
    pb.define_proc(eng, "read8", def_read8)

    def def_write8(w: BlockWriter):
        ad, vl = eng.arg("ad"), eng.arg("vl")
        reg, i, src, dst, ln, nb, vb = [L(k) for k in ("w8.rg", "w8.i", "w8.sc", "w8.ds", "w8.ln", "w8.nb", "w8.vb")]
        w8t = L("w8.t")

        def emit_mbc_write(w: BlockWriter):
            if mbc_id == 1:
                w.if_else(ad.lt(8192),
                    lambda w: w.if_else((vl % 16).eq(10), lambda w: w.set_var("ramEn", 1), lambda w: w.set_var("ramEn", 0)),
                    lambda w: w.if_else(ad.lt(16384),
                        lambda w: (
                            w.set_var("w8.nb", vl % 32), w.if_(nb.eq(0), lambda w: w.set_var("w8.nb", 1)),
                            w.set_var("romBank", mbc1B2 * 32 + nb),
                            w.call("syncRomOff"),
                        ),
                        lambda w: w.if_else(ad.lt(24576),
                            lambda w: (
                                w.set_var("mbc1B2", vl % 4),
                                w.set_var("romBank", (romBank % 32) + mbc1B2 * 32),
                                w.call("syncRomOff"),
                                w.if_(mbcMode.eq(1), lambda w: (
                                    w.set_var("ramBank", mbc1B2),
                                    *( [w.set_var("rom0Bank", (mbc1B2 * 32) % rom_banks), w.call("syncRom0")] if mbc1_remap0 else [] ),
                                )),
                            ),
                            lambda w: (
                                w.set_var("mbcMode", vl % 2),
                                w.if_else(mbcMode.eq(1),
                                    lambda w: (
                                        w.set_var("ramBank", mbc1B2),
                                        *( [w.set_var("rom0Bank", (mbc1B2 * 32) % rom_banks), w.call("syncRom0")] if mbc1_remap0 else [] ),
                                    ),
                                    lambda w: (
                                        w.set_var("ramBank", 0),
                                        *( [w.set_var("rom0Bank", 0), w.call("syncRom0")] if mbc1_remap0 else [] ),
                                    )),
                            ))))
            elif mbc_id == 3:
                w.if_else(ad.lt(8192),
                    lambda w: w.if_else((vl % 16).eq(10), lambda w: w.set_var("ramEn", 1), lambda w: w.set_var("ramEn", 0)),
                    lambda w: w.if_else(ad.lt(16384),
                        lambda w: (
                            w.set_var("w8.nb", vl % 128), w.if_(nb.eq(0), lambda w: w.set_var("w8.nb", 1)),
                            w.set_var("romBank", nb), w.call("syncRomOff"),
                        ),
                        lambda w: w.if_else(ad.lt(24576),
                            lambda w: w.if_else(vl.lt(4),
                                lambda w: (w.set_var("ramBank", vl), w.set_var("rtcSel", vl)),
                                lambda w: w.if_(op_and(vl.gt(7), vl.lt(13)), lambda w: w.set_var("rtcSel", vl))),
                            lambda w: (
                                w.if_(op_and(rtcPrev.eq(0), vl.eq(1)), lambda w: (
                                    w.replace_item("RTC_LAT", 1, eng.item("RTC", 1)),
                                    w.replace_item("RTC_LAT", 2, eng.item("RTC", 2)),
                                    w.replace_item("RTC_LAT", 3, eng.item("RTC", 3)),
                                    w.replace_item("RTC_LAT", 4, eng.item("RTC", 4)),
                                    w.replace_item("RTC_LAT", 5, eng.item("RTC", 5)),
                                )),
                                w.set_var("rtcPrev", vl),
                            ))))
            elif mbc_id == 5:
                w.if_else(ad.lt(8192),
                    lambda w: w.if_else((vl % 16).eq(10), lambda w: w.set_var("ramEn", 1), lambda w: w.set_var("ramEn", 0)),
                    lambda w: w.if_else(ad.lt(12288),
                        lambda w: (w.set_var("romBank", floor_(romBank / 256) * 256 + vl), w.call("syncRomOff")),
                        lambda w: w.if_else(ad.lt(16384),
                            lambda w: (w.set_var("romBank", (romBank % 256) + (vl % 2) * 256), w.call("syncRomOff")),
                            lambda w: w.if_(ad.lt(24576), lambda w: w.set_var("ramBank", vl % 16)))))

        def invalidate_map_cell(w_m: BlockWriter, nb_expr: Expr):
            w_m.replace_item("MAP_COS_EP", nb_expr, 0)
            if has_mt:
                m_base = L("w8.mb")
                m_x = L("w8.mx")
                m_y = L("w8.my")
                w_m.set_var("w8.mb", floor_((nb_expr - 1) / 1024) * 1024 + 1)
                w_m.set_var("w8.mx", (nb_expr - 1) % 32)
                w_m.set_var("w8.my", floor_(((nb_expr - 1) % 1024) / 32))
                w_m.replace_item("MAP_MT", m_base + m_y * 32 + m_x, -2)
                w_m.replace_item("MAP_MT", m_base + m_y * 32 + ((m_x + 31) % 32), -2)
                w_m.replace_item("MAP_MT", m_base + ((m_y + 31) % 32) * 32 + m_x, -2)
                w_m.replace_item("MAP_MT", m_base + ((m_y + 31) % 32) * 32 + ((m_x + 31) % 32), -2)

        def def_markTileDirty(w_t: BlockWriter):
            nb_expr = eng.arg("nb")
            w_t.if_else(nb_expr.lt(6144),
                lambda w: (
                    w.set_var("w8.nb", floor_(nb_expr / 16) + 1 + vramBank * 384),
                    w.if_(eng.item("tileDirty", nb).eq(0), lambda w: (w.replace_item("tileDirty", nb, 1), w.add_to_list("dirtyTiles", nb))),
                    w.replace_item("tileVer", nb, (eng.item("tileVer", nb) + 1) % 4096),
                    w.change_var("tileEpoch", 1),
                ),
                lambda w: (
                    w.change_var("vramEpoch", 1),
                    *( [w.if_(vramBank.eq(1), lambda ww: ww.set_var("cgbBgPrioUsed", 1))] if is_cgb else [] ),
                    w.set_var("w8.nb", nb_expr - 6143),
                    w.repeat(16, lambda wm: (
                        invalidate_map_cell(wm, nb),
                        wm.if_(eng.item("dirtyMapMark", nb).eq(0), lambda ww: (
                            ww.replace_item("dirtyMapMark", nb, 1),
                            ww.add_to_list("dirtyMap", nb),
                        )),
                        wm.change_var("w8.nb", 1),
                    )),
                ))
        pb.define_proc(eng, "markTileDirty", def_markTileDirty)

        def mark_tile_dirty(w_t: BlockWriter, nb_expr: Expr):
            w_t.call("markTileDirty", nb_expr)

        def def_doHdma(w_h: BlockWriter):
            w_h.set_var("vramDirty", 1)
            w_h.set_var("w8.sc", hdmaSrc)
            w_h.set_var("w8.ds", hdmaDst)
            w_h.set_var("w8.ln", hdmaRem * 16)
            w_h.set_var("w8.i", 0)
            hk = L("w8.k")
            hdma_stop = op_or(hdmaRem.eq(0), op_and(inTick.eq(1), timer_().gt(budEnd)))

            def _hdma_generic(wg: BlockWriter):
                wg.repeat_until(hdma_stop, lambda w2: (
                    w2.repeat(16, lambda w3: (
                        w3.call("read8", (src + i) % 65536),
                        w3.set_var("w8.nb", (dst + i) % 8192),
                        w3.replace_item("VRAM", vramBank * 8192 + nb + 1, retV),
                        w3.if_((nb % 16).eq(0), lambda w4: mark_tile_dirty(w4, nb)),
                        w3.change_var("w8.i", 1),
                    )),
                    w2.change_var("hdmaRem", -1),
                ))

            def emit_hdma_rom0(w_r0: BlockWriter):
                def _rom0_fast(w_f: BlockWriter):
                    w_f.repeat_until(hdma_stop, lambda w: (
                        w.set_var("w8.nb", (dst + i) % 8192),
                        w.set_var("w8.vb", vramBank * 8192 + nb),
                        w.set_var("w8.k", 0),
                        w.repeat(16, lambda w2: (
                            w2.replace_item("VRAM", vb + hk + 1, emit_read_rom0(src + i + hk)),
                            w2.change_var("w8.k", 1),
                        )),
                        mark_tile_dirty(w, nb),
                        w.change_var("w8.i", 16),
                        w.change_var("hdmaRem", -1),
                    ))
                if mbc1_remap0:
                    w_r0.if_else(rom0Bank.eq(0), _rom0_fast, _hdma_generic)
                else:
                    _rom0_fast(w_r0)

            def emit_hdma_romx(w_rx: BlockWriter):
                if flat_rom:
                    w_rx.repeat_until(hdma_stop, lambda w: (
                        w.set_var("w8.nb", (dst + i) % 8192),
                        w.set_var("w8.vb", vramBank * 8192 + nb),
                        w.set_var("w8.k", 0),
                        w.repeat(16, lambda w2: (
                            w2.replace_item("VRAM", vb + hk + 1, eng.item("ROM", romOff + src + i + hk)),
                            w2.change_var("w8.k", 1),
                        )),
                        mark_tile_dirty(w, nb),
                        w.change_var("w8.i", 16),
                        w.change_var("hdmaRem", -1),
                    ))
                elif use_hex:
                    w_rx.set_var("rx.p", src * 2 - 32767)
                    w_rx.repeat_until(hdma_stop, lambda w: (
                        w.set_var("w8.nb", (dst + i) % 8192),
                        w.set_var("w8.vb", vramBank * 8192 + nb),
                        w.set_var("rx.g", op_join("0x", op_join(
                            op_join(op_join(op_letter_of(rxp, curBankStr), op_letter_of(rxp + 1, curBankStr)),
                                    op_join(op_letter_of(rxp + 2, curBankStr), op_letter_of(rxp + 3, curBankStr))),
                            op_join(op_join(op_join(op_letter_of(rxp + 4, curBankStr), op_letter_of(rxp + 5, curBankStr)),
                                            op_join(op_letter_of(rxp + 6, curBankStr), op_letter_of(rxp + 7, curBankStr))),
                                    op_join(op_join(op_letter_of(rxp + 8, curBankStr), op_letter_of(rxp + 9, curBankStr)),
                                            op_join(op_letter_of(rxp + 10, curBankStr), op_letter_of(rxp + 11, curBankStr)))),
                        )) + 0),
                        w.replace_item("VRAM", vb + 1, floor_(rxg / 1099511627776)),
                        w.replace_item("VRAM", vb + 2, floor_(rxg / 4294967296) % 256),
                        w.replace_item("VRAM", vb + 3, floor_(rxg / 16777216) % 256),
                        w.replace_item("VRAM", vb + 4, floor_(rxg / 65536) % 256),
                        w.replace_item("VRAM", vb + 5, floor_(rxg / 256) % 256),
                        w.replace_item("VRAM", vb + 6, rxg % 256),
                        w.set_var("rx.g", op_join("0x", op_join(
                            op_join(op_join(op_letter_of(rxp + 12, curBankStr), op_letter_of(rxp + 13, curBankStr)),
                                    op_join(op_letter_of(rxp + 14, curBankStr), op_letter_of(rxp + 15, curBankStr))),
                            op_join(op_join(op_join(op_letter_of(rxp + 16, curBankStr), op_letter_of(rxp + 17, curBankStr)),
                                            op_join(op_letter_of(rxp + 18, curBankStr), op_letter_of(rxp + 19, curBankStr))),
                                    op_join(op_join(op_letter_of(rxp + 20, curBankStr), op_letter_of(rxp + 21, curBankStr)),
                                            op_join(op_letter_of(rxp + 22, curBankStr), op_letter_of(rxp + 23, curBankStr)))),
                        )) + 0),
                        w.replace_item("VRAM", vb + 7, floor_(rxg / 1099511627776)),
                        w.replace_item("VRAM", vb + 8, floor_(rxg / 4294967296) % 256),
                        w.replace_item("VRAM", vb + 9, floor_(rxg / 16777216) % 256),
                        w.replace_item("VRAM", vb + 10, floor_(rxg / 65536) % 256),
                        w.replace_item("VRAM", vb + 11, floor_(rxg / 256) % 256),
                        w.replace_item("VRAM", vb + 12, rxg % 256),
                        w.set_var("rx.g", op_join("0x", op_join(
                            op_join(op_join(op_letter_of(rxp + 24, curBankStr), op_letter_of(rxp + 25, curBankStr)),
                                    op_join(op_letter_of(rxp + 26, curBankStr), op_letter_of(rxp + 27, curBankStr))),
                            op_join(op_join(op_letter_of(rxp + 28, curBankStr), op_letter_of(rxp + 29, curBankStr)),
                                    op_join(op_letter_of(rxp + 30, curBankStr), op_letter_of(rxp + 31, curBankStr))),
                        )) + 0),
                        w.replace_item("VRAM", vb + 13, floor_(rxg / 16777216)),
                        w.replace_item("VRAM", vb + 14, floor_(rxg / 65536) % 256),
                        w.replace_item("VRAM", vb + 15, floor_(rxg / 256) % 256),
                        w.replace_item("VRAM", vb + 16, rxg % 256),
                        mark_tile_dirty(w, nb),
                        w.change_var("rx.p", 32),
                        w.change_var("w8.i", 16),
                        w.change_var("hdmaRem", -1),
                    ))
                else:
                    # > 1 MB ROM_CACHE 16-byte/tile copy (compact loop keeps 4MB JSON < 4.90 MiB!)
                    w_rx.set_var("rx.p", src - 16384)
                    w_rx.if_else((rxp + ln).le(curBankLen),
                        lambda w: (
                            w.set_var("rx.g", cacheOff + rxp),
                            w.repeat_until(hdma_stop, lambda w: (
                                w.set_var("w8.nb", (dst + i) % 8192),
                                w.set_var("w8.vb", vramBank * 8192 + nb),
                                w.set_var("w8.k", 0),
                                w.repeat(16, lambda w2: (
                                    w2.replace_item("VRAM", vb + hk + 1, eng.item("ROM_CACHE", rxg + hk)),
                                    w2.change_var("w8.k", 1),
                                )),
                                mark_tile_dirty(w, nb),
                                w.change_var("rx.g", 16),
                                w.change_var("w8.i", 16),
                                w.change_var("hdmaRem", -1),
                            )),
                        ),
                        lambda w: w.repeat_until(hdma_stop, lambda w: (
                            w.set_var("w8.nb", (dst + i) % 8192),
                            w.set_var("w8.vb", vramBank * 8192 + nb),
                            w.set_var("w8.k", 0),
                            w.repeat(16, lambda w2: (
                                w2.if_else((rxp + hk).lt(curBankLen),
                                    lambda w3: w3.replace_item("VRAM", vb + hk + 1, eng.item("ROM_CACHE", cacheOff + rxp + hk)),
                                    lambda w3: w3.replace_item("VRAM", vb + hk + 1, curBankPad)),
                                w2.change_var("w8.k", 1),
                            )),
                            mark_tile_dirty(w, nb),
                            w.change_var("rx.p", 16),
                            w.change_var("w8.i", 16),
                            w.change_var("hdmaRem", -1),
                        )))

            w_h.if_else((src + ln).le(16384),
                emit_hdma_rom0,
                lambda w: w.if_else(op_and(src.ge(16384), (src + ln).le(32768)),
                    emit_hdma_romx,
                    lambda w: w.if_else(op_or(op_and(src.ge(49152), (src + ln).le(53248)), op_and(src.ge(53248), (src + ln).le(57344))),
                        lambda w: (
                            w.if_else(src.lt(53248),
                                lambda w2: w2.set_var("rx.g", src - 49151),
                                lambda w2: w2.set_var("rx.g", wramOff + src)),
                            w.repeat_until(hdma_stop, lambda w2: (
                                w2.set_var("w8.nb", (dst + i) % 8192),
                                w2.set_var("w8.vb", vramBank * 8192 + nb),
                                w2.set_var("w8.k", 0),
                                w2.repeat(16, lambda w3: (
                                    w3.replace_item("VRAM", vb + hk + 1, eng.item("WRAM", rxg + i + hk)),
                                    w3.change_var("w8.k", 1),
                                )),
                                mark_tile_dirty(w2, nb),
                                w2.change_var("w8.i", 16),
                                w2.change_var("hdmaRem", -1),
                            )),
                        ),
                        _hdma_generic)))
            w_h.set_var("hdmaSrc", (src + i) % 65536)
            w_h.set_var("hdmaDst", (dst + i) % 8192)
            w_h.if_(hdmaRem.eq(0), lambda w: (
                w.replace_item("IO", 0x52, floor_(hdmaSrc / 256)), w.replace_item("IO", 0x53, hdmaSrc % 256),
                w.replace_item("IO", 0x54, floor_(hdmaDst / 256)), w.replace_item("IO", 0x55, hdmaDst % 256),
                w.replace_item("IO", 0x56, 255),
            ))
        pb.define_proc(eng, "doHdma", def_doHdma)

        def emit_hdma5(w_h: BlockWriter):
            w_h.set_var("hdmaSrc", floor_((eng.item("IO", 0x52) * 256 + eng.item("IO", 0x53)) / 16) * 16)
            w_h.set_var("hdmaDst", (floor_((eng.item("IO", 0x54) * 256 + eng.item("IO", 0x55)) / 16) * 16) % 8192)
            w_h.set_var("hdmaRem", (vl % 128) + 1)
            w_h.call("doHdma")

        def emit_sc_w(w_s: BlockWriter):
            w_s.if_else(op_and(vl.ge(128), (vl % 2).eq(1)),
                lambda w: (
                    w.replace_item("IO", 2, 255), w.replace_item("IO", 3, vl - 128),
                    w.set_var("w8.t", eng.item("IO", 16)),
                    w.if_((floor_(w8t / 8) % 2).eq(0), lambda w: w.replace_item("IO", 16, w8t + 8)),
                    w.call("syncCycLim"),
                ),
                lambda w: w.replace_item("IO", 3, vl))

        def emit_tac_w(w_s: BlockWriter):
            w_s.replace_item("IO", 8, vl)
            w_s.set_var("tacOn", floor_(vl / 4) % 2)
            w_s.set_var("tacPer", 1024)
            w_s.if_((vl % 4).eq(1), lambda w: w.set_var("tacPer", 16))
            w_s.if_((vl % 4).eq(2), lambda w: w.set_var("tacPer", 64))
            w_s.if_((vl % 4).eq(3), lambda w: w.set_var("tacPer", 256))
            w_s.call("syncCycLim")

        def emit_lcdc_w(w_s: BlockWriter):
            w_s.if_else(vl.lt(128),
                lambda w: (
                    w.replace_item("IO", 0x41, vl),
                    w.replace_item("IO", 0x45, 0), w.set_var("lyCnt", 0), w.set_var("modeLim", 0),
                    w.replace_item("IO", 0x42, floor_(eng.item("IO", 0x42) / 4) * 4),
                ),
                lambda w: (
                    w.if_else(eng.item("IO", 0x41).lt(128),
                        lambda ww: (
                            ww.set_var("cycLim", 0),
                            ww.replace_item("IO", 0x41, vl),
                            ww.call("snapLine0"),
                        ),
                        lambda ww: (
                            ww.replace_item("IO", 0x41, vl),
                            ww.if_(eng.item("IO", 0x45).lt(144), lambda ws: ws.call("recordSplit", 0)),
                        )),
                ))

        def emit_lyc_w(w_s: BlockWriter):
            w_s.replace_item("IO", 0x46, vl)
            w_s.if_(eng.item("IO", 0x41).ge(128), lambda w: (
                w.set_var("w8.t", eng.item("IO", 0x42)),
                w.if_else(eng.item("IO", 0x45).eq(vl),
                    lambda w: (
                        w.if_((floor_(w8t / 4) % 2).eq(0), lambda w: w.replace_item("IO", 0x42, w8t + 4)),
                        w.if_((floor_(w8t / 64) % 2).eq(1), lambda w: (
                            w.set_var("w8.t", eng.item("IO", 16)),
                            w.if_((floor_(w8t / 2) % 2).eq(0), lambda w: w.replace_item("IO", 16, w8t + 2)),
                            w.call("syncCycLim"),
                        )),
                    ),
                    lambda w: w.if_((floor_(w8t / 4) % 2).eq(1), lambda w: w.replace_item("IO", 0x42, w8t - 4))),
            ))

        def emit_oamdma_w(w_s: BlockWriter):
            w_s.replace_item("IO", 0x47, vl)
            w_s.set_var("oamDirty", 1)
            w_s.set_var("w8.sc", vl * 256)
            if len(rom) <= 2 * 1024 * 1024:
                w_s.if_else(vl.eq(192),
                    lambda w: [w.replace_item("OAM", k, eng.item("WRAM", k)) for k in range(1, 161)],
                    lambda w: w.if_else(op_and(vl.gt(192), vl.lt(208)),
                        lambda w2: (
                            w2.set_var("w8.sc", src - 49151), w2.set_var("w8.i", 1),
                            w2.repeat(10, lambda w3: (
                                w3.replace_item("OAM", i, eng.item("WRAM", src)),
                                *[w3.replace_item("OAM", i + k, eng.item("WRAM", src + k)) for k in range(1, 16)],
                                w3.change_var("w8.i", 16), w3.change_var("w8.sc", 16),
                            )),
                        ),
                        lambda w2: w2.if_else(op_and(vl.ge(208), vl.lt(224)),
                            lambda w3: (
                                w3.set_var("w8.sc", wramOff + src), w3.set_var("w8.i", 1),
                                w3.repeat(10, lambda w4: (
                                    w4.replace_item("OAM", i, eng.item("WRAM", src)),
                                    *[w4.replace_item("OAM", i + k, eng.item("WRAM", src + k)) for k in range(1, 16)],
                                    w4.change_var("w8.i", 16), w4.change_var("w8.sc", 16),
                                )),
                            ),
                            lambda w3: (
                                w3.set_var("w8.i", 0),
                                w3.repeat(160, lambda w4: (
                                    w4.call("read8", src + i),
                                    w4.replace_item("OAM", i + 1, retV),
                                    w4.change_var("w8.i", 1),
                                )),
                            ))))
            else:
                w_s.if_else(op_and(vl.ge(192), vl.lt(208)),
                    lambda w2: (
                        w2.set_var("w8.sc", src - 49151), w2.set_var("w8.i", 1),
                        w2.repeat(10, lambda w3: (
                            w3.replace_item("OAM", i, eng.item("WRAM", src)),
                            *[w3.replace_item("OAM", i + k, eng.item("WRAM", src + k)) for k in range(1, 16)],
                            w3.change_var("w8.i", 16), w3.change_var("w8.sc", 16),
                        )),
                    ),
                    lambda w2: w2.if_else(op_and(vl.ge(208), vl.lt(224)),
                        lambda w3: (
                            w3.set_var("w8.sc", wramOff + src), w3.set_var("w8.i", 1),
                            w3.repeat(10, lambda w4: (
                                w4.replace_item("OAM", i, eng.item("WRAM", src)),
                                *[w4.replace_item("OAM", i + k, eng.item("WRAM", src + k)) for k in range(1, 16)],
                                w4.change_var("w8.i", 16), w4.change_var("w8.sc", 16),
                            )),
                        ),
                        lambda w3: (
                            w3.set_var("w8.i", 0),
                            w3.repeat(160, lambda w4: (
                                w4.call("read8", src + i),
                                w4.replace_item("OAM", i + 1, retV),
                                w4.change_var("w8.i", 1),
                            )),
                        )))

        def emit_raster_io_w(w_r: BlockWriter):
            w_r.replace_item("IO", reg + 1, vl)
            w_r.if_(op_and(eng.item("IO", 0x41).gt(127), eng.item("IO", 0x45).lt(144)), lambda w: w.call("recordSplit", 0))

        def emit_cram_w(w_c: BlockWriter, is_obj: bool):
            cram_lst = "OBJ_CRAM" if is_obj else "BG_CRAM"
            cps_name = "ocps" if is_obj else "bcps"
            cps_var = ocps if is_obj else bcps
            ver_lst = "OBJ_PAL_VER" if is_obj else "BG_PAL_VER"
            key_lst = "OBJ_PAL_KEY" if is_obj else "BG_PAL_KEY"
            ci_v, p_v, b_v, w16_v, h_v = [L(k) for k in ("w8.ci", "w8.cp", "w8.cb", "w8.w16", "w8.ch")]
            w_c.set_var("w8.ci", cps_var % 64)
            w_c.replace_item(cram_lst, ci_v + 1, vl)
            w_c.set_var("cgbPalUsed", 1)
            w_c.set_var("cgbPalDirty", 1)
            w_c.set_var("s0CramDirty", 1)
            w_c.set_var("w8.cp", floor_(ci_v / 8))
            w_c.replace_item(ver_lst, p_v + 1, (eng.item(ver_lst, p_v + 1) + 1) % 4096)
            if is_obj:
                w_c.change_var("objPalEpoch", 1)
            w_c.set_var("w8.cb", p_v * 8 + floor_((ci_v % 8) / 2) * 2 + 1)
            w_c.set_var("w8.w16", eng.item(cram_lst, b_v) + (eng.item(cram_lst, b_v + 1) % 128) * 256)
            w_c.replace_item(
                "CGB_RGB24",
                (32 if is_obj else 0) + p_v * 4 + floor_((ci_v % 8) / 2) + 1,
                (w16_v % 32) * 524288 + (floor_(w16_v / 32) % 32) * 2048 + (floor_(w16_v / 1024) % 32) * 8,
            )
            w_c.set_var("w8.cb", p_v * 8 + 1)
            if not is_obj:
                c0_e = eng.item(cram_lst, b_v) + (eng.item(cram_lst, b_v + 1) % 128) * 256
                w_c.set_var("w8.ch", 33557505 + c0_e)
                w_c.set_var("w8.ch", (h_v * 32771 + (eng.item(cram_lst, b_v + 2) + (eng.item(cram_lst, b_v + 3) % 128) * 256) + 1) % HASH_MOD)
                w_c.set_var("w8.ch", (h_v * 32771 + (eng.item(cram_lst, b_v + 4) + (eng.item(cram_lst, b_v + 5) % 128) * 256) + 1) % HASH_MOD)
                w_c.set_var("w8.ch", (h_v * 32771 + (eng.item(cram_lst, b_v + 6) + (eng.item(cram_lst, b_v + 7) % 128) * 256) + 1) % HASH_MOD)
                w_c.if_(h_v.eq(0), lambda w: w.set_var("w8.ch", 1))
                w_c.replace_item("BG_PAL_KEY", p_v + 1, h_v)
            w_c.set_var("w8.ch", 33557505)
            w_c.set_var("w8.ch", (h_v * 32771 + (eng.item(cram_lst, b_v + 2) + (eng.item(cram_lst, b_v + 3) % 128) * 256) + 1) % HASH_MOD)
            w_c.set_var("w8.ch", (h_v * 32771 + (eng.item(cram_lst, b_v + 4) + (eng.item(cram_lst, b_v + 5) % 128) * 256) + 1) % HASH_MOD)
            w_c.set_var("w8.ch", (h_v * 32771 + (eng.item(cram_lst, b_v + 6) + (eng.item(cram_lst, b_v + 7) % 128) * 256) + 1) % HASH_MOD)
            w_c.if_(h_v.eq(0), lambda w: w.set_var("w8.ch", 1))
            w_c.replace_item("OBJ_PAL_KEY" if is_obj else "BG_T0_PAL_KEY", p_v + 1, h_v)
            w_c.if_(cps_var.gt(127), lambda w: w.set_var(cps_name, 128 + ((cps_var + 1) % 64)))
            w_c.if_(op_and(eng.item("IO", 0x41).gt(127), eng.item("IO", 0x45).lt(144)), lambda w: (
                w.set_var("cramMidDirty", 1),
                w.call("recordSplit", 1),
            ))

        def emit_io_special_w(w_s: BlockWriter):
            if not is_cgb:
                w_s.if_else(reg.lt(0x40),
                    lambda w: w.if_else(reg.eq(0x02), emit_sc_w,
                        lambda w: w.if_else(reg.eq(0x04),
                            lambda w: (w.replace_item("IO", 5, 0), w.set_var("divCnt", 0)),
                            lambda w: w.if_else(reg.eq(0x07), emit_tac_w,
                                lambda w: (w.replace_item("IO", reg + 1, vl), w.if_(reg.eq(0x0F), lambda w: w.call("syncCycLim")))))),
                    lambda w: w.if_else(reg.lt(0x45),
                        lambda w: w.if_else(reg.eq(0x40), emit_lcdc_w,
                            lambda w: w.if_else(reg.eq(0x41),
                                lambda w: (w.replace_item("IO", 0x42, 128 + (floor_(vl / 8) % 16) * 8 + (eng.item("IO", 0x42) % 8)), w.call("syncCycLim")),
                                emit_raster_io_w)),
                        lambda w: w.if_else(reg.eq(0x45), emit_lyc_w,
                            lambda w: w.if_else(reg.eq(0x46), emit_oamdma_w, emit_raster_io_w))))
            else:
                w_s.if_else(reg.lt(0x46),
                    lambda w: w.if_else(reg.lt(0x40),
                        lambda w: w.if_else(reg.eq(0x02), emit_sc_w,
                            lambda w: w.if_else(reg.eq(0x04),
                                lambda w: (w.replace_item("IO", 5, 0), w.set_var("divCnt", 0)),
                                lambda w: w.if_else(reg.eq(0x07), emit_tac_w,
                                    lambda w: (w.replace_item("IO", reg + 1, vl), w.if_(reg.eq(0x0F), lambda w: w.call("syncCycLim")))))),
                        lambda w: w.if_else(reg.eq(0x40), emit_lcdc_w,
                            lambda w: w.if_else(reg.eq(0x41),
                                lambda w: (w.replace_item("IO", 0x42, 128 + (floor_(vl / 8) % 16) * 8 + (eng.item("IO", 0x42) % 8)), w.call("syncCycLim")),
                                lambda w: w.if_else(reg.eq(0x45), emit_lyc_w, emit_raster_io_w)))),
                    lambda w: w.if_else(reg.lt(0x55),
                        lambda w: w.if_else(reg.eq(0x46), emit_oamdma_w,
                            lambda w: w.if_else(reg.eq(0x4D),
                                lambda w: w.replace_item("IO", 0x4E, dblSpd * 128 + (vl % 2)),
                                lambda w: w.if_else(reg.eq(0x4F),
                                    lambda w: (w.set_var("vramBank", vl % 2), w.set_var("vramOff", vramBank * 8192 - 32767)),
                                    emit_raster_io_w))),
                        lambda w: w.if_else(reg.lt(0x6A),
                            lambda w: w.if_else(reg.eq(0x55), emit_hdma5,
                                lambda w: w.if_else(reg.eq(0x68), lambda w: w.set_var("bcps", vl),
                                    lambda w: w.if_else(reg.eq(0x69), lambda w: emit_cram_w(w, False),
                                        lambda w: w.replace_item("IO", reg + 1, vl)))),
                            lambda w: w.if_else(reg.eq(0x6A), lambda w: w.set_var("ocps", vl),
                                lambda w: w.if_else(reg.eq(0x6B), lambda w: emit_cram_w(w, True),
                                    lambda w: w.if_else(reg.eq(0x70), lambda w: (
                                        w.set_var("w8.nb", vl % 8), w.if_(nb.eq(0), lambda w: w.set_var("w8.nb", 1)),
                                        w.set_var("wramBank", nb), w.set_var("wramOff", nb * 4096 - 53247),
                                    ), lambda w: w.replace_item("IO", reg + 1, vl)))))))

        w.if_else(ad.lt(49152),
            lambda w: w.if_else(ad.lt(32768),
                emit_mbc_write,
                lambda w: w.if_else(ad.lt(40960),
                    lambda w: w.if_else(ad.lt(38912),
                        lambda w: w.if_(eng.item("VRAM", vramOff + ad).ne(vl), lambda ww: (
                            ww.replace_item("VRAM", vramOff + ad, vl),
                            ww.set_var("vramDirty", 1),
                            ww.set_var("w8.nb", floor_((ad - 32768) / 16) + 1 + vramBank * 384),
                            ww.if_(eng.item("tileDirty", nb).eq(0), lambda w2: (
                                w2.replace_item("tileDirty", nb, 1),
                                w2.add_to_list("dirtyTiles", nb),
                            )),
                            ww.replace_item("tileVer", nb, (eng.item("tileVer", nb) + 1) % 4096),
                            ww.change_var("tileEpoch", 1),
                        )),
                        lambda w: (
                            w.replace_item("VRAM", vramOff + ad, vl),
                            w.set_var("w8.nb", ad - 38911),
                            *( [w.if_(op_and(vramBank.eq(1), vl.gt(127)), lambda ww: ww.set_var("cgbBgPrioUsed", 1))] if is_cgb else [] ),
                            invalidate_map_cell(w, nb),
                            w.if_(eng.item("dirtyMapMark", nb).eq(0), lambda ww: (
                                ww.replace_item("dirtyMapMark", nb, 1),
                                ww.add_to_list("dirtyMap", nb),
                            )),
                        )),
                    lambda w: w.if_(ramEn.eq(1), lambda w: (
                        w.if_else(rtcSel.gt(7),
                            lambda w: (
                                w.if_else(rtcSel.lt(10), lambda w: w.set_var("w8.t", vl % 64),
                                    lambda w: w.if_else(rtcSel.eq(10), lambda w: w.set_var("w8.t", vl % 32),
                                        lambda w: w.if_else(rtcSel.eq(11), lambda w: w.set_var("w8.t", vl),
                                            lambda w: w.set_var("w8.t", b_and(vl, 193))))),
                                w.replace_item("RTC", rtcSel - 7, w8t),
                            ),
                            lambda w: w.replace_item("SRAM", ((ramBank * 8192 + ad - 40960) % sram_sz) + 1, vl))
                        if mbc_id == 3 else
                        w.replace_item("SRAM", ((ramBank * 8192 + ad - 40960) % sram_sz) + 1, vl)
                    )))),
            lambda w: w.if_else(ad.lt(53248),
                lambda w: w.replace_item("WRAM", ad - 49151, vl),
                lambda w: w.if_else(ad.lt(65024),
                    lambda w: w.if_else(ad.lt(57344),
                        lambda w: w.replace_item("WRAM", wramOff + ad, vl),
                        lambda w: w.if_else(ad.lt(61440),
                            lambda w: w.replace_item("WRAM", ad - 57343, vl),
                            lambda w: w.replace_item("WRAM", wramOff + ad - 8192, vl))),
                    lambda w: w.if_else(ad.lt(65280),
                        lambda w: w.if_(ad.lt(65184), lambda w: (w.replace_item("OAM", ad - 65023, vl), w.set_var("oamDirty", 1))),
                        lambda w: w.if_else(ad.lt(65408),
                            lambda w: (
                                w.set_var("w8.rg", ad - 65280),
                                w.if_else(eng.item("IO_SP_W", reg + 1).eq(0),
                                    lambda w: w.replace_item("IO", reg + 1, vl),
                                    emit_io_special_w),
                            ),
                            lambda w: w.if_else(ad.lt(65535),
                                lambda w: w.replace_item("HRAM", ad - 65407, vl),
                                lambda w: (w.set_var("rIE", vl), w.call("syncCycLim"))))))))
    pb.define_proc(eng, "write8", def_write8)

    def def_push2(w: BlockWriter):
        hi, lo = eng.arg("hi"), eng.arg("lo")
        w.if_else(op_and(rSP.gt(65409), rSP.lt(65535)),
            lambda w: (
                w.change_var("rSP", -2),
                w.replace_item("HRAM", rSP - 65407, lo),
                w.replace_item("HRAM", rSP - 65406, hi),
            ),
            lambda w: w.if_else(op_and(rSP.gt(49153), rSP.lt(53247)),
                lambda w: (
                    w.change_var("rSP", -2),
                    w.replace_item("WRAM", rSP - 49151, lo),
                    w.replace_item("WRAM", rSP - 49150, hi),
                ),
                lambda w: (
                    w.set_var("rSP", (rSP + 65534) % 65536),
                    w.call("write8", rSP, lo),
                    w.call("write8", (rSP + 1) % 65536, hi),
                )))
    pb.define_proc(eng, "push2", def_push2)

    def def_pop2(w: BlockWriter):
        w.if_else(op_and(rSP.gt(65407), rSP.lt(65534)),
            lambda w: (
                w.set_var("retLo", eng.item("HRAM", rSP - 65407)),
                w.set_var("retHi", eng.item("HRAM", rSP - 65406)),
                w.change_var("rSP", 2),
            ),
            lambda w: w.if_else(op_and(rSP.gt(49151), rSP.lt(53247)),
                lambda w: (
                    w.set_var("retLo", eng.item("WRAM", rSP - 49151)),
                    w.set_var("retHi", eng.item("WRAM", rSP - 49150)),
                    w.change_var("rSP", 2),
                ),
                lambda w: (
                    w.call("read8", rSP), w.set_var("retLo", retV),
                    w.call("read8", (rSP + 1) % 65536), w.set_var("retHi", retV),
                    w.set_var("rSP", (rSP + 2) % 65536),
                )))
    pb.define_proc(eng, "pop2", def_pop2)

    def def_push16(w: BlockWriter):
        vl = eng.arg("vl")
        w.call("push2", floor_(vl / 256), vl % 256)
    pb.define_proc(eng, "push16", def_push16)

    def def_pop16(w: BlockWriter):
        w.call("pop2")
        w.set_var("ret16", retLo + retHi * 256)
    pb.define_proc(eng, "pop16", def_pop16)

    # =========================================================================
    # 5. HARDWARE TIMERS (DIV, TIMA) & PPU LY / VBLANK / STAT INTERRUPTS
    # =========================================================================
    def def_syncCycLim(w: BlockWriter):
        hw_if_s = L("hw.if")
        w.if_else(op_or(imeDly.gt(0), op_and(tacOn.eq(1), op_and(tacPer.le(64), (floor_(rIE / 4) % 2).eq(1)))),
            lambda w: w.set_var("cycLim", 0),
            lambda w: (
                w.if_else(op_and(tacOn.eq(0), op_or((rIE % 4).lt(2), (floor_(eng.item("IO", 0x42) / 8) % 8).eq(0))),
                    lambda w: w.set_var("cycLim", 455 + dblSpd * 456 if is_cgb else 455),
                    lambda w: w.set_var("cycLim", 79 + dblSpd * 80 if is_cgb else 79)),
                w.if_(op_and(ime.eq(1), op_and(rIE.gt(0), (eng.item("IO", 16) % 32).gt(0))), lambda w: (
                    w.set_var("hw.if", eng.item("IO", 16) % 32),
                    w.if_(b_and(rIE, hw_if_s).gt(0), lambda w: w.set_var("cycLim", 0)),
                )),
            ))
    pb.define_proc(eng, "syncCycLim", def_syncCycLim)

    def def_hwAdv(w: BlockWriter):
        c = eng.arg("c")
        t, ly, st = [L(k) for k in ("hw.t", "hw.ly", "hw.st")]
        hw_if, hw_p = L("hw.if"), L("hw.p")
        if is_cgb:
            w.set_var("hw.p", c / (1 + dblSpd))
            w.change_var("cyc", hw_p)
        else:
            w.change_var("cyc", c)
        w.change_var("divCnt", c)
        w.if_(divCnt.ge(256), lambda w: (
            w.replace_item("IO", 5, (eng.item("IO", 5) + floor_(divCnt / 256)) % 256),
            w.set_var("divCnt", divCnt % 256),
        ))
        w.if_(tacOn.eq(1), lambda w: (
            w.change_var("timaCnt", c),
            w.repeat_until(timaCnt.lt(tacPer), lambda w: (
                w.change_var("timaCnt", -tacPer),
                w.set_var("hw.t", eng.item("IO", 6) + 1),
                w.if_else(t.gt(255),
                    lambda w: (
                        w.replace_item("IO", 6, eng.item("IO", 7)),
                        w.set_var("hw.if", eng.item("IO", 16)),
                        w.if_((floor_(hw_if / 4) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 4)),
                    ),
                    lambda w: w.replace_item("IO", 6, t)),
            )),
        ))
        # PPU LY scanlines & accurate STAT Modes 0 (HBlank), 1 (VBlank), 2 (OAM), 3 (Transfer)!
        om, nm, hw_m2 = L("hw.om"), L("hw.nm"), L("hw.m2")
        w.if_else(eng.item("IO", 0x41).ge(128),
            lambda w: (
                w.set_var("hw.om", eng.item("IO", 0x42) % 4),
                w.set_var("hw.ly", eng.item("IO", 0x45)),
                w.if_(modeLim.eq(0), lambda w: w.set_var("hw.m2", 1)),
                w.change_var("lyCnt", hw_p if is_cgb else c),
                w.repeat_until(lyCnt.lt(456), lambda w: (
                    w.change_var("lyCnt", -456),
                    w.set_var("hw.ly", (eng.item("IO", 0x45) + 1) % 154),
                    w.replace_item("IO", 0x45, ly),
                    w.if_(ly.eq(0), lambda w: w.call("snapLine0")),
                    w.if_(ly.lt(144), lambda w: w.set_var("hw.m2", 1)),
                    w.if_(ly.eq(144), lambda w: (
                        w.set_var("hw.if", eng.item("IO", 16)),
                        w.if_((hw_if % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 1)),
                    )),
                    w.set_var("hw.st", eng.item("IO", 0x42)),
                    w.if_else(ly.eq(eng.item("IO", 0x46)),
                        lambda w: (
                            w.if_((floor_(st / 4) % 2).eq(0), lambda w: w.change_var("hw.st", 4)),
                            w.if_((floor_(st / 64) % 2).eq(1), lambda w: (
                                w.set_var("hw.if", eng.item("IO", 16)),
                                w.if_((floor_(hw_if / 2) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 2)),
                            )),
                        ),
                        lambda w: w.if_((floor_(st / 4) % 2).eq(1), lambda w: w.change_var("hw.st", -4))),
                    w.replace_item("IO", 0x42, st),
                )),
                w.set_var("hw.ly", eng.item("IO", 0x45)),
                w.if_else(ly.ge(144),
                    lambda w: (w.set_var("hw.nm", 1), w.set_var("modeLim", 456)),
                    lambda w: w.if_else(lyCnt.lt(80),
                        lambda w: (w.set_var("hw.nm", 2), w.set_var("modeLim", 80)),
                        lambda w: w.if_else(lyCnt.lt(252),
                            lambda w: (w.set_var("hw.nm", 3), w.set_var("modeLim", 252)),
                            lambda w: (w.set_var("hw.nm", 0), w.set_var("modeLim", 456))))),
                w.if_(nm.ne(om), lambda w: (
                    w.set_var("hw.st", floor_(eng.item("IO", 0x42) / 4) * 4 + nm),
                    w.replace_item("IO", 0x42, st),
                    w.if_(nm.lt(3), lambda w: w.if_else(nm.eq(0),
                        lambda w: w.if_((floor_(st / 8) % 2).eq(1), lambda w: (w.set_var("hw.if", eng.item("IO", 16)), w.if_((floor_(hw_if / 2) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 2)))),
                        lambda w: w.if_else(nm.eq(2),
                            lambda w: w.if_((floor_(st / 32) % 2).eq(1), lambda w: (w.set_var("hw.if", eng.item("IO", 16)), w.if_((floor_(hw_if / 2) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 2)))),
                            lambda w: w.if_((floor_(st / 16) % 2).eq(1), lambda w: (w.set_var("hw.if", eng.item("IO", 16)), w.if_((floor_(hw_if / 2) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 2))))))),
                )),
                w.if_(hw_m2.eq(1), lambda w: (
                    w.set_var("hw.m2", 0),
                    w.if_(nm.ne(2), lambda w: (
                        w.set_var("hw.st", eng.item("IO", 0x42)),
                        w.if_((floor_(st / 32) % 2).eq(1), lambda w: (
                            w.set_var("hw.if", eng.item("IO", 16)),
                            w.if_((floor_(hw_if / 2) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 2)),
                        )),
                    )),
                )),
            ),
            lambda w: w.set_var("modeLim", 0))
    pb.define_proc(eng, "hwAdv", def_hwAdv)

    def def_tickHW(w: BlockWriter):
        c = eng.arg("c")
        pend = L("hw.pn")
        hw_if = L("hw.if")
        hw_p = L("hw.p")
        t, ly, st = [L(k) for k in ("hw.t", "hw.ly", "hw.st")]
        om, nm, hw_m2 = L("hw.om"), L("hw.nm"), L("hw.m2")
        w.set_var("irqHit", 0)
        if is_cgb:
            w.set_var("hw.p", c / (1 + dblSpd))
        p_expr = hw_p if is_cgb else c
        w.change_var("cyc", p_expr)
        w.change_var("divCnt", c)
        w.if_(divCnt.gt(255), lambda w: (
            w.replace_item("IO", 5, (eng.item("IO", 5) + floor_(divCnt / 256)) % 256),
            w.set_var("divCnt", divCnt % 256),
        ))
        w.if_(tacOn.eq(1), lambda w: (
            w.change_var("timaCnt", c),
            w.repeat_until(timaCnt.lt(tacPer), lambda w: (
                w.change_var("timaCnt", -tacPer),
                w.set_var("hw.t", eng.item("IO", 6) + 1),
                w.if_else(t.gt(255),
                    lambda w: (
                        w.replace_item("IO", 6, eng.item("IO", 7)),
                        w.set_var("hw.if", eng.item("IO", 16)),
                        w.if_((floor_(hw_if / 4) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 4)),
                    ),
                    lambda w: w.replace_item("IO", 6, t)),
            )),
        ))
        w.if_else((lyCnt + p_expr).lt(modeLim),
            lambda w: w.change_var("lyCnt", p_expr),
            lambda w: w.if_else(eng.item("IO", 0x41).gt(127),
                lambda w: (
                    w.set_var("hw.om", eng.item("IO", 0x42) % 4),
                    w.set_var("hw.ly", eng.item("IO", 0x45)),
                    w.if_(modeLim.eq(0), lambda w: (w.set_var("hw.m2", 1), w.call("syncCycLim"))),
                    w.change_var("lyCnt", p_expr),
                    w.repeat_until(lyCnt.lt(456), lambda w: (
                        w.change_var("lyCnt", -456),
                        w.set_var("hw.ly", (ly + 1) % 154),
                        w.replace_item("IO", 0x45, ly),
                        w.if_(ly.eq(0), lambda w: w.call("snapLine0")),
                        w.if_(ly.lt(144), lambda w: w.set_var("hw.m2", 1)),
                        w.if_(ly.eq(144), lambda w: (
                            w.set_var("hw.if", eng.item("IO", 16)),
                            w.if_((hw_if % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 1)),
                        )),
                        w.set_var("hw.st", eng.item("IO", 0x42)),
                        w.if_else(ly.eq(eng.item("IO", 0x46)),
                            lambda w: (
                                w.if_((floor_(st / 4) % 2).eq(0), lambda w: w.change_var("hw.st", 4)),
                                w.if_((floor_(st / 64) % 2).eq(1), lambda w: (
                                    w.set_var("hw.if", eng.item("IO", 16)),
                                    w.if_((floor_(hw_if / 2) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 2)),
                                )),
                            ),
                            lambda w: w.if_((floor_(st / 4) % 2).eq(1), lambda w: w.change_var("hw.st", -4))),
                        w.replace_item("IO", 0x42, st),
                    )),
                    w.if_else(ly.gt(143),
                        lambda w: (w.set_var("hw.nm", 1), w.set_var("modeLim", 456)),
                        lambda w: w.if_else(lyCnt.lt(80),
                            lambda w: (w.set_var("hw.nm", 2), w.set_var("modeLim", 80)),
                            lambda w: w.if_else(lyCnt.lt(252),
                                lambda w: (w.set_var("hw.nm", 3), w.set_var("modeLim", 252)),
                                lambda w: (w.set_var("hw.nm", 0), w.set_var("modeLim", 456))))),
                    w.if_(nm.ne(om), lambda w: (
                        w.set_var("hw.st", floor_(eng.item("IO", 0x42) / 4) * 4 + nm),
                        w.replace_item("IO", 0x42, st),
                        w.if_(nm.lt(3), lambda w: w.if_else(nm.eq(0),
                            lambda w: w.if_((floor_(st / 8) % 2).eq(1), lambda w: (w.set_var("hw.if", eng.item("IO", 16)), w.if_((floor_(hw_if / 2) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 2)))),
                            lambda w: w.if_else(nm.eq(2),
                                lambda w: w.if_((floor_(st / 32) % 2).eq(1), lambda w: (w.set_var("hw.if", eng.item("IO", 16)), w.if_((floor_(hw_if / 2) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 2)))),
                                lambda w: w.if_((floor_(st / 16) % 2).eq(1), lambda w: (w.set_var("hw.if", eng.item("IO", 16)), w.if_((floor_(hw_if / 2) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 2))))))),
                    )),
                    w.if_(hw_m2.eq(1), lambda w: (
                        w.set_var("hw.m2", 0),
                        w.if_(nm.ne(2), lambda w: (
                            w.set_var("hw.st", eng.item("IO", 0x42)),
                            w.if_((floor_(st / 32) % 2).eq(1), lambda w: (
                                w.set_var("hw.if", eng.item("IO", 16)),
                                w.if_((floor_(hw_if / 2) % 2).eq(0), lambda w: w.replace_item("IO", 16, hw_if + 2)),
                            )),
                        )),
                    )),
                ),
                lambda w: w.set_var("modeLim", 0)))
        # EI 1-instruction delay (runs identically for both static blocks & fallback!)
        w.if_(imeDly.gt(0), lambda w: w.if_else(imeDly.eq(1),
            lambda w: (w.set_var("ime", 1), w.set_var("imeDly", 0), w.call("syncCycLim")),
            lambda w: w.change_var("imeDly", -1)))
        # Fast-path Pending Interrupt Servicing (guard rIE > 0 so IO[16] % 32 is skipped when IE=0!)
        w.if_(rIE.gt(0), lambda w: w.if_((eng.item("IO", 16) % 32).gt(0), lambda w: (
            w.set_var("hw.if", eng.item("IO", 16)),
            w.set_var("hw.pn", hw_if % 32),
            w.set_var("hw.pn", b_and(rIE, pend)),
            w.if_(pend.gt(0), lambda w: (
                w.set_var("halted", 0),
                w.if_(ime.eq(1), lambda w: (
                    w.set_var("ime", 0), w.set_var("irqHit", 1), w.set_var("chkBB", 1),
                    w.if_else((pend % 2).eq(1),
                        lambda w: (w.replace_item("IO", 16, hw_if - 1), w.call("push2", floor_(rPC / 256), rPC % 256), w.set_var("rPC", 64)),
                        lambda w: w.if_else((floor_(pend / 2) % 2).eq(1),
                            lambda w: (w.replace_item("IO", 16, hw_if - 2), w.call("push2", floor_(rPC / 256), rPC % 256), w.set_var("rPC", 72)),
                            lambda w: w.if_else((floor_(pend / 4) % 2).eq(1),
                                lambda w: (w.replace_item("IO", 16, hw_if - 4), w.call("push2", floor_(rPC / 256), rPC % 256), w.set_var("rPC", 80)),
                                lambda w: w.if_else((floor_(pend / 8) % 2).eq(1),
                                    lambda w: (w.replace_item("IO", 16, hw_if - 8), w.call("push2", floor_(rPC / 256), rPC % 256), w.set_var("rPC", 88)),
                                    lambda w: (w.replace_item("IO", 16, hw_if - 16), w.call("push2", floor_(rPC / 256), rPC % 256), w.set_var("rPC", 96)))))),
                    w.call("hwAdv", 20),
                )),
            )),
        )))
    pb.define_proc(eng, "tickHW", def_tickHW)

    def def_eiStep(w: BlockWriter):
        nxt0, c0 = eng.arg("nxt0"), eng.arg("c0")
        w.set_var("rPC", nxt0)
        w.change_var("fbCyc", c0)
        w.call("tickHW", fbCyc)
        w.set_var("fbCyc", 0)
        w.set_var("chkBB", 1)
    pb.define_proc(eng, "eiStep", def_eiStep)

    fw_dp = L("fw.dp"); fw_dc = L("fw.dc"); fw_td = L("fw.td"); fw_st = L("fw.st")
    fw_ly = L("fw.ly"); fw_lc = L("fw.lc"); fw_if = L("fw.if"); fw_ov = L("fw.ov")

    def emit_adv_div_tima(w_a: BlockWriter, d_ppu_expr: Expr) -> None:
        w_a.set_var("fw.dp", d_ppu_expr)
        w_a.if_(fw_dp.gt(0), lambda w: (
            w.set_var("fw.dc", fw_dp * (1 + dblSpd) if is_cgb else fw_dp),
            w.change_var("cyc", fw_dp),
            w.change_var("divCnt", fw_dc),
            w.if_(divCnt.ge(256), lambda w: (
                w.replace_item("IO", 5, (eng.item("IO", 5) + floor_(divCnt / 256)) % 256),
                w.set_var("divCnt", divCnt % 256),
            )),
            w.if_(tacOn.eq(1), lambda w: (
                w.change_var("timaCnt", fw_dc),
                w.if_(timaCnt.ge(tacPer), lambda w: (
                    w.set_var("fw.td", floor_(timaCnt / tacPer)),
                    w.set_var("timaCnt", timaCnt % tacPer),
                    w.set_var("fw.ov", eng.item("IO", 6) + fw_td),
                    w.if_else(fw_ov.gt(255),
                        lambda w: (
                            w.set_var("fw.dc", 256 - eng.item("IO", 7)),
                            w.replace_item("IO", 6, eng.item("IO", 7) + ((fw_ov - 256) % fw_dc)),
                            w.set_var("fw.if", eng.item("IO", 16)),
                            w.if_((floor_(fw_if / 4) % 2).eq(0), lambda w: w.replace_item("IO", 16, fw_if + 4)),
                        ),
                        lambda w: w.replace_item("IO", 6, fw_ov)),
                )),
            )),
        ))

    def def_fastWaitIRQ(w: BlockWriter):
        """Timer-safe, STAT-Mode-aware, LYC-aware, DIV-accurate fast-forward for HALT & IRQ spin waits!"""
        tmr_on = op_and((floor_(rIE / 4) % 2).eq(1), tacOn.eq(1))
        no_ppu_irq = (rIE % 4).eq(0)
        stat_ie = (floor_(rIE / 2) % 2).eq(1)
        p4_expr = (4 / (1 + dblSpd)) if is_cgb else Expr("lit", 4)

        w.if_else(op_or(op_or(eng.item("IO", 0x41).lt(128), tmr_on), no_ppu_irq),
            lambda w: (
                w.set_var("fw.dp", 456),
                w.if_(eng.item("IO", 0x41).ge(128), lambda w: (
                    w.set_var("fw.ly", eng.item("IO", 0x45)),
                    w.set_var("fw.st", eng.item("IO", 0x42)),
                    w.if_else(op_and(fw_ly.lt(144), op_or((floor_(fw_st / 8) % 2).eq(1), (floor_(fw_st / 32) % 2).eq(1))),
                        lambda w: w.if_else(lyCnt.lt(80), lambda w: w.set_var("fw.dp", 80 - lyCnt),
                            lambda w: w.if_else(lyCnt.lt(252), lambda w: w.set_var("fw.dp", 252 - lyCnt),
                                lambda w: w.set_var("fw.dp", 456 - lyCnt))),
                        lambda w: w.set_var("fw.dp", 456 - lyCnt)),
                )),
                w.set_var("fw.dc", fw_dp * (1 + dblSpd) if is_cgb else fw_dp),
                w.if_(tmr_on, lambda w: (
                    w.set_var("fw.td", (256 - eng.item("IO", 6)) * tacPer - timaCnt),
                    w.if_(fw_td.lt(fw_dc), lambda w: w.set_var("fw.dc", fw_td)),
                )),
                w.if_(fw_dc.lt(4), lambda w: w.set_var("fw.dc", 4)),
                w.call("tickHW", fw_dc),
            ),
            lambda w: (
                w.set_var("fw.ly", eng.item("IO", 0x45)),
                w.set_var("fw.lc", eng.item("IO", 0x46)),
                w.set_var("fw.st", eng.item("IO", 0x42)),
                w.if_else(op_and(op_and(fw_ly.lt(144), stat_ie), op_or((floor_(fw_st / 8) % 2).eq(1), (floor_(fw_st / 32) % 2).eq(1))),
                    lambda w: (
                        w.if_else(lyCnt.lt(80), lambda w: w.set_var("fw.dp", 80 - lyCnt),
                            lambda w: w.if_else(lyCnt.lt(252), lambda w: w.set_var("fw.dp", 252 - lyCnt),
                                lambda w: w.set_var("fw.dp", 456 - lyCnt))),
                        w.set_var("fw.dc", fw_dp * (1 + dblSpd) if is_cgb else fw_dp),
                        w.if_(fw_dc.lt(4), lambda w: w.set_var("fw.dc", 4)),
                        w.call("tickHW", fw_dc),
                    ),
                    lambda w: (
                        w.set_var("fw.ov", 0),
                        w.if_else(fw_ly.lt(144),
                            lambda w2: w2.if_else(op_and(op_and(fw_ly.lt(fw_lc), fw_lc.lt(144)), op_and((floor_(fw_st / 64) % 2).eq(1), stat_ie)),
                                lambda w3: w3.set_var("fw.td", fw_lc),
                                lambda w3: (
                                    w3.set_var("fw.td", 144),
                                    w3.if_(op_or(
                                        op_and((floor_(fw_st / 64) % 2).eq(1), op_and(fw_ly.lt(fw_lc), fw_lc.lt(144))),
                                        op_or(
                                            op_and((floor_(fw_st / 8) % 2).eq(1), op_or(fw_ly.lt(143), lyCnt.lt(252))),
                                            op_and((floor_(fw_st / 32) % 2).eq(1), fw_ly.lt(143)),
                                        )),
                                        lambda w4: w4.set_var("fw.ov", 1)),
                                )),
                            lambda w2: w2.if_else(op_and(op_and(fw_ly.lt(fw_lc), fw_lc.le(153)), op_and((floor_(fw_st / 64) % 2).eq(1), stat_ie)),
                                lambda w3: w3.set_var("fw.td", fw_lc),
                                lambda w3: (
                                    w3.set_var("fw.td", 154),
                                    w3.if_(op_and((floor_(fw_st / 64) % 2).eq(1), op_and(fw_ly.lt(fw_lc), fw_lc.le(153))),
                                        lambda w4: w4.set_var("fw.ov", 1)),
                                ))),
                        w.if_(fw_ov.eq(1), lambda w2: (
                            w2.set_var("fw.if", eng.item("IO", 16)),
                            w2.if_((floor_(fw_if / 2) % 2).eq(0), lambda w3: w3.replace_item("IO", 16, fw_if + 2)),
                        )),
                        w.replace_item("IO", 0x45, fw_td - 1),
                        emit_adv_div_tima(w, (fw_td - fw_ly) * 456 - lyCnt - p4_expr),
                        w.set_var("lyCnt", 456 - p4_expr),
                        w.call("tickHW", 4),
                    )),
            ))
    pb.define_proc(eng, "fastWaitIRQ", def_fastWaitIRQ)

    # =========================================================================
    # 6. REGISTER, ALU, DAA & CB SHARED HELPERS (USED BY BOTH STATIC & FALLBACK!)
    # =========================================================================
    def def_getR8(w: BlockWriter):
        ri = eng.arg("ri")
        w.if_else(ri.lt(4),
            lambda w: w.if_else(ri.lt(2),
                lambda w: w.if_else(ri.eq(0), lambda w: w.set_var("retV", rB), lambda w: w.set_var("retV", rC)),
                lambda w: w.if_else(ri.eq(2), lambda w: w.set_var("retV", rD), lambda w: w.set_var("retV", rE))),
            lambda w: w.if_else(ri.lt(6),
                lambda w: w.if_else(ri.eq(4), lambda w: w.set_var("retV", rH), lambda w: w.set_var("retV", rL)),
                lambda w: w.if_else(ri.eq(6), lambda w: w.call("read8", rH * 256 + rL), lambda w: w.set_var("retV", rA))))
    pb.define_proc(eng, "getR8", def_getR8)

    def def_setR8(w: BlockWriter):
        ri, vl = eng.arg("ri"), eng.arg("vl")
        w.if_else(ri.lt(4),
            lambda w: w.if_else(ri.lt(2),
                lambda w: w.if_else(ri.eq(0), lambda w: w.set_var("rB", vl), lambda w: w.set_var("rC", vl)),
                lambda w: w.if_else(ri.eq(2), lambda w: w.set_var("rD", vl), lambda w: w.set_var("rE", vl))),
            lambda w: w.if_else(ri.lt(6),
                lambda w: w.if_else(ri.eq(4), lambda w: w.set_var("rH", vl), lambda w: w.set_var("rL", vl)),
                lambda w: w.if_else(ri.eq(6), lambda w: w.call("write8", rH * 256 + rL, vl), lambda w: w.set_var("rA", vl))))
    pb.define_proc(eng, "setR8", def_setR8)

    def def_doALU(w: BlockWriter):
        gr, vl = eng.arg("gr"), eng.arg("vl")
        r, c = L("al.r"), L("al.c")
        w.if_else(gr.lt(4),
            lambda w: w.if_else(gr.lt(2),
                # 0: ADD, 1: ADC
                lambda w: (
                    w.if_else(gr.eq(0), lambda w: w.set_var("al.c", 0), lambda w: w.set_var("al.c", fC)),
                    w.set_var("al.r", rA + vl + c),
                    w.if_else(((rA % 16) + (vl % 16) + c).gt(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                    w.if_else(r.gt(255), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                    w.set_var("rA", r % 256), w.set_var("fN", 0),
                    w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                ),
                # 2: SUB, 3: SBC
                lambda w: (
                    w.if_else(gr.eq(2), lambda w: w.set_var("al.c", 0), lambda w: w.set_var("al.c", fC)),
                    w.set_var("al.r", rA - vl - c),
                    w.if_else((rA % 16).lt((vl % 16) + c), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                    w.if_else(r.lt(0), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                    w.set_var("rA", (r + 512) % 256), w.set_var("fN", 1),
                    w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                )),
            lambda w: w.if_else(gr.lt(6),
                lambda w: w.if_else(gr.eq(4),
                    # 4: AND
                    lambda w: (
                        w.set_var("rA", b_and(rA, vl)), w.set_var("fN", 0), w.set_var("fH", 1), w.set_var("fC", 0),
                        w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                    ),
                    # 5: XOR
                    lambda w: (
                        w.set_var("rA", b_xor(rA, vl)), w.set_var("fN", 0), w.set_var("fH", 0), w.set_var("fC", 0),
                        w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                    )),
                lambda w: w.if_else(gr.eq(6),
                    # 6: OR
                    lambda w: (
                        w.set_var("rA", b_or(rA, vl)), w.set_var("fN", 0), w.set_var("fH", 0), w.set_var("fC", 0),
                        w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                    ),
                    # 7: CP
                    lambda w: (
                        w.set_var("al.r", rA - vl),
                        w.if_else((rA % 16).lt(vl % 16), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                        w.if_else(r.lt(0), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                        w.set_var("fN", 1),
                        w.if_else(r.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                    ))))
    pb.define_proc(eng, "doALU", def_doALU)

    def def_doDAA(w: BlockWriter):
        a = L("da.a")
        w.set_var("da.a", rA)
        w.if_else(fN.eq(0),
            lambda w: (
                w.if_(op_or(fC.eq(1), a.gt(153)), lambda w: (w.change_var("da.a", 96), w.set_var("fC", 1))),
                w.if_(op_or(fH.eq(1), (a % 16).gt(9)), lambda w: w.change_var("da.a", 6)),
            ),
            lambda w: (
                w.if_(fC.eq(1), lambda w: w.change_var("da.a", -96)),
                w.if_(fH.eq(1), lambda w: w.change_var("da.a", -6)),
            ))
        w.set_var("rA", (a + 512) % 256)
        w.set_var("fH", 0)
        w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
    pb.define_proc(eng, "doDAA", def_doDAA)

    def def_execCB(w: BlockWriter):
        cb = eng.arg("cb")
        r, grp, b, v, c, pw = [L(k) for k in ("cb.r", "cb.g", "cb.b", "cb.v", "cb.c", "cb.p")]
        w.set_var("cb.r", cb % 8)
        w.set_var("cb.g", floor_(cb / 64))
        w.set_var("cb.b", floor_(cb / 8) % 8)
        w.call("getR8", r); w.set_var("cb.v", retV)
        w.if_else(grp.eq(0),
            lambda w: (
                w.if_else(b.lt(4),
                    lambda w: w.if_else(b.lt(2),
                        lambda w: w.if_else(b.eq(0),
                            lambda w: (w.set_var("cb.c", floor_(v / 128)), w.set_var("cb.v", (v * 2) % 256 + c)),
                            lambda w: (w.set_var("cb.c", v % 2), w.set_var("cb.v", floor_(v / 2) + c * 128))),
                        lambda w: w.if_else(b.eq(2),
                            lambda w: (w.set_var("cb.c", floor_(v / 128)), w.set_var("cb.v", (v * 2) % 256 + fC)),
                            lambda w: (w.set_var("cb.c", v % 2), w.set_var("cb.v", floor_(v / 2) + fC * 128)))),
                    lambda w: w.if_else(b.lt(6),
                        lambda w: w.if_else(b.eq(4),
                            lambda w: (w.set_var("cb.c", floor_(v / 128)), w.set_var("cb.v", (v * 2) % 256)),
                            lambda w: (w.set_var("cb.c", v % 2), w.set_var("cb.v", floor_(v / 2) + floor_(v / 128) * 128))),
                        lambda w: w.if_else(b.eq(6),
                            lambda w: (w.set_var("cb.c", 0), w.set_var("cb.v", (v % 16) * 16 + floor_(v / 16))),
                            lambda w: (w.set_var("cb.c", v % 2), w.set_var("cb.v", floor_(v / 2)))))),
                w.call("setR8", r, v)
                , w.set_var("fC", c), w.set_var("fN", 0), w.set_var("fH", 0),
                w.if_else(v.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
            ),
            lambda w: (
                w.set_var("cb.p", eng.item("POW2", b + 1)),
                w.if_else(grp.eq(1),
                    # BIT b, r
                    lambda w: (
                        w.if_else((floor_(v / pw) % 2).eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                        w.set_var("fN", 0), w.set_var("fH", 1),
                    ),
                    lambda w: w.if_else(grp.eq(2),
                        # RES b, r
                        lambda w: w.if_((floor_(v / pw) % 2).eq(1), lambda w: w.call("setR8", r, v - pw)),
                        # SET b, r
                        lambda w: w.if_((floor_(v / pw) % 2).eq(0), lambda w: w.call("setR8", r, v + pw)))),
            ))
    pb.define_proc(eng, "execCB", def_execCB)

    def def_fbPreIO(w: BlockWriter):
        ln = eng.arg("ln")
        w.set_var("rPC", (rPC + 65536 - ln) % 65536)
        w.call("tickHW", fbCyc)
        w.set_var("fbCyc", 0)
        w.if_else(irqHit.eq(1),
            lambda w: (w.set_var("chkBB", 1), w.set_var("fb.dn", 1)),
            lambda w: w.set_var("rPC", (rPC + ln) % 65536))
    pb.define_proc(eng, "fbPreIO", def_fbPreIO)

    def _emit_pre_io_proc(pname: str, cyc_v: Expr, cyc_n: str):
        def def_fn(w: BlockWriter):
            pc_a, ac_a = eng.arg("pc"), eng.arg("ac")
            w.set_var("irqHit", 0)
            w.if_((cyc_v + ac_a).gt(0), lambda w: (
                w.set_var("rPC", pc_a),
                w.change_var(cyc_n, ac_a),
                w.call("tickHW", cyc_v),
                w.if_else(irqHit.eq(1),
                    lambda w: w.set_var(cyc_n, 0),
                    lambda w: w.set_var(cyc_n, Expr("lit", 0) - ac_a)),
            ))
        pb.define_proc(eng, pname, def_fn)

    def _emit_post_io_proc(pname: str, cyc_v: Expr, cyc_n: str):
        def def_fn(w: BlockWriter):
            pc_a, pcc_a = eng.arg("pc"), eng.arg("pc_c")
            w.set_var("irqHit", 0)
            w.set_var("rPC", pc_a)
            w.change_var(cyc_n, pcc_a)
            w.call("tickHW", cyc_v)
            w.if_else(irqHit.eq(1),
                lambda w: w.set_var(cyc_n, 0),
                lambda w: w.set_var(cyc_n, Expr("lit", 0) - pcc_a))
        pb.define_proc(eng, pname, def_fn)

    _emit_pre_io_proc("stPreIO", fbCyc, "fbCyc")
    _emit_post_io_proc("stPostIO", fbCyc, "fbCyc")
    _emit_pre_io_proc("slPreIO", L("sl.cy"), "sl.cy")
    _emit_post_io_proc("slPostIO", L("sl.cy"), "sl.cy")

    # =========================================================================
    # 7. TURBO 16-INSTR BATCHED FALLBACK SM83 INTERPRETER (BALANCED TREES + HAS_BB)
    # =========================================================================
    def def_execFallback(w: BlockWriter):
        op, t1, t2, r1, r2, cc, hl, ad, s8 = [
            L(k) for k in ("fb.op", "fb.t1", "fb.t2", "fb.r1", "fb.r2", "fb.cc", "fb.hl", "fb.ad", "fb.s8")
        ]
        fb_n, fb_dn, fb_lim, fb_mx = L("fb.n"), L("fb.dn"), L("fb.lim"), L("fb.mx")

        def fetch8(w, dst_name):
            # Direct ROM0 / ROMX / HRAM opcode fetch (skips 7-level read8 proc call 99.95% of the time!)
            w.if_else(rPC.lt(32768),
                lambda w: w.if_else(rPC.lt(16384),
                    lambda w: (emit_read_rom0_stmt(w, rPC, dst_name), w.change_var("rPC", 1)),
                    lambda w: (emit_read_romx_stmt(w, rPC, dst_name), w.change_var("rPC", 1))),
                lambda w: w.if_else(op_and(rPC.gt(65407), rPC.lt(65535)),
                    lambda w: (w.set_var(dst_name, eng.item("HRAM", rPC - 65407)), w.change_var("rPC", 1)),
                    lambda w: (
                        w.call("read8", rPC), w.set_var(dst_name, retV),
                        w.if_else(rPC.lt(65535), lambda w: w.change_var("rPC", 1), lambda w: w.set_var("rPC", 0)),
                    )))

        def fetch16(w, dst_name):
            fetch8(w, "fb.t1")
            fetch8(w, "fb.t2")
            w.set_var(dst_name, t1 + t2 * 256)

        def set_chk_bb(w):
            w.if_(rPC.lt(32768), lambda w: w.if_(op_or(rPC.lt(16384), eng.item("HAS_BB", romBankMod + 1).eq(1)), lambda w: (
                w.set_var("chkBB", 1),
                w.set_var("fb.dn", 1),
            )))

        def fb_tick(w, c_expr, flush: bool = False):
            halt_cond = op_or(irqHit.eq(1), hdmaRem.gt(0)) if is_cgb else irqHit.eq(1)
            if flush:
                w.call("tickHW", fbCyc + c_expr)
                w.set_var("fbCyc", 0)
                w.set_var("fb.lim", frameLim - cyc)
                w.if_(op_or(halt_cond, fb_lim.le(384)), lambda w: w.set_var("fb.dn", 1))
            else:
                w.change_var("fbCyc", c_expr)
                w.if_(fbCyc.gt(cycLim), lambda w: (
                    w.call("tickHW", fbCyc),
                    w.set_var("fbCyc", 0),
                    w.set_var("fb.lim", frameLim - cyc),
                    w.if_(op_or(halt_cond, fb_lim.le(384)), lambda w: w.set_var("fb.dn", 1)),
                ))
                if is_cgb:
                    w.if_(hdmaRem.gt(0), lambda w: w.set_var("fb.dn", 1))

        def eval_cc(w, cc_expr):
            w.if_else(cc_expr.lt(2),
                lambda w: w.if_else(cc_expr.eq(0), lambda w: w.set_var("fb.t2", 1 - fZ), lambda w: w.set_var("fb.t2", fZ)),
                lambda w: w.if_else(cc_expr.eq(2), lambda w: w.set_var("fb.t2", 1 - fC), lambda w: w.set_var("fb.t2", fC)))

        def fb_load_r(w, r_expr, dst_name):
            w.if_else(r_expr.lt(4),
                lambda w: w.if_else(r_expr.lt(2),
                    lambda w: w.if_else(r_expr.eq(0), lambda w: w.set_var(dst_name, rB), lambda w: w.set_var(dst_name, rC)),
                    lambda w: w.if_else(r_expr.eq(2), lambda w: w.set_var(dst_name, rD), lambda w: w.set_var(dst_name, rE))),
                lambda w: w.if_else(r_expr.lt(6),
                    lambda w: w.if_else(r_expr.eq(4), lambda w: w.set_var(dst_name, rH), lambda w: w.set_var(dst_name, rL)),
                    lambda w: w.if_else(r_expr.eq(6),
                        lambda w: (w.call("read8", rH * 256 + rL), w.set_var(dst_name, retV)),
                        lambda w: w.set_var(dst_name, rA))))

        def fb_store_r(w, r_expr, val_expr):
            w.if_else(r_expr.lt(4),
                lambda w: w.if_else(r_expr.lt(2),
                    lambda w: w.if_else(r_expr.eq(0), lambda w: w.set_var("rB", val_expr), lambda w: w.set_var("rC", val_expr)),
                    lambda w: w.if_else(r_expr.eq(2), lambda w: w.set_var("rD", val_expr), lambda w: w.set_var("rE", val_expr))),
                lambda w: w.if_else(r_expr.lt(6),
                    lambda w: w.if_else(r_expr.eq(4), lambda w: w.set_var("rH", val_expr), lambda w: w.set_var("rL", val_expr)),
                    lambda w: w.if_else(r_expr.eq(6),
                        lambda w: w.call("write8", rH * 256 + rL, val_expr),
                        lambda w: w.set_var("rA", val_expr))))

        def fb_alu(w, gr_expr, val_expr):
            w.if_else(gr_expr.lt(4),
                lambda w: w.if_else(gr_expr.lt(2),
                    lambda w: w.if_else(gr_expr.eq(0),
                        lambda w: (
                            w.set_var("fb.ad", rA + val_expr),
                            w.if_else(((rA % 16) + (val_expr % 16)).gt(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                            w.if_else(ad.gt(255), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                            w.set_var("rA", ad % 256), w.set_var("fN", 0),
                            w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                        ),
                        lambda w: (
                            w.set_var("fb.ad", rA + val_expr + fC),
                            w.if_else(((rA % 16) + (val_expr % 16) + fC).gt(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                            w.if_else(ad.gt(255), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                            w.set_var("rA", ad % 256), w.set_var("fN", 0),
                            w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                        )),
                    lambda w: w.if_else(gr_expr.eq(2),
                        lambda w: (
                            w.set_var("fb.ad", rA - val_expr),
                            w.if_else((rA % 16).lt(val_expr % 16), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                            w.if_else(ad.lt(0), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                            w.set_var("rA", (ad + 256) % 256), w.set_var("fN", 1),
                            w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                        ),
                        lambda w: (
                            w.set_var("fb.ad", rA - val_expr - fC),
                            w.if_else((rA % 16).lt((val_expr % 16) + fC), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                            w.if_else(ad.lt(0), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                            w.set_var("rA", (ad + 512) % 256), w.set_var("fN", 1),
                            w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                        ))),
                lambda w: w.if_else(gr_expr.lt(6),
                    lambda w: w.if_else(gr_expr.eq(4),
                        lambda w: (
                            w.set_var("rA", b_and(rA, val_expr)), w.set_var("fN", 0), w.set_var("fH", 1), w.set_var("fC", 0),
                            w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                        ),
                        lambda w: (
                            w.set_var("rA", b_xor(rA, val_expr)), w.set_var("fN", 0), w.set_var("fH", 0), w.set_var("fC", 0),
                            w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                        )),
                    lambda w: w.if_else(gr_expr.eq(6),
                        lambda w: (
                            w.set_var("rA", b_or(rA, val_expr)), w.set_var("fN", 0), w.set_var("fH", 0), w.set_var("fC", 0),
                            w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                        ),
                        lambda w: (
                            w.set_var("fb.ad", rA - val_expr),
                            w.if_else((rA % 16).lt(val_expr % 16), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                            w.if_else(ad.lt(0), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                            w.set_var("fN", 1),
                            w.if_else(ad.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                        ))))

        w.set_var("irqHit", 0); w.set_var("fb.n", 0); w.set_var("fb.dn", 0); w.set_var("fb.lim", frameLim - cyc)
        w.if_else((fb_lim - fbCyc).gt(768),
            lambda w: w.set_var("fb.mx", 32),
            lambda w: w.if_else((fb_lim - fbCyc).gt(384), lambda w: w.set_var("fb.mx", 16), lambda w: w.set_var("fb.mx", 1)))
        w.repeat_until(fb_dn.eq(1), lambda w: (
            w.change_var("fb.n", 1),
            fetch8(w, "fb.op"),

            # Split 256 opcodes cleanly into 4 quarters with lazy r1/r2 decoding!
            w.if_else(op.lt(128),
                lambda w: w.if_else(op.lt(64),
                    # QUARTER 0: 0x00..0x3F
                    lambda w: (
                        w.set_var("fb.r2", op % 8),
                        w.if_else(r2.lt(4),
                            lambda w: w.if_else(r2.eq(0),
                                # 0x00 NOP, 0x08 LD (a16),SP, 0x10 STOP, 0x18 JR | 0x20/28/30/38 JR cc
                                lambda w: w.if_else(op.lt(32),
                                    lambda w: w.if_else(op.eq(0), lambda w: fb_tick(w, 4),
                                        lambda w: w.if_else(op.eq(24), lambda w: (
                                            fetch8(w, "fb.s8"), w.if_(s8.ge(128), lambda w: w.change_var("fb.s8", -256)),
                                            w.set_var("rPC", (rPC + s8 + 65536) % 65536), set_chk_bb(w), fb_tick(w, 12),
                                        ),
                                        lambda w: w.if_else(op.eq(8), lambda w: (
                                            fetch16(w, "fb.ad"),
                                            w.if_(op_and(ad.ge(65279), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 3)),
                                            w.if_(irqHit.eq(0), lambda w: (
                                                w.call("write8", ad, rSP % 256), w.call("write8", (ad + 1) % 65536, floor_(rSP / 256)),
                                                fb_tick(w, 20),
                                            )),
                                        ),
                                        lambda w: (
                                            w.set_var("irqHit", 0),
                                            w.if_(fbCyc.gt(0), lambda w: (
                                                w.set_var("rPC", (rPC + 65535) % 65536),
                                                w.call("tickHW", fbCyc),
                                                w.set_var("fbCyc", 0),
                                                w.if_(irqHit.eq(0), lambda w: w.set_var("rPC", (rPC + 1) % 65536)),
                                            )),
                                            w.if_else(irqHit.eq(1),
                                                lambda w: (w.set_var("chkBB", 1), w.set_var("fb.dn", 1)),
                                                lambda w: (
                                                    w.if_else(rPC.lt(65535), lambda w: w.change_var("rPC", 1), lambda w: w.set_var("rPC", 0)),
                                                    set_chk_bb(w),
                                                    *(
                                                        [w.if_((eng.item("IO", 0x4E) % 2).eq(1), lambda w: (
                                                            w.set_var("dblSpd", 1 - dblSpd),
                                                            w.replace_item("IO", 0x4E, dblSpd * 128),
                                                            w.call("syncCycLim"),
                                                        ))]
                                                        if is_cgb else []
                                                    ),
                                                    fb_tick(w, 4, flush=True),
                                                )),
                                        )))),
                                    lambda w: (
                                        fetch8(w, "fb.s8"),
                                        w.if_else(op.eq(32),
                                            lambda w: w.if_else(fZ.eq(0),
                                                lambda w: (w.if_(s8.gt(127), lambda w: w.change_var("fb.s8", -256)), w.set_var("rPC", (rPC + s8 + 65536) % 65536), set_chk_bb(w), fb_tick(w, 12)),
                                                lambda w: fb_tick(w, 8)),
                                            lambda w: w.if_else(op.eq(40),
                                                lambda w: w.if_else(fZ.eq(1),
                                                    lambda w: (w.if_(s8.gt(127), lambda w: w.change_var("fb.s8", -256)), w.set_var("rPC", (rPC + s8 + 65536) % 65536), set_chk_bb(w), fb_tick(w, 12)),
                                                    lambda w: fb_tick(w, 8)),
                                                lambda w: w.if_else(op.eq(48),
                                                    lambda w: w.if_else(fC.eq(0),
                                                        lambda w: (w.if_(s8.gt(127), lambda w: w.change_var("fb.s8", -256)), w.set_var("rPC", (rPC + s8 + 65536) % 65536), set_chk_bb(w), fb_tick(w, 12)),
                                                        lambda w: fb_tick(w, 8)),
                                                    lambda w: w.if_else(fC.eq(1),
                                                        lambda w: (w.if_(s8.gt(127), lambda w: w.change_var("fb.s8", -256)), w.set_var("rPC", (rPC + s8 + 65536) % 65536), set_chk_bb(w), fb_tick(w, 12)),
                                                        lambda w: fb_tick(w, 8))))),
                                    )),
                                lambda w: (
                                    w.set_var("fb.r1", floor_(op / 8) % 8),
                                    w.if_else(r2.eq(1),
                                        # LD rr, d16 (even r1) | ADD HL, rr (odd r1)
                                        lambda w: w.if_else((r1 % 2).eq(0),
                                            lambda w: (
                                                fetch16(w, "fb.ad"),
                                                w.if_else(op.lt(32),
                                                    lambda w: w.if_else(op.eq(1),
                                                        lambda w: (w.set_var("rB", floor_(ad / 256)), w.set_var("rC", ad % 256)),
                                                        lambda w: (w.set_var("rD", floor_(ad / 256)), w.set_var("rE", ad % 256))),
                                                    lambda w: w.if_else(op.eq(33),
                                                        lambda w: (w.set_var("rH", floor_(ad / 256)), w.set_var("rL", ad % 256)),
                                                        lambda w: w.set_var("rSP", ad))),
                                                fb_tick(w, 12),
                                            ),
                                            lambda w: (
                                                w.set_var("fb.hl", rH * 256 + rL),
                                                w.if_else(op.lt(32),
                                                    lambda w: w.if_else(op.eq(9), lambda w: w.set_var("fb.ad", rB * 256 + rC), lambda w: w.set_var("fb.ad", rD * 256 + rE)),
                                                    lambda w: w.if_else(op.eq(41), lambda w: w.set_var("fb.ad", hl), lambda w: w.set_var("fb.ad", rSP))),
                                                w.set_var("fb.t1", hl + ad),
                                                w.if_else(((hl % 4096) + (ad % 4096)).gt(4095), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                                                w.if_else(t1.gt(65535), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                                                w.set_var("fN", 0), w.set_var("fb.t1", t1 % 65536),
                                                w.set_var("rH", floor_(t1 / 256)), w.set_var("rL", t1 % 256),
                                                fb_tick(w, 8),
                                            )),
                                        lambda w: w.if_else(r2.eq(2),
                                            # LD (BC/DE/HL+/HL-), A and LD A, (BC/DE/HL+/HL-) — balanced 3-level tree on r1!
                                            lambda w: (
                                                w.if_else(r1.lt(4),
                                                    lambda w: w.if_else(r1.lt(2),
                                                        lambda w: w.if_else(r1.eq(0),
                                                            lambda w: (
                                                                w.if_(op_and(rB.eq(255), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 1)),
                                                                w.if_(irqHit.eq(0), lambda w: w.call("write8", rB * 256 + rC, rA)),
                                                            ),
                                                            lambda w: (
                                                                w.if_(op_and(rB.eq(255), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 1)),
                                                                w.if_(irqHit.eq(0), lambda w: (w.call("read8", rB * 256 + rC), w.set_var("rA", retV))),
                                                            )),
                                                        lambda w: w.if_else(r1.eq(2),
                                                            lambda w: (
                                                                w.if_(op_and(rD.eq(255), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 1)),
                                                                w.if_(irqHit.eq(0), lambda w: w.call("write8", rD * 256 + rE, rA)),
                                                            ),
                                                            lambda w: (
                                                                w.if_(op_and(rD.eq(255), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 1)),
                                                                w.if_(irqHit.eq(0), lambda w: (w.call("read8", rD * 256 + rE), w.set_var("rA", retV))),
                                                            ))),
                                                    lambda w: w.if_else(r1.lt(6),
                                                        lambda w: w.if_else(r1.eq(4),
                                                            lambda w: w.if_else(op_and(rH.gt(191), rH.lt(208)),
                                                                lambda w: (
                                                                    w.replace_item("WRAM", rH * 256 + rL - 49151, rA),
                                                                    w.if_else(rL.eq(255), lambda w: (w.set_var("rL", 0), w.set_var("rH", (rH + 1) % 256)), lambda w: w.change_var("rL", 1)),
                                                                ),
                                                                lambda w: (
                                                                    w.if_(op_and(rH.eq(255), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 1)),
                                                                    w.if_(irqHit.eq(0), lambda w: (
                                                                        w.call("write8", rH * 256 + rL, rA),
                                                                        w.if_else(rL.eq(255), lambda w: (w.set_var("rL", 0), w.set_var("rH", (rH + 1) % 256)), lambda w: w.change_var("rL", 1)),
                                                                    )),
                                                                )),
                                                            lambda w: w.if_else(op_and(rH.gt(191), rH.lt(208)),
                                                                lambda w: (
                                                                    w.set_var("rA", eng.item("WRAM", rH * 256 + rL - 49151)),
                                                                    w.if_else(rL.eq(255), lambda w: (w.set_var("rL", 0), w.set_var("rH", (rH + 1) % 256)), lambda w: w.change_var("rL", 1)),
                                                                ),
                                                                lambda w: (
                                                                    w.if_(op_and(rH.eq(255), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 1)),
                                                                    w.if_(irqHit.eq(0), lambda w: (
                                                                        w.call("read8", rH * 256 + rL), w.set_var("rA", retV),
                                                                        w.if_else(rL.eq(255), lambda w: (w.set_var("rL", 0), w.set_var("rH", (rH + 1) % 256)), lambda w: w.change_var("rL", 1)),
                                                                    )),
                                                                ))),
                                                        lambda w: w.if_else(r1.eq(6),
                                                            lambda w: w.if_else(op_and(rH.gt(191), rH.lt(208)),
                                                                lambda w: (
                                                                    w.replace_item("WRAM", rH * 256 + rL - 49151, rA),
                                                                    w.if_else(rL.eq(0), lambda w: (w.set_var("rL", 255), w.set_var("rH", (rH + 255) % 256)), lambda w: w.change_var("rL", -1)),
                                                                ),
                                                                lambda w: (
                                                                    w.if_(op_and(rH.eq(255), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 1)),
                                                                    w.if_(irqHit.eq(0), lambda w: (
                                                                        w.call("write8", rH * 256 + rL, rA),
                                                                        w.if_else(rL.eq(0), lambda w: (w.set_var("rL", 255), w.set_var("rH", (rH + 255) % 256)), lambda w: w.change_var("rL", -1)),
                                                                    )),
                                                                )),
                                                            lambda w: w.if_else(op_and(rH.gt(191), rH.lt(208)),
                                                                lambda w: (
                                                                    w.set_var("rA", eng.item("WRAM", rH * 256 + rL - 49151)),
                                                                    w.if_else(rL.eq(0), lambda w: (w.set_var("rL", 255), w.set_var("rH", (rH + 255) % 256)), lambda w: w.change_var("rL", -1)),
                                                                ),
                                                                lambda w: (
                                                                    w.if_(op_and(rH.eq(255), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 1)),
                                                                    w.if_(irqHit.eq(0), lambda w: (
                                                                        w.call("read8", rH * 256 + rL), w.set_var("rA", retV),
                                                                        w.if_else(rL.eq(0), lambda w: (w.set_var("rL", 255), w.set_var("rH", (rH + 255) % 256)), lambda w: w.change_var("rL", -1)),
                                                                    )),
                                                                ))))),
                                                w.if_(irqHit.eq(0), lambda w: fb_tick(w, 8)),
                                            ),
                                            # INC rr (even r1) | DEC rr (odd r1)
                                            lambda w: (
                                                w.if_else((r1 % 2).eq(0), lambda w: w.set_var("fb.s8", 1), lambda w: w.set_var("fb.s8", 65535)),
                                                w.if_else(op.lt(32),
                                                    lambda w: w.if_else(op.lt(16),
                                                        lambda w: (w.set_var("fb.hl", (rB * 256 + rC + s8) % 65536), w.set_var("rB", floor_(hl / 256)), w.set_var("rC", hl % 256)),
                                                        lambda w: (w.set_var("fb.hl", (rD * 256 + rE + s8) % 65536), w.set_var("rD", floor_(hl / 256)), w.set_var("rE", hl % 256))),
                                                    lambda w: w.if_else(op.lt(48),
                                                        lambda w: (w.set_var("fb.hl", (rH * 256 + rL + s8) % 65536), w.set_var("rH", floor_(hl / 256)), w.set_var("rL", hl % 256)),
                                                        lambda w: w.set_var("rSP", (rSP + s8) % 65536))),
                                                fb_tick(w, 8),
                                            ))))),
                            # r2 in 4..7 (balanced!): INC r8, DEC r8, LD r8,d8, RLCA/RRCA/RLA/RRA/DAA/CPL/SCF/CCF
                            lambda w: w.if_else(r2.lt(6),
                                lambda w: w.if_else(r2.eq(4),
                                    lambda w: w.if_else(op.eq(60),
                                        lambda w: (
                                            w.if_else((rA % 16).eq(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                                            w.set_var("rA", (rA + 1) % 256),
                                            w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)), w.set_var("fN", 0),
                                            fb_tick(w, 4),
                                        ),
                                        lambda w: (
                                            w.set_var("fb.r1", floor_(op / 8) % 8),
                                            w.if_(op_and(r1.eq(6), op_and(rH.eq(255), fbCyc.gt(0))), lambda w: w.call("fbPreIO", 1)),
                                            w.if_(irqHit.eq(0), lambda w: (
                                                fb_load_r(w, r1, "fb.t1"),
                                                w.if_else((t1 % 16).eq(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                                                w.set_var("fb.t2", (t1 + 1) % 256), fb_store_r(w, r1, t2),
                                                w.if_else(t2.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)), w.set_var("fN", 0),
                                                w.if_else(r1.eq(6), lambda w: fb_tick(w, 12), lambda w: fb_tick(w, 4)),
                                            )),
                                        )),
                                    lambda w: w.if_else(op.eq(61),
                                        lambda w: (
                                            w.if_else((rA % 16).eq(0), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                                            w.set_var("rA", (rA + 255) % 256),
                                            w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)), w.set_var("fN", 1),
                                            fb_tick(w, 4),
                                        ),
                                        lambda w: (
                                            w.set_var("fb.r1", floor_(op / 8) % 8),
                                            w.if_(op_and(r1.eq(6), op_and(rH.eq(255), fbCyc.gt(0))), lambda w: w.call("fbPreIO", 1)),
                                            w.if_(irqHit.eq(0), lambda w: (
                                                fb_load_r(w, r1, "fb.t1"),
                                                w.if_else((t1 % 16).eq(0), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                                                w.set_var("fb.t2", (t1 + 255) % 256), fb_store_r(w, r1, t2),
                                                w.if_else(t2.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)), w.set_var("fN", 1),
                                                w.if_else(r1.eq(6), lambda w: fb_tick(w, 12), lambda w: fb_tick(w, 4)),
                                            )),
                                        ))),
                                lambda w: w.if_else(r2.eq(6),
                                    lambda w: (
                                        fetch8(w, "fb.t1"),
                                        w.if_else(op.eq(62),
                                            lambda w: (w.set_var("rA", t1), fb_tick(w, 8)),
                                            lambda w: (
                                                w.set_var("fb.r1", floor_(op / 8) % 8),
                                                w.if_(op_and(r1.eq(6), op_and(rH.eq(255), fbCyc.gt(0))), lambda w: w.call("fbPreIO", 2)),
                                                w.if_(irqHit.eq(0), lambda w: (
                                                    fb_store_r(w, r1, t1),
                                                    w.if_else(r1.eq(6), lambda w: fb_tick(w, 12), lambda w: fb_tick(w, 8)),
                                                )),
                                            )),
                                    ),
                                    lambda w: (
                                        w.set_var("fb.r1", floor_(op / 8) % 8),
                                        w.if_else(r1.lt(4),
                                            lambda w: w.if_else(r1.lt(2),
                                                lambda w: w.if_else(r1.eq(0),
                                                    lambda w: (w.set_var("fC", floor_(rA / 128)), w.set_var("rA", (rA * 2) % 256 + fC), w.set_var("fZ", 0), w.set_var("fN", 0), w.set_var("fH", 0)),
                                                    lambda w: (w.set_var("fC", rA % 2), w.set_var("rA", floor_(rA / 2) + fC * 128), w.set_var("fZ", 0), w.set_var("fN", 0), w.set_var("fH", 0))),
                                                lambda w: w.if_else(r1.eq(2),
                                                    lambda w: (w.set_var("fb.t1", floor_(rA / 128)), w.set_var("rA", (rA * 2) % 256 + fC), w.set_var("fC", t1), w.set_var("fZ", 0), w.set_var("fN", 0), w.set_var("fH", 0)),
                                                    lambda w: (w.set_var("fb.t1", rA % 2), w.set_var("rA", floor_(rA / 2) + fC * 128), w.set_var("fC", t1), w.set_var("fZ", 0), w.set_var("fN", 0), w.set_var("fH", 0)))),
                                            lambda w: w.if_else(r1.lt(6),
                                                lambda w: w.if_else(r1.eq(4),
                                                    lambda w: w.call("doDAA"),
                                                    lambda w: (w.set_var("rA", 255 - rA), w.set_var("fN", 1), w.set_var("fH", 1))),
                                                lambda w: w.if_else(r1.eq(6),
                                                    lambda w: (w.set_var("fN", 0), w.set_var("fH", 0), w.set_var("fC", 1)),
                                                    lambda w: (w.set_var("fN", 0), w.set_var("fH", 0), w.set_var("fC", 1 - fC))))),
                                        fb_tick(w, 4),
                                    ))))),
                    # QUARTER 1: 0x40..0x7F (LD r, r' and 0x76 HALT!)
                    lambda w: w.if_else(op.eq(118),
                        lambda w: (w.set_var("halted", 1), w.set_var("chkBB", 1), w.set_var("fb.dn", 1), fb_tick(w, 4, flush=True)),
                        lambda w: (
                            w.set_var("fb.r1", floor_(op / 8) % 8),
                            w.set_var("fb.r2", op % 8),
                            w.if_(op_and(op_or(r1.eq(6), r2.eq(6)), op_and(rH.eq(255), fbCyc.gt(0))), lambda w: w.call("fbPreIO", 1)),
                            w.if_(irqHit.eq(0), lambda w: (
                                w.if_else(r2.eq(7), lambda w: w.set_var("fb.t1", rA), lambda w: fb_load_r(w, r2, "fb.t1")),
                                w.if_else(r1.eq(7), lambda w: w.set_var("rA", t1), lambda w: fb_store_r(w, r1, t1)),
                                w.if_else(op_or(r1.eq(6), r2.eq(6)), lambda w: fb_tick(w, 8), lambda w: fb_tick(w, 4)),
                            )),
                        ))),
                lambda w: w.if_else(op.lt(192),
                    # QUARTER 2: 0x80..0xBF (ALU A, r8!)
                    lambda w: (
                        w.set_var("fb.r1", floor_(op / 8) % 8),
                        w.set_var("fb.r2", op % 8),
                        w.if_(op_and(r2.eq(6), op_and(rH.eq(255), fbCyc.gt(0))), lambda w: w.call("fbPreIO", 1)),
                        w.if_(irqHit.eq(0), lambda w: (
                            w.if_else(r2.eq(7), lambda w: w.set_var("fb.t1", rA), lambda w: fb_load_r(w, r2, "fb.t1")),
                            fb_alu(w, r1, t1),
                            w.if_else(r2.eq(6), lambda w: fb_tick(w, 8), lambda w: fb_tick(w, 4)),
                        )),
                    ),
                    # QUARTER 3: 0xC0..0xFF (Control flow, Stack, CB, LDH, SP math!)
                    lambda w: w.if_else(op.lt(224),
                        # 0xC0..0xDF
                        lambda w: w.if_else(op.eq(201),
                            lambda w: (w.call("pop2"), w.set_var("rPC", retLo + retHi * 256), set_chk_bb(w), fb_tick(w, 16)),
                            lambda w: (
                                w.set_var("fb.r2", op % 8),
                                w.if_else(r2.lt(4),
                                    lambda w: w.if_else(r2.lt(2),
                                        lambda w: w.if_else(r2.eq(0),
                                            lambda w: (
                                                w.set_var("fb.r1", floor_(op / 8) % 8),
                                                eval_cc(w, r1),
                                                w.if_else(t2.eq(1), lambda w: (w.call("pop2"), w.set_var("rPC", retLo + retHi * 256), set_chk_bb(w), fb_tick(w, 20)), lambda w: fb_tick(w, 8)),
                                            ),
                                            lambda w: (
                                                w.set_var("fb.r1", floor_(op / 8) % 8),
                                                w.if_else((r1 % 2).eq(0),
                                                    lambda w: (
                                                        w.call("pop2"),
                                                        w.if_else(op.eq(193),
                                                            lambda w: (w.set_var("rB", retHi), w.set_var("rC", retLo)),
                                                            lambda w: w.if_else(op.eq(209),
                                                                lambda w: (w.set_var("rD", retHi), w.set_var("rE", retLo)),
                                                                lambda w: (w.set_var("rH", retHi), w.set_var("rL", retLo)))),
                                                        fb_tick(w, 12),
                                                    ),
                                                    lambda w: (
                                                        w.call("pop2"), w.set_var("rPC", retLo + retHi * 256), set_chk_bb(w),
                                                        w.set_var("ime", 1), fb_tick(w, 16, flush=True),
                                                    )),
                                            )),
                                        lambda w: w.if_else(r2.eq(2),
                                            lambda w: (
                                                w.set_var("fb.r1", floor_(op / 8) % 8),
                                                fetch16(w, "fb.ad"), eval_cc(w, r1),
                                                w.if_else(t2.eq(1), lambda w: (w.set_var("rPC", ad), set_chk_bb(w), fb_tick(w, 16)), lambda w: fb_tick(w, 12)),
                                            ),
                                            lambda w: w.if_else(op.eq(203),
                                                lambda w: (
                                                    fetch8(w, "fb.t1"),
                                                    w.if_(op_and((t1 % 8).eq(6), op_and(rH.eq(255), fbCyc.gt(0))), lambda w: w.call("fbPreIO", 2)),
                                                    w.if_(irqHit.eq(0), lambda w: (
                                                        w.call("execCB", t1),
                                                        w.if_else((t1 % 8).eq(6),
                                                            lambda w: w.if_else(floor_(t1 / 64).eq(1), lambda w: fb_tick(w, 12), lambda w: fb_tick(w, 16)),
                                                            lambda w: fb_tick(w, 8)),
                                                    )),
                                                ),
                                                lambda w: (fetch16(w, "fb.ad"), w.set_var("rPC", ad), set_chk_bb(w), fb_tick(w, 16))))),
                                    lambda w: w.if_else(r2.lt(6),
                                        lambda w: w.if_else(r2.eq(4),
                                            lambda w: (
                                                w.set_var("fb.r1", floor_(op / 8) % 8),
                                                fetch16(w, "fb.ad"), eval_cc(w, r1),
                                                w.if_else(t2.eq(1), lambda w: (w.call("push2", floor_(rPC / 256), rPC % 256), w.set_var("rPC", ad), set_chk_bb(w), fb_tick(w, 24)), lambda w: fb_tick(w, 12)),
                                            ),
                                            lambda w: w.if_else(op.eq(205),
                                                lambda w: (fetch16(w, "fb.ad"), w.call("push2", floor_(rPC / 256), rPC % 256), w.set_var("rPC", ad), set_chk_bb(w), fb_tick(w, 24)),
                                                lambda w: (
                                                    w.if_else(op.eq(197),
                                                        lambda w: w.call("push2", rB, rC),
                                                        lambda w: w.call("push2", rD, rE)),
                                                    fb_tick(w, 16),
                                                ))),
                                        lambda w: (
                                            w.set_var("fb.r1", floor_(op / 8) % 8),
                                            w.if_else(r2.eq(6),
                                                lambda w: (fetch8(w, "fb.t1"), fb_alu(w, r1, t1), fb_tick(w, 8)),
                                                lambda w: (w.call("push2", floor_(rPC / 256), rPC % 256), w.set_var("rPC", r1 * 8), set_chk_bb(w), fb_tick(w, 16))),
                                        ))),
                            )),
                        # 0xE0..0xFF: balanced binary tree on op (with r2==6/7 ALU/RST)!
                        lambda w: w.if_else((op % 8).ge(6),
                            lambda w: (
                                w.set_var("fb.r1", floor_(op / 8) % 8),
                                w.if_else((op % 8).eq(6),
                                    lambda w: (fetch8(w, "fb.t1"), fb_alu(w, r1, t1), fb_tick(w, 8)),
                                    lambda w: (w.call("push2", floor_(rPC / 256), rPC % 256), w.set_var("rPC", r1 * 8), set_chk_bb(w), fb_tick(w, 16))),
                            ),
                            lambda w: w.if_else(op.lt(240),
                                # 0xE0..0xEF: 224,225,226,229,232,233,234
                                lambda w: w.if_else(op.lt(229),
                                    lambda w: w.if_else(op.eq(224),
                                        lambda w: (
                                            fetch8(w, "fb.t1"),
                                            w.if_else(op_and(t1.gt(127), t1.lt(255)),
                                                lambda w: w.replace_item("HRAM", t1 - 127, rA),
                                                lambda w: (
                                                    w.if_(op_and(fbCyc.gt(0), t1.ne(70)), lambda w: w.call("fbPreIO", 2)),
                                                    w.if_(irqHit.eq(0), lambda w: w.call("write8", 65280 + t1, rA)),
                                                )),
                                            w.if_(irqHit.eq(0), lambda w: fb_tick(w, 12)),
                                        ),
                                        lambda w: w.if_else(op.eq(225),
                                            lambda w: (w.call("pop2"), w.set_var("rH", retHi), w.set_var("rL", retLo), fb_tick(w, 12)),
                                            lambda w: (
                                                w.if_(op_and(op_or(rC.lt(128), rC.eq(255)), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 1)),
                                                w.if_(irqHit.eq(0), lambda w: (w.call("write8", 65280 + rC, rA), fb_tick(w, 8))),
                                            ))),
                                    lambda w: w.if_else(op.lt(233),
                                        lambda w: w.if_else(op.eq(229),
                                            lambda w: (w.call("push2", rH, rL), fb_tick(w, 16)),
                                            lambda w: (
                                                fetch8(w, "fb.t1"),
                                                w.if_else(((rSP % 16) + (t1 % 16)).gt(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                                                w.if_else(((rSP % 256) + t1).gt(255), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                                                w.set_var("fZ", 0), w.set_var("fN", 0),
                                                w.set_var("fb.s8", t1), w.if_(s8.ge(128), lambda w: w.change_var("fb.s8", -256)),
                                                w.set_var("rSP", (rSP + s8 + 65536) % 65536), fb_tick(w, 16),
                                            )),
                                        lambda w: w.if_else(op.eq(233),
                                            lambda w: (w.set_var("rPC", rH * 256 + rL), set_chk_bb(w), fb_tick(w, 4)),
                                            lambda w: (
                                                fetch16(w, "fb.ad"),
                                                w.if_(op_and(ad.ge(65280), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 3)),
                                                w.if_(irqHit.eq(0), lambda w: (w.call("write8", ad, rA), fb_tick(w, 16))),
                                            )))),
                                # 0xF0..0xFF: 240,241,242,243,245,248,249,250,251
                                lambda w: w.if_else(op.lt(245),
                                    lambda w: w.if_else(op.lt(242),
                                        lambda w: w.if_else(op.eq(240),
                                            lambda w: (
                                                fetch8(w, "fb.t1"),
                                                w.if_else(op_and(t1.gt(127), t1.lt(255)),
                                                    lambda w: w.set_var("rA", eng.item("HRAM", t1 - 127)),
                                                    lambda w: (
                                                        w.if_(fbCyc.gt(0), lambda w: w.call("fbPreIO", 2)),
                                                        w.if_(irqHit.eq(0), lambda w: (w.call("read8", 65280 + t1), w.set_var("rA", retV))),
                                                    )),
                                                w.if_(irqHit.eq(0), lambda w: fb_tick(w, 12)),
                                            ),
                                            lambda w: (
                                                w.call("pop2"), w.set_var("rA", retHi),
                                                w.set_var("fZ", floor_(retLo / 128) % 2), w.set_var("fN", floor_(retLo / 64) % 2),
                                                w.set_var("fH", floor_(retLo / 32) % 2), w.set_var("fC", floor_(retLo / 16) % 2),
                                                fb_tick(w, 12),
                                            )),
                                        lambda w: w.if_else(op.eq(242),
                                            lambda w: (
                                                w.if_(op_and(op_or(rC.lt(128), rC.eq(255)), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 1)),
                                                w.if_(irqHit.eq(0), lambda w: (w.call("read8", 65280 + rC), w.set_var("rA", retV), fb_tick(w, 8))),
                                            ),
                                            lambda w: (
                                                w.if_(fbCyc.gt(0), lambda w: w.call("fbPreIO", 1)),
                                                w.if_(irqHit.eq(0), lambda w: (
                                                    w.set_var("ime", 0), w.set_var("imeDly", 0), w.call("syncCycLim"), fb_tick(w, 4, flush=True),
                                                )),
                                            ))),
                                    lambda w: w.if_else(op.lt(249),
                                        lambda w: w.if_else(op.eq(245),
                                            lambda w: (w.call("push2", rA, fZ * 128 + fN * 64 + fH * 32 + fC * 16), fb_tick(w, 16)),
                                            lambda w: (
                                                fetch8(w, "fb.t1"),
                                                w.if_else(((rSP % 16) + (t1 % 16)).gt(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0)),
                                                w.if_else(((rSP % 256) + t1).gt(255), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                                                w.set_var("fZ", 0), w.set_var("fN", 0),
                                                w.set_var("fb.s8", t1), w.if_(s8.ge(128), lambda w: w.change_var("fb.s8", -256)),
                                                w.set_var("fb.hl", (rSP + s8 + 65536) % 65536),
                                                w.set_var("rH", floor_(hl / 256)), w.set_var("rL", hl % 256), fb_tick(w, 12),
                                            )),
                                        lambda w: w.if_else(op.eq(249),
                                            lambda w: (w.set_var("rSP", rH * 256 + rL), fb_tick(w, 8)),
                                            lambda w: w.if_else(op.eq(250),
                                                lambda w: (
                                                    fetch16(w, "fb.ad"),
                                                    w.if_(op_and(ad.ge(65280), fbCyc.gt(0)), lambda w: w.call("fbPreIO", 3)),
                                                    w.if_(irqHit.eq(0), lambda w: (w.call("read8", ad), w.set_var("rA", retV), fb_tick(w, 16))),
                                                ),
                                                lambda w: (w.if_(imeDly.eq(0), lambda w: w.set_var("imeDly", 2)), w.set_var("cycLim", 0), set_chk_bb(w), fb_tick(w, 4, flush=True))))))))))),
            w.if_(fb_n.eq(fb_mx), lambda w: w.set_var("fb.dn", 1)),
        ))
    pb.define_proc(eng, "execFallback", def_execFallback)

    # =========================================================================
    # 8. TRUE STATIC SM83 BASIC-BLOCK COMPILER (DEAD-FLAG ELIM + SELF-LOOP!)
    # =========================================================================
    REG_VARS = {0: ("rB", rB), 1: ("rC", rC), 2: ("rD", rD), 3: ("rE", rE), 4: ("rH", rH), 5: ("rL", rL), 7: ("rA", rA)}
    st1 = L("st.1"); st2 = L("st.2")

    def cc_expr(cc: int) -> Expr:
        if cc == 0: return fZ.eq(0)
        if cc == 1: return fZ.eq(1)
        if cc == 2: return fC.eq(0)
        return fC.eq(1)

    def emit_r8_load(w: BlockWriter, ri: int) -> Expr:
        if ri == 6:
            w.call("read8", rH * 256 + rL)
            return retV
        return REG_VARS[ri][1]

    def emit_r8_store(w: BlockWriter, ri: int, val_expr: Expr) -> None:
        if ri == 6:
            w.call("write8", rH * 256 + rL, val_expr)
        else:
            w.set_var(REG_VARS[ri][0], val_expr)

    def emit_static_alu(w: BlockWriter, grp: int, v_expr: Expr, live: int) -> None:
        if grp == 0:  # ADD A, v
            if (live & (FH | FC)) == 0:
                w.set_var("rA", (rA + v_expr) % 256)
            else:
                w.set_var("st.1", rA + v_expr)
                if live & FH: w.if_else(((rA % 16) + (v_expr % 16)).gt(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0))
                if live & FC: w.if_else(st1.gt(255), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0))
                w.set_var("rA", st1 % 256)
            if live & FN: w.set_var("fN", 0)
            if live & FZ: w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
        elif grp == 1:  # ADC A, v
            w.set_var("st.1", rA + v_expr + fC)
            if live & FH: w.if_else(((rA % 16) + (v_expr % 16) + fC).gt(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0))
            if live & FC: w.if_else(st1.gt(255), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0))
            w.set_var("rA", st1 % 256)
            if live & FN: w.set_var("fN", 0)
            if live & FZ: w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
        elif grp == 2:  # SUB A, v
            if (live & (FH | FC)) == 0:
                w.set_var("rA", (rA - v_expr + 256) % 256)
            else:
                w.set_var("st.1", rA - v_expr)
                if live & FH: w.if_else((rA % 16).lt(v_expr % 16), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0))
                if live & FC: w.if_else(st1.lt(0), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0))
                w.set_var("rA", (st1 + 256) % 256)
            if live & FN: w.set_var("fN", 1)
            if live & FZ: w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
        elif grp == 3:  # SBC A, v
            w.set_var("st.1", rA - v_expr - fC)
            if live & FH: w.if_else((rA % 16).lt((v_expr % 16) + fC), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0))
            if live & FC: w.if_else(st1.lt(0), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0))
            w.set_var("rA", (st1 + 256) % 256)
            if live & FN: w.set_var("fN", 1)
            if live & FZ: w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
        elif grp == 4:  # AND
            w.set_var("rA", b_and(rA, v_expr))
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 1)
            if live & FC: w.set_var("fC", 0)
            if live & FZ: w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
        elif grp == 5:  # XOR
            w.set_var("rA", b_xor(rA, v_expr))
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 0)
            if live & FC: w.set_var("fC", 0)
            if live & FZ: w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
        elif grp == 6:  # OR
            w.set_var("rA", b_or(rA, v_expr))
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 0)
            if live & FC: w.set_var("fC", 0)
            if live & FZ: w.if_else(rA.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
        else:  # CP
            w.set_var("st.1", rA - v_expr)
            if live & FH: w.if_else((rA % 16).lt(v_expr % 16), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0))
            if live & FC: w.if_else(st1.lt(0), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0))
            if live & FN: w.set_var("fN", 1)
            if live & FZ: w.if_else(st1.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))

    SAFE_IO_R = {0x01, 0x02, 0x04, 0x05, 0x06, 0x07, 0x40, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x4B, 0x51, 0x52, 0x53, 0x54, 0x55} | set(range(0x10, 0x27)) | set(range(0x30, 0x40))
    SAFE_IO_W = {0x01, 0x05, 0x06, 0x51, 0x52, 0x53, 0x54} | set(range(0x10, 0x27)) | set(range(0x30, 0x40))

    def emit_static_cb(w: BlockWriter, cb: int, live: int, pre_io_fn=None, post_io_fn=None) -> None:
        r = cb & 7
        grp = cb >> 6
        if r == 6:
            if pre_io_fn:
                pre_io_fn(w, "rH")
            w.call("execCB", cb)
            if grp != 1 and post_io_fn:
                post_io_fn(w)
            return
        rname, rvar = REG_VARS[r]
        b = (cb >> 3) & 7
        if grp == 1:  # BIT b, r
            if live & FZ:
                if b == 0:
                    w.if_else((rvar % 2).eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
                elif b == 7:
                    w.if_else(rvar.lt(128), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
                else:
                    w.if_else((floor_(rvar / (1 << b)) % 2).eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 1)
        elif grp == 2:  # RES b, r
            if b == 0:
                w.if_((rvar % 2).eq(1), lambda w: w.change_var(rname, -1))
            elif b == 7:
                w.if_(rvar.gt(127), lambda w: w.change_var(rname, -128))
            else:
                pw = 1 << b
                w.if_((floor_(rvar / pw) % 2).eq(1), lambda w: w.change_var(rname, -pw))
        elif grp == 3:  # SET b, r
            if b == 0:
                w.if_((rvar % 2).eq(0), lambda w: w.change_var(rname, 1))
            elif b == 7:
                w.if_(rvar.lt(128), lambda w: w.change_var(rname, 128))
            else:
                pw = 1 << b
                w.if_((floor_(rvar / pw) % 2).eq(0), lambda w: w.change_var(rname, pw))
        else:  # grp == 0: RLC/RRC/RL/RR/SLA/SRA/SWAP/SRL
            if b == 0:  # RLC
                w.set_var("st.1", floor_(rvar / 128)); w.set_var(rname, (rvar * 2) % 256 + st1)
            elif b == 1:  # RRC
                w.set_var("st.1", rvar % 2); w.set_var(rname, floor_(rvar / 2) + st1 * 128)
            elif b == 2:  # RL
                w.set_var("st.1", floor_(rvar / 128)); w.set_var(rname, (rvar * 2) % 256 + fC)
            elif b == 3:  # RR
                w.set_var("st.1", rvar % 2); w.set_var(rname, floor_(rvar / 2) + fC * 128)
            elif b == 4:  # SLA
                w.set_var("st.1", floor_(rvar / 128)); w.set_var(rname, (rvar * 2) % 256)
            elif b == 5:  # SRA
                w.set_var("st.1", rvar % 2); w.set_var(rname, floor_(rvar / 2) + floor_(rvar / 128) * 128)
            elif b == 6:  # SWAP
                w.set_var("st.1", 0); w.set_var(rname, (rvar % 16) * 16 + floor_(rvar / 16))
            else:  # SRL
                w.set_var("st.1", rvar % 2); w.set_var(rname, floor_(rvar / 2))
            if live & FC: w.set_var("fC", 0 if b == 6 else st1)
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 0)
            if live & FZ: w.if_else(rvar.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))

    def emit_static_instr(w: BlockWriter, ins: Instr, skip_term: bool = False, pre_io_fn=None, post_io_fn=None) -> None:
        op = ins.op
        live = ins.live_flags_after
        nxt = (ins.addr + ins.length) & 0xFFFF

        if op == 0x00:
            return
        if op == 0x76:  # HALT
            w.set_var("halted", 1); w.set_var("rPC", nxt); return
        if op == 0x10:  # STOP (toggles CGB KEY1 double-speed bit 7 if armed!)
            if is_cgb:
                w.if_((eng.item("IO", 0x4E) % 2).eq(1), lambda w: (
                    w.set_var("dblSpd", 1 - dblSpd),
                    w.replace_item("IO", 0x4E, dblSpd * 128),
                    w.call("syncCycLim"),
                ))
            w.set_var("rPC", nxt); return
        if op == 0xCB:
            emit_static_cb(w, ins.cb, live, pre_io_fn=pre_io_fn, post_io_fn=post_io_fn); return
        if op == 0xF3:
            w.set_var("ime", 0); w.set_var("imeDly", 0); w.call("syncCycLim"); return
        if op == 0xFB:
            w.if_(imeDly.eq(0), lambda w: w.set_var("imeDly", 2)); w.set_var("cycLim", 0); w.set_var("rPC", nxt); return

        # Fast-path XOR A (0xAF) -> zero A directly!
        if op == 0xAF:
            w.set_var("rA", 0)
            if live & FZ: w.set_var("fZ", 1)
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 0)
            if live & FC: w.set_var("fC", 0)
            return

        # Fast-path WRAM0 for LD (HL), A (0x77) & LD A, (HL) (0x7E)
        if op == 0x77:
            w.if_else(op_and(rH.gt(191), rH.lt(208)),
                lambda w: w.replace_item("WRAM", rH * 256 + rL - 49151, rA),
                lambda w: (
                    *([pre_io_fn(w, "rH")] if pre_io_fn else []),
                    w.call("write8", rH * 256 + rL, rA),
                    *([post_io_fn(w)] if post_io_fn else []),
                ))
            return
        if op == 0x7E:
            w.if_else(op_and(rH.gt(191), rH.lt(208)),
                lambda w: w.set_var("rA", eng.item("WRAM", rH * 256 + rL - 49151)),
                lambda w: (
                    *([pre_io_fn(w, "rH")] if pre_io_fn else []),
                    w.call("read8", rH * 256 + rL),
                    w.set_var("rA", retV),
                ))
            return

        # LD r, r' (0x40..0x7F)
        if 0x40 <= op <= 0x7F:
            dst, src = (op >> 3) & 7, op & 7
            if dst != src:
                if (src == 6 or dst == 6) and pre_io_fn:
                    pre_io_fn(w, "rH")
                v = emit_r8_load(w, src)
                emit_r8_store(w, dst, v)
                if dst == 6 and post_io_fn:
                    post_io_fn(w)
            return

        # ALU A, r (0x80..0xBF)
        if 0x80 <= op <= 0xBF:
            grp, src = (op >> 3) & 7, op & 7
            if src == 6 and pre_io_fn:
                pre_io_fn(w, "rH")
            v = emit_r8_load(w, src)
            emit_static_alu(w, grp, v, live)
            return

        # ALU A, d8
        if (op & 0xC7) == 0xC6:
            emit_static_alu(w, (op >> 3) & 7, Expr("lit", ins.imm8), live)
            return

        # LD r8, d8
        if (op & 0xC7) == 0x06:
            r = (op >> 3) & 7
            if r == 6 and pre_io_fn:
                pre_io_fn(w, "rH")
            emit_r8_store(w, r, Expr("lit", ins.imm8))
            if r == 6 and post_io_fn:
                post_io_fn(w)
            return

        # INC r8 / DEC r8 (Dead-flag eliminated!)
        if (op & 0xC7) == 0x04:
            r = (op >> 3) & 7
            if r != 6:
                rname, rvar = REG_VARS[r]
                if live & FH: w.if_else((rvar % 16).eq(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0))
                w.set_var(rname, (rvar + 1) % 256)
                if live & FN: w.set_var("fN", 0)
                if live & FZ: w.if_else(rvar.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
            else:
                if pre_io_fn:
                    pre_io_fn(w, "rH")
                v = emit_r8_load(w, r)
                if live & FH: w.if_else((v % 16).eq(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0))
                w.set_var("st.1", (v + 1) % 256)
                emit_r8_store(w, r, st1)
                if live & FN: w.set_var("fN", 0)
                if live & FZ: w.if_else(st1.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
                if post_io_fn:
                    post_io_fn(w)
            return
        if (op & 0xC7) == 0x05:
            r = (op >> 3) & 7
            if r != 6:
                rname, rvar = REG_VARS[r]
                if live & FH: w.if_else((rvar % 16).eq(0), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0))
                w.set_var(rname, (rvar + 255) % 256)
                if live & FN: w.set_var("fN", 1)
                if live & FZ: w.if_else(rvar.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
            else:
                if pre_io_fn:
                    pre_io_fn(w, "rH")
                v = emit_r8_load(w, r)
                if live & FH: w.if_else((v % 16).eq(0), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0))
                w.set_var("st.1", (v + 255) % 256)
                emit_r8_store(w, r, st1)
                if live & FN: w.set_var("fN", 1)
                if live & FZ: w.if_else(st1.eq(0), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
                if post_io_fn:
                    post_io_fn(w)
            return

        # LD rr, d16
        if op == 0x01: w.set_var("rB", ins.imm16 >> 8); w.set_var("rC", ins.imm16 & 255); return
        if op == 0x11: w.set_var("rD", ins.imm16 >> 8); w.set_var("rE", ins.imm16 & 255); return
        if op == 0x21: w.set_var("rH", ins.imm16 >> 8); w.set_var("rL", ins.imm16 & 255); return
        if op == 0x31: w.set_var("rSP", ins.imm16); return

        # Byte-pair INC / DEC rr (3 AST ops on 99.6% common path, 7 AST blocks vs 10!)
        def emit_pair_step(w_p: BlockWriter, hi_n: str, lo_n: str, hi_v: Expr, lo_v: Expr, is_inc: bool):
            if is_inc:
                w_p.if_else(lo_v.eq(255),
                    lambda w: (w.set_var(lo_n, 0), w.set_var(hi_n, (hi_v + 1) % 256)),
                    lambda w: w.change_var(lo_n, 1))
            else:
                w_p.if_else(lo_v.eq(0),
                    lambda w: (w.set_var(lo_n, 255), w.set_var(hi_n, (hi_v + 255) % 256)),
                    lambda w: w.change_var(lo_n, -1))

        if op in (0x03, 0x0B): emit_pair_step(w, "rB", "rC", rB, rC, op == 0x03); return
        if op in (0x13, 0x1B): emit_pair_step(w, "rD", "rE", rD, rE, op == 0x13); return
        if op in (0x23, 0x2B): emit_pair_step(w, "rH", "rL", rH, rL, op == 0x23); return
        if op in (0x33, 0x3B):
            w.set_var("rSP", (rSP + (1 if op == 0x33 else 65535)) % 65536); return

        # ADD HL, rr
        if op in (0x09, 0x19, 0x29, 0x39):
            w.set_var("st.1", rH * 256 + rL)
            rhs = (rB * 256 + rC) if op == 0x09 else ((rD * 256 + rE) if op == 0x19 else (st1 if op == 0x29 else rSP))
            w.set_var("st.2", rhs)
            if live & FH: w.if_else(((st1 % 4096) + (st2 % 4096)).gt(4095), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0))
            w.set_var("st.1", st1 + st2)
            if live & FC: w.if_else(st1.gt(65535), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0))
            if live & FN: w.set_var("fN", 0)
            w.set_var("st.1", st1 % 65536)
            w.set_var("rH", floor_(st1 / 256)); w.set_var("rL", st1 % 256); return

        # Direct-Address Fast-Path Inlining! (HRAM / WRAM / Safe IO / Constant ROM0!)
        if op == 0xE0:  # LDH (n), A
            if 0x80 <= ins.imm8 <= 0xFE:
                w.replace_item("HRAM", ins.imm8 - 0x7F, rA)
            elif ins.imm8 == 0xFF:
                w.set_var("rIE", rA); w.call("syncCycLim")
            elif is_cgb and ins.imm8 == 0x70:
                w.set_var("st.1", rA % 8)
                w.if_(st1.eq(0), lambda w: w.set_var("st.1", 1))
                w.set_var("wramBank", st1)
                w.set_var("wramOff", st1 * 4096 - 53247)
            elif is_cgb and ins.imm8 == 0x4F:
                w.set_var("vramBank", rA % 2)
                w.set_var("vramOff", vramBank * 8192 - 32767)
            elif ins.imm8 in SAFE_IO_W:
                w.replace_item("IO", ins.imm8 + 1, rA)
            else:
                w.call("write8", 0xFF00 + ins.imm8, rA)
            return
        if op == 0xF0:  # LDH A, (n)
            if 0x80 <= ins.imm8 <= 0xFE:
                w.set_var("rA", eng.item("HRAM", ins.imm8 - 0x7F))
            elif ins.imm8 == 0xFF:
                w.set_var("rA", rIE)
            elif ins.imm8 == 0x00:
                w.set_var("st.1", eng.item("IO", 1)); w.set_var("st.2", 15)
                w.if_((floor_(st1 / 16) % 2).eq(0), lambda w: w.set_var("st.2", b_and(st2, joyDpad)))
                w.if_((floor_(st1 / 32) % 2).eq(0), lambda w: w.set_var("st.2", b_and(st2, joyBtn)))
                w.set_var("rA", 192 + b_and(st1, 48) + st2)
            elif ins.imm8 == 0x0F:
                w.set_var("rA", 224 + (eng.item("IO", 16) % 32))
            elif ins.imm8 in SAFE_IO_R:
                w.set_var("rA", eng.item("IO", ins.imm8 + 1))
            else:
                w.call("read8", 0xFF00 + ins.imm8); w.set_var("rA", retV)
            return
        if op == 0xEA:  # LD (a16), A
            if mbc_id == 5 and 0x2000 <= ins.imm16 < 0x3000:
                if rom_banks <= 256 and (256 % rom_banks) == 0:
                    w.set_var("romBank", rA); w.call("syncRomOff")
                else:
                    w.set_var("romBank", floor_(romBank / 256) * 256 + rA); w.call("syncRomOff")
            elif mbc_id == 5 and 0x3000 <= ins.imm16 < 0x4000:
                w.set_var("romBank", (romBank % 256) + (rA % 2) * 256); w.call("syncRomOff")
            elif mbc_id == 1 and 0x2000 <= ins.imm16 < 0x4000:
                w.set_var("st.1", rA % 32)
                w.if_(st1.eq(0), lambda w: w.set_var("st.1", 1))
                w.set_var("romBank", mbc1B2 * 32 + st1); w.call("syncRomOff")
            elif mbc_id == 3 and 0x2000 <= ins.imm16 < 0x4000:
                w.set_var("st.1", rA % 128)
                w.if_(st1.eq(0), lambda w: w.set_var("st.1", 1))
                w.set_var("romBank", st1); w.call("syncRomOff")
            elif 0xC000 <= ins.imm16 < (0xD000 if is_cgb else 0xE000):
                w.replace_item("WRAM", ins.imm16 - 0xBFFF, rA)
            elif is_cgb and 0xD000 <= ins.imm16 < 0xE000:
                w.replace_item("WRAM", wramOff + ins.imm16, rA)
            elif 0xFF80 <= ins.imm16 <= 0xFFFE:
                w.replace_item("HRAM", ins.imm16 - 0xFF7F, rA)
            elif ins.imm16 == 0xFFFF:
                w.set_var("rIE", rA); w.call("syncCycLim")
            elif is_cgb and ins.imm16 == 0xFF70:
                w.set_var("st.1", rA % 8)
                w.if_(st1.eq(0), lambda w: w.set_var("st.1", 1))
                w.set_var("wramBank", st1)
                w.set_var("wramOff", st1 * 4096 - 53247)
            elif is_cgb and ins.imm16 == 0xFF4F:
                w.set_var("vramBank", rA % 2)
                w.set_var("vramOff", vramBank * 8192 - 32767)
            elif 0xFF00 <= ins.imm16 < 0xFF80 and (ins.imm16 - 0xFF00) in SAFE_IO_W:
                w.replace_item("IO", ins.imm16 - 0xFF00 + 1, rA)
            else:
                w.call("write8", ins.imm16, rA)
            return
        if op == 0xFA:  # LD A, (a16)
            if ins.imm16 < 0x4000 and ins.imm16 < len(rom):
                if mbc1_remap0:
                    w.if_else(rom0Bank.eq(0),
                        lambda w: w.set_var("rA", rom[ins.imm16]),
                        lambda w: (w.call("read8", ins.imm16), w.set_var("rA", retV)))
                else:
                    w.set_var("rA", rom[ins.imm16])  # Compile-time ROM0 constant!
            elif 0xC000 <= ins.imm16 < (0xD000 if is_cgb else 0xE000):
                w.set_var("rA", eng.item("WRAM", ins.imm16 - 0xBFFF))
            elif is_cgb and 0xD000 <= ins.imm16 < 0xE000:
                w.set_var("rA", eng.item("WRAM", wramOff + ins.imm16))
            elif 0xFF80 <= ins.imm16 <= 0xFFFE:
                w.set_var("rA", eng.item("HRAM", ins.imm16 - 0xFF7F))
            elif ins.imm16 == 0xFFFF:
                w.set_var("rA", rIE)
            elif ins.imm16 == 0xFF00:
                w.set_var("st.1", eng.item("IO", 1)); w.set_var("st.2", 15)
                w.if_((floor_(st1 / 16) % 2).eq(0), lambda w: w.set_var("st.2", b_and(st2, joyDpad)))
                w.if_((floor_(st1 / 32) % 2).eq(0), lambda w: w.set_var("st.2", b_and(st2, joyBtn)))
                w.set_var("rA", 192 + b_and(st1, 48) + st2)
            elif ins.imm16 == 0xFF0F:
                w.set_var("rA", 224 + (eng.item("IO", 16) % 32))
            elif 0xFF00 <= ins.imm16 < 0xFF80 and (ins.imm16 - 0xFF00) in SAFE_IO_R:
                w.set_var("rA", eng.item("IO", ins.imm16 - 0xFF00 + 1))
            else:
                w.call("read8", ins.imm16); w.set_var("rA", retV)
            return
        if op == 0xE2: w.call("write8", 65280 + rC, rA); return
        if op == 0xF2: w.call("read8", 65280 + rC); w.set_var("rA", retV); return

        # Indirect LD A <-> (BC/DE/HL+/HL-) with WRAM0 fast-path!
        if op == 0x02:
            if pre_io_fn: pre_io_fn(w, "rB")
            w.call("write8", rB * 256 + rC, rA)
            if post_io_fn: post_io_fn(w)
            return
        if op == 0x12:
            if pre_io_fn: pre_io_fn(w, "rD")
            w.call("write8", rD * 256 + rE, rA)
            if post_io_fn: post_io_fn(w)
            return
        if op in (0x22, 0x32):
            is_inc = (op == 0x22)
            if pre_io_fn or post_io_fn:
                w.if_else(op_and(rH.gt(191), rH.lt(208)),
                    lambda w: (
                        w.replace_item("WRAM", rH * 256 + rL - 49151, rA),
                        emit_pair_step(w, "rH", "rL", rH, rL, is_inc),
                    ),
                    lambda w: (
                        *([pre_io_fn(w, "rH")] if pre_io_fn else []),
                        w.call("write8", rH * 256 + rL, rA),
                        emit_pair_step(w, "rH", "rL", rH, rL, is_inc),
                        *([post_io_fn(w)] if post_io_fn else []),
                    ))
            else:
                w.if_else(op_and(rH.gt(191), rH.lt(208)),
                    lambda w: w.replace_item("WRAM", rH * 256 + rL - 49151, rA),
                    lambda w: w.call("write8", rH * 256 + rL, rA))
                emit_pair_step(w, "rH", "rL", rH, rL, is_inc)
            return
        if op == 0x0A:
            if pre_io_fn: pre_io_fn(w, "rB")
            w.call("read8", rB * 256 + rC); w.set_var("rA", retV); return
        if op == 0x1A:
            if pre_io_fn: pre_io_fn(w, "rD")
            w.call("read8", rD * 256 + rE); w.set_var("rA", retV); return
        if op in (0x2A, 0x3A):
            is_inc = (op == 0x2A)
            w.if_else(op_and(rH.gt(191), rH.lt(208)),
                lambda w: w.set_var("rA", eng.item("WRAM", rH * 256 + rL - 49151)),
                lambda w: (
                    *([pre_io_fn(w, "rH")] if pre_io_fn else []),
                    w.call("read8", rH * 256 + rL),
                    w.set_var("rA", retV),
                ))
            emit_pair_step(w, "rH", "rL", rH, rL, is_inc); return

        # Rotates / Misc ALU
        if op == 0x07:
            w.set_var("fC", floor_(rA / 128)); w.set_var("rA", (rA * 2) % 256 + fC)
            if live & FZ: w.set_var("fZ", 0)
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 0)
            return
        if op == 0x0F:
            w.set_var("fC", rA % 2); w.set_var("rA", floor_(rA / 2) + fC * 128)
            if live & FZ: w.set_var("fZ", 0)
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 0)
            return
        if op == 0x17:
            w.set_var("st.1", floor_(rA / 128)); w.set_var("rA", (rA * 2) % 256 + fC); w.set_var("fC", st1)
            if live & FZ: w.set_var("fZ", 0)
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 0)
            return
        if op == 0x1F:
            w.set_var("st.1", rA % 2); w.set_var("rA", floor_(rA / 2) + fC * 128); w.set_var("fC", st1)
            if live & FZ: w.set_var("fZ", 0)
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 0)
            return
        if op == 0x27: w.call("doDAA"); return
        if op == 0x2F:
            w.set_var("rA", 255 - rA)
            if live & FN: w.set_var("fN", 1)
            if live & FH: w.set_var("fH", 1)
            return
        if op == 0x37:
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 0)
            w.set_var("fC", 1); return
        if op == 0x3F:
            if live & FN: w.set_var("fN", 0)
            if live & FH: w.set_var("fH", 0)
            w.set_var("fC", 1 - fC); return

        # PUSH / POP / SP (via fast HRAM/WRAM0 push2 / pop2!)
        if op == 0xC5: w.call("push2", rB, rC); return
        if op == 0xD5: w.call("push2", rD, rE); return
        if op == 0xE5: w.call("push2", rH, rL); return
        if op == 0xF5: w.call("push2", rA, fZ * 128 + fN * 64 + fH * 32 + fC * 16); return
        if op == 0xC1: w.call("pop2"); w.set_var("rB", retHi); w.set_var("rC", retLo); return
        if op == 0xD1: w.call("pop2"); w.set_var("rD", retHi); w.set_var("rE", retLo); return
        if op == 0xE1: w.call("pop2"); w.set_var("rH", retHi); w.set_var("rL", retLo); return
        if op == 0xF1:
            w.call("pop2"); w.set_var("rA", retHi)
            if live & FZ: w.if_else(retLo.gt(127), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0))
            if live & FN: w.set_var("fN", floor_(retLo / 64) % 2)
            if live & FH: w.set_var("fH", floor_(retLo / 32) % 2)
            if live & FC: w.set_var("fC", floor_(retLo / 16) % 2)
            return
        if op == 0x08: w.call("write8", ins.imm16, rSP % 256); w.call("write8", (ins.imm16 + 1) & 0xFFFF, floor_(rSP / 256)); return
        if op == 0xF9: w.set_var("rSP", rH * 256 + rL); return
        if op in (0xE8, 0xF8):
            r8 = ins.imm8
            if live & FH: w.if_else(((rSP % 16) + (r8 & 15)).gt(15), lambda w: w.set_var("fH", 1), lambda w: w.set_var("fH", 0))
            if live & FC: w.if_else(((rSP % 256) + r8).gt(255), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0))
            if live & FZ: w.set_var("fZ", 0)
            if live & FN: w.set_var("fN", 0)
            w.set_var("st.1", (rSP + ins.rel8 + 65536) % 65536)
            if op == 0xE8: w.set_var("rSP", st1)
            else: w.set_var("rH", floor_(st1 / 256)); w.set_var("rL", st1 % 256)
            return

        # Control-Flow Terminators!
        if skip_term:
            return
        if op == 0xC3: w.set_var("rPC", ins.imm16); return
        if op == 0x18: w.set_var("rPC", (nxt + ins.rel8) & 0xFFFF); return
        if op == 0xE9: w.set_var("rPC", rH * 256 + rL); return
        if op == 0xC9: w.call("pop2"); w.set_var("rPC", retLo + retHi * 256); return
        if op == 0xD9: w.call("pop2"); w.set_var("rPC", retLo + retHi * 256); w.set_var("ime", 1); return
        if op == 0xCD: w.call("push2", nxt >> 8, nxt & 255); w.set_var("rPC", ins.imm16); return
        if (op & 0xC7) == 0xC7: w.call("push2", nxt >> 8, nxt & 255); w.set_var("rPC", op & 0x38); return
        if op in (0x20, 0x28, 0x30, 0x38):
            tgt = (nxt + ins.rel8) & 0xFFFF
            w.if_else(cc_expr((op >> 3) & 3),
                lambda w: (w.set_var("rPC", tgt), w.change_var("cyc", 4)),
                lambda w: w.set_var("rPC", nxt))
            return
        if op in (0xC2, 0xCA, 0xD2, 0xDA):
            w.if_else(cc_expr((op >> 3) & 3),
                lambda w: (w.set_var("rPC", ins.imm16), w.change_var("cyc", 4)),
                lambda w: w.set_var("rPC", nxt))
            return
        if op in (0xC4, 0xCC, 0xD4, 0xDC):
            w.if_else(cc_expr((op >> 3) & 3),
                lambda w: (w.call("push2", nxt >> 8, nxt & 255), w.set_var("rPC", ins.imm16), w.change_var("cyc", 12)),
                lambda w: w.set_var("rPC", nxt))
            return
        if op in (0xC0, 0xC8, 0xD0, 0xD8):
            w.if_else(cc_expr((op >> 3) & 3),
                lambda w: (w.call("pop2"), w.set_var("rPC", retLo + retHi * 256), w.change_var("cyc", 12)),
                lambda w: w.set_var("rPC", nxt))
            return

    compiled_map = {bb.key: bi for bi, bb in enumerate(blocks)}
    HW_IO_REGS = {0x02, 0x04, 0x05, 0x06, 0x07, 0x0F, 0x40, 0x41, 0x44, 0x45, 0x4D, 0x55}
    RASTER_IO_W = {0x42, 0x43, 0x47, 0x48, 0x49, 0x4A, 0x4B} | ({0x69, 0x6B} if is_cgb else set())

    def bb_touches_hw_io(block: BasicBlock) -> bool:
        for ins in block.all_instrs():
            if ins.op in (0x10, 0xF3, 0xE2, 0xF2):
                return True
            if ins.op == 0x08 and ins.imm16 >= 0xFEFF:
                return True
            if ins.op in (0xE0, 0xF0) and (ins.imm8 in HW_IO_REGS or ins.imm8 == 0xFF):
                return True
            if ins.op == 0xE0 and ins.imm8 in RASTER_IO_W:
                return True
            if ins.op in (0xEA, 0xFA) and (ins.imm16 == 0xFFFF or (0xFF00 <= ins.imm16 < 0xFF80 and (ins.imm16 - 0xFF00) in HW_IO_REGS)):
                return True
            if ins.op == 0xEA and 0xFF00 <= ins.imm16 < 0xFF80 and (ins.imm16 - 0xFF00) in RASTER_IO_W:
                return True
        return False

    def bb_may_write_rom(block: BasicBlock) -> bool:
        for ins in block.all_instrs():
            if ins.op == 0xEA and ins.imm16 < 0x8000:
                return True
            if ins.op in (0x02, 0x12, 0x22, 0x32):
                return True
            if (0x40 <= ins.op <= 0x7F and ((ins.op >> 3) & 7) == 6) or (ins.op in (0x34, 0x35, 0x36)):
                return True
            if ins.op == 0xCB and (ins.cb & 7) == 6 and (ins.cb >> 6) != 1:
                return True
        return False

    def emit_chain(w_in: BlockWriter, src_bb: BasicBlock, tgt_pc: int, force_bank_check: bool = False) -> None:
        if tgt_pc >= 0x8000:
            return
        if src_bb.bank == 0 and tgt_pc >= 0x4000:
            return
        ekey = tgt_pc if tgt_pc < 0x4000 else ((src_bb.bank << 16) | tgt_pc)
        tgt_bi = compiled_map.get(ekey)
        if tgt_bi is None:
            return
        if tgt_pc < 0x4000:
            bcond = rom0Bank.eq(0) if mbc1_remap0 else None
        else:
            bcond = romBankMod.eq(src_bb.bank) if (force_bank_check or bb_may_write_rom(src_bb)) else None
        no_halt = op_and(irqHit.eq(0), hdmaRem.eq(0)) if is_cgb else irqHit.eq(0)
        cond = op_and(op_and(no_halt, (cyc + fbCyc).lt(frameLim)), op_and(chainD.lt(32), timer_().lt(budEnd)))
        if bcond is not None:
            cond = op_and(bcond, cond)
        w_in.if_(cond, lambda w: (
            w.change_var("chainD", 1),
            w.call(f"bb_{tgt_bi}"),
            w.change_var("chainD", -1),
        ))

    p4_expr = (4 / (1 + dblSpd)) if is_cgb else Expr("lit", 4)

    def _ir_spine_cyc(nodes: List) -> int:
        c = 0
        for nd in nodes:
            if isinstance(nd, IRSeq):
                c += sum(ins.cycles for ins in nd.instrs)
            else:
                c += nd.br_instr.cycles
        return c

    # Emit each statically compiled Basic Block!
    for bi, bb in enumerate(blocks):
        def make_bb_fn(block: BasicBlock):
            def def_bb(w: BlockWriter):
                touches_hw = bb_touches_hw_io(block)
                tot_cyc = (
                    _ir_spine_cyc(block.ir_nodes) + (block.ir_tail.cycles if block.ir_tail else 0)
                    if block.ir_nodes is not None
                    else sum(ins.cycles for ins in block.instrs)
                )

                def flush_entry_fb(w_e: BlockWriter):
                    w_e.if_(fbCyc.gt(0), lambda w: (
                        w.call("tickHW", fbCyc),
                        w.set_var("fbCyc", 0),
                        w.if_(irqHit.eq(1), lambda w: w.stop_this_script()),
                    ))

                if block.is_vblank_wait:
                    flush_entry_fb(w)
                    if block.instrs:
                        ins0 = block.instrs[0]
                        w.if_(imeDly.gt(0), lambda w: (
                            emit_static_instr(w, ins0),
                            w.call("eiStep", (ins0.addr + ins0.length) & 0xFFFF, ins0.cycles),
                            w.stop_this_script(),
                        ))
                    tgt_ly = 145 if block.vbl_cp_val == 0x91 else 144
                    is_nz = block.instrs[-1].op in (0x20, 0xC2)
                    ime_ready = ime.eq(1)
                    w.set_var("st.1", eng.item("IO", 16) % 32)
                    w.set_var("st.2", b_and(rIE, st1))
                    pend_now = op_and(rIE.gt(0), st2.gt(0))
                    tmr_on = op_and((floor_(rIE / 4) % 2).eq(1), tacOn.eq(1))
                    stat_arm = op_and((floor_(rIE / 2) % 2).eq(1), op_or((floor_(eng.item("IO", 0x42) / 64) % 2).eq(1), op_or((floor_(eng.item("IO", 0x42) / 32) % 2).eq(1), (floor_(eng.item("IO", 0x42) / 8) % 2).eq(1))))

                    def emit_advance_to_tgt(w_a: BlockWriter):
                        if tgt_ly == 144:
                            emit_adv_div_tima(w_a, (144 - eng.item("IO", 0x45)) * 456 - lyCnt - p4_expr)
                            w_a.replace_item("IO", 0x45, 143)
                            w_a.set_var("lyCnt", 456 - p4_expr)
                            w_a.call("tickHW", 4)
                        else:
                            w_a.if_(eng.item("IO", 0x45).lt(144), lambda w: (
                                emit_adv_div_tima(w, (144 - eng.item("IO", 0x45)) * 456 - lyCnt - p4_expr),
                                w.replace_item("IO", 0x45, 143),
                                w.set_var("lyCnt", 456 - p4_expr),
                                w.call("tickHW", 4),
                            ))
                            w_a.if_(irqHit.eq(0), lambda w: (
                                emit_adv_div_tima(w, (145 - eng.item("IO", 0x45)) * 456 - lyCnt - p4_expr),
                                w.replace_item("IO", 0x45, 144),
                                w.set_var("lyCnt", 456 - p4_expr),
                                w.call("tickHW", 4),
                            ))

                    def emit_vbl_exit_ok(w_x: BlockWriter):
                        w_x.if_(irqHit.eq(0), lambda w: (
                            w.set_var("rA", tgt_ly), w.set_var("fZ", 1), w.set_var("fN", 1), w.set_var("fH", 0), w.set_var("fC", 0),
                            w.set_var("rPC", block.end_pc),
                        ))

                    w.if_else(eng.item("IO", 0x41).lt(128),
                        lambda w: (
                            w.set_var("rA", eng.item("IO", 0x45)),
                            w.set_var("fN", 1), w.set_var("fH", 0),
                            w.if_else(rA.eq(block.vbl_cp_val), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                            w.if_else(rA.lt(block.vbl_cp_val), lambda w: w.set_var("fC", 1), lambda w: w.set_var("fC", 0)),
                            w.if_else(cc_expr((block.instrs[-1].op >> 3) & 3),
                                lambda w: (w.set_var("rPC", block.start_pc), w.call("tickHW", tot_cyc + 4)),
                                lambda w: (w.set_var("rPC", block.end_pc), w.call("tickHW", tot_cyc))),
                        ),
                        lambda w: w.if_else(eng.item("IO", 0x45).lt(tgt_ly),
                            lambda w: w.if_else(op_and(ime_ready, pend_now),
                                lambda w: (w.set_var("rPC", block.start_pc), w.call("tickHW", 12)),
                                lambda w: w.if_else(op_and(ime_ready, op_or(tmr_on, stat_arm)),
                                    lambda w: (w.set_var("rPC", block.start_pc), w.call("fastWaitIRQ")),
                                    lambda w: (emit_advance_to_tgt(w), emit_vbl_exit_ok(w)))),
                            lambda w: (
                                w.if_else(eng.item("IO", 0x45).gt(tgt_ly),
                                    lambda w: w.if_else(op_and(ime_ready, pend_now),
                                        lambda w: (w.set_var("rPC", block.start_pc), w.call("tickHW", 12)),
                                        lambda w: w.if_else(op_and(ime_ready, op_or(tmr_on, stat_arm)),
                                            lambda w: (w.set_var("rPC", block.start_pc), w.call("fastWaitIRQ")),
                                        lambda w: (
                                            emit_adv_div_tima(w, (154 - eng.item("IO", 0x45)) * 456 - lyCnt - p4_expr),
                                            w.replace_item("IO", 0x45, 153),
                                            w.set_var("lyCnt", 456 - p4_expr),
                                            w.call("tickHW", 4),
                                            w.if_(irqHit.eq(0), lambda w: (emit_advance_to_tgt(w), emit_vbl_exit_ok(w))),
                                        ))),
                                    lambda w: (
                                        w.set_var("rA", tgt_ly), w.set_var("fZ", 1), w.set_var("fN", 1), w.set_var("fH", 0), w.set_var("fC", 0),
                                        w.set_var("rPC", block.end_pc),
                                        w.call("tickHW", tot_cyc),
                                    ))
                                if is_nz else
                                (
                                    w.set_var("rA", eng.item("IO", 0x45)), w.set_var("fN", 1), w.set_var("fH", 0), w.set_var("fC", 0),
                                    w.if_else(rA.eq(block.vbl_cp_val), lambda w: w.set_var("fZ", 1), lambda w: w.set_var("fZ", 0)),
                                    w.set_var("rPC", block.end_pc),
                                    w.call("tickHW", tot_cyc),
                                )
                            )))
                    w.if_(op_and(irqHit.eq(0), rPC.eq(block.end_pc)), lambda w: emit_chain(w, block, block.end_pc))
                    return

                if block.is_stat_wait:
                    flush_entry_fb(w)
                    if block.instrs:
                        ins0 = block.instrs[0]
                        w.if_(imeDly.gt(0), lambda w: (
                            emit_static_instr(w, ins0),
                            w.call("eiStep", (ins0.addr + ins0.length) & 0xFFFF, ins0.cycles),
                            w.stop_this_script(),
                        ))
                    ime_ready = ime.eq(1)
                    w.set_var("st.1", eng.item("IO", 16) % 32)
                    w.set_var("st.2", b_and(rIE, st1))
                    pend_now = op_and(rIE.gt(0), st2.gt(0))
                    tmr_on = op_and((floor_(rIE / 4) % 2).eq(1), tacOn.eq(1))
                    m2_arm = op_and(op_and((floor_(rIE / 2) % 2).eq(1), (floor_(eng.item("IO", 0x42) / 32) % 2).eq(1)), lyCnt.lt(80))
                    uses_and = any(ins.op == 0xE6 for ins in block.instrs)

                    def do_stat_fast(w_f: BlockWriter):
                        w_f.if_else(op_and(op_and(eng.item("IO", 0x41).ge(128), eng.item("IO", 0x45).lt(144)), lyCnt.lt(252)),
                            lambda w: w.if_else(op_and(ime_ready, pend_now),
                                lambda w: (w.set_var("rPC", block.start_pc), w.call("tickHW", 12)),
                                lambda w: w.if_else(op_and(ime_ready, op_or(tmr_on, m2_arm)),
                                    lambda w: (w.set_var("rPC", block.start_pc), w.call("fastWaitIRQ")),
                                lambda w: (
                                    emit_adv_div_tima(w, 252 - lyCnt - p4_expr),
                                    w.set_var("lyCnt", 252 - p4_expr),
                                    w.call("tickHW", 4),
                                    w.set_var("rA", 0) if uses_and else w.set_var("rA", eng.item("IO", 0x42)),
                                    w.set_var("fZ", 1), w.set_var("fN", 0), w.set_var("fH", 1),
                                    *( [w.set_var("fC", 0)] if uses_and else [] ),
                                    w.if_(irqHit.eq(0), lambda w: w.set_var("rPC", block.end_pc)),
                                ))),
                            lambda w: (
                                w.set_var("rA", 0) if uses_and else w.set_var("rA", eng.item("IO", 0x42)),
                                w.set_var("fZ", 1), w.set_var("fN", 0), w.set_var("fH", 1),
                                *( [w.set_var("fC", 0)] if uses_and else [] ),
                                w.set_var("rPC", block.end_pc),
                                w.call("tickHW", tot_cyc),
                            ))

                    if block.stat_mask == 3:
                        w.if_else(op_and(eng.item("IO", 0x41).ge(128), eng.item("IO", 0x45).ge(144)),
                            lambda w: (
                                w.set_var("rA", 1) if uses_and else w.set_var("rA", eng.item("IO", 0x42)),
                                w.set_var("fZ", 0), w.set_var("fN", 0), w.set_var("fH", 1),
                                *( [w.set_var("fC", 0)] if uses_and else [] ),
                                w.set_var("rPC", block.start_pc),
                                w.if_else(ime_ready, lambda w: w.call("fastWaitIRQ"), lambda w: w.call("tickHW", tot_cyc + 4)),
                            ),
                            do_stat_fast)
                    else:
                        do_stat_fast(w)
                    w.if_(op_and(irqHit.eq(0), rPC.eq(block.end_pc)), lambda w: emit_chain(w, block, block.end_pc))
                    return

                if block.is_irq_wait and block.instrs[-1].op in (0x18, 0xC3):
                    flush_entry_fb(w)
                    if block.instrs:
                        ins0 = block.instrs[0]
                        nxt0 = block.start_pc if len(block.instrs) == 1 else ((ins0.addr + ins0.length) & 0xFFFF)
                        w.if_(imeDly.gt(0), lambda w: (
                            emit_static_instr(w, ins0),
                            w.call("eiStep", nxt0, ins0.cycles),
                            w.stop_this_script(),
                        ))
                    w.set_var("rPC", block.start_pc)
                    w.if_else(ime.eq(1), lambda w: w.call("fastWaitIRQ"), lambda w: w.call("tickHW", 256))
                    return

                if block.is_irq_wait and block.instrs[-1].op in (0x20, 0x28, 0xC2, 0xCA):
                    flush_entry_fb(w)
                    last_cc = (block.instrs[-1].op >> 3) & 3
                    for idx, ins in enumerate(block.instrs[:-1]):
                        emit_static_instr(w, ins)
                        if idx == 0 and len(block.instrs) >= 2:
                            w.if_(imeDly.gt(0), lambda w: (w.call("eiStep", (ins.addr + ins.length) & 0xFFFF, ins.cycles), w.stop_this_script()))
                    w.if_else(cc_expr(last_cc),
                        lambda w: (
                            w.set_var("rPC", block.start_pc),
                            w.if_else(ime.eq(1), lambda w: w.call("fastWaitIRQ"), lambda w: w.call("tickHW", 256)),
                        ),
                        lambda w: (
                            w.set_var("rPC", block.end_pc),
                            w.call("tickHW", tot_cyc),
                            w.if_(irqHit.eq(0), lambda w: emit_chain(w, block, block.end_pc)),
                        ))
                    return

                st_hp = L("st.hp")

                def _touches_hl_other(ins: Instr) -> bool:
                    iop = ins.op
                    if iop in (0x22, 0x2A):
                        return False
                    if iop in (0x21, 0x23, 0x24, 0x25, 0x26, 0x29, 0x2B, 0x2C, 0x2D, 0x2E,
                               0x09, 0x19, 0x39, 0x32, 0x34, 0x35, 0x36, 0x3A,
                               0xE1, 0xE5, 0xE9, 0xF8, 0xF9):
                        return True
                    if 0x40 <= iop <= 0x7F and (((iop >> 3) & 7) in (4, 5, 6) or (iop & 7) in (4, 5, 6)):
                        return True
                    if 0x80 <= iop <= 0xBF and (iop & 7) in (4, 5, 6):
                        return True
                    if iop == 0xCB and (ins.cb & 7) in (4, 5, 6):
                        return True
                    return False

                def emit_folded_seq(
                    w_s: BlockWriter,
                    ins_list: List[Instr],
                    skip_term: bool = True,
                    allow_ei_first: bool = False,
                    check_timing_io: bool = False,
                    flushed_ref: Optional[List[int]] = None,
                    fast_hl_state: Optional[List[int]] = None,
                    fuse_tail_br: Optional[Instr] = None,
                    cyc_var: str = "fbCyc",
                    base_cyc: int = 0,
                    is_block_exit: bool = True,
                ) -> Optional[Expr]:
                    pending_a = None  # (expr, lo, hi, refs, nonneg)
                    cum = 0
                    fl_ref = flushed_ref if flushed_ref is not None else [0]
                    pre_proc = "slPreIO" if cyc_var == "sl.cy" else "stPreIO"
                    post_proc = "slPostIO" if cyc_var == "sl.cy" else "stPostIO"
                    _IND_W_OPS = (0x02, 0x12, 0x22, 0x32, 0x34, 0x35, 0x36, 0x77, 0x70, 0x71, 0x72, 0x73, 0x74, 0x75)

                    def flush_a(w_o: BlockWriter):
                        nonlocal pending_a
                        if pending_a is not None:
                            w_o.set_var("rA", pending_a[0])
                            pending_a = None

                    def unwrap_m256(e: Expr, nn: bool) -> Expr:
                        if nn and e.kind == "block" and e.data[0] == "operator_mod":
                            n2 = e.data[1]["NUM2"]
                            if n2.kind == "lit" and n2.data == 256:
                                return e.data[1]["NUM1"]
                        return e

                    def try_fold_a(ins: Instr, force_live: Optional[int] = None) -> bool:
                        nonlocal pending_a
                        iop = ins.op
                        lv = ins.live_flags_after if force_live is None else force_live
                        if lv != 0:
                            return False
                        if 0x78 <= iop <= 0x7F and iop != 0x76:
                            src = iop & 7
                            if src == 6:
                                return False
                            if src == 7:
                                return True
                            rname, rvar = REG_VARS[src]
                            pending_a = (rvar, 0, 255, frozenset({rname}), True)
                            return True
                        if iop == 0x3E:
                            pending_a = (Expr("lit", ins.imm8), ins.imm8, ins.imm8, frozenset(), True)
                            return True
                        if iop == 0xAF:
                            pending_a = (Expr("lit", 0), 0, 0, frozenset(), True)
                            return True
                        if iop == 0x87:  # ADD A, A
                            if pending_a is None:
                                expr, lo, hi, refs, nn = rA, 0, 255, frozenset({"rA"}), True
                            else:
                                expr, lo, hi, refs, nn = pending_a
                            base = unwrap_m256(expr, nn)
                            if (base.kind == "block" and base.data[0] == "operator_multiply"
                                    and base.data[1]["NUM2"].kind == "lit"
                                    and isinstance(base.data[1]["NUM2"].data, int)
                                    and base.data[1]["NUM2"].data <= 128):
                                new_e = base.data[1]["NUM1"] * (base.data[1]["NUM2"].data * 2)
                            else:
                                new_e = base * 2
                            lo2, hi2 = lo * 2, hi * 2
                            if hi2 <= 255:
                                pending_a = (new_e, lo2, hi2, refs, nn)
                            else:
                                pending_a = (new_e % 256, 0, 255, refs, nn)
                            return True
                        if iop == 0xC6:  # ADD A, d8
                            if ins.imm8 == 0:
                                return True
                            if pending_a is None:
                                expr, lo, hi, refs, nn = rA, 0, 255, frozenset({"rA"}), True
                            else:
                                expr, lo, hi, refs, nn = pending_a
                            base = unwrap_m256(expr, nn)
                            new_e = base + ins.imm8
                            lo2, hi2 = lo + ins.imm8, hi + ins.imm8
                            if hi2 <= 255:
                                pending_a = (new_e, lo2, hi2, refs, nn)
                            else:
                                pending_a = (new_e % 256, 0, 255, refs, nn)
                            return True
                        if iop == 0xD6:  # SUB d8
                            if ins.imm8 == 0:
                                return True
                            if pending_a is not None and pending_a[1] >= ins.imm8:
                                expr, lo, hi, refs, nn = pending_a
                                pending_a = (expr - ins.imm8, lo - ins.imm8, hi - ins.imm8, refs, nn)
                                return True
                            return False
                        if 0x80 <= iop <= 0x85:  # ADD A, r
                            src = iop & 7
                            rname, rvar = REG_VARS[src]
                            if pending_a is None:
                                expr, lo, hi, refs, nn = rA, 0, 255, frozenset({"rA"}), True
                            else:
                                expr, lo, hi, refs, nn = pending_a
                            base = unwrap_m256(expr, nn)
                            if hi == 0 and lo == 0:
                                pending_a = (rvar, 0, 255, refs | {rname}, True)
                            else:
                                pending_a = ((base + rvar) % 256, 0, 255, refs | {rname}, nn)
                            return True
                        if iop == 0xE6 and (ins.imm8 & (ins.imm8 + 1)) == 0:
                            if ins.imm8 == 255:
                                return True
                            if ins.imm8 == 0:
                                pending_a = (Expr("lit", 0), 0, 0, frozenset(), True)
                                return True
                            if pending_a is None:
                                expr, lo, hi, refs, nn = rA, 0, 255, frozenset({"rA"}), True
                            else:
                                expr, lo, hi, refs, nn = pending_a
                            m = ins.imm8 + 1
                            if nn and hi < m:
                                return True
                            base = unwrap_m256(expr, nn)
                            pending_a = (base % m, 0, ins.imm8, refs, True)
                            return True
                        if iop in (0xEE, 0xF6) and ins.imm8 == 0:
                            return True
                        return False

                    ret_cond: Optional[Expr] = None
                    n_ins = len(ins_list)
                    for idx, ins in enumerate(ins_list):
                        if check_timing_io:
                            is_timing_io = (
                                ins.op in (0x10, 0xF3, 0xE2, 0xF2)
                                or (ins.op == 0x08 and ins.imm16 >= 0xFEFF)
                                or (ins.op in (0xE0, 0xF0) and (ins.imm8 in HW_IO_REGS or ins.imm8 == 0xFF))
                                or (ins.op == 0xE0 and ins.imm8 in RASTER_IO_W)
                                or (ins.op in (0xEA, 0xFA) and (ins.imm16 == 0xFFFF or (0xFF00 <= ins.imm16 < 0xFF80 and (ins.imm16 - 0xFF00) in HW_IO_REGS)))
                                or (ins.op == 0xEA and 0xFF00 <= ins.imm16 < 0xFF80 and (ins.imm16 - 0xFF00) in RASTER_IO_W)
                            )
                            if is_timing_io:
                                flush_a(w_s)
                                pre = base_cyc + cum - fl_ref[0]
                                if pre > 0:
                                    cyc_expr = sl_cy if cyc_var == "sl.cy" else fbCyc
                                    w_s.change_var(cyc_var, pre)
                                    w_s.if_(cyc_expr.gt(0), lambda w: (
                                        w.set_var("rPC", ins.addr),
                                        w.call("tickHW", cyc_expr),
                                        w.set_var(cyc_var, 0),
                                        w.if_(irqHit.eq(1), lambda w: w.stop_this_script()),
                                    ))
                                    fl_ref[0] += pre

                        is_ei_slot = allow_ei_first and idx == 0

                        # Flag-elided conditional branch fusion on final instruction!
                        if fuse_tail_br is not None and idx == n_ins - 1 and not is_ei_slot:
                            br_cc = (fuse_tail_br.op >> 3) & 3
                            if (fuse_tail_br.live_flags_after & FALL) == 0:
                                if br_cc in (2, 3) and ins.op == 0xFE and ins.live_flags_after == FC:
                                    flush_a(w_s)
                                    ret_cond = rA.lt(ins.imm8) if br_cc == 3 else rA.gt(ins.imm8 - 1)
                                    cum += ins.cycles
                                    break
                                if br_cc in (0, 1) and ins.live_flags_after == FZ:
                                    if ins.op == 0xFE:
                                        flush_a(w_s)
                                        ret_cond = rA.eq(ins.imm8) if br_cc == 1 else rA.ne(ins.imm8)
                                        cum += ins.cycles
                                        break
                                    if ins.op == 0xB7:
                                        flush_a(w_s)
                                        ret_cond = rA.eq(0) if br_cc == 1 else rA.gt(0)
                                        cum += ins.cycles
                                        break
                                    if ins.op == 0xE6:
                                        if not try_fold_a(ins, force_live=0):
                                            flush_a(w_s)
                                            emit_static_alu(w_s, 4, Expr("lit", ins.imm8), 0)
                                        flush_a(w_s)
                                        ret_cond = rA.eq(0) if br_cc == 1 else rA.gt(0)
                                        cum += ins.cycles
                                        break
                                    if (ins.op & 0xC7) in (0x04, 0x05) and ((ins.op >> 3) & 7) != 6:
                                        flush_a(w_s)
                                        rname, rvar = REG_VARS[(ins.op >> 3) & 7]
                                        delta = 1 if (ins.op & 0xC7) == 0x04 else 255
                                        w_s.set_var(rname, (rvar + delta) % 256)
                                        ret_cond = rvar.eq(0) if br_cc == 1 else rvar.gt(0)
                                        cum += ins.cycles
                                        break

                        if fast_hl_state is not None and ins.op in (0x22, 0x2A):
                            flush_a(w_s)
                            hl_idx, k_hl = fast_hl_state[0], fast_hl_state[1]
                            if hl_idx == 0:
                                w_s.set_var("st.hp", rH * 256 + rL - 49151)
                            idx_expr = (st_hp + hl_idx) if hl_idx > 0 else st_hp
                            if ins.op == 0x22:
                                w_s.replace_item("WRAM", idx_expr, rA)
                            else:
                                w_s.set_var("rA", eng.item("WRAM", idx_expr))
                            fast_hl_state[0] += 1
                            if fast_hl_state[0] == k_hl:
                                w_s.change_var("rL", k_hl)
                        elif not is_ei_slot and try_fold_a(ins):
                            pass
                        else:
                            flush_a(w_s)
                            pre_fn = None
                            post_fn = None
                            if check_timing_io:
                                add_pre = base_cyc + cum - fl_ref[0]
                                def pre_fn(w_m: BlockWriter, reg_hi: str, _pc=ins.addr, _ap=add_pre):
                                    reg_v = rH if reg_hi == "rH" else (rB if reg_hi == "rB" else rD)
                                    w_m.if_(reg_v.eq(255), lambda w: (
                                        w.call(pre_proc, _pc, _ap),
                                        w.if_(irqHit.eq(1), lambda w: w.stop_this_script()),
                                    ))
                                if not is_ei_slot and not (is_block_exit and idx == n_ins - 1):
                                    add_post = base_cyc + cum + ins.cycles - fl_ref[0]
                                    def post_fn(w_m: BlockWriter, _nxt=(ins.addr + ins.length) & 0xFFFF, _ap=add_post):
                                        w_m.if_(op_and(cycLim.eq(0), imeDly.eq(0)), lambda w: (
                                            w.call(post_proc, _nxt, _ap),
                                            w.if_(irqHit.eq(1), lambda w: w.stop_this_script()),
                                        ))
                            emit_static_instr(w_s, ins, skip_term=skip_term, pre_io_fn=pre_fn, post_io_fn=post_fn)

                        cum += ins.cycles
                        is_ind_w = (
                            ins.op in _IND_W_OPS
                            or (ins.op == 0xCB and (ins.cb & 7) == 6 and (ins.cb >> 6) != 1)
                        )
                        if is_cgb and (
                            (ins.op == 0xE0 and ins.imm8 == 0x55)
                            or (ins.op == 0xEA and ins.imm16 == 0xFF55)
                            or ins.op == 0xE2
                            or is_ind_w
                            or (ins.op == 0x08 and ins.imm16 >= 0xFEFF)
                        ):
                            rem_hdma_c = base_cyc + cum - fl_ref[0]
                            w_s.if_(hdmaRem.gt(0), lambda w: (
                                w.set_var("rPC", (ins.addr + ins.length) & 0xFFFF),
                                w.set_var("chkBB", 1),
                                *(
                                    [w.change_var("fbCyc", sl_cy + rem_hdma_c), w.set_var("sl.cy", 0)]
                                    if cyc_var == "sl.cy" else
                                    [w.change_var("fbCyc", rem_hdma_c)]
                                ),
                                w.stop_this_script(),
                            ))
                        if is_ei_slot:
                            flush_a(w_s)
                            w_s.if_(imeDly.gt(0), lambda w: (
                                w.call("eiStep", (ins.addr + ins.length) & 0xFFFF, ins.cycles),
                                w.stop_this_script(),
                            ))
                        is_dir_post_w = (
                            ins.op == 0xE2
                            or (ins.op == 0xE0 and ins.imm8 in (0x02, 0x07, 0x0F, 0x40, 0x41, 0x45, 0xFF))
                            or (ins.op == 0xEA and ins.imm16 in (0xFF02, 0xFF07, 0xFF0F, 0xFF40, 0xFF41, 0xFF45, 0xFFFF))
                            or (ins.op == 0x08 and ins.imm16 >= 0xFEFF)
                        )
                        if check_timing_io and not (is_block_exit and idx == n_ins - 1) and (is_dir_post_w or (is_ei_slot and is_ind_w)):
                            post_c = base_cyc + cum - fl_ref[0]
                            w_s.if_(cycLim.eq(0), lambda w: (
                                w.call(post_proc, (ins.addr + ins.length) & 0xFFFF, post_c),
                                w.if_(irqHit.eq(1), lambda w: w.stop_this_script()),
                            ))

                    flush_a(w_s)
                    return ret_cond

                def emit_ir_list(
                    w_in: BlockWriter,
                    nodes: List,
                    cyc_var: str,
                    is_root: bool = False,
                    fast_hl_state: Optional[List[int]] = None,
                    tail_br: Optional[Instr] = None,
                    base_cyc: int = 0,
                    has_tail: bool = False,
                ) -> Optional[Expr]:
                    next_if_cond: Optional[Expr] = None
                    tail_cond: Optional[Expr] = None
                    cur_cyc = base_cyc
                    for nidx, nd in enumerate(nodes):
                        if isinstance(nd, IRSeq):
                            f_br = None
                            if nidx + 1 < len(nodes) and not isinstance(nodes[nidx + 1], IRSeq):
                                f_br = nodes[nidx + 1].br_instr
                            elif nidx == len(nodes) - 1 and tail_br is not None:
                                f_br = tail_br
                            c_res = emit_folded_seq(
                                w_in,
                                nd.instrs,
                                skip_term=True,
                                allow_ei_first=(is_root and nidx == 0),
                                check_timing_io=True,
                                flushed_ref=[0],
                                fast_hl_state=fast_hl_state,
                                fuse_tail_br=f_br,
                                cyc_var=cyc_var,
                                base_cyc=cur_cyc,
                                is_block_exit=(is_root and nidx == len(nodes) - 1 and not has_tail),
                            )
                            cur_cyc += sum(ins.cycles for ins in nd.instrs)
                            if nidx + 1 < len(nodes) and not isinstance(nodes[nidx + 1], IRSeq):
                                next_if_cond = c_res
                            elif nidx == len(nodes) - 1 and tail_br is not None:
                                tail_cond = c_res
                        else:
                            t_cyc = 4 + _ir_spine_cyc(nd.taken_nodes)
                            f_cyc = _ir_spine_cyc(nd.fall_nodes)
                            cond = next_if_cond if next_if_cond is not None else cc_expr((nd.br_instr.op >> 3) & 3)
                            next_if_cond = None
                            br_c = cur_cyc + nd.br_instr.cycles
                            def _arm(nodes_a: List, add_c: int, arm_base: int):
                                def fn(wa: BlockWriter):
                                    if nodes_a:
                                        emit_ir_list(wa, nodes_a, cyc_var, is_root=False, base_cyc=arm_base, has_tail=True)
                                    if add_c:
                                        wa.change_var(cyc_var, add_c)
                                return fn
                            w_in.if_else(cond, _arm(nd.taken_nodes, t_cyc, br_c + 4), _arm(nd.fall_nodes, f_cyc, br_c))
                            cur_cyc = br_c
                    return tail_cond

                tail_ins = block.ir_tail if block.ir_nodes is not None else block.instrs[-1]

                if block.is_self_loop and tail_ins is not None and tail_ins.op in (0x20, 0x28, 0x30, 0x38, 0xC2, 0xCA, 0xD2, 0xDA):
                    # Batched Interrupt-Safe Self-Loop (cycLim tickHW batching, 1-op repeat_until!)
                    flush_entry_fb(w)
                    last_cc = (tail_ins.op >> 3) & 3
                    done = L("sl.dn"); sl_cy = L("sl.cy"); sl_lim = L("sl.lm")
                    w.set_var("sl.dn", 0); w.set_var("sl.cy", 0); w.set_var("irqHit", 0)
                    w.set_var("sl.lm", frameT0 + cpuBud - 0.001)

                    def make_sl_taken(rem_c: int):
                        def sl_taken(w_t: BlockWriter):
                            w_t.change_var("sl.cy", rem_c + 4)
                            if touches_hw:
                                w_t.set_var("rPC", block.start_pc)
                                w_t.call("tickHW", sl_cy)
                                w_t.set_var("sl.cy", 0)
                                w_t.if_(op_or(irqHit.eq(1), op_or(cyc.ge(frameLim), timer_().gt(sl_lim))), lambda w: w.set_var("sl.dn", 1))
                            else:
                                w_t.if_(op_or(sl_cy.gt(cycLim), op_and(sl_cy.gt(159), timer_().gt(sl_lim))), lambda w: (
                                    w.set_var("rPC", block.start_pc),
                                    w.call("tickHW", sl_cy),
                                    w.set_var("sl.cy", 0),
                                    w.if_(op_or(irqHit.eq(1), op_or(cyc.ge(frameLim), timer_().gt(sl_lim))), lambda w: w.set_var("sl.dn", 1)),
                                ))
                        return sl_taken

                    def make_sl_not_taken(rem_c: int):
                        def sl_not_taken(w_n: BlockWriter):
                            w_n.set_var("sl.dn", 2)
                            w_n.set_var("rPC", block.end_pc)
                            w_n.change_var("fbCyc", sl_cy + rem_c)
                            w_n.set_var("sl.cy", 0)
                            w_n.if_(fbCyc.gt(cycLim), lambda w: (w.call("tickHW", fbCyc), w.set_var("fbCyc", 0)))
                        return sl_not_taken

                    # Check eligibility for WRAM0 multi-(HL+) burst optimization!
                    k_hl = 0
                    if not touches_hw and not any(_touches_hl_other(ins) for ins in block.all_instrs()):
                        if block.ir_nodes is not None:
                            def _ir_arm_has_hl(nds: List) -> bool:
                                for nd in nds:
                                    if isinstance(nd, IRSeq):
                                        if any(ins.op in (0x22, 0x2A) for ins in nd.instrs):
                                            return True
                                    elif _ir_arm_has_hl(nd.taken_nodes) or _ir_arm_has_hl(nd.fall_nodes):
                                        return True
                                return False
                            if not any(_ir_arm_has_hl(nd.taken_nodes) or _ir_arm_has_hl(nd.fall_nodes) for nd in block.ir_nodes if not isinstance(nd, IRSeq)):
                                k_hl = sum(1 for nd in block.ir_nodes if isinstance(nd, IRSeq) for ins in nd.instrs if ins.op in (0x22, 0x2A))
                        else:
                            k_hl = sum(1 for ins in block.instrs[:-1] if ins.op in (0x22, 0x2A))
                    all_list = block.all_instrs()
                    if not (2 <= k_hl <= 8 and all_list and all_list[0].op not in (0x22, 0x2A)):
                        k_hl = 0

                    def emit_sl_once(wb: BlockWriter, fast_hl: bool):
                        hl_st = [0, k_hl] if fast_hl else None
                        sl_fl = [0]
                        if block.ir_nodes is not None:
                            t_cond = emit_ir_list(wb, block.ir_nodes, "sl.cy", is_root=True, fast_hl_state=hl_st, tail_br=tail_ins, has_tail=True)
                        else:
                            t_cond = emit_folded_seq(
                                wb,
                                block.instrs[:-1],
                                skip_term=False,
                                allow_ei_first=(len(block.instrs) >= 2),
                                check_timing_io=True,
                                flushed_ref=sl_fl,
                                fast_hl_state=hl_st,
                                fuse_tail_br=tail_ins,
                                cyc_var="sl.cy",
                                is_block_exit=False,
                            )
                        rem_c = tot_cyc - sl_fl[0]
                        wb.if_else(t_cond if t_cond is not None else cc_expr(last_cc), make_sl_taken(rem_c), make_sl_not_taken(rem_c))

                    def sl_body(wb: BlockWriter):
                        if k_hl > 0:
                            wb.if_else(op_and(rH.gt(191), op_and(rH.lt(208), rL.lt(256 - k_hl))),
                                lambda wf: emit_sl_once(wf, True),
                                lambda ws: emit_sl_once(ws, False))
                        else:
                            emit_sl_once(wb, False)

                    w.repeat_until(done.gt(0), sl_body)
                    w.if_(done.eq(2), lambda w: emit_chain(w, block, block.end_pc))
                    return

                # Standard straight-line / branching / diamond-fused basic block!
                if touches_hw:
                    flush_entry_fb(w)

                if block.ir_nodes is not None:
                    last_ins = block.ir_tail
                    last_op = last_ins.op if last_ins is not None else -1
                    nxt = ((last_ins.addr + last_ins.length) & 0xFFFF) if last_ins is not None else block.end_pc

                    def emit_fb_flush_ir(w_e: BlockWriter, extra_c: int = 0):
                        w_e.set_var("irqHit", 0)
                        w_e.change_var("fbCyc", tot_cyc + extra_c if extra_c else tot_cyc)
                        w_e.if_(fbCyc.gt(cycLim), lambda w: (w.call("tickHW", fbCyc), w.set_var("fbCyc", 0)))

                    tail_br_arg = last_ins if (last_ins is not None and last_op in (0x20, 0x28, 0x30, 0x38, 0xC2, 0xCA, 0xD2, 0xDA)) else None
                    t_cond = emit_ir_list(w, block.ir_nodes, "fbCyc", is_root=True, tail_br=tail_br_arg, has_tail=(last_ins is not None))
                    if last_ins is not None and last_op in (0x20, 0x28, 0x30, 0x38):
                        tgt = (nxt + last_ins.rel8) & 0xFFFF
                        w.if_else(t_cond if t_cond is not None else cc_expr((last_op >> 3) & 3),
                            lambda w: (w.set_var("rPC", tgt), emit_fb_flush_ir(w, extra_c=4), emit_chain(w, block, tgt)),
                            lambda w: (w.set_var("rPC", nxt), emit_fb_flush_ir(w), emit_chain(w, block, nxt)))
                        return
                    if last_ins is not None and last_op in (0xC2, 0xCA, 0xD2, 0xDA):
                        w.if_else(t_cond if t_cond is not None else cc_expr((last_op >> 3) & 3),
                            lambda w: (w.set_var("rPC", last_ins.imm16), emit_fb_flush_ir(w, extra_c=4), emit_chain(w, block, last_ins.imm16)),
                            lambda w: (w.set_var("rPC", nxt), emit_fb_flush_ir(w), emit_chain(w, block, nxt)))
                        return
                    if last_ins is not None:
                        emit_static_instr(w, last_ins)
                    else:
                        w.set_var("rPC", block.end_pc)
                    emit_fb_flush_ir(w)
                    if last_op == 0xC3:
                        emit_chain(w, block, last_ins.imm16)
                    elif last_op == 0x18:
                        emit_chain(w, block, (nxt + last_ins.rel8) & 0xFFFF)
                    else:
                        emit_chain(w, block, block.end_pc)
                    return

                last_ins = block.instrs[-1]
                last_op = last_ins.op
                nxt = (last_ins.addr + last_ins.length) & 0xFFFF
                flushed_ref = [0]

                def emit_seq_with_div_ei(w_s: BlockWriter, ins_list: List[Instr], fuse_br: Optional[Instr] = None, is_block_exit: bool = True) -> Optional[Expr]:
                    return emit_folded_seq(
                        w_s,
                        ins_list,
                        skip_term=False,
                        allow_ei_first=(len(block.instrs) >= 2),
                        check_timing_io=True,
                        flushed_ref=flushed_ref,
                        fuse_tail_br=fuse_br,
                        is_block_exit=is_block_exit,
                    )

                def emit_fb_flush_end(w_e: BlockWriter, extra_c: int = 0, force_flush: bool = False):
                    rem = tot_cyc - flushed_ref[0]
                    w_e.set_var("irqHit", 0)
                    w_e.change_var("fbCyc", rem + extra_c if extra_c else rem)
                    if force_flush or touches_hw or last_op in (0x76, 0x10, 0xFB, 0xD9):
                        w_e.call("tickHW", fbCyc)
                        w_e.set_var("fbCyc", 0)
                    else:
                        w_e.if_(fbCyc.gt(cycLim), lambda w: (w.call("tickHW", fbCyc), w.set_var("fbCyc", 0)))

                if last_op in (0x20, 0x28, 0x30, 0x38):
                    t_cond = emit_seq_with_div_ei(w, block.instrs[:-1], fuse_br=last_ins, is_block_exit=False)
                    tgt = (nxt + last_ins.rel8) & 0xFFFF
                    w.if_else(t_cond if t_cond is not None else cc_expr((last_op >> 3) & 3),
                        lambda w: (w.set_var("rPC", tgt), emit_fb_flush_end(w, extra_c=4), emit_chain(w, block, tgt)),
                        lambda w: (w.set_var("rPC", nxt), emit_fb_flush_end(w), emit_chain(w, block, nxt)))
                    return

                if last_op in (0xC2, 0xCA, 0xD2, 0xDA):
                    t_cond = emit_seq_with_div_ei(w, block.instrs[:-1], fuse_br=last_ins, is_block_exit=False)
                    w.if_else(t_cond if t_cond is not None else cc_expr((last_op >> 3) & 3),
                        lambda w: (w.set_var("rPC", last_ins.imm16), emit_fb_flush_end(w, extra_c=4), emit_chain(w, block, last_ins.imm16)),
                        lambda w: (w.set_var("rPC", nxt), emit_fb_flush_end(w), emit_chain(w, block, nxt)))
                    return

                emit_seq_with_div_ei(w, block.instrs)
                term_ops = {
                    0xC3, 0x18, 0xE9, 0xC9, 0xD9, 0xCD, 0x76, 0x10, 0xFB,
                    0x20, 0x28, 0x30, 0x38, 0xC2, 0xCA, 0xD2, 0xDA,
                    0xC4, 0xCC, 0xD4, 0xDC, 0xC0, 0xC8, 0xD0, 0xD8,
                    0xC7, 0xCF, 0xD7, 0xDF, 0xE7, 0xEF, 0xF7, 0xFF,
                }
                if last_op not in term_ops:
                    w.set_var("rPC", block.end_pc)
                emit_fb_flush_end(w)

                if last_op == 0xC3:
                    emit_chain(w, block, last_ins.imm16)
                elif last_op == 0x18:
                    emit_chain(w, block, (nxt + last_ins.rel8) & 0xFFFF)
                elif last_op == 0xCD:
                    emit_chain(w, block, last_ins.imm16)
                    if nxt < 0x8000 and ((0 if nxt < 0x4000 else block.bank) << 16 | nxt) in compiled_map:
                        w.if_(rPC.eq(nxt), lambda w: emit_chain(w, block, nxt, force_bank_check=True))
                elif (last_op & 0xC7) == 0xC7:
                    emit_chain(w, block, last_op & 0x38)
                    if nxt < 0x8000 and ((0 if nxt < 0x4000 else block.bank) << 16 | nxt) in compiled_map:
                        w.if_(rPC.eq(nxt), lambda w: emit_chain(w, block, nxt, force_bank_check=True))
                elif last_op not in term_ops:
                    emit_chain(w, block, block.end_pc)
            return def_bb
        pb.define_proc(eng, f"bb_{bi}", make_bb_fn(bb))

    # =========================================================================
    # 9. O(log N) LEAF-ONLY `<` BINARY-SEARCH STATIC DISPATCHER!
    # =========================================================================
    def def_dispatchStatic(w: BlockWriter):
        if not blocks:
            w.set_var("chkBB", 0); w.call("execFallback")
            return
        w.if_else(rPC.lt(16384),
            lambda w: w.set_var("bKey", rom0Bank * 65536 + rPC if mbc1_remap0 else rPC),
            lambda w: w.set_var("bKey", romBankMod * 65536 + rPC))

        def emit_bst(w_in: BlockWriter, lo: int, hi: int):
            if lo > hi:
                w_in.set_var("chkBB", 0); w_in.call("execFallback")
                return
            if lo == hi:
                w_in.if_else(bKey.eq(blocks[lo].key),
                    lambda w: w.call(f"bb_{lo}"),
                    lambda w: (w.set_var("chkBB", 0), w.call("execFallback")))
                return
            mid = (lo + hi + 1) // 2
            w_in.if_else(bKey.lt(blocks[mid].key),
                lambda w: emit_bst(w, lo, mid - 1),
                lambda w: emit_bst(w, mid, hi))

        emit_bst(w, 0, len(blocks) - 1)
    pb.define_proc(eng, "dispatchStatic", def_dispatchStatic)

    # =========================================================================
    # 10. PIXEL-EXACT 30 FPS PPU (DMG/CGB PALETTES, SPLITS, 0x80 PRIO, OAM DIFF, MAP_COS/MT)
    # =========================================================================
    def def_snapLine0(w: BlockWriter):
        i = L("sl0.i")
        w.set_var("ls0.lc", s0_lc); w.set_var("ls0.sx", s0_sx); w.set_var("ls0.sy", s0_sy)
        w.set_var("ls0.wx", s0_wx); w.set_var("ls0.wy", s0_wy)
        w.set_var("ls0.bp", s0_bp); w.set_var("ls0.o0", s0_o0); w.set_var("ls0.o1", s0_o1)
        w.set_var("s0.lc", eng.item("IO", 0x41))
        w.set_var("s0.sx", eng.item("IO", 0x44))
        w.set_var("s0.sy", eng.item("IO", 0x43))
        w.set_var("s0.wx", eng.item("IO", 0x4C) - 7)
        w.set_var("s0.wy", eng.item("IO", 0x4B))
        w.set_var("s0.bp", eng.item("IO", 0x48))
        w.set_var("s0.o0", eng.item("IO", 0x49))
        w.set_var("s0.o1", eng.item("IO", 0x4A))
        w.if_(op_or(eng.list_len("curSplit").gt(0), eng.list_len("lastSplit").gt(0)), lambda w: (
            w.delete_all("lastSplit"),
            w.if_(eng.list_len("curSplit").gt(0), lambda w: (
                w.set_var("sl0.i", 1),
                w.repeat(eng.list_len("curSplit"), lambda w: (
                    w.add_to_list("lastSplit", eng.item("curSplit", i)),
                    w.change_var("sl0.i", 1),
                )),
                w.delete_all("curSplit"),
            )),
        ))
        if is_cgb:
            w.if_(op_or(eng.list_len("lastSplit").gt(0), op_or(s0CramDirty.eq(1), op_or(cramMidDirty.eq(1), eng.list_len("SPLIT_CRAM").gt(0)))), lambda w: (
                w.set_var("sl0.i", 1),
                w.repeat(128, lambda w: (
                    w.replace_item("LS0_CRAM", i, eng.item("S0_CRAM", i)),
                    w.change_var("sl0.i", 1),
                )),
                w.set_var("sl0.i", 1),
                w.repeat(64, lambda w: (
                    w.replace_item("LS0_RGB24", i, eng.item("S0_RGB24", i)),
                    w.change_var("sl0.i", 1),
                )),
                w.set_var("sl0.i", 1),
                w.repeat(24, lambda w: (
                    w.replace_item("LS0_PAL_KEY", i, eng.item("S0_PAL_KEY", i)),
                    w.change_var("sl0.i", 1),
                )),
            ))
            w.if_(op_or(s0CramDirty.eq(1), op_or(cramMidDirty.eq(1), eng.list_len("SPLIT_CRAM").gt(0))), lambda w: (
                w.set_var("sl0.i", 1),
                w.repeat(64, lambda w: (
                    w.replace_item("S0_CRAM", i, eng.item("BG_CRAM", i)),
                    w.replace_item("S0_CRAM", i + 64, eng.item("OBJ_CRAM", i)),
                    w.replace_item("S0_RGB24", i, eng.item("CGB_RGB24", i)),
                    w.change_var("sl0.i", 1),
                )),
                w.set_var("sl0.i", 1),
                w.repeat(8, lambda w: (
                    w.replace_item("S0_PAL_KEY", i, eng.item("BG_PAL_KEY", i)),
                    w.replace_item("S0_PAL_KEY", i + 8, eng.item("BG_T0_PAL_KEY", i)),
                    w.replace_item("S0_PAL_KEY", i + 16, eng.item("OBJ_PAL_KEY", i)),
                    w.change_var("sl0.i", 1),
                )),
            ))
            w.if_(op_or(eng.list_len("SPLIT_CRAM").gt(0), eng.list_len("LSPLIT_CRAM").gt(0)), lambda w: (
                w.delete_all("LSPLIT_CRAM"),
                w.delete_all("LSPLIT_RGB24"),
                w.delete_all("LSPLIT_PAL_KEY"),
                w.if_(eng.list_len("SPLIT_CRAM").gt(0), lambda w2: (
                    w2.set_var("sl0.i", 1),
                    w2.repeat(eng.list_len("SPLIT_CRAM"), lambda w3: (
                        w3.add_to_list("LSPLIT_CRAM", eng.item("SPLIT_CRAM", i)),
                        w3.change_var("sl0.i", 1),
                    )),
                    w2.set_var("sl0.i", 1),
                    w2.repeat(eng.list_len("SPLIT_RGB24"), lambda w3: (
                        w3.add_to_list("LSPLIT_RGB24", eng.item("SPLIT_RGB24", i)),
                        w3.change_var("sl0.i", 1),
                    )),
                    w2.set_var("sl0.i", 1),
                    w2.repeat(eng.list_len("SPLIT_PAL_KEY"), lambda w3: (
                        w3.add_to_list("LSPLIT_PAL_KEY", eng.item("SPLIT_PAL_KEY", i)),
                        w3.change_var("sl0.i", 1),
                    )),
                    w2.delete_all("SPLIT_CRAM"),
                    w2.delete_all("SPLIT_RGB24"),
                    w2.delete_all("SPLIT_PAL_KEY"),
                )),
            ))
            w.set_var("cramMidDirty", 0)
            w.set_var("s0CramDirty", 0)
    pb.define_proc(eng, "snapLine0", def_snapLine0)

    def def_recordSplit(w: BlockWriter):
        isCram = eng.arg("isCram")
        ey, n, cid, k, base = [L(nm) for nm in ("rs.ey", "rs.n", "rs.cid", "rs.k", "rs.bs")]
        w.if_else(lyCnt.lt(80), lambda w: w.set_var("rs.ey", eng.item("IO", 0x45)),
                  lambda w: w.set_var("rs.ey", eng.item("IO", 0x45) + 1))
        w.if_(ey.lt(144), lambda w: (
            w.set_var("rs.n", eng.list_len("curSplit")),
            w.if_(n.eq(0), lambda w: (
                w.add_to_list("curSplit", 0),
                w.add_to_list("curSplit", s0_lc),
                w.add_to_list("curSplit", s0_sx),
                w.add_to_list("curSplit", s0_sy),
                w.add_to_list("curSplit", s0_wx),
                w.add_to_list("curSplit", s0_wy),
                w.add_to_list("curSplit", s0_bp),
                w.add_to_list("curSplit", s0_o0),
                w.add_to_list("curSplit", s0_o1),
                w.add_to_list("curSplit", 0),
                w.set_var("rs.n", 10),
            )),
            w.set_var("rs.cid", 0),
            *(
                [
                    w.if_(cramMidDirty.eq(1), lambda w: (
                        w.if_else(isCram.eq(1),
                            lambda w: (
                                w.if_else(op_and(eng.item("curSplit", n - 9).eq(ey), eng.item("curSplit", n).gt(0)),
                                    lambda w: (
                                        w.set_var("rs.cid", eng.item("curSplit", n)),
                                        w.set_var("rs.bs", (cid - 1) * 128),
                                        w.set_var("rs.k", 1),
                                        w.repeat(64, lambda w: (
                                            w.replace_item("SPLIT_CRAM", base + k, eng.item("BG_CRAM", k)),
                                            w.replace_item("SPLIT_CRAM", base + 64 + k, eng.item("OBJ_CRAM", k)),
                                            w.replace_item("SPLIT_RGB24", (cid - 1) * 64 + k, eng.item("CGB_RGB24", k)),
                                            w.change_var("rs.k", 1),
                                        )),
                                        w.set_var("rs.bs", (cid - 1) * 24),
                                        w.set_var("rs.k", 1),
                                        w.repeat(8, lambda w: (
                                            w.replace_item("SPLIT_PAL_KEY", base + k, eng.item("BG_PAL_KEY", k)),
                                            w.replace_item("SPLIT_PAL_KEY", base + 8 + k, eng.item("BG_T0_PAL_KEY", k)),
                                            w.replace_item("SPLIT_PAL_KEY", base + 16 + k, eng.item("OBJ_PAL_KEY", k)),
                                            w.change_var("rs.k", 1),
                                        )),
                                    ),
                                    lambda w: (
                                        w.set_var("rs.k", 1),
                                        w.repeat(64, lambda w: (w.add_to_list("SPLIT_CRAM", eng.item("BG_CRAM", k)), w.change_var("rs.k", 1))),
                                        w.set_var("rs.k", 1),
                                        w.repeat(64, lambda w: (w.add_to_list("SPLIT_CRAM", eng.item("OBJ_CRAM", k)), w.change_var("rs.k", 1))),
                                        w.set_var("rs.k", 1),
                                        w.repeat(64, lambda w: (w.add_to_list("SPLIT_RGB24", eng.item("CGB_RGB24", k)), w.change_var("rs.k", 1))),
                                        w.set_var("rs.k", 1),
                                        w.repeat(8, lambda w: (w.add_to_list("SPLIT_PAL_KEY", eng.item("BG_PAL_KEY", k)), w.change_var("rs.k", 1))),
                                        w.set_var("rs.k", 1),
                                        w.repeat(8, lambda w: (w.add_to_list("SPLIT_PAL_KEY", eng.item("BG_T0_PAL_KEY", k)), w.change_var("rs.k", 1))),
                                        w.set_var("rs.k", 1),
                                        w.repeat(8, lambda w: (w.add_to_list("SPLIT_PAL_KEY", eng.item("OBJ_PAL_KEY", k)), w.change_var("rs.k", 1))),
                                        w.set_var("rs.cid", floor_(eng.list_len("SPLIT_CRAM") / 128)),
                                    )),
                            ),
                            lambda w: w.if_(eng.list_len("SPLIT_CRAM").gt(0), lambda w: w.set_var("rs.cid", eng.item("curSplit", n)))),
                    ))
                ] if is_cgb else []
            ),
            w.if_else(eng.item("curSplit", n - 9).eq(ey),
                lambda w: (
                    w.replace_item("curSplit", n - 8, eng.item("IO", 0x41)),
                    w.replace_item("curSplit", n - 7, eng.item("IO", 0x44)),
                    w.replace_item("curSplit", n - 6, eng.item("IO", 0x43)),
                    w.replace_item("curSplit", n - 5, eng.item("IO", 0x4C) - 7),
                    w.replace_item("curSplit", n - 4, eng.item("IO", 0x4B)),
                    w.replace_item("curSplit", n - 3, eng.item("IO", 0x48)),
                    w.replace_item("curSplit", n - 2, eng.item("IO", 0x49)),
                    w.replace_item("curSplit", n - 1, eng.item("IO", 0x4A)),
                    w.replace_item("curSplit", n, cid),
                ),
                lambda w: (
                    w.add_to_list("curSplit", ey),
                    w.add_to_list("curSplit", eng.item("IO", 0x41)),
                    w.add_to_list("curSplit", eng.item("IO", 0x44)),
                    w.add_to_list("curSplit", eng.item("IO", 0x43)),
                    w.add_to_list("curSplit", eng.item("IO", 0x4C) - 7),
                    w.add_to_list("curSplit", eng.item("IO", 0x4B)),
                    w.add_to_list("curSplit", eng.item("IO", 0x48)),
                    w.add_to_list("curSplit", eng.item("IO", 0x49)),
                    w.add_to_list("curSplit", eng.item("IO", 0x4A)),
                    w.add_to_list("curSplit", cid),
                )),
        ))
    pb.define_proc(eng, "recordSplit", def_recordSplit)

    def def_resolveTile(w: BlockWriter):
        """O(1) Open-Addressing Tile Hash Lookup (4x unrolled hash + 1.3 probes avg vs 850-item scan!)."""
        ts = eng.arg("ts")
        off, h, i, sl, k, idx = [L(nm) for nm in ("rt.o", "rt.h", "rt.i", "rt.s", "rt.k", "rt.x")]
        if is_cgb:
            w.if_else(ts.gt(384), lambda w: w.set_var("rt.o", 8192 + (ts - 385) * 16 + 1), lambda w: w.set_var("rt.o", (ts - 1) * 16 + 1))
        else:
            w.set_var("rt.o", (ts - 1) * 16 + 1)
        w.set_var("rt.h", 0); w.set_var("rt.i", 0)
        w.repeat(4, lambda w: (
            w.set_var("rt.h", (h * HASH_MUL + eng.item("VRAM", off + i) + 1) % HASH_MOD),
            w.set_var("rt.h", (h * HASH_MUL + eng.item("VRAM", off + i + 1) + 1) % HASH_MOD),
            w.set_var("rt.h", (h * HASH_MUL + eng.item("VRAM", off + i + 2) + 1) % HASH_MOD),
            w.set_var("rt.h", (h * HASH_MUL + eng.item("VRAM", off + i + 3) + 1) % HASH_MOD),
            w.change_var("rt.i", 4),
        ))
        w.if_(h.eq(0), lambda w: w.set_var("rt.h", 1))
        w.replace_item("tileHash", ts, h)
        w.set_var("rt.s", (h % ht_size) + 1)
        w.set_var("rt.k", eng.item("HT_KEY", sl))
        w.repeat_until(op_or(k.eq(0), k.eq(h)), lambda w: (
            w.set_var("rt.s", (sl % ht_size) + 1),
            w.set_var("rt.k", eng.item("HT_KEY", sl)),
        ))
        w.if_else(k.eq(h),
            lambda w: (
                w.set_var("rt.x", eng.item("HT_VAL", sl)),
                w.replace_item("tileCos", ts, cmap["bg_tile_0"] + idx - 1),
                w.replace_item("tileSpCos", ts, cmap["sp_tile_0"] + idx - 1),
            ),
            lambda w: (
                w.replace_item("tileCos", ts, 0),
                w.replace_item("tileSpCos", ts, 0),
            ))
        w.replace_item("tileDirty", ts, 0)
        w.replace_item("tileVer", ts, (eng.item("tileVer", ts) + 1) % 4096)
        w.change_var("mapEpoch", 1)
        if has_mt:
            w.change_var("mtEpoch", 1)
    pb.define_proc(eng, "resolveTile", def_resolveTile)

    if has_vht:
        def def_resolveVar(w: BlockWriter):
            th, ph, tr0, yf = [eng.arg(k) for k in ("th", "ph", "tr0", "yf")]
            vh, sl, k = [L(nm) for nm in ("rv.h", "rv.s", "rv.k")]
            w.set_var("rv.h", (((th * HASH_MUL + ph + 1) % HASH_MOD) * HASH_MUL + (tr0 * 2 + yf + 1)) % HASH_MOD)
            w.if_(vh.eq(0), lambda w: w.set_var("rv.h", 1))
            w.set_var("rv.s", (vh % vht_size) + 1)
            w.set_var("rv.k", eng.item("VHT_KEY", sl))
            w.repeat_until(op_or(k.eq(0), k.eq(vh)), lambda w: (
                w.set_var("rv.s", (sl % vht_size) + 1),
                w.set_var("rv.k", eng.item("VHT_KEY", sl)),
            ))
            w.if_else(k.eq(vh),
                lambda w: w.set_var("retCos", eng.item("VHT_VAL", sl)),
                lambda w: w.set_var("retCos", 0))
        pb.define_proc(eng, "resolveVar", def_resolveVar)

    def _emit_cgb_pal_key_load(w_in: BlockWriter, dst_var: str, cram_id_expr: Expr, slot_off_expr: Expr):
        """Load 1-based CGB palette key from live/S0/LS0/SPLIT/LSPLIT lists based on cramId."""
        w_in.if_else(cram_id_expr.eq(0),
            lambda w: (
                w.if_else(slot_off_expr.lt(8),
                    lambda w2: w2.set_var(dst_var, eng.item("BG_PAL_KEY", slot_off_expr + 1)),
                    lambda w2: w2.if_else(slot_off_expr.lt(16),
                        lambda w3: w3.set_var(dst_var, eng.item("BG_T0_PAL_KEY", slot_off_expr - 7)),
                        lambda w3: w3.set_var(dst_var, eng.item("OBJ_PAL_KEY", slot_off_expr - 15)))),
            ),
            lambda w: w.if_else(cram_id_expr.eq(1),
                lambda w2: w2.set_var(dst_var, eng.item("S0_PAL_KEY", slot_off_expr + 1)),
                lambda w2: w2.if_else(cram_id_expr.eq(2),
                    lambda w3: w3.set_var(dst_var, eng.item("LS0_PAL_KEY", slot_off_expr + 1)),
                    lambda w3: w3.if_else(cram_id_expr.lt(1000),
                        lambda w4: w4.set_var(dst_var, eng.item("SPLIT_PAL_KEY", (cram_id_expr - 3) * 24 + slot_off_expr + 1)),
                        lambda w4: w4.set_var(dst_var, eng.item("LSPLIT_PAL_KEY", (cram_id_expr - 1001) * 24 + slot_off_expr + 1))))))

    def _emit_cgb_rgb24_load(w_in: BlockWriter, pk_expr: Expr, base_var: str, c0_n: str, c1_n: str, c2_n: str, c3_n: str):
        rb_e = L(base_var)
        def _rd(wr: BlockWriter, lst_n: str):
            wr.set_var(c0_n, eng.item(lst_n, rb_e + 1))
            wr.set_var(c1_n, eng.item(lst_n, rb_e + 2))
            wr.set_var(c2_n, eng.item(lst_n, rb_e + 3))
            wr.set_var(c3_n, eng.item(lst_n, rb_e + 4))
        w_in.if_else(pk_expr.lt(17),
            lambda w: (w.set_var(base_var, (pk_expr - 1) * 4), _rd(w, "CGB_RGB24")),
            lambda w: w.if_else(pk_expr.lt(33),
                lambda w2: (w2.set_var(base_var, (pk_expr - 17) * 4), _rd(w2, "S0_RGB24")),
                lambda w2: w2.if_else(pk_expr.lt(49),
                    lambda w3: (w3.set_var(base_var, (pk_expr - 33) * 4), _rd(w3, "LS0_RGB24")),
                    lambda w3: w3.if_else(pk_expr.lt(16000),
                        lambda w4: (w4.set_var(base_var, floor_((pk_expr - 49) / 16) * 64 + ((pk_expr - 1) % 16) * 4), _rd(w4, "SPLIT_RGB24")),
                        lambda w4: (w4.set_var(base_var, floor_((pk_expr - 16017) / 16) * 64 + ((pk_expr - 1) % 16) * 4), _rd(w4, "LSPLIT_RGB24"))))))

    def def_resBgCell(w: BlockWriter):
        mp, tb, bp, t0 = [eng.arg(k) for k in ("mp", "tb", "bp", "t0")]
        ts, ba, xf, yf, pal, ph = [L(k) for k in ("rc.ts", "rc.ba", "rc.xf", "rc.yf", "rc.pl", "rc.ph")]
        w.set_var("rc.ts", eng.item("S_TID", tb + eng.item("VRAM", mp)))
        if is_cgb:
            w.set_var("rc.ba", eng.item("VRAM", mp + 8192))
            w.change_var("rc.ts", eng.item("B_VBK", ba + 1))
            w.set_var("rc.xf", eng.item("B_XFL", ba + 1))
            w.set_var("rc.yf", eng.item("B_YFL", ba + 1))
            w.set_var("rc.pl", ba % 8)
        else:
            w.set_var("rc.xf", 0); w.set_var("rc.yf", 0); w.set_var("rc.pl", 0)
        w.if_(eng.item("tileDirty", ts).eq(1), lambda w: w.call("resolveTile", ts))
        if not is_cgb:
            w.if_else(t0.eq(0),
                lambda w: w.if_else(op_and(bp.eq(228), yf.eq(0)),
                    lambda w: w.set_var("retCos", eng.item("tileCos", ts)),
                    lambda w: (
                        w.set_var("retCos", 0) if not has_vht else
                        w.call("resolveVar", eng.item("tileHash", ts), 256 + bp, 0, yf)
                    )),
                lambda w: w.if_else(op_and(floor_(bp / 4).eq(57), yf.eq(0)),
                    lambda w: w.set_var("retCos", eng.item("tileSpCos", ts)),
                    lambda w: (
                        w.set_var("retCos", 0) if not has_vht else
                        w.call("resolveVar", eng.item("tileHash", ts), 512 + floor_(bp / 4) * 4, 1, yf)
                    )))
        else:
            w.if_else(cgbPalUsed.eq(0),
                lambda w: w.if_else(yf.eq(0),
                    lambda w: w.if_else(t0.eq(0),
                        lambda w: w.set_var("retCos", eng.item("tileCos", ts)),
                        lambda w: w.set_var("retCos", eng.item("tileSpCos", ts))),
                    lambda w: (
                        w.set_var("retCos", 0) if not has_vht else
                        w.call("resolveVar", eng.item("tileHash", ts), 484 + t0 * 256, t0, 1)
                    )),
                lambda w: (
                    w.set_var("retCos", 0) if not has_vht else (
                        _emit_cgb_pal_key_load(w, "rc.ph", L("rf.cr"), t0 * 8 + pal),
                        w.call("resolveVar", eng.item("tileHash", ts), ph, t0, yf),
                    )
                ))
        w.if_(op_and(xf.eq(1), retCos.gt(0)), lambda w: w.set_var("retCos", Expr("lit", 0) - retCos))
        w.if_(t0.eq(0), lambda w: (
            w.replace_item("MAP_COS", mp - 6144, retCos),
            w.replace_item("MAP_COS_EP", mp - 6144, mapEpoch),
        ))
    pb.define_proc(eng, "resBgCell", def_resBgCell)

    if has_mt:
        def def_resMtCell(w: BlockWriter):
            mp, mb, tb, bp = [eng.arg(k) for k in ("mp", "mb", "tb", "bp")]
            mx, my, m10, m01, m11 = [L(k) for k in ("rm.x", "rm.y", "rm.10", "rm.01", "rm.11")]
            c0, c1, c2, c3, k1, k2, h, sl = [L(k) for k in ("rm.c0", "rm.c1", "rm.c2", "rm.c3", "rm.k1", "rm.k2", "rm.h", "rm.s")]
            w.set_var("rm.x", (mp - mb) % 32)
            w.set_var("rm.y", floor_((mp - mb) / 32))
            w.set_var("rm.10", mb + my * 32 + ((mx + 1) % 32))
            w.set_var("rm.01", mb + ((my + 1) % 32) * 32 + mx)
            w.set_var("rm.11", mb + ((my + 1) % 32) * 32 + ((mx + 1) % 32))
            w.if_(eng.item("MAP_COS_EP", mp - 6144).ne(mapEpoch), lambda w: w.call("resBgCell", mp, tb, bp, 0))
            w.if_(eng.item("MAP_COS_EP", m10 - 6144).ne(mapEpoch), lambda w: w.call("resBgCell", m10, tb, bp, 0))
            w.if_(eng.item("MAP_COS_EP", m01 - 6144).ne(mapEpoch), lambda w: w.call("resBgCell", m01, tb, bp, 0))
            w.if_(eng.item("MAP_COS_EP", m11 - 6144).ne(mapEpoch), lambda w: w.call("resBgCell", m11, tb, bp, 0))
            w.set_var("rm.c0", eng.item("MAP_COS", mp - 6144))
            w.set_var("rm.c1", eng.item("MAP_COS", m10 - 6144))
            w.set_var("rm.c2", eng.item("MAP_COS", m01 - 6144))
            w.set_var("rm.c3", eng.item("MAP_COS", m11 - 6144))
            w.if_else(op_and(op_and(c0.ne(0), c1.ne(0)), op_and(c2.ne(0), c3.ne(0))),
                lambda w: (
                    *(
                        [] if is_cgb else [
                            w.if_else(op_and(op_and(c0.eq(cmap["bg_tile_0"]), c1.eq(cmap["bg_tile_0"])),
                                             op_and(c2.eq(cmap["bg_tile_0"]), c3.eq(cmap["bg_tile_0"]))),
                                lambda w2: w2.replace_item("MAP_MT", mp - 6144, -1),
                                lambda w2: (
                                    w2.set_var("rm.k1", (c0 + 8192) * 16384 + (c1 + 8192)),
                                    w2.set_var("rm.k2", (c2 + 8192) * 16384 + (c3 + 8192)),
                                    w2.set_var("rm.h", ((k1 % HASH_MOD) * HASH_MUL + k2) % HASH_MOD),
                                    w2.if_(h.eq(0), lambda w3: w3.set_var("rm.h", 1)),
                                    w2.set_var("rm.s", (h % mtht_size) + 1),
                                    w2.repeat_until(op_or(eng.item("MTHT_VAL", sl).eq(0), op_and(eng.item("MTHT_K1", sl).eq(k1), eng.item("MTHT_K2", sl).eq(k2))),
                                        lambda w3: w3.set_var("rm.s", (sl % mtht_size) + 1)),
                                    w2.replace_item("MAP_MT", mp - 6144, eng.item("MTHT_VAL", sl)),
                                )),
                        ]
                    ),
                    *(
                        [
                            w.set_var("rm.k1", (c0 + 8192) * 16384 + (c1 + 8192)),
                            w.set_var("rm.k2", (c2 + 8192) * 16384 + (c3 + 8192)),
                            w.set_var("rm.h", ((k1 % HASH_MOD) * HASH_MUL + k2) % HASH_MOD),
                            w.if_(h.eq(0), lambda w: w.set_var("rm.h", 1)),
                            w.set_var("rm.s", (h % mtht_size) + 1),
                            w.repeat_until(op_or(eng.item("MTHT_VAL", sl).eq(0), op_and(eng.item("MTHT_K1", sl).eq(k1), eng.item("MTHT_K2", sl).eq(k2))),
                                lambda w: w.set_var("rm.s", (sl % mtht_size) + 1)),
                            w.replace_item("MAP_MT", mp - 6144, eng.item("MTHT_VAL", sl)),
                        ] if is_cgb else []
                    ),
                ),
                lambda w: w.replace_item("MAP_MT", mp - 6144, 0))
        pb.define_proc(eng, "resMtCell", def_resMtCell)

    if has_mt:
        def def_clearMapMt(w_cm: BlockWriter):
            w_cm.set_var("rm.i", 1)
            w_cm.repeat(256, lambda w2: (
                *[w2.replace_item("MAP_MT", L("rm.i") + k, -2) for k in range(8)],
                w2.change_var("rm.i", 8),
            ))
            w_cm.set_var("lastMtEpoch", mtEpoch)
        pb.define_proc(eng, "clearMapMt", def_clearMapMt)

    def def_drawDynTile(w: BlockWriter):
        """
        Pixel-Exact Universal Tile Renderer (BG, Window & OAM Sprites):
          - Fast p4_* GPU PNG strips for DMG 0xE4 (and CGB pre-palette boot cgbPalUsed==0).
          - Pixel-exact horizontal RLE4 pen strokes for arbitrary DMG (BGP/OBP0/1) & CGB (BG_CRAM/OBJ_CRAM) palettes.
          - Supports fractional scanline row range [r0, r1) for mid-screen raster split & Window clipping!
        """
        ts, sx, sy, tr0, pk, xfl, yfl, r0, r1 = [
            eng.arg(k) for k in ("ts", "sx", "sy", "tr0", "pk", "xfl", "yfl", "r0", "r1")
        ]
        ro, dy, py, b0, b1, cL, cR, cid = [
            L(k) for k in ("dt.ro", "dt.dy", "dt.py", "dt.0", "dt.1", "dt.l", "dt.rr", "dt.c")
        ]
        dc0, dc1, dc2, dc3 = [L(k) for k in ("dt.c0", "dt.c1", "dt.c2", "dt.c3")]
        ri, rn, rbase, rx0, rx1, rci, rcol, bx = [
            L(k) for k in ("dt.ri", "dt.rn", "dt.rb", "dt.x0", "dt.x1", "dt.ci", "dt.cl", "dt.bx")
        ]

        if is_cgb:
            w.if_else(ts.gt(384), lambda w: w.set_var("dt.ro", 8192 + (ts - 385) * 16 + 1), lambda w: w.set_var("dt.ro", (ts - 1) * 16 + 1))
        else:
            w.set_var("dt.ro", (ts - 1) * 16 + 1)
        w.if_else(yfl.eq(1),
            lambda w: (w.change_var("dt.ro", (7 - r0) * 2), w.set_var("dt.dy", -2)),
            lambda w: (w.change_var("dt.ro", r0 * 2), w.set_var("dt.dy", 2)))
        w.set_var("dt.py", sy - r0 * 2)
        w.if_(curDir.ne(90), lambda w: (w.point_in_direction(90), w.set_var("curDir", 90)))
        w.change_var("dynCnt", 1)

        def emit_p4_path(wp: BlockWriter):
            wp.if_(tr0.eq(0), lambda w: w.if_else(op_and(r0.eq(0), r1.eq(8)),
                lambda w: (
                    w.if_(curCos.ne(cmap["bg_tile_0"]), lambda w: (w.switch_costume(cmap["bg_tile_0"]), w.set_var("curCos", cmap["bg_tile_0"]))),
                    w.goto(sx, sy), w.pen_stamp(),
                ),
                lambda w: (
                    w.if_(curPenSz.ne(2), lambda w: (w.pen_size(2), w.set_var("curPenSz", 2))),
                    w.if_(curPenCol.ne(14743760), lambda w: (w.pen_color_rgb(14743760), w.set_var("curPenCol", 14743760))),
                    w.set_var("dt.ri", 0),
                    w.repeat(r1 - r0, lambda w: (
                        w.goto(sx + 1, py - ri * 2 - 0.5), w.pen_down(), w.goto(sx + 15, py - ri * 2 - 0.5), w.pen_up(),
                        w.change_var("dt.ri", 1),
                    )),
                )))
            wp.if_else(xfl.eq(0),
                lambda w: w.repeat(r1 - r0, lambda w: (
                    w.set_var("dt.0", eng.item("VRAM", ro)),
                    w.set_var("dt.1", eng.item("VRAM", ro + 1)),
                    w.if_((b0 + b1).gt(0), lambda w: (
                        w.set_var("dt.l", eng.item("IHI_LO", b0 + 1) + eng.item("IHI_HI", b1 + 1)),
                        w.if_(cL.gt(0), lambda w: (
                            w.set_var("dt.c", cmap["strip_0"] + cL),
                            w.if_(curCos.ne(cid), lambda w: (w.switch_costume(cid), w.set_var("curCos", cid))),
                            w.goto(sx, py), w.pen_stamp(),
                        )),
                        w.set_var("dt.rr", eng.item("ILO_LO", b0 + 1) + eng.item("ILO_HI", b1 + 1)),
                        w.if_(cR.gt(0), lambda w: (
                            w.set_var("dt.c", cmap["strip_0"] + cR),
                            w.if_(curCos.ne(cid), lambda w: (w.switch_costume(cid), w.set_var("curCos", cid))),
                            w.goto(sx + 8, py), w.pen_stamp(),
                        )),
                    )),
                    w.change_var("dt.ro", dy),
                    w.change_var("dt.py", -2),
                )),
                lambda w: w.repeat(r1 - r0, lambda w: (
                    w.set_var("dt.0", eng.item("VRAM", ro)),
                    w.set_var("dt.1", eng.item("VRAM", ro + 1)),
                    w.if_((b0 + b1).gt(0), lambda w: (
                        w.set_var("dt.rr", eng.item("ILO_LO", b0 + 1) + eng.item("ILO_HI", b1 + 1)),
                        w.if_(cR.gt(0), lambda w: (
                            w.set_var("dt.c", cmap["strip_0"] + eng.item("FLIP4", cR + 1)),
                            w.if_(curCos.ne(cid), lambda w: (w.switch_costume(cid), w.set_var("curCos", cid))),
                            w.goto(sx, py), w.pen_stamp(),
                        )),
                        w.set_var("dt.l", eng.item("IHI_LO", b0 + 1) + eng.item("IHI_HI", b1 + 1)),
                        w.if_(cL.gt(0), lambda w: (
                            w.set_var("dt.c", cmap["strip_0"] + eng.item("FLIP4", cL + 1)),
                            w.if_(curCos.ne(cid), lambda w: (w.switch_costume(cid), w.set_var("curCos", cid))),
                            w.goto(sx + 8, py), w.pen_stamp(),
                        )),
                    )),
                    w.change_var("dt.ro", dy),
                    w.change_var("dt.py", -2),
                )))

        def emit_rle_stroke_half(wh: BlockWriter, code_expr: Expr, bx_expr: Expr):
            wh.set_var("dt.bx", bx_expr)
            wh.set_var("dt.rn", eng.item("RLE4_N", code_expr + 1))
            wh.set_var("dt.rb", code_expr * 4 + 1)
            wh.set_var("dt.ri", 0)
            wh.repeat(rn, lambda w: (
                w.set_var("dt.ci", eng.item("RLE4_C", rbase + ri)),
                w.if_(op_or(tr0.eq(0), rci.gt(0)), lambda w: (
                    w.if_else(rci.lt(2),
                        lambda w: w.if_else(rci.eq(0), lambda w: w.set_var("dt.cl", dc0), lambda w: w.set_var("dt.cl", dc1)),
                        lambda w: w.if_else(rci.eq(2), lambda w: w.set_var("dt.cl", dc2), lambda w: w.set_var("dt.cl", dc3))),
                    w.if_(curPenCol.ne(rcol), lambda w: (w.pen_color_rgb(rcol), w.set_var("curPenCol", rcol))),
                    w.set_var("dt.x0", eng.item("RLE4_X0", rbase + ri)),
                    w.set_var("dt.x1", eng.item("RLE4_X1", rbase + ri)),
                    w.if_else(rx1.eq(rx0),
                        lambda w: (w.goto(bx + rx0 * 2, py - 1), w.pen_down(), w.pen_up()),
                        lambda w: (w.goto(bx + rx0 * 2, py - 0.5), w.pen_down(), w.goto(bx + rx1 * 2, py - 0.5), w.pen_up())),
                )),
                w.change_var("dt.ri", 1),
            ))

        def emit_rle_path(wr: BlockWriter):
            if not is_cgb:
                wr.set_var("dt.c0", eng.item("DMG_RGB24", (pk % 4) + 1))
                wr.set_var("dt.c1", eng.item("DMG_RGB24", (floor_(pk / 4) % 4) + 1))
                wr.set_var("dt.c2", eng.item("DMG_RGB24", (floor_(pk / 16) % 4) + 1))
                wr.set_var("dt.c3", eng.item("DMG_RGB24", (floor_(pk / 64) % 4) + 1))
            else:
                _emit_cgb_rgb24_load(wr, pk, "dt.rb", "dt.c0", "dt.c1", "dt.c2", "dt.c3")
            wr.if_(curPenSz.ne(2), lambda w: (w.pen_size(2), w.set_var("curPenSz", 2)))
            wr.if_else(op_and(eng.item("tileDirty", ts).eq(0), eng.item("tileCos", ts).eq(cmap["bg_tile_0"])),
                lambda w_blk: w_blk.if_(tr0.eq(0), lambda w_b: (
                    w_b.if_(curPenCol.ne(dc0), lambda w2: (w2.pen_color_rgb(dc0), w2.set_var("curPenCol", dc0))),
                    w_b.repeat(r1 - r0, lambda w2: (
                        w2.goto(sx + 1, py - 0.5), w2.pen_down(), w2.goto(sx + 15, py - 0.5), w2.pen_up(),
                        w2.change_var("dt.py", -2),
                    )),
                )),
                lambda w_full: w_full.repeat(r1 - r0, lambda w: (
                    w.set_var("dt.0", eng.item("VRAM", ro)),
                    w.set_var("dt.1", eng.item("VRAM", ro + 1)),
                    w.if_else(op_and(b0.eq(0), b1.eq(0)),
                        lambda w: w.if_(tr0.eq(0), lambda w: (
                            w.if_(curPenCol.ne(dc0), lambda w: (w.pen_color_rgb(dc0), w.set_var("curPenCol", dc0))),
                            w.goto(sx + 1, py - 0.5), w.pen_down(), w.goto(sx + 15, py - 0.5), w.pen_up(),
                        )),
                        lambda w: w.if_else(op_and(b0.eq(255), b1.eq(0)),
                            lambda w: (
                                w.if_(curPenCol.ne(dc1), lambda w: (w.pen_color_rgb(dc1), w.set_var("curPenCol", dc1))),
                                w.goto(sx + 1, py - 0.5), w.pen_down(), w.goto(sx + 15, py - 0.5), w.pen_up(),
                            ),
                            lambda w: w.if_else(op_and(b0.eq(0), b1.eq(255)),
                                lambda w: (
                                    w.if_(curPenCol.ne(dc2), lambda w: (w.pen_color_rgb(dc2), w.set_var("curPenCol", dc2))),
                                    w.goto(sx + 1, py - 0.5), w.pen_down(), w.goto(sx + 15, py - 0.5), w.pen_up(),
                                ),
                                lambda w: w.if_else(op_and(b0.eq(255), b1.eq(255)),
                                    lambda w: (
                                        w.if_(curPenCol.ne(dc3), lambda w: (w.pen_color_rgb(dc3), w.set_var("curPenCol", dc3))),
                                        w.goto(sx + 1, py - 0.5), w.pen_down(), w.goto(sx + 15, py - 0.5), w.pen_up(),
                                    ),
                                    lambda w: (
                                        w.set_var("dt.l", eng.item("IHI_LO", b0 + 1) + eng.item("IHI_HI", b1 + 1)),
                                        w.set_var("dt.rr", eng.item("ILO_LO", b0 + 1) + eng.item("ILO_HI", b1 + 1)),
                                        w.if_else(xfl.eq(0),
                                            lambda w: (
                                                emit_rle_stroke_half(w, cL, sx + 1),
                                                emit_rle_stroke_half(w, cR, sx + 9),
                                            ),
                                            lambda w: (
                                                emit_rle_stroke_half(w, eng.item("FLIP4", cR + 1), sx + 1),
                                                emit_rle_stroke_half(w, eng.item("FLIP4", cL + 1), sx + 9),
                                            )),
                                    ))))),
                    w.change_var("dt.ro", dy),
                    w.change_var("dt.py", -2),
                )))

        if not is_cgb:
            w.if_else(op_or(op_and(tr0.eq(0), pk.eq(228)), op_and(tr0.eq(1), floor_(pk / 4).eq(57))),
                emit_p4_path, emit_rle_path)
        else:
            w.if_else(cgbPalUsed.eq(0), emit_p4_path, emit_rle_path)
    pb.define_proc(eng, "drawDynTile", def_drawDynTile)

    # Shared PPU frame/band state exprs read by extracted renderFrame helper procs
    _rf_lcdc, _rf_scx8, _rf_scy8, _rf_ox, _rf_oy, _rf_bx0, _rf_by0, _rf_mapB, _rf_tb = [
        L(k) for k in ("rf.lc", "rf.x8", "rf.y8", "rf.ox", "rf.oy", "rf.bx", "rf.by", "rf.mb", "rf.tb")
    ]
    _rf_wOn, _rf_wx, _rf_wy, _rf_wmb, _rf_cols, _rf_rows, _rf_wCols, _rf_wRows = [
        L(k) for k in ("rf.wo", "rf.wx", "rf.wy", "rf.wm", "rf.cn", "rf.rn", "rf.wc", "rf.wr")
    ]
    _rf_bgp, _rf_obp0, _rf_obp1, _rf_cramId, _rf_sh, _rf_hp, _rf_bm, _rf_ov, _rf_ad = [
        L(k) for k in ("rf.bp", "rf.o0", "rf.o1", "rf.cr", "rf.sh", "rf.hp", "rf.bm", "rf.ov", "rf.ad")
    ]

    def _emit_stamp_signed(w_in: BlockWriter, cid_expr: Expr, sx_e: Expr, sy_e: Expr):
        w_in.if_else(cid_expr.lt(0),
            lambda w: (
                w.if_(curCos.ne(Expr("lit", 0) - cid_expr), lambda w2: (w2.switch_costume(Expr("lit", 0) - cid_expr), w2.set_var("curCos", Expr("lit", 0) - cid_expr))),
                w.if_(curDir.ne(-90), lambda w2: (w2.point_in_direction(-90), w2.set_var("curDir", -90))),
                w.goto(sx_e + 16, sy_e),
            ),
            lambda w: (
                w.if_(curCos.ne(cid_expr), lambda w2: (w2.switch_costume(cid_expr), w2.set_var("curCos", cid_expr))),
                w.if_(curDir.ne(90), lambda w2: (w2.point_in_direction(90), w2.set_var("curDir", 90))),
                w.goto(sx_e, sy_e),
            ))
        w_in.pen_stamp()

    def def_drawBgCell(w: BlockWriter):
        mp, sx, sy, sb = [eng.arg(k) for k in ("mp", "sx", "sy", "sb")]
        cs, ts, ba, xf, yf, pk = [L(k) for k in ("bc.cs", "bc.ts", "bc.ba", "bc.xf", "bc.yf", "bc.pk")]
        w.if_(eng.item("MAP_COS_EP", mp - 6144).ne(mapEpoch), lambda w2: w2.call("resBgCell", mp, _rf_tb, _rf_bgp, 0))
        w.set_var("bc.cs", eng.item("MAP_COS", mp - 6144))
        w.if_else(cs.ne(0),
            lambda w2: w2.if_(op_not(op_and(sb.eq(1), cs.eq(cmap["bg_tile_0"]))),
                lambda w3: _emit_stamp_signed(w3, cs, sx, sy)),
            lambda w2: (
                w2.set_var("bc.ts", eng.item("S_TID", _rf_tb + eng.item("VRAM", mp))),
                *(
                    [
                        w2.set_var("bc.ba", eng.item("VRAM", mp + 8192)),
                        w2.change_var("bc.ts", eng.item("B_VBK", ba + 1)),
                        w2.set_var("bc.xf", eng.item("B_XFL", ba + 1)),
                        w2.set_var("bc.yf", eng.item("B_YFL", ba + 1)),
                        w2.set_var("bc.pk", _rf_cramId * 16 + (ba % 8) + 1),
                    ] if is_cgb else [
                        w2.set_var("bc.xf", 0), w2.set_var("bc.yf", 0), w2.set_var("bc.pk", _rf_bgp),
                    ]
                ),
                w2.call("drawDynTile", ts, sx, sy, 0, pk, xf, yf, 0, 8),
            ))
    pb.define_proc(eng, "drawBgCell", def_drawBgCell)

    def def_drawBgTrans0(w: BlockWriter):
        mp, sx, sy, tb, bp, cr, r0, r1 = [eng.arg(k) for k in ("mp", "sx", "sy", "tb", "bp", "cr", "r0", "r1")]
        ts, ba, xf, yf, pk = [L(k) for k in ("bc.ts", "bc.ba", "bc.xf", "bc.yf", "bc.pk")]
        def _dyn(wd: BlockWriter, rr0, rr1):
            wd.set_var("bc.ts", eng.item("S_TID", tb + eng.item("VRAM", mp)))
            if is_cgb:
                wd.set_var("bc.ba", eng.item("VRAM", mp + 8192))
                wd.change_var("bc.ts", eng.item("B_VBK", ba + 1))
                wd.set_var("bc.xf", eng.item("B_XFL", ba + 1))
                wd.set_var("bc.yf", eng.item("B_YFL", ba + 1))
                wd.set_var("bc.pk", cr * 16 + (ba % 8) + 1)
            else:
                wd.set_var("bc.xf", 0); wd.set_var("bc.yf", 0); wd.set_var("bc.pk", bp)
            wd.call("drawDynTile", ts, sx, sy, 1, pk, xf, yf, rr0, rr1)
        w.if_else(op_and(r0.eq(0), r1.eq(8)),
            lambda w2: (
                w2.call("resBgCell", mp, tb, bp, 1),
                w2.if_else(retCos.ne(0),
                    lambda w3: w3.if_(op_and(retCos.ne(cmap["sp_tile_0"]), retCos.ne(0 - cmap["sp_tile_0"])),
                        lambda w4: _emit_stamp_signed(w4, retCos, sx, sy)),
                    lambda w3: _dyn(w3, 0, 8)),
            ),
            lambda w2: _dyn(w2, r0, r1))
    pb.define_proc(eng, "drawBgTrans0", def_drawBgTrans0)

    def def_drawBgCellCols(w: BlockWriter):
        mp, sx, sy, tb, bp, cr, r0, r1, c0, c1 = [
            eng.arg(k) for k in ("mp", "sx", "sy", "tb", "bp", "cr", "r0", "r1", "c0", "c1")
        ]
        ts, ba, xf, yf, pk = [L(k) for k in ("bc.ts", "bc.ba", "bc.xf", "bc.yf", "bc.pk")]
        ro, row, col, ry_t, px_t, b0, b1, pw, ci = [
            L(k) for k in ("cc.ro", "cc.rw", "cc.cl", "cc.yt", "cc.xt", "cc.b0", "cc.b1", "cc.pw", "cc.ci")
        ]
        dc0, dc1, dc2, dc3, rcol = [L(k) for k in ("cc.c0", "cc.c1", "cc.c2", "cc.c3", "cc.rc")]
        w.if_(op_and(r1.gt(r0), c1.gt(c0)), lambda w2: (
            w2.set_var("bc.ts", eng.item("S_TID", tb + eng.item("VRAM", mp))),
            *(
                [
                    w2.set_var("bc.ba", eng.item("VRAM", mp + 8192)),
                    w2.change_var("bc.ts", eng.item("B_VBK", ba + 1)),
                    w2.set_var("bc.xf", eng.item("B_XFL", ba + 1)),
                    w2.set_var("bc.yf", eng.item("B_YFL", ba + 1)),
                    w2.set_var("bc.pk", cr * 16 + (ba % 8) + 1),
                ] if is_cgb else [
                    w2.set_var("bc.xf", 0), w2.set_var("bc.yf", 0), w2.set_var("bc.pk", bp),
                ]
            ),
            *(
                [
                    w2.if_else(ts.gt(384), lambda w3: w3.set_var("cc.ro", 8192 + (ts - 385) * 16 + 1), lambda w3: w3.set_var("cc.ro", (ts - 1) * 16 + 1)),
                    w2.if_else(cgbPalUsed.eq(0),
                        lambda w3: (
                            w3.set_var("cc.c1", 8962160), w3.set_var("cc.c2", 3434582), w3.set_var("cc.c3", 530464),
                        ),
                        lambda w3: _emit_cgb_rgb24_load(w3, pk, "cc.rb", "cc.c0", "cc.c1", "cc.c2", "cc.c3")),
                ] if is_cgb else [
                    w2.set_var("cc.ro", (ts - 1) * 16 + 1),
                    w2.set_var("cc.c1", eng.item("DMG_RGB24", (floor_(pk / 4) % 4) + 1)),
                    w2.set_var("cc.c2", eng.item("DMG_RGB24", (floor_(pk / 16) % 4) + 1)),
                    w2.set_var("cc.c3", eng.item("DMG_RGB24", (floor_(pk / 64) % 4) + 1)),
                ]
            ),
            w2.if_(curPenSz.ne(2), lambda w3: (w3.pen_size(2), w3.set_var("curPenSz", 2))),
            w2.if_(curDir.ne(90), lambda w3: (w3.point_in_direction(90), w3.set_var("curDir", 90))),
            w2.set_var("cc.rw", r0),
            w2.repeat(r1 - r0, lambda w3: (
                w3.if_else(yf.eq(1), lambda w4: w4.set_var("cc.yt", 7 - row), lambda w4: w4.set_var("cc.yt", row)),
                w3.set_var("cc.b0", eng.item("VRAM", ro + ry_t * 2)),
                w3.set_var("cc.b1", eng.item("VRAM", ro + ry_t * 2 + 1)),
                w3.if_((b0 + b1).gt(0), lambda w4: (
                    w4.set_var("cc.cl", c0),
                    w4.repeat(c1 - c0, lambda w5: (
                        w5.if_else(xf.eq(1), lambda w6: w6.set_var("cc.xt", 7 - col), lambda w6: w6.set_var("cc.xt", col)),
                        w5.set_var("cc.pw", eng.item("POW2", (7 - px_t) + 1)),
                        w5.set_var("cc.ci", (floor_(b0 / pw) % 2) + (floor_(b1 / pw) % 2) * 2),
                        w5.if_(ci.gt(0), lambda w6: (
                            w6.if_else(ci.eq(1), lambda w7: w7.set_var("cc.rc", dc1),
                                lambda w7: w7.if_else(ci.eq(2), lambda w7: w7.set_var("cc.rc", dc2), lambda w7: w7.set_var("cc.rc", dc3))),
                            w6.if_(curPenCol.ne(rcol), lambda w7: (w7.pen_color_rgb(rcol), w7.set_var("curPenCol", rcol))),
                            w6.goto(sx + col * 2 + 1, sy - row * 2 - 1), w6.pen_down(), w6.pen_up(),
                        )),
                        w5.change_var("cc.cl", 1),
                    )),
                )),
                w3.change_var("cc.rw", 1),
            )),
        ))
    pb.define_proc(eng, "drawBgCellCols", def_drawBgCellCols)

    def def_drawPrioCell(w: BlockWriter):
        """Stamp BG trans0 clipped strictly outside the Window region (_rf_wx, _rf_wy) when Window is enabled."""
        mp_e, sx_e, sy_e, rx_e, ry_e, r0_e, r1_e = [
            eng.arg(k) for k in ("mp", "sx", "sy", "rx", "ry", "r0", "r1")
        ]
        cut_y = L("pc.cy")
        bot_r0 = L("pc.br")
        w.if_else(op_or(_rf_wOn.eq(0), op_or((rx_e + 8).le(_rf_wx), (ry_e + r1_e).le(_rf_wy))),
            lambda w2: w2.call("drawBgTrans0", mp_e, sx_e, sy_e, _rf_tb, _rf_bgp, _rf_cramId, r0_e, r1_e),
            lambda w2: (
                w2.set_var("pc.cy", _rf_wy - ry_e),
                w2.if_(cut_y.gt(r0_e), lambda w3: w3.call("drawBgTrans0", mp_e, sx_e, sy_e, _rf_tb, _rf_bgp, _rf_cramId, r0_e, cut_y)),
                w2.if_(rx_e.lt(_rf_wx), lambda w3: (
                    w3.set_var("pc.br", r0_e),
                    w3.if_(cut_y.gt(bot_r0), lambda w4: w4.set_var("pc.br", cut_y)),
                    w3.if_(r1_e.gt(bot_r0), lambda w4: w4.call("drawBgCellCols", mp_e, sx_e, sy_e, _rf_tb, _rf_bgp, _rf_cramId, bot_r0, r1_e, 0, _rf_wx - rx_e)),
                )),
            ))
    pb.define_proc(eng, "drawPrioCell", def_drawPrioCell)

    def _emit_prio_cell_clipped(wc: BlockWriter, mp_e: Expr, sx_e: Expr, sy_e: Expr, rx_e: Expr, ry_e: Expr, r0_e: Expr, r1_e: Expr):
        wc.call("drawPrioCell", mp_e, sx_e, sy_e, rx_e, ry_e, r0_e, r1_e)

    def def_fixMixRect(w: BlockWriter):
        """Exact per-pixel OAM 1..40 resolver for cells where 0x80 and 0x00 sprites overlap over bg_ci == 0."""
        ix0, ix1, iy0, iy1 = [eng.arg(k) for k in ("ix0", "ix1", "iy0", "iy1")]
        px, py, mp, ts, ba, xf, yf, mxp, myp, ro, pw, ci = [
            L(k) for k in ("fm.px", "fm.py", "fm.mp", "fm.ts", "fm.ba", "fm.xf", "fm.yf", "fm.mx", "fm.my", "fm.ro", "fm.pw", "fm.ci")
        ]
        k, oay, rx, ry, tid, fl, dn, pk, rcol, b0, b1 = [
            L(k) for k in ("fm.k", "fm.oy", "fm.rx", "fm.ry", "fm.ti", "fm.fl", "fm.dn", "fm.pk", "fm.rc", "fm.b0", "fm.b1")
        ]
        c0, c1, c2, c3 = [L(k) for k in ("fm.c0", "fm.c1", "fm.c2", "fm.c3")]
        w.if_(op_and(ix1.gt(ix0), iy1.gt(iy0)), lambda w2: (
            w2.if_(curPenSz.ne(2), lambda w3: (w3.pen_size(2), w3.set_var("curPenSz", 2))),
            w2.if_(curDir.ne(90), lambda w3: (w3.point_in_direction(90), w3.set_var("curDir", 90))),
            w2.set_var("fm.py", iy0),
            w2.repeat(iy1 - iy0, lambda w3: (
                w3.set_var("fm.px", ix0),
                w3.repeat(ix1 - ix0, lambda w4: (
                    w4.if_else(op_and(_rf_wOn.eq(1), op_and(px.ge(_rf_wx), py.ge(_rf_wy))),
                        lambda w5: (
                            w5.set_var("fm.mx", (px - _rf_wx) % 8),
                            w5.set_var("fm.my", (py - _rf_wy) % 8),
                            w5.set_var("fm.mp", _rf_wmb + floor_((py - _rf_wy) / 8) * 32 + floor_((px - _rf_wx) / 8)),
                        ),
                        lambda w5: (
                            w5.set_var("fm.b0", (px + L("rf.sx")) % 256),
                            w5.set_var("fm.b1", (py + L("rf.sy")) % 256),
                            w5.set_var("fm.mx", b0 % 8),
                            w5.set_var("fm.my", b1 % 8),
                            w5.set_var("fm.mp", _rf_mapB + floor_(b1 / 8) * 32 + floor_(b0 / 8)),
                        )),
                    w4.set_var("fm.ts", eng.item("S_TID", _rf_tb + eng.item("VRAM", mp))),
                    *(
                        [
                            w4.set_var("fm.ba", eng.item("VRAM", mp + 8192)),
                            w4.change_var("fm.ts", eng.item("B_VBK", ba + 1)),
                            w4.if_(eng.item("B_XFL", ba + 1).eq(1), lambda w5: w5.set_var("fm.mx", 7 - mxp)),
                            w4.if_(eng.item("B_YFL", ba + 1).eq(1), lambda w5: w5.set_var("fm.my", 7 - myp)),
                            w4.if_else(ts.gt(384), lambda w5: w5.set_var("fm.ro", 8192 + (ts - 385) * 16 + myp * 2 + 1), lambda w5: w5.set_var("fm.ro", (ts - 1) * 16 + myp * 2 + 1)),
                        ] if is_cgb else [
                            w4.set_var("fm.ro", (ts - 1) * 16 + myp * 2 + 1),
                        ]
                    ),
                    w4.set_var("fm.pw", eng.item("POW2", (7 - mxp) + 1)),
                    w4.set_var("fm.ci", (floor_(eng.item("VRAM", ro) / pw) % 2) + (floor_(eng.item("VRAM", ro + 1) / pw) % 2) * 2),
                    w4.if_(ci.eq(0), lambda w5: (
                        w5.set_var("fm.k", 1),
                        w5.set_var("fm.dn", 0),
                        w5.repeat_until(op_or(dn.eq(1), k.gt(40)), lambda w6: (
                            w6.set_var("fm.oy", eng.item("OAM", k * 4 - 3)),
                            w6.if_(op_and(oay.gt(0), oay.lt(160)), lambda w7: (
                                w7.set_var("fm.ry", oay - 16),
                                w7.if_(op_and(py.ge(ry), py.lt(ry + _rf_sh)), lambda w8: (
                                    w8.set_var("fm.rx", eng.item("OAM", k * 4 - 2) - 8),
                                    w8.if_(op_and(px.ge(rx), px.lt(rx + 8)), lambda w9: (
                                        w9.set_var("fm.ti", eng.item("OAM", k * 4 - 1)),
                                        w9.if_(_rf_sh.eq(16), lambda wa: wa.set_var("fm.ti", floor_(tid / 2) * 2)),
                                        w9.set_var("fm.fl", eng.item("OAM", k * 4)),
                                        w9.set_var("fm.my", py - ry),
                                        w9.if_(eng.item("B_YFL", fl + 1).eq(1), lambda wa: wa.set_var("fm.my", _rf_sh - 1 - myp)),
                                        w9.set_var("fm.mx", px - rx),
                                        w9.if_(eng.item("B_XFL", fl + 1).eq(1), lambda wa: wa.set_var("fm.mx", 7 - mxp)),
                                        w9.set_var("fm.ts", tid + 1 + (eng.item("B_VBK", fl + 1) if is_cgb else 0)),
                                        w9.if_(myp.gt(7), lambda wa: (wa.change_var("fm.ts", 1), wa.change_var("fm.my", -8))),
                                        *(
                                            [
                                                w9.if_else(ts.gt(384),
                                                    lambda wa: wa.set_var("fm.ro", 8192 + (ts - 385) * 16 + myp * 2 + 1),
                                                    lambda wa: wa.set_var("fm.ro", (ts - 1) * 16 + myp * 2 + 1))
                                            ] if is_cgb else [
                                                w9.set_var("fm.ro", (ts - 1) * 16 + myp * 2 + 1)
                                            ]
                                        ),
                                        w9.set_var("fm.pw", eng.item("POW2", (7 - mxp) + 1)),
                                        w9.set_var("fm.ci", (floor_(eng.item("VRAM", ro) / pw) % 2) + (floor_(eng.item("VRAM", ro + 1) / pw) % 2) * 2),
                                        w9.if_(ci.gt(0), lambda wa: (
                                            wa.set_var("fm.dn", 1),
                                            *(
                                                [
                                                    wa.if_else(cgbPalUsed.eq(0),
                                                        lambda wb: wb.set_var("fm.rc", eng.item("DMG_RGB24", ci + 1)),
                                                        lambda wb: (
                                                            _emit_cgb_rgb24_load(wb, _rf_cramId * 16 + 8 + (fl % 8) + 1, "fm.rb", "fm.c0", "fm.c1", "fm.c2", "fm.c3"),
                                                            wb.if_else(ci.eq(1), lambda wc: wc.set_var("fm.rc", c1),
                                                                lambda wc: wc.if_else(ci.eq(2), lambda wc: wc.set_var("fm.rc", c2), lambda wc: wc.set_var("fm.rc", c3))),
                                                        )),
                                                ] if is_cgb else [
                                                    wa.if_else((floor_(fl / 16) % 2).eq(1), lambda wb: wb.set_var("fm.pk", _rf_obp1), lambda wb: wb.set_var("fm.pk", _rf_obp0)),
                                                    wa.set_var("fm.rc", eng.item("DMG_RGB24", (floor_(pk / (1 << (2 * 0))) % 4) + 1) if False else eng.item("DMG_RGB24", (floor_(pk / eng.item("POW2", ci * 2 + 1)) % 4) + 1)),
                                                ]
                                            ),
                                            wa.if_(curPenCol.ne(rcol), lambda wb: (wb.pen_color_rgb(rcol), wb.set_var("curPenCol", rcol))),
                                            wa.goto(-160 + px * 2 + 1, 168 - py * 2 - 1), wa.pen_down(), wa.pen_up(),
                                        )),
                                    )),
                                )),
                            )),
                            w6.change_var("fm.k", 1),
                        )),
                    )),
                    w4.change_var("fm.px", 1),
                )),
                w3.change_var("fm.py", 1),
            )),
        ))
    pb.define_proc(eng, "fixMixRect", def_fixMixRect)

    def def_chkSpOver(w: BlockWriter):
        """Fixed-point Pass 2 over spOverMask to mark stationary sprites overlapping updated sprites/BG."""
        mw = eng.arg("mw")
        i, oay, rx, ry, ch = [L(k) for k in ("od.i", "od.oy2", "od.rx", "od.ry", "od.ch")]
        w.set_var("od.ch", 1)
        w.repeat_until(ch.eq(0), lambda w_fp: (
            w_fp.set_var("od.ch", 0),
            w_fp.set_var("od.i", 40),
            w_fp.repeat(40, lambda w4: (
                w4.if_(eng.item("dirtySp", i).eq(0), lambda w5: (
                    w5.set_var("od.oy2", eng.item("OAM", i * 4 - 3)),
                    w5.if_(oay.gt(0), lambda w6: (
                        w6.set_var("od.rx", eng.item("OAM", i * 4 - 2) - 8),
                        w6.set_var("od.ry", oay - 16),
                        w6.if_(op_and(oay.lt(160), op_and(ry.gt(-_rf_sh), op_and(rx.gt(-8), rx.lt(160)))), lambda w7: (
                            w7.call("chkSpMask", rx, ry, _rf_sh, 1),
                            w7.if_(_rf_ov.eq(1), lambda w8: (
                                w8.replace_item("dirtySp", i, 1), w8.set_var("rf.ad", 1), w8.set_var("od.ch", 1),
                                w8.call("markSpBbox", rx, ry, _rf_sh, 0, 1, mw),
                                w8.if_(eng.item("OAM", i * 4).gt(127), lambda w9: w9.set_var("rf.hp", 1)),
                            )),
                        )),
                    )),
                )),
                w4.change_var("od.i", -1),
            )),
        ))
    pb.define_proc(eng, "chkSpOver", def_chkSpOver)

    def def_markSpBbox(w: BlockWriter):
        rx_a, ry_a, sh_a, mo, mv, mw = [eng.arg(k) for k in ("rx", "ry", "sh", "mo", "mv", "mw")]
        x0, x1, y0, y1, tx, ty, cl = [L(k) for k in ("mb.x0", "mb.x1", "mb.y0", "mb.y1", "mb.tx", "mb.ty", "mb.cl")]
        w.set_var("mb.x0", floor_((rx_a + _rf_scx8) / 8)); w.if_(x0.lt(0), lambda w2: w2.set_var("mb.x0", 0))
        w.set_var("mb.x1", floor_((rx_a + 7 + _rf_scx8) / 8)); w.if_(x1.gt(_rf_cols - 1), lambda w2: w2.set_var("mb.x1", _rf_cols - 1))
        w.set_var("mb.y0", floor_((ry_a + _rf_scy8) / 8)); w.if_(y0.lt(0), lambda w2: w2.set_var("mb.y0", 0))
        w.set_var("mb.y1", floor_((ry_a + sh_a - 1 + _rf_scy8) / 8)); w.if_(y1.gt(_rf_rows - 1), lambda w2: w2.set_var("mb.y1", _rf_rows - 1))
        w.if_(op_and(x1.gt(x0 - 1), y1.gt(y0 - 1)), lambda w2: (
            w2.set_var("mb.ty", y0),
            w2.repeat(y1 - y0 + 1, lambda w3: (
                w3.set_var("mb.tx", x0),
                w3.repeat(x1 - x0 + 1, lambda w4: (
                    w4.set_var("mb.cl", ty * 21 + tx + 1),
                    w4.if_(mo.eq(1), lambda w5: w5.if_(eng.item("oldSpMark", cl).eq(0), lambda w6: (w6.replace_item("oldSpMark", cl, 1), w6.add_to_list("oldSp", cl)))),
                    w4.if_(mv.eq(1), lambda w5: w5.if_(eng.item("spOverMask", cl).eq(0), lambda w6: (w6.replace_item("spOverMask", cl, 1), w6.add_to_list("spOverList", cl)))),
                    w4.change_var("mb.tx", 1),
                )),
                w3.change_var("mb.ty", 1),
            )),
        ))
        w.if_(op_and(mw.eq(1), op_and(_rf_wOn.eq(1), op_and((ry_a + sh_a).gt(_rf_wy), (rx_a + 8).gt(_rf_wx)))), lambda w2: (
            w2.set_var("mb.x0", floor_((rx_a - _rf_wx) / 8)), w2.if_(x0.lt(0), lambda w3: w3.set_var("mb.x0", 0)),
            w2.set_var("mb.x1", floor_((rx_a + 7 - _rf_wx) / 8)), w2.if_(x1.gt(_rf_wCols - 1), lambda w3: w3.set_var("mb.x1", _rf_wCols - 1)),
            w2.set_var("mb.y0", floor_((ry_a - _rf_wy) / 8)), w2.if_(y0.lt(0), lambda w3: w3.set_var("mb.y0", 0)),
            w2.set_var("mb.y1", floor_((ry_a + sh_a - 1 - _rf_wy) / 8)), w2.if_(y1.gt(_rf_wRows - 1), lambda w3: w3.set_var("mb.y1", _rf_wRows - 1)),
            w2.if_(op_and(x1.gt(x0 - 1), y1.gt(y0 - 1)), lambda w3: (
                w3.set_var("mb.ty", y0),
                w3.repeat(y1 - y0 + 1, lambda w4: (
                    w4.set_var("mb.tx", x0),
                    w4.repeat(x1 - x0 + 1, lambda w5: (
                        w5.set_var("mb.cl", ty * 21 + tx + 1),
                        w5.if_(eng.item("dirtyWinMark", cl).eq(0), lambda w6: (w6.replace_item("dirtyWinMark", cl, 1), w6.add_to_list("dirtyWin", cl))),
                        w5.change_var("mb.tx", 1),
                    )),
                    w4.change_var("mb.ty", 1),
                )),
            )),
        ))
    pb.define_proc(eng, "markSpBbox", def_markSpBbox)

    def def_clearList(w: BlockWriter):
        which = eng.arg("w")
        i = L("cl.i")
        def _clr(wb: BlockWriter, lst: str, mark: str):
            wb.if_(eng.list_len(lst).gt(0), lambda w2: (
                w2.set_var("cl.i", 1),
                w2.repeat(eng.list_len(lst), lambda w3: (
                    w3.replace_item(mark, eng.item(lst, i), 0),
                    w3.change_var("cl.i", 1),
                )),
                w2.delete_all(lst),
            ))
        w.if_else(which.lt(2),
            lambda w2: w2.if_else(which.eq(0), lambda w3: _clr(w3, "oldSp", "oldSpMark"), lambda w3: _clr(w3, "spOverList", "spOverMask")),
            lambda w2: w2.if_else(which.eq(2), lambda w3: _clr(w3, "dirtyMap", "dirtyMapMark"), lambda w3: _clr(w3, "dirtyWin", "dirtyWinMark")))
    pb.define_proc(eng, "clearList", def_clearList)

    def def_drawBgCellDyn(w: BlockWriter):
        mp_e, sx_e, sy_e, t0_e, r0_e, r1_e = [
            eng.arg(k) for k in ("mp", "sx", "sy", "t0", "r0", "r1")
        ]
        ts, ba, xf, yf, pk = [L(k) for k in ("bd.ts", "bd.ba", "bd.xf", "bd.yf", "bd.pk")]
        w.set_var("bd.ts", eng.item("S_TID", _rf_tb + eng.item("VRAM", mp_e)))
        if is_cgb:
            w.set_var("bd.ba", eng.item("VRAM", mp_e + 8192))
            w.change_var("bd.ts", eng.item("B_VBK", ba + 1))
            w.set_var("bd.xf", eng.item("B_XFL", ba + 1))
            w.set_var("bd.yf", eng.item("B_YFL", ba + 1))
            w.set_var("bd.pk", _rf_cramId * 16 + (ba % 8) + 1)
        else:
            w.set_var("bd.xf", 0); w.set_var("bd.yf", 0); w.set_var("bd.pk", _rf_bgp)
        w.call("drawDynTile", ts, sx_e, sy_e, t0_e, pk, xf, yf, r0_e, r1_e)
    pb.define_proc(eng, "drawBgCellDyn", def_drawBgCellDyn)

    def def_splitBgCell(w: BlockWriter):
        mp_e, sx_e, sy_e, ov0_e, ov1_e, gt_e, gb_e, nf_e = [
            eng.arg(k) for k in ("mp", "sx", "sy", "v0", "v1", "gt", "gb", "nf")
        ]
        w.if_else(op_and(ov0_e.eq(gt_e), ov1_e.eq(gb_e)),
            lambda w2: w2.call("drawBgCell", mp_e, sx_e, sy_e, 0),
            lambda w2: w2.call("drawBgCellDyn", mp_e, sx_e, sy_e, 0, ov0_e - gt_e, ov1_e - gt_e))
    pb.define_proc(eng, "splitBgCell", def_splitBgCell)

    def def_winCellStamp(w: BlockWriter):
        wtx_e, wty_e, r0_e, r1_e, t0_e = [
            eng.arg(k) for k in ("tx", "ty", "r0", "r1", "t0")
        ]
        mp, sx, sy = L("wc.mp"), L("wc.px"), L("wc.py")
        w.set_var("wc.mp", _rf_wmb + wty_e * 32 + wtx_e)
        w.set_var("wc.px", -160 + _rf_wx * 2 + wtx_e * 16)
        w.set_var("wc.py", 168 - _rf_wy * 2 - wty_e * 16)
        w.if_else(op_and(t0_e.eq(0), op_and(r0_e.eq(0), r1_e.eq(8))),
            lambda w2: w2.call("drawBgCell", mp, sx, sy, 0),
            lambda w2: w2.if_else(op_and(t0_e.eq(1), op_and(r0_e.eq(0), r1_e.eq(8))),
                lambda w3: w3.call("drawBgTrans0", mp, sx, sy, _rf_tb, _rf_bgp, _rf_cramId, 0, 8),
                lambda w3: w3.call("drawBgCellDyn", mp, sx, sy, t0_e, r0_e, r1_e)))
    pb.define_proc(eng, "winCellStamp", def_winCellStamp)

    def def_markPrioCells(w: BlockWriter):
        rx_a, ry_a, sh_a, ca = [eng.arg(k) for k in ("rx", "ry", "sh", "ca")]
        x0, x1, y0, y1, tx, ty, cl, mp = [
            L(k) for k in ("mp.x0", "mp.x1", "mp.y0", "mp.y1", "mp.tx", "mp.ty", "mp.cl", "mp.mp")
        ]
        w.set_var("mp.x0", floor_((rx_a + _rf_scx8) / 8)); w.if_(x0.lt(0), lambda w2: w2.set_var("mp.x0", 0))
        w.set_var("mp.x1", floor_((rx_a + 7 + _rf_scx8) / 8)); w.if_(x1.gt(_rf_cols - 1), lambda w2: w2.set_var("mp.x1", _rf_cols - 1))
        w.set_var("mp.y0", floor_((ry_a + _rf_scy8) / 8)); w.if_(y0.lt(0), lambda w2: w2.set_var("mp.y0", 0))
        w.set_var("mp.y1", floor_((ry_a + sh_a - 1 + _rf_scy8) / 8)); w.if_(y1.gt(_rf_rows - 1), lambda w2: w2.set_var("mp.y1", _rf_rows - 1))
        w.if_(op_and(x1.gt(x0 - 1), y1.gt(y0 - 1)), lambda w2: (
            w2.set_var("mp.ty", y0),
            w2.repeat(y1 - y0 + 1, lambda w3: (
                w3.set_var("mp.tx", x0),
                w3.repeat(x1 - x0 + 1, lambda w4: (
                    w4.set_var("mp.cl", ty * 21 + tx + 1),
                    w4.if_else(ca.eq(0),
                        lambda w5: w5.if_(eng.item("prioMark", cl).eq(0), lambda w6: (w6.replace_item("prioMark", cl, 1), w6.add_to_list("prioCells", cl))),
                        lambda w5: (
                            w5.set_var("mp.mp", _rf_mapB + ((_rf_by0 + ty) % 32) * 32 + ((_rf_bx0 + tx) % 32)),
                            w5.if_(eng.item("VRAM", mp + 8192).gt(127), lambda w6: w6.if_(eng.item("prioMark", cl).eq(0), lambda w7: (w7.replace_item("prioMark", cl, 1), w7.add_to_list("prioCells", cl)))),
                        ) if is_cgb else lambda w5: None),
                    w4.change_var("mp.tx", 1),
                )),
                w3.change_var("mp.ty", 1),
            )),
        ))
        w.if_(op_and(_rf_wOn.eq(1), op_and((ry_a + sh_a).gt(_rf_wy), (rx_a + 8).gt(_rf_wx))), lambda w2: (
            w2.set_var("mp.x0", floor_((rx_a - _rf_wx) / 8)), w2.if_(x0.lt(0), lambda w3: w3.set_var("mp.x0", 0)),
            w2.set_var("mp.x1", floor_((rx_a + 7 - _rf_wx) / 8)), w2.if_(x1.gt(_rf_wCols - 1), lambda w3: w3.set_var("mp.x1", _rf_wCols - 1)),
            w2.set_var("mp.y0", floor_((ry_a - _rf_wy) / 8)), w2.if_(y0.lt(0), lambda w3: w3.set_var("mp.y0", 0)),
            w2.set_var("mp.y1", floor_((ry_a + sh_a - 1 - _rf_wy) / 8)), w2.if_(y1.gt(_rf_wRows - 1), lambda w3: w3.set_var("mp.y1", _rf_wRows - 1)),
            w2.if_(op_and(x1.gt(x0 - 1), y1.gt(y0 - 1)), lambda w3: (
                w3.set_var("mp.ty", y0),
                w3.repeat(y1 - y0 + 1, lambda w4: (
                    w4.set_var("mp.tx", x0),
                    w4.repeat(x1 - x0 + 1, lambda w5: (
                        w5.set_var("mp.cl", ty * 21 + tx + 1),
                        w5.if_else(ca.eq(0),
                            lambda w6: w6.if_(eng.item("prioWinMark", cl).eq(0), lambda w7: (w7.replace_item("prioWinMark", cl, 1), w7.add_to_list("prioWin", cl))),
                            lambda w6: (
                                w6.set_var("mp.mp", _rf_wmb + ty * 32 + tx),
                                w6.if_(eng.item("VRAM", mp + 8192).gt(127), lambda w7: w7.if_(eng.item("prioWinMark", cl).eq(0), lambda w8: (w8.replace_item("prioWinMark", cl, 1), w8.add_to_list("prioWin", cl)))),
                            ) if is_cgb else lambda w6: None),
                        w5.change_var("mp.tx", 1),
                    )),
                    w4.change_var("mp.ty", 1),
                )),
            )),
        ))
    pb.define_proc(eng, "markPrioCells", def_markPrioCells)

    def def_collectMixRects(w: BlockWriter):
        si_a, rx_a, ry_a, sh_a, y0_b, y1_b, um = [eng.arg(k) for k in ("si", "rx", "ry", "sh", "y0", "y1", "um")]
        k, tid, tx, ty, tsh, x0, x1, y0, y1 = [
            L(k) for k in ("cm.k", "cm.ti", "cm.tx", "cm.ty", "cm.ts", "cm.x0", "cm.x1", "cm.y0", "cm.y1")
        ]
        w.set_var("cm.k", 1)
        w.repeat(eng.list_len("hpSpList"), lambda w2: (
            w2.set_var("cm.ti", eng.item("hpSpList", k)),
            w2.if_(tid.lt(si_a), lambda w3: (
                w3.if_else(um.eq(1),
                    lambda w4: (w4.set_var("cm.tx", eng.item("spPrevX", tid)), w4.set_var("cm.ty", eng.item("spPrevY", tid)), w4.set_var("cm.ts", eng.item("spPrevSh", tid))),
                    lambda w4: (w4.set_var("cm.tx", eng.item("OAM", tid * 4 - 2) - 8), w4.set_var("cm.ty", eng.item("OAM", tid * 4 - 3) - 16), w4.set_var("cm.ts", sh_a))),
                w3.set_var("cm.x0", rx_a), w3.if_(tx.gt(x0), lambda w4: w4.set_var("cm.x0", tx)),
                w3.if_(x0.lt(0), lambda w4: w4.set_var("cm.x0", 0)),
                w3.set_var("cm.x1", rx_a + 8), w3.if_((tx + 8).lt(x1), lambda w4: w4.set_var("cm.x1", tx + 8)),
                w3.if_(x1.gt(160), lambda w4: w4.set_var("cm.x1", 160)),
                w3.set_var("cm.y0", ry_a), w3.if_(ty.gt(y0), lambda w4: w4.set_var("cm.y0", ty)),
                w3.if_(y0.lt(y0_b), lambda w4: w4.set_var("cm.y0", y0_b)),
                w3.set_var("cm.y1", ry_a + sh_a), w3.if_((ty + tsh).lt(y1), lambda w4: w4.set_var("cm.y1", ty + tsh)),
                w3.if_(y1.gt(y1_b), lambda w4: w4.set_var("cm.y1", y1_b)),
                w3.if_(op_and(x1.gt(x0), y1.gt(y0)), lambda w4: (
                    w4.add_to_list("mixRects", x0), w4.add_to_list("mixRects", x1),
                    w4.add_to_list("mixRects", y0), w4.add_to_list("mixRects", y1),
                )),
            )),
            w2.change_var("cm.k", 1),
        ))
    pb.define_proc(eng, "collectMixRects", def_collectMixRects)

    def def_flushPrioLists(w: BlockWriter):
        y0_b, y1_b = eng.arg("y0"), eng.arg("y1")
        i, cell, tx, ty, gyT, gyB, ov0, ov1, mpos, sx, sy = [
            L(k) for k in ("fp.i", "fp.cl", "fp.tx", "fp.ty", "fp.gt", "fp.gb", "fp.v0", "fp.v1", "fp.mp", "fp.px", "fp.py")
        ]
        w.if_(eng.list_len("prioCells").gt(0), lambda w2: (
            w2.set_var("fp.i", 1),
            w2.repeat(eng.list_len("prioCells"), lambda w3: (
                w3.set_var("fp.cl", eng.item("prioCells", i)),
                w3.replace_item("prioMark", cell, 0),
                w3.set_var("fp.tx", eng.item("CELL_TX", cell)),
                w3.set_var("fp.ty", eng.item("CELL_TY", cell)),
                w3.set_var("fp.gt", ty * 8 - _rf_scy8), w3.set_var("fp.gb", gyT + 8),
                w3.set_var("fp.v0", gyT), w3.if_(ov0.lt(y0_b), lambda w4: w4.set_var("fp.v0", y0_b)),
                w3.set_var("fp.v1", gyB), w3.if_(ov1.gt(y1_b), lambda w4: w4.set_var("fp.v1", y1_b)),
                w3.if_(ov1.gt(ov0), lambda w4: (
                    w4.set_var("fp.mp", _rf_mapB + ((_rf_by0 + ty) % 32) * 32 + ((_rf_bx0 + tx) % 32)),
                    w4.set_var("fp.px", -160 + tx * 16 - _rf_ox),
                    w4.set_var("fp.py", 168 - ty * 16 + _rf_oy),
                    _emit_prio_cell_clipped(w4, mpos, sx, sy, tx * 8 - _rf_scx8, ty * 8 - _rf_scy8, ov0 - gyT, ov1 - gyT),
                )),
                w3.change_var("fp.i", 1),
            )),
            w2.delete_all("prioCells"),
        ))
        w.if_(eng.list_len("prioWin").gt(0), lambda w2: (
            w2.set_var("fp.i", 1),
            w2.repeat(eng.list_len("prioWin"), lambda w3: (
                w3.set_var("fp.cl", eng.item("prioWin", i)),
                w3.replace_item("prioWinMark", cell, 0),
                w3.set_var("fp.tx", eng.item("CELL_TX", cell)),
                w3.set_var("fp.ty", eng.item("CELL_TY", cell)),
                w3.set_var("fp.gt", _rf_wy + ty * 8), w3.set_var("fp.gb", gyT + 8),
                w3.set_var("fp.v0", gyT), w3.if_(ov0.lt(y0_b), lambda w4: w4.set_var("fp.v0", y0_b)),
                w3.set_var("fp.v1", gyB), w3.if_(ov1.gt(y1_b), lambda w4: w4.set_var("fp.v1", y1_b)),
                w3.if_(ov1.gt(ov0), lambda w4: w4.call("winCellStamp", tx, ty, ov0 - gyT, ov1 - gyT, 1)),
                w3.change_var("fp.i", 1),
            )),
            w2.delete_all("prioWin"),
        ))
    pb.define_proc(eng, "flushPrioLists", def_flushPrioLists)

    def def_chkSpMask(w: BlockWriter):
        rx_a, ry_a, sh_a, md = [eng.arg(k) for k in ("rx", "ry", "sh", "md")]
        x0, x1, y0, y1, tx, ty, cl = [L(k) for k in ("mb.x0", "mb.x1", "mb.y0", "mb.y1", "mb.tx", "mb.ty", "mb.cl")]
        w.set_var("rf.ov", 0)
        w.set_var("mb.x0", floor_((rx_a + _rf_scx8) / 8)); w.if_(x0.lt(0), lambda w2: w2.set_var("mb.x0", 0))
        w.set_var("mb.x1", floor_((rx_a + 7 + _rf_scx8) / 8)); w.if_(x1.gt(_rf_cols - 1), lambda w2: w2.set_var("mb.x1", _rf_cols - 1))
        w.set_var("mb.y0", floor_((ry_a + _rf_scy8) / 8)); w.if_(y0.lt(0), lambda w2: w2.set_var("mb.y0", 0))
        w.set_var("mb.y1", floor_((ry_a + sh_a - 1 + _rf_scy8) / 8)); w.if_(y1.gt(_rf_rows - 1), lambda w2: w2.set_var("mb.y1", _rf_rows - 1))
        w.if_(op_and(x1.gt(x0 - 1), y1.gt(y0 - 1)), lambda w2: (
            w2.set_var("mb.ty", y0),
            w2.repeat(y1 - y0 + 1, lambda w3: (
                w3.set_var("mb.tx", x0),
                w3.repeat(x1 - x0 + 1, lambda w4: (
                    w4.set_var("mb.cl", ty * 21 + tx + 1),
                    w4.if_else(md.eq(0),
                        lambda w5: w5.if_(eng.item("oldSpMark", cl).eq(1), lambda w6: w6.set_var("rf.ov", 1)),
                        lambda w5: w5.if_(eng.item("spOverMask", cl).eq(1), lambda w6: w6.set_var("rf.ov", 1))),
                    w4.change_var("mb.tx", 1),
                )),
                w3.change_var("mb.ty", 1),
            )),
        ))
    pb.define_proc(eng, "chkSpMask", def_chkSpMask)

    def def_drawOneSp(w: BlockWriter):
        si_a, b0_a, b1_a = [eng.arg(k) for k in ("si", "b0", "b1")]
        ry, rx, tid, fl, xfl, yfl, sx, sy, ts, v0, v1, cs, pk, c1_v, c2_v = [
            L(k) for k in ("ds.ry", "ds.rx", "ds.ti", "ds.fl", "ds.xf", "ds.yf", "ds.px", "ds.py", "ds.ts", "ds.v0", "ds.v1", "ds.cs", "ds.pk", "ds.c1", "ds.c2")
        ]
        def _draw_tile(wt: BlockWriter, y_expr: Expr, r0_e: Expr, r1_e: Expr, cache_var: Optional[str] = None):
            wt.if_(eng.item("tileDirty", ts).eq(1), lambda w2: w2.call("resolveTile", ts))
            wt.set_var("ds.cs", eng.item("tileSpCos", ts))
            if cache_var:
                wt.set_var(cache_var, -1)
            wt.if_(cs.ne(cmap["sp_tile_0"]), lambda w2: w2.if_else(op_and(r0_e.eq(0), r1_e.eq(8)),
                lambda w3: (
                    w3.set_var("ds.cs", 0),
                    *(
                        [
                            w3.if_else(cgbPalUsed.eq(0),
                                lambda w4: w4.if_else(yfl.eq(0),
                                    lambda w5: w5.set_var("ds.cs", eng.item("tileSpCos", ts)),
                                    lambda w5: (w5.call("resolveVar", eng.item("tileHash", ts), 740, 1, 1), w5.set_var("ds.cs", retCos)) if has_vht else None),
                                lambda w4: (
                                    _emit_cgb_pal_key_load(w4, "ds.pk", _rf_cramId, 16 + (fl % 8)),
                                    w4.call("resolveVar", eng.item("tileHash", ts), pk, 1, yfl),
                                    w4.set_var("ds.cs", retCos),
                                ) if has_vht else None)
                        ] if is_cgb else [
                            w3.if_else((floor_(fl / 16) % 2).eq(1), lambda w4: w4.set_var("ds.pk", _rf_obp1), lambda w4: w4.set_var("ds.pk", _rf_obp0)),
                            w3.if_else(op_and(floor_(pk / 4).eq(57), yfl.eq(0)),
                                lambda w4: w4.set_var("ds.cs", eng.item("tileSpCos", ts)),
                                lambda w4: (
                                    w4.call("resolveVar", eng.item("tileHash", ts), 512 + floor_(pk / 4) * 4, 1, yfl),
                                    w4.set_var("ds.cs", retCos),
                                ) if has_vht else None),
                        ]
                    ),
                    w3.if_else(cs.gt(0),
                        lambda w4: (
                            *( [w4.set_var(cache_var, cs)] if cache_var else [] ),
                            w4.if_(cs.ne(curCos), lambda w5: (w5.switch_costume(cs), w5.set_var("curCos", cs))),
                            w4.if_else(xfl.eq(1),
                                lambda w5: (w5.if_(curDir.ne(-90), lambda w6: (w6.point_in_direction(-90), w6.set_var("curDir", -90))), w5.goto(sx + 16, y_expr)),
                                lambda w5: (w5.if_(curDir.ne(90), lambda w6: (w6.point_in_direction(90), w6.set_var("curDir", 90))), w5.goto(sx, y_expr))),
                            w4.pen_stamp(),
                        ),
                        lambda w4: (
                            *( [w4.set_var(cache_var, 0)] if cache_var else [] ),
                            *( [w4.set_var("ds.pk", _rf_cramId * 16 + 8 + (fl % 8) + 1)] if is_cgb else [] ),
                            w4.call("drawDynTile", ts, sx, y_expr, 1, pk, xfl, yfl, 0, 8),
                        )),
                ),
                lambda w3: (
                    *( [w3.set_var(cache_var, 0)] if cache_var else [] ),
                    *(
                        [w3.set_var("ds.pk", _rf_cramId * 16 + 8 + (fl % 8) + 1)] if is_cgb
                        else [w3.if_else((floor_(fl / 16) % 2).eq(1), lambda w4: w4.set_var("ds.pk", _rf_obp1), lambda w4: w4.set_var("ds.pk", _rf_obp0))]
                    ),
                    w3.call("drawDynTile", ts, sx, y_expr, 1, pk, xfl, yfl, r0_e, r1_e),
                )))
        w.set_var("ds.ry", eng.item("OAM", si_a * 4 - 3) - 16)
        w.set_var("ds.rx", eng.item("OAM", si_a * 4 - 2) - 8)
        w.set_var("ds.ti", eng.item("OAM", si_a * 4 - 1))
        w.if_(_rf_sh.eq(16), lambda w2: w2.set_var("ds.ti", floor_(tid / 2) * 2))
        w.set_var("ds.fl", eng.item("OAM", si_a * 4))
        w.set_var("ds.xf", eng.item("B_XFL", fl + 1))
        w.set_var("ds.yf", eng.item("B_YFL", fl + 1))
        w.set_var("ds.px", -160 + rx * 2)
        w.set_var("ds.py", 168 - ry * 2)
        def _emit_uncached(w_u: BlockWriter):
            w_u.if_else(op_and(_rf_sh.eq(16), yfl.eq(1)), lambda w4: w4.set_var("ds.ts", tid + 2), lambda w4: w4.set_var("ds.ts", tid + 1))
            if is_cgb:
                w_u.change_var("ds.ts", eng.item("B_VBK", fl + 1))
            w_u.if_else(b0_a.lt(0),
                lambda w4: (w4.set_var("ds.v0", ry), w4.set_var("ds.v1", ry + 8)),
                lambda w4: (
                    w4.set_var("ds.v0", ry), w4.if_(v0.lt(b0_a), lambda w5: w5.set_var("ds.v0", b0_a)),
                    w4.set_var("ds.v1", ry + 8), w4.if_(v1.gt(b1_a), lambda w5: w5.set_var("ds.v1", b1_a)),
                ))
            w_u.if_(v1.gt(v0), lambda w4: _draw_tile(w4, sy, v0 - ry, v1 - ry, "ds.c1"))
            w_u.if_(_rf_sh.eq(16), lambda w4: (
                w4.if_else(b0_a.lt(0),
                    lambda w5: (w5.set_var("ds.v0", ry + 8), w5.set_var("ds.v1", ry + 16)),
                    lambda w5: (
                        w5.set_var("ds.v0", ry + 8), w5.if_(v0.lt(b0_a), lambda w6: w6.set_var("ds.v0", b0_a)),
                        w5.set_var("ds.v1", ry + 16), w5.if_(v1.gt(b1_a), lambda w6: w6.set_var("ds.v1", b1_a)),
                    )),
                w4.if_(v1.gt(v0), lambda w5: (
                    w5.if_else(yfl.eq(1), lambda w6: w6.set_var("ds.ts", tid + 1), lambda w6: w6.set_var("ds.ts", tid + 2)),
                    *( [w5.change_var("ds.ts", eng.item("B_VBK", fl + 1))] if is_cgb else [] ),
                    _draw_tile(w5, sy - 16, v0 - (ry + 8), v1 - (ry + 8), "ds.c2"),
                )),
            ))
            w_u.if_(op_and(b0_a.lt(0), _rf_cramId.eq(0)), lambda w4: (
                w4.replace_item("SP_COS1", si_a, c1_v),
                w4.replace_item("SP_COS2", si_a, c2_v),
                w4.replace_item("SP_KEY1", si_a, eng.item("OAM", si_a * 4 - 1) * 256 + fl),
                w4.replace_item("SP_KEY2", si_a, (eng.item("spPrevS2", si_a) * 2 + cgbPalUsed) if is_cgb else eng.item("spPrevS2", si_a)),
                w4.if_else(op_and(c1_v.ne(0), op_or(_rf_sh.eq(8), c2_v.ne(0))),
                    lambda w5: w5.replace_item("SP_EP", si_a, ((tileEpoch * 65536 + objPalEpoch * 2 + cgbPalUsed) if is_cgb else (tileEpoch * 65536 + _rf_obp0 * 256 + _rf_obp1)) * 2 + floor_(_rf_sh / 16)),
                    lambda w5: w5.replace_item("SP_EP", si_a, -1)),
            ))

        w.set_var("ds.c1", 0)
        w.set_var("ds.c2", 0)
        w.if_else(op_and(b0_a.lt(0), op_and(_rf_cramId.eq(0), op_and(eng.item("SP_KEY1", si_a).eq(eng.item("OAM", si_a * 4 - 1) * 256 + fl),
                  eng.item("SP_EP", si_a).eq(((tileEpoch * 65536 + objPalEpoch * 2 + cgbPalUsed) if is_cgb else (tileEpoch * 65536 + _rf_obp0 * 256 + _rf_obp1)) * 2 + floor_(_rf_sh / 16))))),
            lambda w3: (
                w3.if_else(xfl.eq(1),
                    lambda w4: (w4.change_var("ds.px", 16), w4.if_(curDir.ne(-90), lambda w5: (w5.point_in_direction(-90), w5.set_var("curDir", -90)))),
                    lambda w4: w4.if_(curDir.ne(90), lambda w5: (w5.point_in_direction(90), w5.set_var("curDir", 90)))),
                w3.set_var("ds.cs", eng.item("SP_COS1", si_a)),
                w3.if_(cs.gt(0), lambda w4: (
                    w4.if_(cs.ne(curCos), lambda w5: (w5.switch_costume(cs), w5.set_var("curCos", cs))),
                    w4.goto(sx, sy), w4.pen_stamp(),
                )),
                w3.if_(_rf_sh.eq(16), lambda w4: (
                    w4.set_var("ds.cs", eng.item("SP_COS2", si_a)),
                    w4.if_(cs.gt(0), lambda w5: (
                        w5.if_(cs.ne(curCos), lambda w6: (w6.switch_costume(cs), w6.set_var("curCos", cs))),
                        w5.goto(sx, sy - 16), w5.pen_stamp(),
                    )),
                )),
            ),
            _emit_uncached)
    pb.define_proc(eng, "drawOneSp", def_drawOneSp)

    def def_oamDiff(w: BlockWriter):
        frd = eng.arg("frd")
        i, oay, rx, ry, cv, tid, fl, t1, t2, s1, s2, chg = [
            L(k) for k in ("od.i", "od.oy2", "od.rx", "od.ry", "od.cv", "od.ti", "od.fl", "od.t1", "od.t2", "od.s1", "od.s2", "od.chg")
        ]
        w.set_var("rf.hp", 0)
        w.set_var("rf.ad", 0)
        w.if_(op_or(op_or(frd.eq(1), oamDirty.eq(1)), anySpVis.eq(1)), lambda wg: (
            wg.if_else((floor_(_rf_lcdc / 4) % 2).eq(1), lambda w2: w2.set_var("rf.sh", 16), lambda w2: w2.set_var("rf.sh", 8)),
            wg.if_else((floor_(_rf_lcdc / 2) % 2).eq(1),
                lambda w2: (
                    w2.set_var("anySpVis", 0),
                    w2.set_var("od.i", 1),
                    w2.repeat(40, lambda w3: (
                        w3.set_var("od.oy2", eng.item("OAM", i * 4 - 3)),
                        w3.if_else(op_and(oay.eq(0), eng.item("spPrevVis", i).eq(0)),
                            lambda w4: w4.replace_item("dirtySp", i, 0),
                            lambda w4: (
                                w4.set_var("od.rx", eng.item("OAM", i * 4 - 2) - 8),
                                w4.set_var("od.ry", oay - 16),
                                w4.set_var("od.cv", 0),
                                w4.if_(op_and(op_and(oay.gt(0), oay.lt(160)), op_and(ry.gt(-_rf_sh), op_and(rx.gt(-8), rx.lt(160)))),
                                    lambda w5: w5.set_var("od.cv", 1)),
                                w4.if_else(cv.eq(0),
                                    lambda w5: w5.if_else(eng.item("spPrevVis", i).eq(1),
                                        lambda w6: (
                                            w6.replace_item("dirtySp", i, 1), w6.set_var("rf.ad", 1),
                                            w6.if_(frd.eq(0), lambda w7: w7.call("markSpBbox", eng.item("spPrevX", i), eng.item("spPrevY", i), eng.item("spPrevSh", i), 1, 1, 1)),
                                        ),
                                        lambda w6: w6.replace_item("dirtySp", i, 0)),
                                    lambda w5: (
                                        w5.set_var("anySpVis", 1),
                                        w5.set_var("od.ti", eng.item("OAM", i * 4 - 1)),
                                        w5.if_(_rf_sh.eq(16), lambda w6: w6.set_var("od.ti", floor_(tid / 2) * 2)),
                                        w5.set_var("od.fl", eng.item("OAM", i * 4)),
                                        w5.set_var("od.t1", tid + 1 + (eng.item("B_VBK", fl + 1) if is_cgb else 0)),
                                        w5.set_var("od.t2", tid + 2 + (eng.item("B_VBK", fl + 1) if is_cgb else 0)),
                                        w5.if_(_rf_sh.eq(8), lambda w6: w6.set_var("od.t2", 1)),
                                        w5.if_(eng.item("tileDirty", t1).eq(1), lambda w6: w6.call("resolveTile", t1)),
                                        w5.if_(op_and(_rf_sh.eq(16), eng.item("tileDirty", t2).eq(1)), lambda w6: w6.call("resolveTile", t2)),
                                        w5.set_var("od.s1", (tid * 256 + fl) * 2),
                                        w5.if_(_rf_sh.eq(16), lambda w6: w6.change_var("od.s1", 1)),
                                        w5.set_var("od.s2", (eng.item("tileVer", t1) * 4096 + eng.item("tileVer", t2)) * 256 + (eng.item("OBJ_PAL_VER", (fl % 8) + 1) if is_cgb else 0)),
                                        *( [] if is_cgb else [
                                            w5.if_else((floor_(fl / 16) % 2).eq(1), lambda w6: w6.change_var("od.s2", _rf_obp1), lambda w6: w6.change_var("od.s2", _rf_obp0)),
                                        ] ),
                                        w5.set_var("od.chg", 0),
                                        w5.if_(op_or(eng.item("spPrevVis", i).eq(0), op_or(rx.ne(eng.item("spPrevX", i)), op_or(ry.ne(eng.item("spPrevY", i)), op_or(s1.ne(eng.item("spPrevS1", i)), s2.ne(eng.item("spPrevS2", i)))))),
                                            lambda w6: w6.set_var("od.chg", 1)),
                                        w5.if_else(chg.eq(1),
                                            lambda w6: (
                                                w6.replace_item("dirtySp", i, 1), w6.set_var("rf.ad", 1),
                                                w6.if_(frd.eq(0), lambda w7: (
                                                    w7.if_(eng.item("spPrevVis", i).eq(1), lambda w8: w8.call("markSpBbox", eng.item("spPrevX", i), eng.item("spPrevY", i), eng.item("spPrevSh", i), 1, 1, 1)),
                                                    w7.call("markSpBbox", rx, ry, _rf_sh, 0, 1, 1),
                                                )),
                                            ),
                                            lambda w6: (
                                                w6.replace_item("dirtySp", i, 0),
                                                w6.if_(frd.eq(0), lambda w7: (
                                                    w7.call("chkSpMask", rx, ry, _rf_sh, 0),
                                                    w7.if_(_rf_ov.eq(1), lambda w8: (
                                                        w8.replace_item("dirtySp", i, 1), w8.set_var("rf.ad", 1),
                                                        w8.call("markSpBbox", rx, ry, _rf_sh, 0, 1, 1),
                                                    )),
                                                )),
                                            )),
                                        w5.if_(op_and(eng.item("dirtySp", i).eq(1), fl.gt(127)), lambda w6: w6.set_var("rf.hp", 1)),
                                    )),
                            )),
                        w3.change_var("od.i", 1),
                    )),
                    w2.if_(op_and(frd.eq(0), eng.list_len("spOverList").gt(0)), lambda w3: w3.call("chkSpOver", 1)),
                ),
                lambda w2: (
                    w2.set_var("anySpVis", 0),
                    w2.set_var("od.i", 1),
                    w2.repeat(40, lambda w3: (
                        w3.replace_item("dirtySp", i, 0),
                        w3.if_(eng.item("spPrevVis", i).eq(1), lambda w4: (
                            w4.if_(frd.eq(0), lambda w5: w5.call("markSpBbox", eng.item("spPrevX", i), eng.item("spPrevY", i), eng.item("spPrevSh", i), 1, 0, 1)),
                            w4.replace_item("spPrevVis", i, 0),
                        )),
                        w3.change_var("od.i", 1),
                    )),
                )),
        ))
    pb.define_proc(eng, "oamDiff", def_oamDiff)

    def def_finishOam(w: BlockWriter):
        frd = eng.arg("frd")
        i, oi, oay, rx, ry, tid, fl, t1, t2, s1, s2, ep_v, sh16_v = [
            L(k) for k in ("fo.i", "fo.oi", "fo.oy2", "fo.rx", "fo.ry", "fo.ti", "fo.fl", "fo.t1", "fo.t2", "fo.s1", "fo.s2", "fo.ep", "fo.s6")
        ]
        x0, x1, y0, y1, tx, ty, cl, mp, sx, sy = [
            L(k) for k in ("fo.x0", "fo.x1", "fo.y0", "fo.y1", "fo.tx", "fo.ty", "fo.cl", "fo.mp", "fo.px", "fo.py")
        ]
        ep_expr = ((tileEpoch * 65536 + objPalEpoch * 2 + cgbPalUsed) if is_cgb else (tileEpoch * 65536 + _rf_obp0 * 256 + _rf_obp1)) * 2 + sh16_v
        w.if_else(frd.eq(1),
            lambda w_f: (
                w_f.set_var("rf.hp", 0),
                w_f.set_var("anySpVis", 0),
                w_f.delete_all("visSp"),
                w_f.if_else((floor_(_rf_lcdc / 4) % 2).eq(1),
                    lambda w2: (w2.set_var("rf.sh", 16), w2.set_var("fo.s6", 1), w2.set_var("fo.mh", 0)),
                    lambda w2: (w2.set_var("rf.sh", 8), w2.set_var("fo.s6", 0), w2.set_var("fo.mh", 8))),
                w_f.if_else(_rf_cramId.eq(0), lambda w2: w2.set_var("fo.ep", ep_expr), lambda w2: w2.set_var("fo.ep", -999)),
                w_f.if_else((floor_(_rf_lcdc / 2) % 2).eq(1),
                    lambda w2: (
                        w2.set_var("rf.bm", (_rf_lcdc % 2) if is_cgb else 1),
                        w2.set_var("fo.i", 1),
                        w2.set_var("fo.oi", 4),
                        w2.repeat(40, lambda w3: (
                            w3.set_var("fo.oy2", eng.item("OAM", oi - 3)),
                            w3.if_else(oay.gt(L("fo.mh")),
                                lambda w4: w4.if_else(oay.lt(160),
                                    lambda w5: (
                                        w5.set_var("fo.rx", eng.item("OAM", oi - 2) - 8),
                                        w5.if_else(op_and(rx.gt(-8), rx.lt(160)),
                                            lambda w6: (
                                                w6.set_var("fo.ry", oay - 16),
                                                w6.set_var("fo.fl", eng.item("OAM", oi)),
                                                w6.set_var("fo.s1", eng.item("OAM", oi - 1) * 256 + fl),
                                                w6.if_else(op_and(eng.item("SP_EP", i).eq(ep_v), eng.item("SP_KEY1", i).eq(s1)),
                                                    lambda w7: (
                                                        w7.replace_item("spPrevX", i, rx),
                                                        w7.replace_item("spPrevY", i, ry),
                                                        w7.if_(eng.item("spPrevVis", i).eq(0), lambda w8: (
                                                            w8.set_var("fo.ti", eng.item("OAM", oi - 1)),
                                                            w8.if_(sh16_v.eq(1), lambda w9: w9.change_var("fo.ti", Expr("lit", 0) - (tid % 2))),
                                                            w8.replace_item("spPrevVis", i, 1),
                                                            w8.replace_item("spPrevSh", i, _rf_sh),
                                                            w8.replace_item("spPrevFl", i, fl),
                                                            w8.replace_item("spPrevS1", i, (tid * 256 + fl) * 2 + sh16_v),
                                                        )),
                                                        w7.add_to_list("visSp", i),
                                                    ),
                                                    lambda w7: (
                                                        w7.replace_item("SP_EP", i, -1),
                                                        w7.set_var("fo.ti", eng.item("OAM", oi - 1)),
                                                        w7.if_(sh16_v.eq(1), lambda w8: w8.change_var("fo.ti", Expr("lit", 0) - (tid % 2))),
                                                        w7.set_var("fo.t1", tid + 1 + (eng.item("B_VBK", fl + 1) if is_cgb else 0)),
                                                        w7.set_var("fo.t2", tid + 2 + (eng.item("B_VBK", fl + 1) if is_cgb else 0)),
                                                        w7.if_(sh16_v.eq(0), lambda w8: w8.set_var("fo.t2", 1)),
                                                        w7.if_(eng.item("tileDirty", t1).eq(1), lambda w8: w8.call("resolveTile", t1)),
                                                        w7.if_(op_and(sh16_v.eq(1), eng.item("tileDirty", t2).eq(1)), lambda w8: w8.call("resolveTile", t2)),
                                                        w7.replace_item("spPrevVis", i, 1),
                                                        w7.replace_item("spPrevX", i, rx),
                                                        w7.replace_item("spPrevY", i, ry),
                                                        w7.replace_item("spPrevSh", i, _rf_sh),
                                                        w7.replace_item("spPrevFl", i, fl),
                                                        w7.replace_item("spPrevS1", i, (tid * 256 + fl) * 2 + sh16_v),
                                                        w7.set_var("fo.s2", (eng.item("tileVer", t1) * 4096 + eng.item("tileVer", t2)) * 256 + (eng.item("OBJ_PAL_VER", (fl % 8) + 1) if is_cgb else 0)),
                                                        *( [] if is_cgb else [
                                                            w7.if_else((floor_(fl / 16) % 2).eq(1), lambda w8: w8.change_var("fo.s2", _rf_obp1), lambda w8: w8.change_var("fo.s2", _rf_obp0)),
                                                        ] ),
                                                        w7.replace_item("spPrevS2", i, s2),
                                                        w7.add_to_list("visSp", i),
                                                    )),
                                                w6.if_(fl.gt(127), lambda w7: w7.set_var("rf.hp", 1)),
                                            ),
                                            lambda w6: w6.if_(eng.item("spPrevVis", i).eq(1), lambda w7: w7.replace_item("spPrevVis", i, 0))),
                                    ),
                                    lambda w5: w5.if_(eng.item("spPrevVis", i).eq(1), lambda w6: w6.replace_item("spPrevVis", i, 0))),
                                lambda w4: w4.if_(eng.item("spPrevVis", i).eq(1), lambda w5: w5.replace_item("spPrevVis", i, 0))),
                            w3.change_var("fo.i", 1),
                            w3.change_var("fo.oi", 4),
                        )),
                        w2.if_(eng.list_len("visSp").gt(0), lambda w3: w3.set_var("anySpVis", 1)),
                    ),
                    lambda w2: (
                        w2.set_var("fo.i", 1),
                        w2.repeat(40, lambda w3: (
                            w3.if_(eng.item("spPrevVis", i).eq(1), lambda w4: w4.replace_item("spPrevVis", i, 0)),
                            w3.change_var("fo.i", 1),
                        )),
                    )),
            ),
            lambda w_inc: (
                w_inc.if_else(_rf_sh.eq(16), lambda w2: w2.set_var("fo.s6", 1), lambda w2: w2.set_var("fo.s6", 0)),
                w_inc.if_else(_rf_cramId.eq(0), lambda w2: w2.set_var("fo.ep", ep_expr), lambda w2: w2.set_var("fo.ep", -999)),
                w_inc.delete_all("visSp"),
                w_inc.if_(op_and((floor_(_rf_lcdc / 2) % 2).eq(1), _rf_ad.eq(1)), lambda w2: (
                    w2.set_var("rf.bm", (_rf_lcdc % 2) if is_cgb else 1),
                    w2.set_var("fo.i", 1),
                    w2.repeat(40, lambda w3: (
                        w3.if_(eng.item("dirtySp", i).eq(1), lambda w4: (
                            w4.set_var("fo.oy2", eng.item("OAM", i * 4 - 3)),
                            w4.set_var("fo.rx", eng.item("OAM", i * 4 - 2) - 8),
                            w4.set_var("fo.ry", oay - 16),
                            w4.if_else(op_and(op_and(oay.gt(0), oay.lt(160)), op_and(ry.gt(-_rf_sh), op_and(rx.gt(-8), rx.lt(160)))),
                                lambda w5: (
                                    w5.set_var("fo.ti", eng.item("OAM", i * 4 - 1)),
                                    w5.if_(sh16_v.eq(1), lambda w6: w6.set_var("fo.ti", floor_(tid / 2) * 2)),
                                    w5.set_var("fo.fl", eng.item("OAM", i * 4)),
                                    w5.if_(eng.item("SP_KEY1", i).ne(eng.item("OAM", i * 4 - 1) * 256 + fl), lambda w6: w6.replace_item("SP_EP", i, -1)),
                                    w5.set_var("fo.t1", tid + 1 + (eng.item("B_VBK", fl + 1) if is_cgb else 0)),
                                    w5.set_var("fo.t2", tid + 2 + (eng.item("B_VBK", fl + 1) if is_cgb else 0)),
                                    w5.if_(sh16_v.eq(0), lambda w6: w6.set_var("fo.t2", 1)),
                                    w5.if_(eng.item("tileDirty", t1).eq(1), lambda w6: w6.call("resolveTile", t1)),
                                    w5.if_(op_and(sh16_v.eq(1), eng.item("tileDirty", t2).eq(1)), lambda w6: w6.call("resolveTile", t2)),
                                    w5.replace_item("spPrevVis", i, 1),
                                    w5.replace_item("spPrevX", i, rx),
                                    w5.replace_item("spPrevY", i, ry),
                                    w5.replace_item("spPrevSh", i, _rf_sh),
                                    w5.replace_item("spPrevFl", i, fl),
                                    w5.replace_item("spPrevS1", i, (tid * 256 + fl) * 2 + sh16_v),
                                    w5.set_var("fo.s2", (eng.item("tileVer", t1) * 4096 + eng.item("tileVer", t2)) * 256 + (eng.item("OBJ_PAL_VER", (fl % 8) + 1) if is_cgb else 0)),
                                    *( [] if is_cgb else [
                                        w5.if_else((floor_(fl / 16) % 2).eq(1), lambda w6: w6.change_var("fo.s2", _rf_obp1), lambda w6: w6.change_var("fo.s2", _rf_obp0)),
                                    ] ),
                                    w5.replace_item("spPrevS2", i, s2),
                                    w5.add_to_list("visSp", i),
                                ),
                                lambda w5: w5.replace_item("spPrevVis", i, 0)),
                        )),
                        w3.change_var("fo.i", 1),
                    )),
                )),
            ))
        w.if_(eng.list_len("visSp").gt(0), lambda w2: (
            w2.if_else(op_or(op_and(_rf_hp.eq(1), _rf_bm.eq(1)), op_and(cgbBgPrioUsed.eq(1), _rf_bm.eq(1)) if is_cgb else op_and(_rf_hp.eq(1), _rf_bm.eq(1))),
                lambda w3: (
                    w3.delete_all("hpSpList"),
                    w3.delete_all("mixRects"),
                    w3.if_(_rf_hp.eq(1), lambda w4: (
                        w4.set_var("fo.k", eng.list_len("visSp")),
                        w4.repeat(eng.list_len("visSp"), lambda w5: (
                            w5.set_var("fo.i", eng.item("visSp", L("fo.k"))),
                            w5.if_(i.lt(0), lambda w6: w6.set_var("fo.i", Expr("lit", 0) - i)),
                            w5.if_(eng.item("spPrevFl", i).gt(127), lambda w7: (
                                w7.call("drawOneSp", i, -1, 0),
                                w7.add_to_list("hpSpList", i),
                                w7.call("markPrioCells", eng.item("spPrevX", i), eng.item("spPrevY", i), eng.item("spPrevSh", i), 0),
                            )),
                            w5.change_var("fo.k", -1),
                        )),
                        w4.call("flushPrioLists", 0, 144),
                    )),
                    w3.set_var("fo.k", eng.list_len("visSp")),
                    w3.repeat(eng.list_len("visSp"), lambda w4: (
                        w4.set_var("fo.i", eng.item("visSp", L("fo.k"))),
                        w4.if_(i.lt(0), lambda w5: w5.set_var("fo.i", Expr("lit", 0) - i)),
                        w4.if_(eng.item("spPrevFl", i).lt(128), lambda w6: (
                            w6.call("drawOneSp", i, -1, 0),
                            w6.if_(eng.list_len("hpSpList").gt(0), lambda w7: w7.call("collectMixRects", i, eng.item("spPrevX", i), eng.item("spPrevY", i), eng.item("spPrevSh", i), 0, 144, 1)),
                            *(
                                [
                                    w6.if_(cgbBgPrioUsed.eq(1), lambda w7: w7.call("markPrioCells", eng.item("spPrevX", i), eng.item("spPrevY", i), eng.item("spPrevSh", i), 1))
                                ] if is_cgb else []
                            ),
                        )),
                        w4.change_var("fo.k", -1),
                    )),
                    w3.if_(eng.list_len("mixRects").gt(0), lambda w4: (
                        w4.set_var("fo.i", 1),
                        w4.repeat(floor_(eng.list_len("mixRects") / 4), lambda w5: (
                            w5.call("fixMixRect", eng.item("mixRects", i), eng.item("mixRects", i + 1), eng.item("mixRects", i + 2), eng.item("mixRects", i + 3)),
                            w5.change_var("fo.i", 4),
                        )),
                        w4.delete_all("mixRects"),
                    )),
                    w3.delete_all("hpSpList"),
                    *(
                        [
                            w3.call("flushPrioLists", 0, 144),
                        ] if is_cgb else []
                    ),
                ),
                lambda w3: (
                    w3.set_var("fo.k", eng.list_len("visSp")),
                    w3.repeat(eng.list_len("visSp"), lambda w4: (
                        w4.set_var("fo.i", eng.item("visSp", L("fo.k"))),
                        w4.if_else(eng.item("SP_EP", i).eq(ep_v),
                            lambda w5: (
                                w5.set_var("ds.px", -160 + eng.item("spPrevX", i) * 2),
                                w5.set_var("ds.py", 168 - eng.item("spPrevY", i) * 2),
                                w5.if_else(eng.item("spPrevFl", i).lt(32),
                                    lambda w6: w6.if_(curDir.ne(90), lambda w7: (w7.point_in_direction(90), w7.set_var("curDir", 90))),
                                    lambda w6: w6.if_else(eng.item("B_XFL", eng.item("spPrevFl", i) + 1).eq(1),
                                        lambda w7: (w7.change_var("ds.px", 16), w7.if_(curDir.ne(-90), lambda w8: (w8.point_in_direction(-90), w8.set_var("curDir", -90)))),
                                        lambda w7: w7.if_(curDir.ne(90), lambda w8: (w8.point_in_direction(90), w8.set_var("curDir", 90))))),
                                w5.set_var("ds.cs", eng.item("SP_COS1", i)),
                                w5.if_(L("ds.cs").gt(0), lambda w6: (
                                    w6.if_(L("ds.cs").ne(curCos), lambda w7: (w7.switch_costume(L("ds.cs")), w7.set_var("curCos", L("ds.cs")))),
                                    w6.goto(L("ds.px"), L("ds.py")), w6.pen_stamp(),
                                )),
                                w5.if_(sh16_v.eq(1), lambda w6: (
                                    w6.set_var("ds.cs", eng.item("SP_COS2", i)),
                                    w6.if_(L("ds.cs").gt(0), lambda w7: (
                                        w7.if_(L("ds.cs").ne(curCos), lambda w8: (w8.switch_costume(L("ds.cs")), w8.set_var("curCos", L("ds.cs")))),
                                        w7.goto(L("ds.px"), L("ds.py") - 16), w7.pen_stamp(),
                                    )),
                                )),
                            ),
                            lambda w5: w5.call("drawOneSp", i, -1, 0)),
                        w4.change_var("fo.k", -1),
                    )),
                )),
            w2.if_(curDir.ne(90), lambda w3: (w3.point_in_direction(90), w3.set_var("curDir", 90))),
        ))
    pb.define_proc(eng, "finishOam", def_finishOam)

    def def_renderFrame(w: BlockWriter):
        """
        Pixel-Exact 30 FPS Tri-Path + Mid-Screen Split + OAM-Diffing PPU:
          - Step 0: Time-sliced O(1) tail-pop `dirtyTiles` resolution (4..12 tiles/frame).
          - Unsplit Mode (0 overhead): MAP_MT 2x2 meta-tiles, MAP_COS cache, OAM diffing, 4-step 0x80 priority.
          - Raster-Split Mode (`splitLog`): exact merged [y0, y1) bands with bandSig caching & [r0, r1) clipping.
        """
        lcdc, scx, scy, ox, oy, bx0, by0, mapB, tb = [
            L(k) for k in ("rf.lc", "rf.sx", "rf.sy", "rf.ox", "rf.oy", "rf.bx", "rf.by", "rf.mb", "rf.tb")
        ]
        tx, ty, tid, ts, cosId, sx, sy, i, fl, sh, xfl, yfl, wx, wy, wmb = [
            L(k) for k in ("rf.tx", "rf.ty", "rf.ti", "rf.ts", "rf.cs", "rf.px", "rf.py", "rf.i", "rf.fl", "rf.sh", "rf.xf", "rf.yf", "rf.wx", "rf.wy", "rf.wm")
        ]
        nf, rb, cb, cell, sig, wOn, scrld = [L(k) for k in ("rf.nf", "rf.rb", "rf.cb", "rf.cl", "rf.sg", "rf.wo", "rf.sc")]
        x0, x1, y0, y1, rx, ry, oay = [L(k) for k in ("rf.x0", "rf.x1", "rf.y0", "rf.y1", "rf.rx", "rf.ry", "rf.oy2")]
        cols_n = L("rf.cn"); rows_n = L("rf.rn")
        mpos = L("rf.mp"); battr = L("rf.ba")
        dlen = L("rf.dl"); dcnt = L("rf.dc"); rDone = L("rf.rd"); mi = L("rf.mi")
        bgp, obp0, obp1, cramId = [L(k) for k in ("rf.bp", "rf.o0", "rf.o1", "rf.cr")]
        scx8, scy8, curVis, spS1, spS2 = [L(k) for k in ("rf.x8", "rf.y8", "rf.cv", "rf.s1", "rf.s2")]
        ovFlag, hasPrioSp, bgMast, spPrio = [L(k) for k in ("rf.ov", "rf.hp", "rf.bm", "rf.sp")]
        palK, mtCos = [L(k) for k in ("rf.pk", "rf.mt")]
        wCols, wRows = L("rf.wc"), L("rf.wr")
        spTs1, spTs2, spChg = L("rf.t1"), L("rf.t2"), L("rf.chg")
        # Split band vars
        by_0, by_1, bandEnd, sIdx, sLen, bIdx, numB = [L(k) for k in ("rf.b0", "rf.b1", "rf.be", "rf.si", "rf.sl", "rf.bi", "rf.nb")]
        gyT, gyB, ov0, ov1, needBg, bSig = [L(k) for k in ("rf.gt", "rf.gb", "rf.v0", "rf.v1", "rf.nd", "rf.bs")]

        def stamp_signed_cos(w_in: BlockWriter, cid_expr: Expr, sx_e: Expr, sy_e: Expr):
            w_in.if_else(cid_expr.lt(0),
                lambda w: (
                    w.if_(curCos.ne(Expr("lit", 0) - cid_expr), lambda w: (w.switch_costume(Expr("lit", 0) - cid_expr), w.set_var("curCos", Expr("lit", 0) - cid_expr))),
                    w.if_(curDir.ne(-90), lambda w: (w.point_in_direction(-90), w.set_var("curDir", -90))),
                    w.goto(sx_e + 16, sy_e),
                ),
                lambda w: (
                    w.if_(curCos.ne(cid_expr), lambda w: (w.switch_costume(cid_expr), w.set_var("curCos", cid_expr))),
                    w.if_(curDir.ne(90), lambda w: (w.point_in_direction(90), w.set_var("curDir", 90))),
                    w.goto(sx_e, sy_e),
                ))
            w_in.pen_stamp()

        def set_bg_pal_key(w_in: BlockWriter, ba_e: Expr, is_t0: int = 0):
            if not is_cgb:
                w_in.set_var("rf.pk", bgp)
            else:
                if is_t0:
                    w_in.set_var("rf.pk", (cramId * 16 + (ba_e % 8) + 1) if cramId is not None else ((ba_e % 8) + 1))
                else:
                    w_in.set_var("rf.pk", cramId * 16 + (ba_e % 8) + 1)

        def emit_draw_bg_cell_dyn(w_in: BlockWriter, mp_e: Expr, sx_e: Expr, sy_e: Expr, t0_val: int, r0_e: Expr, r1_e: Expr):
            w_in.call("drawBgCellDyn", mp_e, sx_e, sy_e, t0_val, r0_e, r1_e)

        def emit_bg_cell_from_mapcos(w_in: BlockWriter, mp_e: Expr, sx_e: Expr, sy_e: Expr, allow_skip_blank: bool = False):
            w_in.call("drawBgCell", mp_e, sx_e, sy_e, nf if allow_skip_blank else 0)

        def emit_bg_cell_trans0(w_in: BlockWriter, mp_e: Expr, sx_e: Expr, sy_e: Expr, r0_e, r1_e):
            w_in.call("drawBgTrans0", mp_e, sx_e, sy_e, tb, bgp, cramId, r0_e, r1_e)

        def clear_old_sp(w_in: BlockWriter): w_in.if_(eng.list_len("oldSp").gt(0), lambda w2: w2.call("clearList", 0))
        def clear_over_mask(w_in: BlockWriter): w_in.if_(eng.list_len("spOverList").gt(0), lambda w2: w2.call("clearList", 1))
        def clear_dirty_map(w_in: BlockWriter): w_in.if_(eng.list_len("dirtyMap").gt(0), lambda w2: w2.call("clearList", 2))
        def clear_dirty_win(w_in: BlockWriter): w_in.if_(eng.list_len("dirtyWin").gt(0), lambda w2: w2.call("clearList", 3))

        def mark_sp_bbox_lists(w_in: BlockWriter, rx_e: Expr, ry_e: Expr, sh_e: Expr, mark_old: bool, mark_over: bool, mark_win: bool):
            w_in.call("markSpBbox", rx_e, ry_e, sh_e, 1 if mark_old else 0, 1 if mark_over else 0, 1 if mark_win else 0)

        def check_sp_bbox_mask(w_in: BlockWriter, rx_e: Expr, ry_e: Expr, sh_e: Expr, mask_name: str):
            w_in.call("chkSpMask", rx_e, ry_e, sh_e, 0 if mask_name == "oldSpMark" else 1)

        def emit_draw_one_sprite(w_in: BlockWriter, si_e: Expr, by0_e: Optional[Expr], by1_e: Optional[Expr]):
            if by0_e is None:
                w_in.call("drawOneSp", si_e, -1, 0)
            else:
                w_in.call("drawOneSp", si_e, by0_e, by1_e)

        def emit_win_cell_stamp(w_in: BlockWriter, wtx_e: Expr, wty_e: Expr, r0_e: Expr, r1_e: Expr, t0_val: int, clipped):
            w_in.call("winCellStamp", wtx_e, wty_e, r0_e, r1_e, t0_val)

        # 0. Time-sliced O(1) tail-pop VRAM tile hash resolution (min 4, max 12 tiles/frame)
        w.set_var("rf.dl", eng.list_len("dirtyTiles"))
        w.if_(dlen.gt(0), lambda w: (
            w.set_var("rf.dc", 0),
            w.repeat_until(op_or(op_or(dlen.eq(0), dcnt.gt(11)), op_and(inTick.eq(1), op_and(dcnt.gt(1), (timer_() - frameT0).gt(0.013)))), lambda w: (
                w.set_var("rf.ts", eng.item("dirtyTiles", dlen)),
                w.if_(eng.item("tileDirty", ts).eq(1), lambda w2: (
                    w2.call("resolveTile", ts),
                    w2.change_var("rf.dc", 1),
                    w2.set_var("vramDirty", 1),
                )),
                w.delete_item("dirtyTiles", dlen),
                w.change_var("rf.dl", -1),
            )),
        ))

        w.set_var("rf.lc", eng.item("IO", 0x41))
        w.if_(lcdc.lt(128), lambda w: (
            w.if_(op_or(forceFull.eq(1), prevLcdc.gt(127)), lambda w: (
                w.pen_clear(), w.clear_effects(), w.set_size(100),
                w.if_(palMode.eq(1), lambda w: w.set_effect("COLOR", 55)),
                w.if_(palMode.eq(2), lambda w: w.set_effect("COLOR", -32)),
                w.if_(palMode.eq(3), lambda w: w.set_effect("COLOR", 38)),
                w.switch_costume(cmap["solid_0"]), w.goto(0, 24), w.pen_stamp(),
                w.set_var("prevLcdc", lcdc), w.set_var("forceFull", 1), w.set_var("scrValid", 0), w.set_var("needHud", 1),
            )),
            w.stop_this_script(),
        ))

        w.clear_effects()
        w.point_in_direction(90); w.set_var("curDir", 90); w.set_var("curCos", -1)
        w.set_var("dynCnt", 0)
        w.if_(palMode.gt(0), lambda w2: (
            w2.if_(palMode.eq(1), lambda w3: w3.set_effect("COLOR", 55)),
            w2.if_(palMode.eq(2), lambda w3: w3.set_effect("COLOR", -32)),
            w2.if_(palMode.eq(3), lambda w3: w3.set_effect("COLOR", 38)),
        ))

        def emit_unsplit_ppu(w_u: BlockWriter):
            hr_v = L("rf.hr")
            pu_v = L("rf.pu")
            bgRows = L("rf.br")
            w_u.set_var("rf.sx", eng.item("IO", 0x44)); w_u.set_var("rf.sy", eng.item("IO", 0x43))
            w_u.set_var("rf.wo", floor_(lcdc / 32) % 2)
            w_u.set_var("rf.wy", eng.item("IO", 0x4B)); w_u.set_var("rf.wx", eng.item("IO", 0x4C) - 7)
            w_u.set_var("rf.bp", eng.item("IO", 0x48))
            w_u.set_var("rf.o0", eng.item("IO", 0x49))
            w_u.set_var("rf.o1", eng.item("IO", 0x4A))
            w_u.set_var("rf.cr", 0)
            w_u.set_var("rf.ad", 0)
            w_u.if_else((floor_(lcdc / 16) % 2).eq(1), lambda w: w.set_var("rf.tb", 257), lambda w: w.set_var("rf.tb", 1))

            w_u.set_var("rf.sc", 0)
            w_u.if_(op_and(prevLcdc.gt(-1), op_or(scx.ne(prevScx), scy.ne(prevScy))), lambda w: w.set_var("rf.sc", 1))
            w_u.set_var("rf.hr", 0)
            w_u.if_(op_or(op_or(scrValid.eq(0), op_and(scrValid.eq(2), op_or(vramDirty.eq(1), unrefined.gt(0)))),
                          op_or(scrld.eq(1), op_or(lcdc.ne(prevLcdc), palMode.ne(prevPal)))), lambda w: w.set_var("rf.hr", 1))
            w_u.if_(prevSplitN.gt(0), lambda w: w.set_var("rf.hr", 1))
            w_u.if_(op_and(wOn.eq(1), op_or(wy.ne(prevWy), wx.ne(prevWx))), lambda w: w.set_var("rf.hr", 1))
            if not is_cgb:
                w_u.if_(bgp.ne(prevBgp), lambda w: w.set_var("rf.hr", 1))
            else:
                w_u.if_(cgbPalDirty.eq(1), lambda w: w.set_var("rf.hr", 1))
            w_u.if_(tb.ne(prevTb), lambda w: w.set_var("rf.hr", 1))

            w_u.set_var("rf.nf", 0)
            w_u.if_(op_or(forceFull.eq(1), hr_v.eq(1)), lambda w: w.set_var("rf.nf", 1))
            if not is_cgb:
                w_u.if_(bgp.ne(prevBgp), lambda w: (
                    w.set_var("prevBgp", bgp),
                    w.change_var("mapEpoch", 1),
                    *( [w.change_var("mtEpoch", 1)] if has_mt else [] ),
                ))
                w_u.if_(op_or(obp0.ne(prevObp0), obp1.ne(prevObp1)), lambda w: (
                    w.set_var("prevObp0", obp0), w.set_var("prevObp1", obp1),
                    w.if_(anySpVis.eq(1), lambda w2: w2.set_var("oamDirty", 1)),
                ))
            else:
                w_u.if_(cgbPalDirty.eq(1), lambda w: (
                    w.set_var("cgbPalDirty", 0),
                    w.change_var("mapEpoch", 1),
                    *( [w.change_var("mtEpoch", 1)] if has_mt else [] ),
                ))
            w_u.if_(tb.ne(prevTb), lambda w: (
                w.set_var("prevTb", tb), w.change_var("mapEpoch", 1),
                *( [w.change_var("mtEpoch", 1)] if has_mt else [] ),
            ))
            w_u.if_(op_or(tb.ne(lastMapTb), op_or(bgp.ne(lastMapBp), lastMapCr.ne(0))), lambda w: (
                w.change_var("mapEpoch", 1),
                *( [w.change_var("mtEpoch", 1)] if has_mt else [] ),
                w.set_var("lastMapTb", tb), w.set_var("lastMapBp", bgp), w.set_var("lastMapCr", 0),
            ))
            w_u.set_var("prevSplitN", 0)

            w_u.set_var("prevScx", scx); w_u.set_var("prevScy", scy); w_u.set_var("prevLcdc", lcdc)
            w_u.set_var("prevPal", palMode); w_u.set_var("prevWy", wy); w_u.set_var("prevWx", wx)
            w_u.if_(forceFull.eq(1), lambda w: (
                w.change_var("mapEpoch", 1),
                *( [w.change_var("mtEpoch", 1)] if has_mt else [] ),
            ))
            w_u.set_var("forceFull", 0)

            w_u.set_var("rf.bx", floor_(scx / 8)); w_u.set_var("rf.by", floor_(scy / 8))
            w_u.set_var("rf.x8", scx % 8); w_u.set_var("rf.y8", scy % 8)
            w_u.set_var("rf.ox", scx8 * 2); w_u.set_var("rf.oy", scy8 * 2)
            w_u.if_else((floor_(lcdc / 8) % 2).eq(1), lambda w: w.set_var("rf.mb", 7169), lambda w: w.set_var("rf.mb", 6145))
            w_u.if_else((floor_(lcdc / 64) % 2).eq(1), lambda w: w.set_var("rf.wm", 7169), lambda w: w.set_var("rf.wm", 6145))
            w_u.if_else(ox.gt(0), lambda w: w.set_var("rf.cn", 21), lambda w: w.set_var("rf.cn", 20))
            w_u.if_else(oy.gt(0), lambda w: w.set_var("rf.rn", 19), lambda w: w.set_var("rf.rn", 18))
            w_u.set_var("rf.br", rows_n)
            w_u.if_(op_and(wOn.eq(1), op_and(wx.lt(1), wy.lt(144))), lambda w: (
                w.if_else(wy.lt(1),
                    lambda w2: w2.set_var("rf.br", 0),
                    lambda w2: (
                        w2.set_var("rf.br", floor_((wy + scy8 + 7) / 8)),
                        w2.if_(bgRows.gt(rows_n), lambda w3: w3.set_var("rf.br", rows_n)),
                    )),
            ))
            w_u.if_else(wx.lt(160), lambda w: w.set_var("rf.wc", floor_((160 - wx + 7) / 8)), lambda w: w.set_var("rf.wc", 0))
            w_u.if_(wCols.gt(21), lambda w: w.set_var("rf.wc", 21))
            w_u.if_else(wy.lt(144), lambda w: w.set_var("rf.wr", floor_((144 - wy + 7) / 8)), lambda w: w.set_var("rf.wr", 0))
            w_u.if_(wRows.gt(18), lambda w: w.set_var("rf.wr", 18))

            def reset_sp_prev_vis(wr: BlockWriter):
                wr.set_var("rf.i", 1)
                wr.repeat(40, lambda w: (w.replace_item("spPrevVis", i, 0), w.change_var("rf.i", 1)))

            def stamp_backdrop(wb: BlockWriter):
                if is_cgb:
                    wb.if_(op_not(op_and(cgbPalUsed.eq(1), op_or(bgRows.eq(rows_n), op_and(wOn.eq(1), op_and(wx.lt(1), (bgRows * 8).ge(wy)))))), lambda w_b: (
                        w_b.switch_costume(cmap["solid_0"]), w_b.goto(0, 24), w_b.pen_stamp(),
                        w_b.if_(cgbPalUsed.eq(1), lambda w: (
                            w.if_(curPenSz.ne(32), lambda w2: (w2.pen_size(32), w2.set_var("curPenSz", 32))),
                            w.set_var("rf.bk", eng.item("CGB_RGB24", 1)),
                            w.if_(curPenCol.ne(L("rf.bk")), lambda w2: (w2.pen_color_rgb(L("rf.bk")), w2.set_var("curPenCol", L("rf.bk")))),
                            w.set_var("rf.py", 152),
                            w.repeat(9, lambda w2: (
                                w2.goto(-144, sy), w2.pen_down(), w2.goto(144, sy), w2.pen_up(),
                                w2.change_var("rf.py", -32),
                            )),
                        )),
                    ))
                else:
                    wb.switch_costume(cmap["solid_0"] + (bgp % 4)); wb.goto(0, 24); wb.pen_stamp()

            def emit_inline_bg_cell(wc: BlockWriter, m0_e: Expr, sx_e: Expr, sy_e: Expr, skip_blk_flag: bool):
                wc.call("drawBgCell", m0_e + 6144, sx_e, sy_e, 1 if skip_blk_flag else 0)

            def _def_quadOrCells(wq: BlockWriter):
                """Ultra-lean Path A / Full Seed renderer (inlined MAP_MT hits, proc fallback on misses)."""
                skip_blk = (not is_cgb)
                r0_b = L("rf.r0")
                r1_b = L("rf.r1")
                xc0_v = L("rf.xc")
                xc1_v = L("rf.x1")
                m0_v = L("rf.m0")
                wq.if_(bgRows.gt(0), lambda w_go: (
                    w_go.set_var("rf.ty", 0),
                    *(
                        [
                            w_go.if_else(bx0.lt(33 - cols_n),
                                lambda w_nw: w_nw.repeat(floor_((bgRows + 1) / 2), lambda w: (
                                    w.set_var("rf.py", 168 - ty * 16 + oy),
                                    w.set_var("rf.r0", (mapB - 6144) + ((by0 + ty) % 32) * 32),
                                    w.set_var("rf.r1", (mapB - 6144) + ((by0 + ty + 1) % 32) * 32),
                                    w.set_var("rf.px", -160 - ox),
                                    w.set_var("rf.m0", r0_b + bx0),
                                    w.repeat(floor_((cols_n + 1) / 2), lambda w2: (
                                        w2.set_var("rf.mt", eng.item("MAP_MT", m0_v)),
                                        w2.if_else(mtCos.gt(0),
                                            lambda w3: (w3.switch_costume(mtCos), w3.goto(sx, sy), w3.pen_stamp()),
                                            lambda w3: (
                                                w3.if_(mtCos.eq(-2), lambda w4: (w4.call("resMtCell", m0_v + 6144, mapB, tb, bgp), w4.set_var("rf.mt", eng.item("MAP_MT", m0_v)))),
                                                w3.if_else(mtCos.gt(0),
                                                    lambda w4: (w4.switch_costume(mtCos), w4.goto(sx, sy), w4.pen_stamp()),
                                                    lambda w4: w4.if_(mtCos.eq(0), lambda w4_f: (
                                                        w4_f.set_var("curCos", -1),
                                                        w4_f.set_var("rf.tx", floor_((sx + 160 + ox + 8) / 16)),
                                                        w4_f.set_var("rf.x1", ((m0_v - r0_b) + 1) % 32),
                                                        emit_inline_bg_cell(w4_f, m0_v, sx, sy, skip_blk),
                                                        w4_f.if_((tx + 1).lt(cols_n), lambda w5: emit_inline_bg_cell(w5, r0_b + xc1_v, sx + 16, sy, skip_blk)),
                                                        w4_f.if_((ty + 1).lt(bgRows), lambda w5: (
                                                            emit_inline_bg_cell(w5, r1_b + (m0_v - r0_b), sx, sy - 16, skip_blk),
                                                            w5.if_((tx + 1).lt(cols_n), lambda w6: emit_inline_bg_cell(w6, r1_b + xc1_v, sx + 16, sy - 16, skip_blk)),
                                                        )),
                                                        w4_f.if_(curDir.ne(90), lambda w5: (w5.point_in_direction(90), w5.set_var("curDir", 90))),
                                                    ))),
                                            )),
                                        w2.change_var("rf.px", 32),
                                        w2.change_var("rf.m0", 2),
                                    )),
                                    w.change_var("rf.ty", 2),
                                )),
                                lambda w_wr: w_wr.repeat(floor_((bgRows + 1) / 2), lambda w: (
                                    w.set_var("rf.py", 168 - ty * 16 + oy),
                                    w.set_var("rf.r0", (mapB - 6144) + ((by0 + ty) % 32) * 32),
                                    w.set_var("rf.r1", (mapB - 6144) + ((by0 + ty + 1) % 32) * 32),
                                    w.set_var("rf.px", -160 - ox),
                                    w.set_var("rf.m0", r0_b + bx0),
                                    w.set_var("rf.xc", r0_b + 31),
                                    w.repeat(floor_((cols_n + 1) / 2), lambda w2: (
                                        w2.set_var("rf.mt", eng.item("MAP_MT", m0_v)),
                                        w2.if_else(mtCos.gt(0),
                                            lambda w3: (w3.switch_costume(mtCos), w3.goto(sx, sy), w3.pen_stamp()),
                                            lambda w3: (
                                                w3.if_(mtCos.eq(-2), lambda w4: (w4.call("resMtCell", m0_v + 6144, mapB, tb, bgp), w4.set_var("rf.mt", eng.item("MAP_MT", m0_v)))),
                                                w3.if_else(mtCos.gt(0),
                                                    lambda w4: (w4.switch_costume(mtCos), w4.goto(sx, sy), w4.pen_stamp()),
                                                    lambda w4: w4.if_(mtCos.eq(0), lambda w4_f: (
                                                        w4_f.set_var("curCos", -1),
                                                        w4_f.set_var("rf.tx", floor_((sx + 160 + ox + 8) / 16)),
                                                        w4_f.set_var("rf.x1", ((m0_v - r0_b) + 1) % 32),
                                                        emit_inline_bg_cell(w4_f, m0_v, sx, sy, skip_blk),
                                                        w4_f.if_((tx + 1).lt(cols_n), lambda w5: emit_inline_bg_cell(w5, r0_b + xc1_v, sx + 16, sy, skip_blk)),
                                                        w4_f.if_((ty + 1).lt(bgRows), lambda w5: (
                                                            emit_inline_bg_cell(w5, r1_b + (m0_v - r0_b), sx, sy - 16, skip_blk),
                                                            w5.if_((tx + 1).lt(cols_n), lambda w6: emit_inline_bg_cell(w6, r1_b + xc1_v, sx + 16, sy - 16, skip_blk)),
                                                        )),
                                                        w4_f.if_(curDir.ne(90), lambda w5: (w5.point_in_direction(90), w5.set_var("curDir", 90))),
                                                    ))),
                                            )),
                                        w2.change_var("rf.px", 32),
                                        w2.change_var("rf.m0", 2),
                                        w2.if_(m0_v.gt(xc0_v), lambda w3: w3.change_var("rf.m0", -32)),
                                    )),
                                    w.change_var("rf.ty", 2),
                                ))),
                            w_go.set_var("curCos", -1),
                        ] if has_mt else [
                            w_go.repeat(bgRows, lambda w: (
                                w.set_var("rf.py", 168 - ty * 16 + oy),
                                w.set_var("rf.r0", (mapB - 6144) + ((by0 + ty) % 32) * 32),
                                w.set_var("rf.px", -160 - ox),
                                w.set_var("rf.tx", 0),
                                w.repeat(cols_n, lambda w2: (
                                    w2.set_var("rf.m0", r0_b + ((bx0 + tx) % 32)),
                                    emit_inline_bg_cell(w2, m0_v, sx, sy, skip_blk),
                                    w2.change_var("rf.px", 16),
                                    w2.change_var("rf.tx", 1),
                                )),
                                w.change_var("rf.ty", 1),
                            )),
                        ]
                    ),
                ))
            pb.define_proc(eng, "quadOrCells", _def_quadOrCells)
            def emit_quad_or_cells(wq: BlockWriter, is_full_seed: bool): wq.call("quadOrCells")

            def _def_procDirtyMap(wm: BlockWriter):
                wm.if_(eng.list_len("dirtyMap").gt(0), lambda w: (
                    w.set_var("rf.i", 1),
                    w.repeat(eng.list_len("dirtyMap"), lambda w: (
                        w.set_var("rf.mp", eng.item("dirtyMap", i)),
                        w.replace_item("dirtyMapMark", mpos, 0),
                        w.if_(op_or(op_and(mapB.eq(6145), mpos.lt(1025)), op_and(mapB.eq(7169), mpos.gt(1024))), lambda w2: (
                            w2.set_var("rf.mi", (mpos - 1) % 1024),
                            w2.set_var("rf.tx", ((mi % 32) - bx0 + 32) % 32),
                            w2.set_var("rf.ty", (floor_(mi / 32) - by0 + 32) % 32),
                            w2.if_(op_and(tx.lt(cols_n), ty.lt(rows_n)), lambda w3: (
                                w3.set_var("rf.cl", ty * 21 + tx + 1),
                                w3.if_(eng.item("oldSpMark", cell).eq(0), lambda w4: (w4.replace_item("oldSpMark", cell, 1), w4.add_to_list("oldSp", cell))),
                                w3.if_(eng.item("spOverMask", cell).eq(0), lambda w4: (w4.replace_item("spOverMask", cell, 1), w4.add_to_list("spOverList", cell))),
                                w3.if_(op_and(wOn.eq(1), op_and((ty * 8 + 8).gt(wy), (tx * 8 + 8).gt(wx))), lambda w4: (
                                    w4.set_var("rf.x0", floor_((tx * 8 - scx8 - wx) / 8)), w4.if_(x0.lt(0), lambda w5: w5.set_var("rf.x0", 0)),
                                    w4.set_var("rf.y0", floor_((ty * 8 - scy8 - wy) / 8)), w4.if_(y0.lt(0), lambda w5: w5.set_var("rf.y0", 0)),
                                    w4.if_(op_and(x0.lt(wCols), y0.lt(wRows)), lambda w5: (
                                        w5.set_var("rf.cl", y0 * 21 + x0 + 1),
                                        w5.if_(eng.item("dirtyWinMark", cell).eq(0), lambda w6: (w6.replace_item("dirtyWinMark", cell, 1), w6.add_to_list("dirtyWin", cell))),
                                    )),
                                )),
                            )),
                        )),
                        w.if_(op_and(wOn.eq(1), op_or(op_and(wmb.eq(6145), mpos.lt(1025)), op_and(wmb.eq(7169), mpos.gt(1024)))),
                            lambda w2: (
                                w2.set_var("rf.mi", (mpos - 1) % 1024),
                                w2.set_var("rf.tx", mi % 32), w2.set_var("rf.ty", floor_(mi / 32)),
                                w2.if_(op_and(tx.lt(wCols), ty.lt(wRows)), lambda w3: (
                                    w3.set_var("rf.cl", ty * 21 + tx + 1),
                                    w3.if_(eng.item("dirtyWinMark", cell).eq(0), lambda w4: (w4.replace_item("dirtyWinMark", cell, 1), w4.add_to_list("dirtyWin", cell))),
                                )),
                            )),
                        w.change_var("rf.i", 1),
                    )),
                    w.delete_all("dirtyMap"),
                ))
            pb.define_proc(eng, "procDirtyMap", _def_procDirtyMap)
            def process_dirty_map_incremental(wm: BlockWriter): wm.call("procDirtyMap")

            def _def_restOldSp(wr: BlockWriter):
                us_a = eng.arg("us")
                wr.if_(eng.list_len("oldSp").gt(0), lambda w: (
                    w.set_var("rf.i", 1),
                    w.repeat(eng.list_len("oldSp"), lambda w: (
                        w.set_var("rf.cl", eng.item("oldSp", i)),
                        w.replace_item("oldSpMark", cell, 0),
                        w.set_var("rf.tx", eng.item("CELL_TX", cell)),
                        w.set_var("rf.ty", eng.item("CELL_TY", cell)),
                        w.set_var("rf.mp", mapB + ((by0 + ty) % 32) * 32 + ((bx0 + tx) % 32)),
                        w.set_var("rf.px", -160 + tx * 16 - ox),
                        w.set_var("rf.py", 168 - ty * 16 + oy),
                        emit_bg_cell_from_mapcos(w, mpos, sx, sy, allow_skip_blank=False),
                        w.if_(us_a.eq(1), lambda w2: (
                            w2.set_var("rf.ts", eng.item("S_TID", tb + eng.item("VRAM", mpos))),
                            *(
                                [
                                    w2.set_var("rf.ba", eng.item("VRAM", mpos + 8192)),
                                    w2.change_var("rf.ts", eng.item("B_VBK", battr + 1)),
                                    w2.set_var("rf.sg", (ts * 32 + (battr % 8) * 4 + eng.item("B_XFL", battr + 1) * 2 + eng.item("B_YFL", battr + 1)) * 4096 + eng.item("tileVer", ts)),
                                ] if is_cgb else [
                                    w2.set_var("rf.sg", ts * 4096 + eng.item("tileVer", ts)),
                                ]
                            ),
                            w2.replace_item("scrSig", cell, sig),
                        )),
                        w.change_var("rf.i", 1),
                    )),
                    w.delete_all("oldSp"),
                ))
            pb.define_proc(eng, "restOldSp", _def_restOldSp)
            def restore_old_sp_cells(wr: BlockWriter, upd_sig: bool = False): wr.call("restOldSp", 1 if upd_sig else 0)

            def run_oam_diff_passes(wo: BlockWriter, full_redraw: bool):
                wo.call("oamDiff", 1 if full_redraw else 0)

            def finish_oam_stamp_and_commit(wo: BlockWriter):
                wo.call("finishOam", nf)

            if has_mt:
                w_u.if_(op_and(nf.eq(1), mtEpoch.ne(lastMtEpoch)), lambda w: w.call("clearMapMt"))
            # 1. Background Layer — Tri-Path Dispatch!
            w_u.if_else(op_and(nf.eq(1), scrld.eq(1)),
                # PATH A: Actively Scrolling!
                lambda w: (
                    w.pen_clear(), stamp_backdrop(w),
                    clear_old_sp(w), clear_over_mask(w), clear_dirty_map(w), clear_dirty_win(w),
                    w.set_var("scrValid", 2), w.set_var("scanRow", 0), w.set_var("winDirty", 1), w.set_var("needHud", 1),
                    emit_quad_or_cells(w, False),
                ),
                # PATH B: Non-Scrolling
                lambda w: w.if_else(op_and(nf.eq(0), op_and(vramDirty.eq(0), unrefined.eq(0))),
                    # PATH B1: Zero-Loop Incremental Path + OAM Diffing!
                    lambda w: w.if_(op_or(oamDirty.eq(1), op_or(eng.list_len("dirtyMap").gt(0), eng.list_len("oldSp").gt(0))), lambda w2: (
                        process_dirty_map_incremental(w2),
                        run_oam_diff_passes(w2, full_redraw=False),
                        clear_over_mask(w2),
                        restore_old_sp_cells(w2),
                    )),
                    # PATH B2: Full Seed OR Row-Sliced Incremental Sweep
                    lambda w: (
                        w.set_var("rf.pu", unrefined),
                        w.if_else(nf.eq(1),
                            lambda w2: (
                                w2.pen_clear(), stamp_backdrop(w2),
                                clear_old_sp(w2), clear_over_mask(w2), clear_dirty_map(w2), clear_dirty_win(w2),
                                w2.set_var("scrValid", 1), w2.set_var("scanRow", 0), w2.set_var("winDirty", 1), w2.set_var("needHud", 1),
                            ),
                            lambda w2: (
                                process_dirty_map_incremental(w2),
                                run_oam_diff_passes(w2, full_redraw=False),
                                clear_over_mask(w2),
                                restore_old_sp_cells(w2, upd_sig=True),
                            )),
                        w.if_(scanRow.eq(0), lambda w2: w2.set_var("unrefined", 0)),
                        w.set_var("vramDirty", 0),
                        w.if_else(op_and(nf.eq(1), has_mt),
                            lambda w2: (
                                emit_quad_or_cells(w2, True),
                                w2.set_var("scanRow", 0),
                            ),
                            lambda w2: (
                                w2.set_var("rf.ty", scanRow),
                                w2.set_var("rf.rd", 0),
                                w2.repeat_until(op_or(ty.gt(bgRows - 1), op_and(nf.eq(0), op_and(rDone.gt(0), op_and(inTick.eq(1), (timer_() - frameT0).gt(0.015))))), lambda w3: (
                                    w3.set_var("rf.py", 168 - ty * 16 + oy),
                                    w3.set_var("rf.rb", mapB + ((by0 + ty) % 32) * 32),
                                    w3.set_var("rf.cb", ty * 21 + 1),
                                    w3.set_var("rf.px", -160 - ox),
                                    w3.set_var("rf.tx", 0),
                                    w3.repeat(cols_n, lambda w4: (
                                        w4.set_var("rf.mp", rb + ((bx0 + tx) % 32)),
                                        w4.set_var("rf.ts", eng.item("S_TID", tb + eng.item("VRAM", mpos))),
                                        *(
                                            [
                                                w4.set_var("rf.ba", eng.item("VRAM", mpos + 8192)),
                                                w4.change_var("rf.ts", eng.item("B_VBK", battr + 1)),
                                                w4.set_var("rf.xf", eng.item("B_XFL", battr + 1)),
                                                w4.set_var("rf.yf", eng.item("B_YFL", battr + 1)),
                                                w4.set_var("rf.sg", (ts * 32 + (battr % 8) * 4 + xfl * 2 + yfl) * 4096 + eng.item("tileVer", ts)),
                                            ] if is_cgb else [
                                                w4.set_var("rf.xf", 0), w4.set_var("rf.yf", 0),
                                                w4.set_var("rf.sg", ts * 4096 + eng.item("tileVer", ts)),
                                            ]
                                        ),
                                        w4.set_var("rf.cl", cb + tx),
                                        w4.if_(op_or(nf.eq(1), eng.item("scrSig", cell).ne(sig)), lambda w5: (
                                            w5.if_(op_and(wOn.eq(1), op_and((ty * 8 + 8).gt(wy), (tx * 8 + 8).gt(wx))), lambda w6: w6.set_var("winDirty", 1)),
                                            w5.if_(op_and(nf.eq(0), anySpVis.eq(1)), lambda w6: w6.if_(eng.item("spOverMask", cell).eq(0), lambda w7: (
                                                w7.replace_item("spOverMask", cell, 1), w7.add_to_list("spOverList", cell),
                                            ))),
                                            w5.if_(eng.item("MAP_COS_EP", mpos - 6144).ne(mapEpoch), lambda w6: w6.call("resBgCell", mpos, tb, bgp, 0)),
                                            w5.set_var("rf.cs", eng.item("MAP_COS", mpos - 6144)),
                                            w5.if_else(cosId.ne(0),
                                                lambda w6: (
                                                    *(
                                                        [w6.if_(op_not(op_and(nf.eq(1), cosId.eq(cmap["bg_tile_0"]))), lambda w7: stamp_signed_cos(w7, cosId, sx, sy))]
                                                        if not is_cgb else [
                                                            w6.if_else(cgbPalUsed.eq(0),
                                                                lambda w7: w7.if_(op_not(op_and(nf.eq(1), cosId.eq(cmap["bg_tile_0"]))), lambda w8: stamp_signed_cos(w8, cosId, sx, sy)),
                                                                lambda w7: stamp_signed_cos(w7, cosId, sx, sy))
                                                        ]
                                                    ),
                                                    w6.replace_item("scrSig", cell, sig),
                                                ),
                                                lambda w6: w6.if_else(op_or(op_and(nf.eq(1), op_or(hr_v.eq(1), eng.item("scrSig", cell).eq(sig))),
                                                                            op_or(dynCnt.lt(4), op_and(dynCnt.lt(8), (timer_() - frameT0).lt(0.020)))),
                                                    lambda w7: (
                                                        w7.set_var("rf.pk", (cramId * 16 + (battr % 8) + 1) if is_cgb else bgp),
                                                        w7.call("drawDynTile", ts, sx, sy, 0, palK, xfl, yfl, 0, 8),
                                                        w7.replace_item("scrSig", cell, sig),
                                                    ),
                                                    lambda w7: (
                                                        w7.if_(nf.eq(1), lambda w8: w8.replace_item("scrSig", cell, -1)),
                                                        w7.change_var("unrefined", 1),
                                                    ))),
                                        )),
                                        w4.change_var("rf.px", 16),
                                        w4.change_var("rf.tx", 1),
                                    )),
                                    w3.change_var("rf.ty", 1),
                                    w3.change_var("rf.rd", 1),
                                )),
                                w2.if_else(ty.lt(bgRows),
                                    lambda w3: (w3.set_var("scanRow", ty), w3.set_var("vramDirty", 1)),
                                    lambda w3: w3.set_var("scanRow", 0)),
                            )),
                    )))

            w_u.if_(eng.list_len("dirtyTiles").gt(0), lambda w: w.set_var("vramDirty", 1))
            if is_cgb:
                w_u.if_(curDir.ne(90), lambda w: (w.point_in_direction(90), w.set_var("curDir", 90)))

            # 2. Window Layer (stride 21, 378 cells, 2x2 meta-tile fast path on full/Path A, incremental dirtyWin!)
            r0_b = L("rf.r0"); r1_b = L("rf.r1"); m0_v = L("rf.m0")
            w_u.if_(op_and(wOn.eq(1), op_and(wy.lt(144), wx.lt(160))), lambda w: (
                w.if_else(op_or(op_or(nf.eq(1), winDirty.eq(1)), vramDirty.eq(1)),
                    lambda w2: (
                        clear_dirty_win(w2),
                        *(
                            [
                                w2.if_else(op_and(nf.eq(1), scrld.eq(1)),
                                    lambda w3: (
                                        w3.set_var("rf.ty", 0),
                                        w3.repeat(floor_((wRows + 1) / 2), lambda w4: (
                                            w4.set_var("rf.py", 168 - wy * 2 - ty * 16),
                                            w4.set_var("rf.r0", (wmb - 6144) + ty * 32),
                                            w4.set_var("rf.r1", (wmb - 6144) + (ty + 1) * 32),
                                            w4.set_var("rf.px", -160 + wx * 2),
                                            w4.set_var("rf.m0", r0_b),
                                            w4.set_var("rf.xc", r0_b + wCols - 1),
                                            w4.repeat(floor_((wCols + 1) / 2), lambda w5: (
                                                w5.if_else(op_and(m0_v.lt(L("rf.xc")), (ty + 1).lt(wRows)),
                                                    lambda w6: (
                                                        w6.set_var("rf.mt", eng.item("MAP_MT", m0_v)),
                                                        w6.if_(mtCos.eq(-2), lambda w7: (w7.call("resMtCell", m0_v + 6144, wmb, tb, bgp), w7.set_var("rf.mt", eng.item("MAP_MT", m0_v)))),
                                                    ),
                                                    lambda w6: w6.set_var("rf.mt", 0)),
                                                w5.if_else(mtCos.gt(0),
                                                    lambda w6: (
                                                        w6.switch_costume(mtCos),
                                                        w6.goto(sx, sy), w6.pen_stamp(),
                                                    ),
                                                    lambda w6: w6.if_(op_or(mtCos.eq(0), op_or(wx.gt(0), ((wy + scy8) % 8).ne(0))), lambda w6_f: (
                                                        w6_f.set_var("curCos", -1),
                                                        w6_f.set_var("rf.tx", m0_v - r0_b),
                                                        emit_inline_bg_cell(w6_f, m0_v, sx, sy, False),
                                                        w6_f.if_((tx + 1).lt(wCols), lambda w7: emit_inline_bg_cell(w7, m0_v + 1, sx + 16, sy, False)),
                                                        w6_f.if_((ty + 1).lt(wRows), lambda w7: (
                                                            emit_inline_bg_cell(w7, r1_b + tx, sx, sy - 16, False),
                                                            w7.if_((tx + 1).lt(wCols), lambda w8: emit_inline_bg_cell(w8, r1_b + tx + 1, sx + 16, sy - 16, False)),
                                                        )),
                                                        w6_f.if_(curDir.ne(90), lambda w7: (w7.point_in_direction(90), w7.set_var("curDir", 90))),
                                                    ))),
                                                w5.change_var("rf.px", 32),
                                                w5.change_var("rf.m0", 2),
                                            )),
                                            w4.change_var("rf.ty", 2),
                                        )),
                                        w3.set_var("curCos", -1),
                                    ),
                                    lambda w3: (
                                        w3.set_var("rf.ty", 0),
                                        w3.repeat(wRows, lambda w4: (
                                            w4.set_var("rf.py", 168 - wy * 2 - ty * 16),
                                            w4.set_var("rf.rb", wmb + ty * 32),
                                            w4.set_var("rf.cb", ty * 21 + 1),
                                            w4.set_var("rf.px", -160 + wx * 2),
                                            w4.set_var("rf.tx", 0),
                                            w4.repeat(wCols, lambda w5: (
                                                w5.set_var("rf.mp", rb + tx),
                                                w5.set_var("rf.ts", eng.item("S_TID", tb + eng.item("VRAM", mpos))),
                                                *(
                                                    [
                                                        w5.set_var("rf.ba", eng.item("VRAM", mpos + 8192)),
                                                        w5.change_var("rf.ts", eng.item("B_VBK", battr + 1)),
                                                        w5.set_var("rf.xf", eng.item("B_XFL", battr + 1)),
                                                        w5.set_var("rf.yf", eng.item("B_YFL", battr + 1)),
                                                        w5.set_var("rf.sg", (ts * 32 + (battr % 8) * 4 + xfl * 2 + yfl) * 4096 + eng.item("tileVer", ts)),
                                                    ] if is_cgb else [
                                                        w5.set_var("rf.xf", 0), w5.set_var("rf.yf", 0),
                                                        w5.set_var("rf.sg", (ts * 4 + xfl * 2 + yfl) * 4096 + eng.item("tileVer", ts)),
                                                    ]
                                                ),
                                                w5.set_var("rf.cl", cb + tx),
                                                w5.if_(op_or(op_or(nf.eq(1), winDirty.eq(1)), eng.item("winSig", cell).ne(sig)), lambda w6: (
                                                    w6.if_(op_and(nf.eq(0), anySpVis.eq(1)), lambda w7: mark_sp_bbox_lists(w7, wx + tx * 8, wy + ty * 8, 8, False, True, False)),
                                                    emit_bg_cell_from_mapcos(w6, mpos, sx, sy, allow_skip_blank=False),
                                                    w6.replace_item("winSig", cell, sig),
                                                )),
                                                w5.change_var("rf.px", 16),
                                                w5.change_var("rf.tx", 1),
                                            )),
                                            w4.change_var("rf.ty", 1),
                                        )),
                                    )),
                            ] if has_mt else [
                                w2.set_var("rf.ty", 0),
                                w2.repeat(wRows, lambda w3: (
                                    w3.set_var("rf.py", 168 - wy * 2 - ty * 16),
                                    w3.set_var("rf.rb", wmb + ty * 32),
                                    w3.set_var("rf.cb", ty * 21 + 1),
                                    w3.set_var("rf.px", -160 + wx * 2),
                                    w3.set_var("rf.tx", 0),
                                    w3.repeat(wCols, lambda w4: (
                                        w4.set_var("rf.mp", rb + tx),
                                        w4.set_var("rf.ts", eng.item("S_TID", tb + eng.item("VRAM", mpos))),
                                        *(
                                            [
                                                w4.set_var("rf.ba", eng.item("VRAM", mpos + 8192)),
                                                w4.change_var("rf.ts", eng.item("B_VBK", battr + 1)),
                                                w4.set_var("rf.xf", eng.item("B_XFL", battr + 1)),
                                                w4.set_var("rf.yf", eng.item("B_YFL", battr + 1)),
                                                w4.set_var("rf.sg", (ts * 32 + (battr % 8) * 4 + xfl * 2 + yfl) * 4096 + eng.item("tileVer", ts)),
                                            ] if is_cgb else [
                                                w4.set_var("rf.xf", 0), w4.set_var("rf.yf", 0),
                                                w4.set_var("rf.sg", (ts * 4 + xfl * 2 + yfl) * 4096 + eng.item("tileVer", ts)),
                                            ]
                                        ),
                                        w4.set_var("rf.cl", cb + tx),
                                        w4.if_(op_or(op_or(nf.eq(1), winDirty.eq(1)), eng.item("winSig", cell).ne(sig)), lambda w5: (
                                            w5.if_(op_and(nf.eq(0), anySpVis.eq(1)), lambda w6: mark_sp_bbox_lists(w6, wx + tx * 8, wy + ty * 8, 8, False, True, False)),
                                            emit_bg_cell_from_mapcos(w5, mpos, sx, sy, allow_skip_blank=False),
                                            w5.replace_item("winSig", cell, sig),
                                        )),
                                        w4.change_var("rf.px", 16),
                                        w4.change_var("rf.tx", 1),
                                    )),
                                    w3.change_var("rf.ty", 1),
                                )),
                            ]
                        ),
                        w2.set_var("winDirty", 0),
                    ),
                    lambda w2: w2.if_(eng.list_len("dirtyWin").gt(0), lambda w3: (
                        w3.set_var("rf.i", 1),
                        w3.repeat(eng.list_len("dirtyWin"), lambda w4: (
                            w4.set_var("rf.cl", eng.item("dirtyWin", i)),
                            w4.replace_item("dirtyWinMark", cell, 0),
                            w4.if_(anySpVis.eq(1), lambda w5: mark_sp_bbox_lists(w5, wx + eng.item("CELL_TX", cell) * 8, wy + eng.item("CELL_TY", cell) * 8, 8, False, True, False)),
                            emit_win_cell_stamp(w4, eng.item("CELL_TX", cell), eng.item("CELL_TY", cell), 0, 8, 0, False),
                            w4.change_var("rf.i", 1),
                        )),
                        w3.delete_all("dirtyWin"),
                    ))),
            ))
            w_u.if_(op_or(wOn.eq(0), op_or(wy.gt(143), wx.gt(159))), lambda w: clear_dirty_win(w))

            # Re-stamp stationary sprites overlapping Path B2 changed BG/Win tiles!
            w_u.if_(op_and(nf.eq(0), op_and(anySpVis.eq(1), eng.list_len("spOverList").gt(0))), lambda w: (
                w.call("chkSpOver", 0),
                clear_over_mask(w),
            ))

            # 3. 40 OAM Sprites (diffed + 4-step 0x80 priority)
            finish_oam_stamp_and_commit(w_u)

        def emit_split_ppu(w_s: BlockWriter):
            # Compute cur_latched_end = 144 if LY >= 144 else (LY if lyCnt < 80 else LY + 1)
            w_s.if_else(eng.item("IO", 0x45).gt(143),
                lambda w: w.set_var("rf.be", 144),
                lambda w: w.if_else(lyCnt.lt(80),
                    lambda w: w.set_var("rf.be", eng.item("IO", 0x45)),
                    lambda w: w.set_var("rf.be", eng.item("IO", 0x45) + 1)))
            w_s.delete_all("mrgSplit")

            mLen = L("rf.ml")
            maxSh = L("rf.ms")
            spOnAny = L("rf.so")
            bkCol = L("rf.bk")
            obVal = L("rf.ob")

            def _def_appendMrgBand(w: BlockWriter):
                y0_a, y1_a = eng.arg("y0"), eng.arg("y1")
                w.set_var("rf.ml", eng.list_len("mrgSplit"))
                w.set_var("rf.chg", 1)
                w.if_(mLen.gt(10), lambda w2: w2.if_(
                    op_and(op_and(eng.item("mrgSplit", mLen - 9).eq(y0_a), eng.item("mrgSplit", mLen - 8).eq(lcdc)),
                           op_and(op_and(eng.item("mrgSplit", mLen - 7).eq(scx), eng.item("mrgSplit", mLen - 6).eq(scy)),
                                  op_and(op_and(eng.item("mrgSplit", mLen - 5).eq(wx), eng.item("mrgSplit", mLen - 4).eq(wy)),
                                         op_and(op_and(eng.item("mrgSplit", mLen - 3).eq(bgp), eng.item("mrgSplit", mLen - 2).eq(obp0)),
                                                op_and(eng.item("mrgSplit", mLen - 1).eq(obp1), eng.item("mrgSplit", mLen).eq(cramId)))))),
                    lambda w3: (w3.replace_item("mrgSplit", mLen - 9, y1_a), w3.set_var("rf.chg", 0)),
                ))
                w.if_(spChg.eq(1), lambda w2: (
                    w2.add_to_list("mrgSplit", y0_a),
                    w2.add_to_list("mrgSplit", y1_a),
                    w2.add_to_list("mrgSplit", lcdc),
                    w2.add_to_list("mrgSplit", scx),
                    w2.add_to_list("mrgSplit", scy),
                    w2.add_to_list("mrgSplit", wx),
                    w2.add_to_list("mrgSplit", wy),
                    w2.add_to_list("mrgSplit", bgp),
                    w2.add_to_list("mrgSplit", obp0),
                    w2.add_to_list("mrgSplit", obp1),
                    w2.add_to_list("mrgSplit", cramId),
                ))
            pb.define_proc(eng, "appendMrgBand", _def_appendMrgBand)

            def append_mrg_band(wb: BlockWriter, y0_e, y1_e, src_lst: Optional[str], off_e: Optional[Expr], is_last: bool = False):
                wb.if_(ensure_expr(y1_e).gt(y0_e), lambda w: (
                    *(
                        [
                            w.set_var("rf.lc", eng.item(src_lst, off_e + 1)),
                            w.set_var("rf.sx", eng.item(src_lst, off_e + 2)),
                            w.set_var("rf.sy", eng.item(src_lst, off_e + 3)),
                            w.set_var("rf.wx", eng.item(src_lst, off_e + 4)),
                            w.set_var("rf.wy", eng.item(src_lst, off_e + 5)),
                            w.set_var("rf.bp", eng.item(src_lst, off_e + 6)),
                            w.set_var("rf.o0", eng.item(src_lst, off_e + 7)),
                            w.set_var("rf.o1", eng.item(src_lst, off_e + 8)),
                            *(
                                [
                                    w.if_else(eng.item(src_lst, off_e + 9).eq(0),
                                        lambda w2: w2.set_var("rf.cr", 2 if is_last else 1),
                                        lambda w2: w2.set_var("rf.cr", eng.item(src_lst, off_e + 9) + (1000 if is_last else 2)))
                                ] if is_cgb else [
                                    w.set_var("rf.cr", 0)
                                ]
                            ),
                        ] if src_lst is not None else []
                    ),
                    w.call("appendMrgBand", y0_e, y1_e),
                ))

            # Merge curSplit over [0, bandEnd)
            w_s.if_(bandEnd.gt(0), lambda w: (
                w.if_else(eng.list_len("curSplit").gt(0),
                    lambda w2: (
                        w2.set_var("rf.si", 1),
                        w2.set_var("rf.sl", eng.list_len("curSplit")),
                        w2.repeat_until(sIdx.gt(sLen), lambda w3: (
                            w3.set_var("rf.b0", eng.item("curSplit", sIdx)),
                            w3.if_else(by_0.lt(bandEnd),
                                lambda w4: (
                                    w4.if_else((sIdx + 10).gt(sLen),
                                        lambda w5: w5.set_var("rf.b1", bandEnd),
                                        lambda w5: (
                                            w5.set_var("rf.b1", eng.item("curSplit", sIdx + 10)),
                                            w5.if_(by_1.gt(bandEnd), lambda w6: w6.set_var("rf.b1", bandEnd)),
                                        )),
                                    append_mrg_band(w4, by_0, by_1, "curSplit", sIdx, is_last=False),
                                    w4.change_var("rf.si", 10),
                                ),
                                lambda w4: w4.set_var("rf.si", sLen + 1)),
                        )),
                    ),
                    lambda w2: (
                        w2.set_var("rf.lc", s0_lc), w2.set_var("rf.sx", s0_sx), w2.set_var("rf.sy", s0_sy),
                        w2.set_var("rf.wx", s0_wx), w2.set_var("rf.wy", s0_wy),
                        w2.set_var("rf.bp", s0_bp), w2.set_var("rf.o0", s0_o0), w2.set_var("rf.o1", s0_o1),
                        w2.set_var("rf.cr", 1 if is_cgb else 0),
                        append_mrg_band(w2, 0, bandEnd, None, None, is_last=False),
                    )),
            ))

            # Merge lastSplit over [bandEnd, 144)
            w_s.if_(bandEnd.lt(144), lambda w: (
                w.if_else(eng.list_len("lastSplit").gt(0),
                    lambda w2: (
                        w2.set_var("rf.si", 1),
                        w2.set_var("rf.sl", eng.list_len("lastSplit")),
                        w2.repeat_until(sIdx.gt(sLen), lambda w3: (
                            w3.set_var("rf.b0", eng.item("lastSplit", sIdx)),
                            w3.if_else((sIdx + 10).gt(sLen),
                                lambda w4: w4.set_var("rf.b1", 144),
                                lambda w4: w4.set_var("rf.b1", eng.item("lastSplit", sIdx + 10))),
                            w3.if_(by_0.lt(bandEnd), lambda w4: w4.set_var("rf.b0", bandEnd)),
                            w3.if_(by_1.gt(by_0), lambda w4: append_mrg_band(w4, by_0, by_1, "lastSplit", sIdx, is_last=True)),
                            w3.change_var("rf.si", 10),
                        )),
                    ),
                    lambda w2: (
                        w2.set_var("rf.lc", ls0_lc), w2.set_var("rf.sx", ls0_sx), w2.set_var("rf.sy", ls0_sy),
                        w2.set_var("rf.wx", ls0_wx), w2.set_var("rf.wy", ls0_wy),
                        w2.set_var("rf.bp", ls0_bp), w2.set_var("rf.o0", ls0_o0), w2.set_var("rf.o1", ls0_o1),
                        w2.set_var("rf.cr", 2 if is_cgb else 0),
                        append_mrg_band(w2, bandEnd, 144, None, None, is_last=True),
                    )),
            ))

            w_s.set_var("rf.nf", 0)
            w_s.if_(op_or(forceFull.eq(1), op_or(scrValid.ne(1), palMode.ne(prevPal))), lambda w: w.set_var("rf.nf", 1))
            w_s.set_var("rf.nb", floor_(eng.list_len("mrgSplit") / 11))
            w_s.if_(op_or(prevSplitN.eq(0), numB.ne(prevSplitN)), lambda w: w.set_var("rf.nf", 1))
            w_s.if_(eng.item("IO", 0x41).ne(prevLcdc), lambda w: w.set_var("rf.nf", 1))
            if is_cgb:
                w_s.if_(cgbPalDirty.eq(1), lambda w: (
                    w.if_(s0CramDirty.eq(0), lambda w2: w2.set_var("cgbPalDirty", 0)),
                    w.set_var("rf.nf", 1),
                    w.change_var("mapEpoch", 1),
                    *( [w.change_var("mtEpoch", 1)] if has_mt else [] ),
                ))
            else:
                w_s.if_(op_or(eng.item("IO", 0x49).ne(prevObp0), eng.item("IO", 0x4A).ne(prevObp1)), lambda w: (
                    w.set_var("prevObp0", eng.item("IO", 0x49)),
                    w.set_var("prevObp1", eng.item("IO", 0x4A)),
                    w.if_(anySpVis.eq(1), lambda w2: w2.set_var("oamDirty", 1)),
                ))
            w_s.set_var("prevSplitN", numB)
            w_s.set_var("prevLcdc", eng.item("IO", 0x41)); w_s.set_var("prevPal", palMode)
            w_s.if_(forceFull.eq(1), lambda w: (
                w.change_var("mapEpoch", 1),
                *( [w.change_var("mtEpoch", 1)] if has_mt else [] ),
            ))
            w_s.set_var("forceFull", 0)

            w_s.if_(nf.eq(1), lambda w: (
                w.pen_clear(),
                w.switch_costume(cmap["solid_0"]), w.goto(0, 24), w.pen_stamp(),
                *(
                    [
                        w.if_(op_and(cgbPalUsed.eq(1), numB.gt(0)), lambda wb: (
                            wb.if_(curPenSz.ne(2), lambda w2: (w2.pen_size(2), w2.set_var("curPenSz", 2))),
                            wb.set_var("rf.cr", eng.item("mrgSplit", 11)),
                            wb.if_else(cramId.eq(1),
                                lambda w2: w2.set_var("rf.bk", eng.item("S0_RGB24", 1)),
                                lambda w2: w2.if_else(cramId.eq(2),
                                    lambda w2: w2.set_var("rf.bk", eng.item("LS0_RGB24", 1)),
                                    lambda w2: w2.if_else(cramId.lt(1000),
                                        lambda w2: w2.set_var("rf.bk", eng.item("SPLIT_RGB24", (cramId - 3) * 64 + 1)),
                                        lambda w2: w2.set_var("rf.bk", eng.item("LSPLIT_RGB24", (cramId - 1001) * 64 + 1))))),
                            wb.if_(curPenCol.ne(bkCol), lambda w2: (w2.pen_color_rgb(bkCol), w2.set_var("curPenCol", bkCol))),
                            wb.set_var("rf.cr", 0),
                            wb.set_var("rf.py", 167.5),
                            wb.repeat(144, lambda w2: (
                                w2.goto(-160, sy), w2.pen_down(), w2.goto(160, sy), w2.pen_up(),
                                w2.change_var("rf.py", -2),
                            )),
                        )),
                    ] if is_cgb else []
                ),
                w.set_var("rf.i", 1), w.repeat(16, lambda w2: (w2.replace_item("bandSig", i, -1), w2.replace_item("bandObp", i, -1), w2.change_var("rf.i", 1))),
                w.set_var("rf.i", 1), w.repeat(40, lambda w2: (w2.replace_item("spPrevVis", i, 0), w2.change_var("rf.i", 1))),
                w.set_var("scrValid", 1), w.set_var("needHud", 1),
                w.set_var("splitBand", 1), w.set_var("splitRow", 0),
            ))
            clear_old_sp(w_s); clear_dirty_win(w_s)
            w_s.if_(op_and(op_or(nf.eq(1), vramDirty.eq(1)), eng.list_len("dirtyMap").gt(0)), lambda w: clear_dirty_map(w))

            # Scan merged bands for max sprite height (8 vs 16) and whether any band enables sprites
            w_s.set_var("rf.ms", 8); w_s.set_var("rf.so", 0)
            w_s.set_var("rf.bi", 1)
            w_s.repeat(numB, lambda w: (
                w.set_var("rf.lc", eng.item("mrgSplit", (bIdx - 1) * 11 + 3)),
                w.if_(op_and(lcdc.gt(127), (floor_(lcdc / 2) % 2).eq(1)), lambda w2: (
                    w2.set_var("rf.so", 1),
                    w2.if_((floor_(lcdc / 4) % 2).eq(1), lambda w3: w3.set_var("rf.ms", 16)),
                )),
                w.change_var("rf.bi", 1),
            ))
            w_s.set_var("rf.i", 1)
            w_s.repeat(40, lambda w: (w.replace_item("spMaxSh", i, 0), w.change_var("rf.i", 1)))

            # Detect OAM changes across 40 sprites (checking ry > -maxSh, tileVer, OBP/OBJ_PAL_VER!)
            w_s.set_var("rf.ad", 0)
            w_s.if_(op_or(op_or(nf.eq(1), oamDirty.eq(1)), op_or(vramDirty.eq(1), anySpVis.eq(1))), lambda w_od: (
                w_od.if_else(spOnAny.eq(1),
                    lambda w_go: (
                        w_go.set_var("anySpVis", 0),
                        w_go.set_var("rf.i", 1),
                        w_go.repeat(40, lambda w: (
                            w.set_var("rf.oy2", eng.item("OAM", i * 4 - 3)),
                            w.set_var("rf.rx", eng.item("OAM", i * 4 - 2) - 8),
                            w.set_var("rf.ry", oay - 16),
                            w.if_else(op_and(oay.gt(0), op_and(oay.lt(160), op_and(ry.gt(Expr("lit", 0) - maxSh), op_and(rx.gt(-8), rx.lt(160))))),
                                lambda w2: (
                                    w2.set_var("anySpVis", 1),
                                    w2.set_var("rf.ti", eng.item("OAM", i * 4 - 1)),
                                    w2.if_(maxSh.eq(16), lambda w3: w3.set_var("rf.ti", floor_(tid / 2) * 2)),
                                    w2.set_var("rf.fl", eng.item("OAM", i * 4)),
                                    w2.set_var("rf.t1", tid + 1 + (eng.item("B_VBK", fl + 1) if is_cgb else 0)),
                                    w2.set_var("rf.t2", tid + 2 + (eng.item("B_VBK", fl + 1) if is_cgb else 0)),
                                    w2.if_(maxSh.eq(8), lambda w3: w3.set_var("rf.t2", 1)),
                                    w2.if_(eng.item("tileDirty", spTs1).eq(1), lambda w3: w3.call("resolveTile", spTs1)),
                                    w2.if_(op_and(maxSh.eq(16), eng.item("tileDirty", spTs2).eq(1)), lambda w3: w3.call("resolveTile", spTs2)),
                                    w2.set_var("rf.s1", (tid * 256 + fl) * 2),
                                    w2.if_(maxSh.eq(16), lambda w3: w3.change_var("rf.s1", 1)),
                                    w2.set_var("rf.s2", (eng.item("tileVer", spTs1) * 4096 + eng.item("tileVer", spTs2)) * 256 + (eng.item("OBJ_PAL_VER", (fl % 8) + 1) if is_cgb else 0)),
                                    *( [] if is_cgb else [
                                        w2.if_else((floor_(fl / 16) % 2).eq(1),
                                            lambda w3: w3.change_var("rf.s2", eng.item("IO", 0x4A)),
                                            lambda w3: w3.change_var("rf.s2", eng.item("IO", 0x49))),
                                    ] ),
                                    w2.if_else(op_or(eng.item("spPrevVis", i).eq(0), op_or(rx.ne(eng.item("spPrevX", i)), op_or(ry.ne(eng.item("spPrevY", i)), op_or(spS1.ne(eng.item("spPrevS1", i)), spS2.ne(eng.item("spPrevS2", i)))))),
                                        lambda w3: (w3.replace_item("dirtySp", i, 1), w3.set_var("rf.ad", 1)),
                                        lambda w3: w3.replace_item("dirtySp", i, 0)),
                                ),
                                lambda w2: w2.if_else(eng.item("spPrevVis", i).eq(1),
                                    lambda w3: (w3.replace_item("dirtySp", i, 1), w3.set_var("rf.ad", 1)),
                                    lambda w3: w3.replace_item("dirtySp", i, 0))),
                            w.change_var("rf.i", 1),
                        )),
                    ),
                    lambda w_off: (
                        w_off.set_var("anySpVis", 0),
                        w_off.set_var("rf.i", 1),
                        w_off.repeat(40, lambda w: (
                            w.replace_item("dirtySp", i, 0),
                            w.if_(eng.item("spPrevVis", i).eq(1), lambda w2: (
                                w2.replace_item("dirtySp", i, 1), w2.set_var("rf.ad", 1),
                            )),
                            w.change_var("rf.i", 1),
                        )),
                    )),
            ))

            splitPaused = L("rf.pz")
            w_s.set_var("rf.pz", 0)
            w_s.set_var("rf.rd", 0)
            w_s.if_(splitBand.gt(numB), lambda w: (w.set_var("splitBand", 1), w.set_var("splitRow", 0)))
            # Render each contiguous scanline band [by_0, by_1)
            w_s.set_var("rf.bi", splitBand)
            w_s.repeat_until(op_or(bIdx.gt(numB), splitPaused.eq(1)), lambda w: (
                w.set_var("rf.si", (bIdx - 1) * 11),
                w.set_var("rf.b0", eng.item("mrgSplit", sIdx + 1)),
                w.set_var("rf.b1", eng.item("mrgSplit", sIdx + 2)),
                w.set_var("rf.lc", eng.item("mrgSplit", sIdx + 3)),
                w.set_var("rf.sx", eng.item("mrgSplit", sIdx + 4)),
                w.set_var("rf.sy", eng.item("mrgSplit", sIdx + 5)),
                w.set_var("rf.wx", eng.item("mrgSplit", sIdx + 6)),
                w.set_var("rf.wy", eng.item("mrgSplit", sIdx + 7)),
                w.set_var("rf.bp", eng.item("mrgSplit", sIdx + 8)),
                w.set_var("rf.o0", eng.item("mrgSplit", sIdx + 9)),
                w.set_var("rf.o1", eng.item("mrgSplit", sIdx + 10)),
                w.set_var("rf.cr", eng.item("mrgSplit", sIdx + 11)),

                w.if_(lcdc.gt(127), lambda w2: (
                    w2.set_var("rf.wo", floor_(lcdc / 32) % 2),
                    w2.set_var("rf.bx", floor_(scx / 8)), w2.set_var("rf.by", floor_(scy / 8)),
                    w2.set_var("rf.x8", scx % 8), w2.set_var("rf.y8", scy % 8),
                    w2.set_var("rf.ox", scx8 * 2), w2.set_var("rf.oy", scy8 * 2),
                    w2.if_else((floor_(lcdc / 8) % 2).eq(1), lambda w3: w3.set_var("rf.mb", 7169), lambda w3: w3.set_var("rf.mb", 6145)),
                    w2.if_else((floor_(lcdc / 64) % 2).eq(1), lambda w3: w3.set_var("rf.wm", 7169), lambda w3: w3.set_var("rf.wm", 6145)),
                    w2.if_else((floor_(lcdc / 16) % 2).eq(1), lambda w3: w3.set_var("rf.tb", 257), lambda w3: w3.set_var("rf.tb", 1)),
                    # Prevent cross-band MAP_COS / MAP_MT aliasing when (tb, bgp, cramId) differs!
                    w2.if_(op_or(tb.ne(lastMapTb), op_or(bgp.ne(lastMapBp), cramId.ne(lastMapCr))), lambda w3: (
                        w3.change_var("mapEpoch", 1),
                        *( [w3.change_var("mtEpoch", 1)] if has_mt else [] ),
                        w3.set_var("lastMapTb", tb), w3.set_var("lastMapBp", bgp), w3.set_var("lastMapCr", cramId),
                    )),
                    w2.if_else(ox.gt(0), lambda w3: w3.set_var("rf.cn", 21), lambda w3: w3.set_var("rf.cn", 20)),
                    w2.if_else(oy.gt(0), lambda w3: w3.set_var("rf.rn", 19), lambda w3: w3.set_var("rf.rn", 18)),
                    w2.if_else(wx.lt(160), lambda w3: w3.set_var("rf.wc", floor_((160 - wx + 7) / 8)), lambda w3: w3.set_var("rf.wc", 0)),
                    w2.if_(wCols.gt(21), lambda w3: w3.set_var("rf.wc", 21)),
                    w2.if_else(wy.lt(144), lambda w3: w3.set_var("rf.wr", floor_((144 - wy + 7) / 8)), lambda w3: w3.set_var("rf.wr", 0)),
                    w2.if_(wRows.gt(18), lambda w3: w3.set_var("rf.wr", 18)),

                    w2.set_var("rf.bs", (((((by_0 * 145 + by_1) * 256 + lcdc) * 256 + scx) * 256 + scy) + (bgp * 65536 + (wx + 7) * 256 + wy) * 10000000 + cramId * 131)),
                    w2.set_var("rf.nd", 0),
                    w2.if_(op_or(nf.eq(1), op_or(vramDirty.eq(1), eng.item("bandSig", bIdx).ne(bSig))), lambda w3: w3.set_var("rf.nd", 1)),

                    w2.if_else((floor_(lcdc / 4) % 2).eq(1), lambda w3: w3.set_var("rf.sh", 16), lambda w3: w3.set_var("rf.sh", 8)),
                    w2.set_var("rf.ob", obp0 * 256 + obp1),
                    *( [] if is_cgb else [
                        w2.if_(op_and(needBg.eq(0), eng.item("bandObp", bIdx).ne(obVal)), lambda w3: (
                            w3.if_((floor_(lcdc / 2) % 2).eq(1), lambda w4: (
                                w4.set_var("rf.i", 1),
                                w4.repeat(40, lambda w5: (
                                    w5.set_var("rf.oy2", eng.item("OAM", i * 4 - 3)),
                                    w5.set_var("rf.rx", eng.item("OAM", i * 4 - 2) - 8),
                                    w5.set_var("rf.ry", oay - 16),
                                    w5.if_(op_and(op_and(oay.gt(0), oay.lt(160)), op_and(op_and(ry.gt(-sh), op_and((ry + sh).gt(by_0), ry.lt(by_1))), op_and(rx.gt(-8), rx.lt(160)))), lambda w6: (
                                        w6.if_(eng.item("dirtySp", i).eq(0), lambda w7: w7.replace_item("dirtySp", i, 2)),
                                        w6.set_var("rf.ad", 1),
                                    )),
                                    w5.change_var("rf.i", 1),
                                )),
                            )),
                            w3.replace_item("bandObp", bIdx, obVal),
                        )),
                    ] ),

                    w2.if_else(needBg.eq(1),
                        lambda w3: (
                            # Render BG rows overlapping [by_0, by_1) (time-sliced when inTick == 1!)
                            w3.set_var("rf.ty", floor_((by_0 + scy8) / 8)),
                            w3.if_(op_and(bIdx.eq(splitBand), splitRow.gt(ty)), lambda w4: w4.set_var("rf.ty", splitRow)),
                            w3.set_var("rf.y1", floor_((by_1 - 1 + scy8) / 8)),
                            w3.repeat_until(op_or(ty.gt(y1), op_and(inTick.eq(1), op_and(rDone.gt(0), (timer_() - frameT0).gt(0.015)))), lambda w4: (
                                w4.set_var("rf.gt", ty * 8 - scy8),
                                w4.set_var("rf.gb", gyT + 8),
                                w4.set_var("rf.v0", gyT), w4.if_(ov0.lt(by_0), lambda w5: w5.set_var("rf.v0", by_0)),
                                w4.set_var("rf.v1", gyB), w4.if_(ov1.gt(by_1), lambda w5: w5.set_var("rf.v1", by_1)),
                                w4.set_var("rf.py", 168 - ty * 16 + oy),
                                w4.set_var("rf.rb", mapB + ((by0 + ty) % 32) * 32),
                                w4.set_var("rf.px", -160 - ox),
                                w4.set_var("rf.tx", 0),
                                w4.repeat(cols_n, lambda w5: (
                                    w5.set_var("rf.mp", rb + ((bx0 + tx) % 32)),
                                    *(
                                        [
                                            w5.set_var("rf.ba", eng.item("VRAM", mpos + 8192)),
                                            w5.set_var("rf.ts", eng.item("S_TID", tb + eng.item("VRAM", mpos)) + eng.item("B_VBK", battr + 1)),
                                            w5.if_(op_not(op_and(nf.eq(1), op_and(cgbPalUsed.eq(1), op_and(cramId.eq(eng.item("mrgSplit", 11)), op_and((battr % 8).eq(0), op_and(eng.item("tileDirty", ts).eq(0), eng.item("tileCos", ts).eq(cmap["bg_tile_0"]))))))), lambda w6: (
                                                w6.call("splitBgCell", mpos, sx, sy, ov0, ov1, gyT, gyB, nf),
                                            )),
                                        ] if is_cgb else [
                                            w5.call("splitBgCell", mpos, sx, sy, ov0, ov1, gyT, gyB, nf),
                                        ]
                                    ),
                                    w5.change_var("rf.px", 16),
                                    w5.change_var("rf.tx", 1),
                                )),
                                w4.change_var("rf.ty", 1),
                                w4.change_var("rf.rd", 1),
                            )),
                            w3.if_else(ty.gt(y1),
                                lambda w4: (
                                    w4.replace_item("bandSig", bIdx, bSig),
                                    w4.replace_item("bandObp", bIdx, obVal),
                                    w4.set_var("splitRow", 0),
                                    # Render Window rows overlapping [max(by_0, wy), by_1)
                                    w4.if_(op_and(wOn.eq(1), op_and(wy.lt(by_1), wx.lt(160))), lambda w5: (
                                        w5.set_var("rf.v0", by_0), w5.if_(ov0.lt(wy), lambda w6: w6.set_var("rf.v0", wy)),
                                        w5.set_var("rf.ty", floor_((ov0 - wy) / 8)),
                                        w5.set_var("rf.y1", floor_((by_1 - 1 - wy) / 8)),
                                        w5.repeat(y1 - ty + 1, lambda w6: (
                                            w6.set_var("rf.gt", wy + ty * 8),
                                            w6.set_var("rf.gb", gyT + 8),
                                            w6.set_var("rf.v0", gyT), w6.if_(ov0.lt(by_0), lambda w7: w7.set_var("rf.v0", by_0)),
                                            w6.set_var("rf.v1", gyB), w6.if_(ov1.gt(by_1), lambda w7: w7.set_var("rf.v1", by_1)),
                                            w6.set_var("rf.tx", 0),
                                            w6.repeat(wCols, lambda w7: (
                                                emit_win_cell_stamp(w7, tx, ty, ov0 - gyT, ov1 - gyT, 0, op_or(ov0.gt(gyT), ov1.lt(gyB))),
                                                w7.change_var("rf.tx", 1),
                                            )),
                                            w6.change_var("rf.ty", 1),
                                        )),
                                    )),
                                ),
                                lambda w4: (
                                    w4.set_var("splitBand", bIdx),
                                    w4.set_var("splitRow", ty),
                                    w4.set_var("rf.pz", 1),
                                    w4.set_var("vramDirty", 1),
                                )),
                        ),
                        lambda w3: (
                            w3.if_(eng.list_len("dirtyMap").gt(0), lambda w4: (
                                w4.set_var("rf.i", 1),
                                w4.repeat(eng.list_len("dirtyMap"), lambda w5: (
                                    w5.set_var("rf.mp", eng.item("dirtyMap", i)),
                                    w5.if_(op_or(op_and(mapB.eq(6145), mpos.lt(1025)), op_and(mapB.eq(7169), mpos.gt(1024))), lambda w6: (
                                        w6.set_var("rf.mi", (mpos - 1) % 1024),
                                        w6.set_var("rf.tx", ((mi % 32) - bx0 + 32) % 32),
                                        w6.set_var("rf.ty", (floor_(mi / 32) - by0 + 32) % 32),
                                        w6.if_(op_and(tx.lt(cols_n), ty.lt(rows_n)), lambda w7: (
                                            w7.set_var("rf.gt", ty * 8 - scy8), w7.set_var("rf.gb", gyT + 8),
                                            w7.set_var("rf.v0", gyT), w7.if_(ov0.lt(by_0), lambda w8: w8.set_var("rf.v0", by_0)),
                                            w7.set_var("rf.v1", gyB), w7.if_(ov1.gt(by_1), lambda w8: w8.set_var("rf.v1", by_1)),
                                            w7.if_(ov1.gt(ov0), lambda w8: (
                                                w8.set_var("rf.px", -160 + tx * 16 - ox),
                                                w8.set_var("rf.py", 168 - ty * 16 + oy),
                                                w8.call("splitBgCell", mpos, sx, sy, ov0, ov1, gyT, gyB, nf),
                                                w8.if_(anySpVis.eq(1), lambda w9: (
                                                    w9.set_var("rf.ad", 1),
                                                    mark_sp_bbox_lists(w9, tx * 8 - scx8, ty * 8 - scy8, 8, False, True, True),
                                                )),
                                            )),
                                        )),
                                    )),
                                    w5.if_(op_and(wOn.eq(1), op_or(op_and(wmb.eq(6145), mpos.lt(1025)), op_and(wmb.eq(7169), mpos.gt(1024)))), lambda w6: (
                                        w6.set_var("rf.mi", (mpos - 1) % 1024),
                                        w6.set_var("rf.tx", mi % 32), w6.set_var("rf.ty", floor_(mi / 32)),
                                        w6.if_(op_and(tx.lt(wCols), ty.lt(wRows)), lambda w7: (
                                            w7.set_var("rf.gt", wy + ty * 8), w7.set_var("rf.gb", gyT + 8),
                                            w7.set_var("rf.v0", gyT), w7.if_(ov0.lt(by_0), lambda w8: w8.set_var("rf.v0", by_0)),
                                            w7.set_var("rf.v1", gyB), w7.if_(ov1.gt(by_1), lambda w8: w8.set_var("rf.v1", by_1)),
                                            w7.if_(ov1.gt(ov0), lambda w8: (
                                                emit_win_cell_stamp(w8, tx, ty, ov0 - gyT, ov1 - gyT, 0, op_or(ov0.gt(gyT), ov1.lt(gyB))),
                                                w8.if_(anySpVis.eq(1), lambda w9: (
                                                    w9.set_var("rf.ad", 1),
                                                    mark_sp_bbox_lists(w9, wx + tx * 8, wy + ty * 8, 8, False, True, False),
                                                )),
                                            )),
                                        )),
                                    )),
                                    w5.change_var("rf.i", 1),
                                )),
                            )),
                            w3.if_(L("rf.ad").eq(1), lambda w3_sp: (
                            # Incremental band: restore ONLY cells touched by moved sprites inside [by_0, by_1)!
                            clear_old_sp(w3_sp),
                            w3_sp.set_var("rf.i", 1),
                            w3_sp.repeat(40, lambda w4: (
                                w4.if_(eng.item("dirtySp", i).gt(0), lambda w5: (
                                    w5.if_(eng.item("spPrevVis", i).eq(1), lambda w6: (
                                        w6.set_var("rf.rx", eng.item("spPrevX", i)),
                                        w6.set_var("rf.ry", eng.item("spPrevY", i)),
                                        w6.set_var("rf.v0", eng.item("spPrevSh", i)),
                                        w6.if_(op_and(ry.gt(-ov0), op_and((ry + ov0).gt(by_0), ry.lt(by_1))),
                                            lambda w7: mark_sp_bbox_lists(w7, rx, ry, ov0, True, True, True)),
                                    )),
                                    w5.set_var("rf.oy2", eng.item("OAM", i * 4 - 3)),
                                    w5.set_var("rf.rx", eng.item("OAM", i * 4 - 2) - 8),
                                    w5.set_var("rf.ry", oay - 16),
                                    w5.if_(op_and(op_and(oay.gt(0), oay.lt(160)), op_and(ry.gt(-sh), op_and((ry + sh).gt(by_0), ry.lt(by_1)))),
                                        lambda w6: mark_sp_bbox_lists(w6, rx, ry, sh, True, True, True)),
                                )),
                                w4.change_var("rf.i", 1),
                            )),
                            # Fixed-point Pass 2: check stationary sprites in this band against oldSpMark/spOverMask
                            w3_sp.set_var("rf.chg", 1),
                            w3_sp.repeat_until(spChg.eq(0), lambda w_fp: (
                                w_fp.set_var("rf.chg", 0),
                                w_fp.set_var("rf.i", 40),
                                w_fp.repeat(40, lambda w4: (
                                    w4.if_(eng.item("dirtySp", i).eq(0), lambda w5: (
                                        w5.set_var("rf.oy2", eng.item("OAM", i * 4 - 3)),
                                        w5.set_var("rf.rx", eng.item("OAM", i * 4 - 2) - 8),
                                        w5.set_var("rf.ry", oay - 16),
                                        w5.if_(op_and(op_and(oay.gt(0), oay.lt(160)), op_and(ry.gt(-sh), op_and(op_and((ry + sh).gt(by_0), ry.lt(by_1)), op_and(rx.gt(-8), rx.lt(160))))), lambda w6: (
                                            check_sp_bbox_mask(w6, rx, ry, sh, "oldSpMark"),
                                            w6.if_(ovFlag.eq(0), lambda w7: check_sp_bbox_mask(w7, rx, ry, sh, "spOverMask")),
                                            w6.if_(ovFlag.eq(1), lambda w7: (
                                                w7.replace_item("dirtySp", i, 2),
                                                w7.set_var("rf.chg", 1),
                                                mark_sp_bbox_lists(w7, rx, ry, sh, True, True, True),
                                            )),
                                        )),
                                    )),
                                    w4.change_var("rf.i", -1),
                                )),
                            )),
                            clear_over_mask(w3_sp),
                            # Restore oldSp clipped to [by_0, by_1)
                            w3_sp.if_(eng.list_len("oldSp").gt(0), lambda w4: (
                                w4.set_var("rf.i", 1),
                                w4.repeat(eng.list_len("oldSp"), lambda w5: (
                                    w5.set_var("rf.cl", eng.item("oldSp", i)),
                                    w5.replace_item("oldSpMark", cell, 0),
                                    w5.set_var("rf.tx", eng.item("CELL_TX", cell)),
                                    w5.set_var("rf.ty", eng.item("CELL_TY", cell)),
                                    w5.set_var("rf.gt", ty * 8 - scy8),
                                    w5.set_var("rf.gb", gyT + 8),
                                    w5.set_var("rf.v0", gyT), w5.if_(ov0.lt(by_0), lambda w6: w6.set_var("rf.v0", by_0)),
                                    w5.set_var("rf.v1", gyB), w5.if_(ov1.gt(by_1), lambda w6: w6.set_var("rf.v1", by_1)),
                                    w5.if_(ov1.gt(ov0), lambda w6: (
                                        w6.set_var("rf.mp", mapB + ((by0 + ty) % 32) * 32 + ((bx0 + tx) % 32)),
                                        w6.set_var("rf.px", -160 + tx * 16 - ox),
                                        w6.set_var("rf.py", 168 - ty * 16 + oy),
                                        w6.call("splitBgCell", mpos, sx, sy, ov0, ov1, gyT, gyB, nf),
                                    )),
                                    w5.change_var("rf.i", 1),
                                )),
                                w4.delete_all("oldSp"),
                            )),
                            w3_sp.if_(eng.list_len("dirtyWin").gt(0), lambda w4: (
                                w4.set_var("rf.i", 1),
                                w4.repeat(eng.list_len("dirtyWin"), lambda w5: (
                                    w5.set_var("rf.cl", eng.item("dirtyWin", i)),
                                    w5.replace_item("dirtyWinMark", cell, 0),
                                    w5.set_var("rf.tx", eng.item("CELL_TX", cell)),
                                    w5.set_var("rf.ty", eng.item("CELL_TY", cell)),
                                    w5.set_var("rf.gt", wy + ty * 8),
                                    w5.set_var("rf.gb", gyT + 8),
                                    w5.set_var("rf.v0", gyT), w5.if_(ov0.lt(by_0), lambda w6: w6.set_var("rf.v0", by_0)),
                                    w5.set_var("rf.v1", gyB), w5.if_(ov1.gt(by_1), lambda w6: w6.set_var("rf.v1", by_1)),
                                    w5.if_(ov1.gt(ov0), lambda w6: emit_win_cell_stamp(w6, tx, ty, ov0 - gyT, ov1 - gyT, 0, op_or(ov0.gt(gyT), ov1.lt(gyB)))),
                                    w5.change_var("rf.i", 1),
                                )),
                                w4.delete_all("dirtyWin"),
                            )),
                        )))),

                    # Sprites clipped to [by_0, by_1) with 4-step 0x80 priority + OAM mixRects + Window straddle clipping!
                    w2.if_(op_and(splitPaused.eq(0), op_and((floor_(lcdc / 2) % 2).eq(1), op_or(needBg.eq(1), L("rf.ad").eq(1)))), lambda w3: (
                        w3.set_var("rf.bm", (lcdc % 2) if is_cgb else 1),
                        w3.delete_all("hpSpList"),
                        w3.delete_all("mixRects"),
                        w3.set_var("rf.i", 40),
                        w3.repeat(40, lambda w4: (
                            w4.if_(op_or(needBg.eq(1), eng.item("dirtySp", i).gt(0)), lambda w5: (
                                w5.set_var("rf.oy2", eng.item("OAM", i * 4 - 3)),
                                w5.set_var("rf.rx", eng.item("OAM", i * 4 - 2) - 8),
                                w5.set_var("rf.ry", oay - 16),
                                w5.if_(op_and(op_and(oay.gt(0), oay.lt(160)), op_and(ry.gt(-sh), op_and(op_and(ry.lt(by_1), (ry + sh).gt(by_0)), op_and(rx.gt(-8), rx.lt(160))))), lambda w6: (
                                    w6.if_(sh.gt(eng.item("spMaxSh", i)), lambda w7: w7.replace_item("spMaxSh", i, sh)),
                                    w6.if_(op_and(bgMast.eq(1), eng.item("OAM", i * 4).gt(127)), lambda w7: (
                                        emit_draw_one_sprite(w7, i, by_0, by_1),
                                        w7.add_to_list("hpSpList", i),
                                        w7.call("markPrioCells", rx, ry, sh, 0),
                                    )),
                                )),
                            )),
                            w4.change_var("rf.i", -1),
                        )),
                        w3.call("flushPrioLists", by_0, by_1),
                        # 0x80 == 0 sprites in this band
                        w3.set_var("rf.i", 40),
                        w3.repeat(40, lambda w4: (
                            w4.if_(op_or(needBg.eq(1), eng.item("dirtySp", i).gt(0)), lambda w5: (
                                w5.set_var("rf.oy2", eng.item("OAM", i * 4 - 3)),
                                w5.set_var("rf.rx", eng.item("OAM", i * 4 - 2) - 8),
                                w5.set_var("rf.ry", oay - 16),
                                w5.if_(op_and(op_and(oay.gt(0), oay.lt(160)), op_and(ry.gt(-sh), op_and(op_and(ry.lt(by_1), (ry + sh).gt(by_0)), op_and(rx.gt(-8), rx.lt(160))))), lambda w6: (
                                    w6.if_(sh.gt(eng.item("spMaxSh", i)), lambda w7: w7.replace_item("spMaxSh", i, sh)),
                                    w6.if_(op_or(bgMast.eq(0), eng.item("OAM", i * 4).lt(128)), lambda w7: (
                                        emit_draw_one_sprite(w7, i, by_0, by_1),
                                        w7.if_(op_and(bgMast.eq(1), eng.list_len("hpSpList").gt(0)), lambda w8: w8.call("collectMixRects", i, rx, ry, sh, by_0, by_1, 0)),
                                        *(
                                            [
                                                w7.if_(op_and(bgMast.eq(1), cgbBgPrioUsed.eq(1)), lambda w8: w8.call("markPrioCells", rx, ry, sh, 1))
                                            ] if is_cgb else []
                                        ),
                                    )),
                                )),
                            )),
                            w4.change_var("rf.i", -1),
                        )),
                        w3.if_(eng.list_len("mixRects").gt(0), lambda w4: (
                            w4.set_var("rf.i", 1),
                            w4.repeat(floor_(eng.list_len("mixRects") / 4), lambda w5: (
                                w5.call("fixMixRect", eng.item("mixRects", i), eng.item("mixRects", i + 1), eng.item("mixRects", i + 2), eng.item("mixRects", i + 3)),
                                w5.change_var("rf.i", 4),
                            )),
                            w4.delete_all("mixRects"),
                        )),
                        w3.delete_all("hpSpList"),
                        *(
                            [
                                w3.call("flushPrioLists", by_0, by_1),
                            ] if is_cgb else []
                        ),
                    )),
                    w2.if_(curDir.ne(90), lambda w3: (w3.point_in_direction(90), w3.set_var("curDir", 90))),
                )),
                # Reset per-band dirtySp == 2 flags back to 0
                w.if_(L("rf.ad").eq(1), lambda w_rs: (
                    w_rs.set_var("rf.i", 1),
                    w_rs.repeat(40, lambda w2: (w2.if_(eng.item("dirtySp", i).eq(2), lambda w3: w3.replace_item("dirtySp", i, 0)), w2.change_var("rf.i", 1))),
                )),
                w.if_(splitPaused.eq(0), lambda w_nx: w_nx.change_var("rf.bi", 1)),
            ))
            w_s.if_(splitPaused.eq(0), lambda w_fin: (
                w_fin.set_var("splitBand", 1), w_fin.set_var("splitRow", 0),
                w_fin.set_var("vramDirty", 0),
                w_fin.if_(eng.list_len("dirtyMap").gt(0), lambda w2: clear_dirty_map(w2)),
                # Commit spPrev* state for all dirtySp == 1 sprites (preserving per-sprite max height spMaxSh!)
                w_fin.if_(L("rf.ad").eq(1), lambda w_cm: (
                    w_cm.set_var("rf.i", 1),
                    w_cm.repeat(40, lambda w: (
                        w.if_(eng.item("dirtySp", i).eq(1), lambda w2: (
                            w2.replace_item("dirtySp", i, 0),
                            w2.set_var("rf.oy2", eng.item("OAM", i * 4 - 3)),
                            w2.set_var("rf.rx", eng.item("OAM", i * 4 - 2) - 8),
                            w2.set_var("rf.ry", oay - 16),
                            w2.set_var("rf.v0", eng.item("spMaxSh", i)),
                            w2.if_else(op_and(oay.gt(0), op_and(oay.lt(160), op_and(ov0.gt(0), op_and(ry.gt(-ov0), op_and(rx.gt(-8), rx.lt(160)))))),
                                lambda w3: (
                                    w3.set_var("rf.ti", eng.item("OAM", i * 4 - 1)),
                                    w3.if_(maxSh.eq(16), lambda w4: w4.set_var("rf.ti", floor_(tid / 2) * 2)),
                                    w3.set_var("rf.fl", eng.item("OAM", i * 4)),
                                    w3.set_var("rf.t1", tid + 1 + (eng.item("B_VBK", fl + 1) if is_cgb else 0)),
                                    w3.set_var("rf.t2", tid + 2 + (eng.item("B_VBK", fl + 1) if is_cgb else 0)),
                                    w3.if_(maxSh.eq(8), lambda w4: w4.set_var("rf.t2", 1)),
                                    w3.replace_item("spPrevVis", i, 1),
                                    w3.replace_item("spPrevX", i, rx),
                                    w3.replace_item("spPrevY", i, ry),
                                    w3.replace_item("spPrevSh", i, ov0),
                                    w3.replace_item("spPrevFl", i, fl),
                                    w3.set_var("rf.s1", (tid * 256 + fl) * 2),
                                    w3.if_(maxSh.eq(16), lambda w4: w4.change_var("rf.s1", 1)),
                                    w3.replace_item("spPrevS1", i, spS1),
                                    w3.set_var("rf.s2", (eng.item("tileVer", spTs1) * 4096 + eng.item("tileVer", spTs2)) * 256 + (eng.item("OBJ_PAL_VER", (fl % 8) + 1) if is_cgb else 0)),
                                    *( [] if is_cgb else [
                                        w3.if_else((floor_(fl / 16) % 2).eq(1),
                                            lambda w4: w4.change_var("rf.s2", eng.item("IO", 0x4A)),
                                            lambda w4: w4.change_var("rf.s2", eng.item("IO", 0x49))),
                                    ] ),
                                    w3.replace_item("spPrevS2", i, spS2),
                                    w3.replace_item("SP_EP", i, -1),
                                ),
                                lambda w3: w3.replace_item("spPrevVis", i, 0)),
                        )),
                        w.change_var("rf.i", 1),
                    )),
                )),
            ))

        w.if_else(op_and(eng.list_len("curSplit").eq(0), eng.list_len("lastSplit").eq(0)),
            emit_unsplit_ppu,
            emit_split_ppu)
        w.set_var("oamDirty", 0)
    pb.define_proc(eng, "renderFrame", def_renderFrame)

    def def_drawHudTxt(w: BlockWriter):
        txt, sx, sy = eng.arg("txt"), eng.arg("sx"), eng.arg("sy")
        i, g = L("ht.i"), L("ht.g")
        w.clear_effects(); w.point_in_direction(90); w.set_size(80)
        w.set_var("ht.i", 1)
        w.repeat(op_length(txt), lambda w: (
            w.set_var("ht.g", eng.item_num_of(op_letter_of(i, txt), "HUD_G")),
            w.if_(g.gt(0), lambda w: (w.switch_costume(cmap["glyph_0"] + g - 1), w.goto(sx + (i - 1) * 7, sy), w.pen_stamp())),
            w.change_var("ht.i", 1),
        ))
    pb.define_proc(eng, "drawHudTxt", def_drawHudTxt)

    # =========================================================================
    # 11. INPUT, RESET, FRAME RUNNER & MAIN 30 FPS TICK
    # =========================================================================
    def def_pollInput(w: BlockWriter):
        md, mx, my = L("pi.md"), L("pi.mx"), L("pi.my")
        w.set_var("joyDpad", 15)
        w.if_(op_or(key_pressed("right arrow"), key_pressed("d")), lambda w: w.change_var("joyDpad", -1))
        w.if_(op_or(key_pressed("left arrow"), key_pressed("a")), lambda w: w.change_var("joyDpad", -2))
        w.if_(op_or(key_pressed("up arrow"), key_pressed("w")), lambda w: w.change_var("joyDpad", -4))
        w.if_(op_or(key_pressed("down arrow"), key_pressed("s")), lambda w: w.change_var("joyDpad", -8))
        w.set_var("joyBtn", 15)
        w.if_(op_or(key_pressed("z"), key_pressed("j")), lambda w: w.change_var("joyBtn", -1))
        w.if_(op_or(key_pressed("x"), key_pressed("k")), lambda w: w.change_var("joyBtn", -2))
        w.if_(op_or(key_pressed("space"), key_pressed("c")), lambda w: w.change_var("joyBtn", -4))
        w.if_(op_or(key_pressed("enter"), key_pressed("v")), lambda w: w.change_var("joyBtn", -8))

        # Clickable Bezel Buttons (PALETTE / SPEED / RESET)
        w.set_var("pi.md", 0)
        w.if_(mouse_down(), lambda w: w.set_var("pi.md", 1))
        w.if_(op_and(md.eq(1), prevClick.eq(0)), lambda w: (
            w.set_var("pi.mx", mouse_x()), w.set_var("pi.my", mouse_y()),
            w.if_(op_and(my.gt(-171), my.lt(-141)), lambda w: (
                w.if_(op_and(mx.gt(-19), mx.lt(67)), lambda w: w.set_var("palMode", (palMode + 1) % 4)),
                w.if_(op_and(mx.gt(69), mx.lt(155)), lambda w: w.set_var("spdMode", (spdMode + 1) % 3)),
                w.if_(op_and(mx.gt(157), mx.lt(229)), lambda w: w.call("resetGB")),
            )),
        ))
        w.set_var("prevClick", md)
    pb.define_proc(eng, "pollInput", def_pollInput)

    def def_resetGB(w: BlockWriter):
        i = L("rs.i")
        w.set_size(100); w.set_rotation_style("left-right")
        w.set_var("rA", 0x11 if is_cgb else 0x01)
        w.set_var("rB", 0); w.set_var("rC", 0x00 if is_cgb else 0x13)
        w.set_var("rD", 0xFF if is_cgb else 0x00); w.set_var("rE", 0x56 if is_cgb else 0xD8)
        w.set_var("rH", 0x00 if is_cgb else 0x01); w.set_var("rL", 0x0D if is_cgb else 0x4D)
        w.set_var("rSP", 0xFFFE); w.set_var("rPC", 0x0100)
        w.set_var("fZ", 1); w.set_var("fN", 0); w.set_var("fH", 0 if is_cgb else 1); w.set_var("fC", 0 if is_cgb else 1)
        w.set_var("ime", 0); w.set_var("imeDly", 0); w.set_var("halted", 0); w.set_var("rIE", 0)
        w.set_var("romBank", 1); w.set_var("ramBank", 0); w.set_var("ramEn", 0); w.set_var("mbcMode", 0)
        w.set_var("mbc1B2", 0); w.set_var("rom0Bank", 0); w.set_var("dblSpd", 0); w.set_var("chainD", 0)
        if use_cached:
            w.set_var("lruClock", 0); w.set_var("cacheUsed", 0); w.set_var("cacheOff", 1)
            w.set_var("curBankLen", 0); w.set_var("curBankPad", 0); w.set_var("curSlotX", 0)
            if mbc1_remap0:
                w.set_var("cache0Off", 1); w.set_var("curBank0Len", 0)
                w.set_var("curBank0Pad", 0); w.set_var("curSlot0", 0)
            if num_unique > 0:
                w.set_var("rs.i", 1); w.repeat(num_unique, lambda w: (w.replace_item("UID_SLOT", i, 0), w.change_var("rs.i", 1)))
            w.set_var("rs.i", 1); w.repeat(cache_slots, lambda w: (w.replace_item("SLOT_UID", i, 0), w.replace_item("SLOT_LRU", i, 0), w.change_var("rs.i", 1)))
        if mbc_id == 3:
            w.set_var("rtcPrev", 255); w.set_var("rtcSel", 0); w.set_var("rtcFrm", 0)
            w.set_var("rs.i", 1); w.repeat(5, lambda w: (w.replace_item("RTC", i, 0), w.replace_item("RTC_LAT", i, 0), w.change_var("rs.i", 1)))
        w.set_var("vramBank", 0); w.set_var("vramOff", -32767)
        w.set_var("wramBank", 1); w.set_var("wramOff", -49151)
        w.set_var("cyc", 0); w.set_var("divCnt", 0); w.set_var("timaCnt", 0); w.set_var("lyCnt", 0)
        w.set_var("tacOn", 0); w.set_var("tacPer", 1024)
        w.set_var("chkBB", 1); w.set_var("fbCyc", 0); w.set_var("cycLim", 239); w.set_var("modeLim", 0); w.set_var("hw.m2", 0); w.set_var("emaPpu", 0.005); w.set_var("skippedPpu", 0)
        w.set_var("inTick", 0); w.set_var("hdmaRem", 0); w.set_var("hdmaSrc", 0); w.set_var("hdmaDst", 0)
        w.set_var("rf.f1", frameLim - 1)
        w.set_var("cgbPalUsed", 0); w.set_var("bcps", 0); w.set_var("ocps", 0)
        w.set_var("cgbPalDirty", 1); w.set_var("cramMidDirty", 0); w.set_var("cgbBgPrioUsed", 0); w.set_var("s0CramDirty", 1)
        w.set_var("tileEpoch", 0); w.set_var("objPalEpoch", 0)
        w.set_var("forceFull", 1); w.set_var("scrValid", 0); w.set_var("vramDirty", 1); w.set_var("unrefined", 0); w.set_var("scanRow", 0)
        w.set_var("splitBand", 1); w.set_var("splitRow", 0)
        w.set_var("oamDirty", 1); w.set_var("anySpVis", 0)
        w.set_var("prevLcdc", -1); w.set_var("prevBgp", -1); w.set_var("prevTb", -1)
        w.set_var("prevObp0", -1); w.set_var("prevObp1", -1); w.set_var("prevSplitN", 0)
        w.set_var("lastMapTb", -1); w.set_var("lastMapBp", -1); w.set_var("lastMapCr", -1)
        w.set_var("prevFps", -1); w.set_var("prevSpd", -1); w.set_var("needHud", 1)
        w.set_var("curPenCol", -1); w.set_var("curPenSz", 0)
        w.change_var("mapEpoch", 1)
        if has_mt:
            w.call("clearMapMt")
        w.set_var("s0.lc", 0x91); w.set_var("s0.sx", 0); w.set_var("s0.sy", 0); w.set_var("s0.wx", -7); w.set_var("s0.wy", 0)
        w.set_var("s0.bp", 0xFC); w.set_var("s0.o0", 0xFF); w.set_var("s0.o1", 0xFF)
        w.set_var("ls0.lc", 0x91); w.set_var("ls0.sx", 0); w.set_var("ls0.sy", 0); w.set_var("ls0.wx", -7); w.set_var("ls0.wy", 0)
        w.set_var("ls0.bp", 0xFC); w.set_var("ls0.o0", 0xFF); w.set_var("ls0.o1", 0xFF)
        w.delete_all("curSplit"); w.delete_all("lastSplit"); w.delete_all("mrgSplit")
        if is_cgb:
            w.set_var("rs.i", 1)
            w.repeat(32, lambda w: (
                w.replace_item("BG_CRAM", i * 2 - 1, 255), w.replace_item("BG_CRAM", i * 2, 127),
                w.replace_item("OBJ_CRAM", i * 2 - 1, 255), w.replace_item("OBJ_CRAM", i * 2, 127),
                w.change_var("rs.i", 1),
            ))
            w.set_var("rs.i", 1)
            w.repeat(64, lambda w: (w.replace_item("CGB_RGB24", i, 16316664), w.change_var("rs.i", 1)))
            w.set_var("rs.i", 1)
            w.repeat(8, lambda w: (
                w.replace_item("BG_PAL_KEY", i, init_bg_key),
                w.replace_item("BG_T0_PAL_KEY", i, init_t0_key),
                w.replace_item("OBJ_PAL_KEY", i, init_t0_key),
                w.replace_item("BG_PAL_VER", i, 1),
                w.replace_item("OBJ_PAL_VER", i, 1),
                w.change_var("rs.i", 1),
            ))
            w.set_var("rs.i", 1)
            w.repeat(64, lambda w: (
                w.replace_item("S0_CRAM", i * 2 - 1, 255), w.replace_item("S0_CRAM", i * 2, 127),
                w.replace_item("LS0_CRAM", i * 2 - 1, 255), w.replace_item("LS0_CRAM", i * 2, 127),
                w.replace_item("S0_RGB24", i, 16316664), w.replace_item("LS0_RGB24", i, 16316664),
                w.change_var("rs.i", 1),
            ))
            w.set_var("rs.i", 1)
            w.repeat(8, lambda w: (
                w.replace_item("S0_PAL_KEY", i, init_bg_key), w.replace_item("LS0_PAL_KEY", i, init_bg_key),
                w.replace_item("S0_PAL_KEY", i + 8, init_t0_key), w.replace_item("LS0_PAL_KEY", i + 8, init_t0_key),
                w.replace_item("S0_PAL_KEY", i + 16, init_t0_key), w.replace_item("LS0_PAL_KEY", i + 16, init_t0_key),
                w.change_var("rs.i", 1),
            ))
            w.delete_all("SPLIT_CRAM"); w.delete_all("SPLIT_RGB24"); w.delete_all("SPLIT_PAL_KEY")
            w.delete_all("LSPLIT_CRAM"); w.delete_all("LSPLIT_RGB24"); w.delete_all("LSPLIT_PAL_KEY")

        w.if_(eng.list_len("dirtyMap").gt(0), lambda w: (
            w.set_var("rs.i", 1),
            w.repeat(eng.list_len("dirtyMap"), lambda w: (
                w.replace_item("dirtyMapMark", eng.item("dirtyMap", i), 0),
                w.change_var("rs.i", 1),
            )),
        ))
        w.delete_all("oldSp"); w.delete_all("dirtyTiles"); w.delete_all("dirtyMap")
        w.delete_all("spOverList"); w.delete_all("prioCells"); w.delete_all("prioWin"); w.delete_all("dirtyWin")
        w.delete_all("hpSpList"); w.delete_all("mixRects")
        w.set_var("rs.i", 1); w.repeat(16, lambda w: (w.replace_item("bandSig", i, -1), w.replace_item("bandObp", i, -1), w.change_var("rs.i", 1)))
        w.set_var("rs.i", 1); w.repeat(400, lambda w: (w.replace_item("oldSpMark", i, 0), w.replace_item("spOverMask", i, 0), w.replace_item("prioMark", i, 0), w.change_var("rs.i", 1)))
        w.set_var("rs.i", 1); w.repeat(378, lambda w: (w.replace_item("winSig", i, -1), w.replace_item("prioWinMark", i, 0), w.replace_item("dirtyWinMark", i, 0), w.change_var("rs.i", 1)))
        w.set_var("rs.i", 1); w.repeat(40, lambda w: (w.replace_item("spPrevVis", i, 0), w.replace_item("dirtySp", i, 0), w.replace_item("spMaxSh", i, 8), w.replace_item("SP_KEY1", i, -1), w.replace_item("SP_KEY2", i, -1), w.replace_item("SP_EP", i, -1), w.change_var("rs.i", 1)))
        w.call("syncRomOff")
        if mbc1_remap0:
            w.call("syncRom0")

        # Fast reset IO (with exact GBC/DMG post-boot defaults), OAM, HRAM & tile cache
        w.set_var("rs.i", 1); w.repeat(128, lambda w: (w.replace_item("IO", i, 0), w.change_var("rs.i", 1)))
        w.replace_item("IO", 0x03, 0x7F if is_cgb else 0x7E)  # SC (Serial)
        w.replace_item("IO", 0x27, 0xF1)  # NR52 (APU enabled)
        w.replace_item("IO", 0x41, 0x91)  # LCDC on
        w.replace_item("IO", 0x42, 0x80)  # STAT mode 0 ready
        w.replace_item("IO", 0x48, 0xFC)  # BGP
        w.replace_item("IO", 0x49, 0xFF)  # OBP0
        w.replace_item("IO", 0x4A, 0xFF)  # OBP1
        w.replace_item("IO", 0x56, 0xFF)  # HDMA5 = 0xFF
        w.replace_item("IO", 0x57, 0x02)  # RP
        w.set_var("rs.i", 1); w.repeat(160, lambda w: (w.replace_item("OAM", i, 0), w.change_var("rs.i", 1)))
        w.set_var("rs.i", 1); w.repeat(127, lambda w: (w.replace_item("HRAM", i, 0), w.change_var("rs.i", 1)))
        w.set_var("rs.i", 1); w.repeat(tile_slots, lambda w: (
            w.replace_item("tileDirty", i, 0),
            w.replace_item("tileHash", i, zero_th),
            w.replace_item("tileCos", i, cmap["bg_tile_0"]),
            w.replace_item("tileSpCos", i, cmap["sp_tile_0"]),
            w.change_var("rs.i", 1),
        ))
    pb.define_proc(eng, "resetGB", def_resetGB)

    def def_runFrame(w: BlockWriter):
        steps = L("rf.st")
        f1 = L("rf.f1")
        w.set_var("cyc", 0); w.set_var("rf.st", 0); w.set_var("chainD", 0); w.set_var("irqHit", 0)
        w.set_var("rf.f1", frameLim - 1); w.set_var("budEnd", frameT0 + cpuBud)
        w.if_(hdmaRem.gt(0), lambda w2: w2.call("doHdma"))
        # Execute 1 Game Boy frame (70,224 PPU dots) within PID-governed 30 FPS time budget!
        w.repeat_until(op_or(op_or(cyc.gt(f1), steps.gt(11999)), op_or(hdmaRem.gt(0), timer_().gt(budEnd))), lambda w: (
            w.if_else(halted.eq(1),
                lambda w: (
                    w.if_(op_and(fbCyc.gt(0), hdmaRem.eq(0)) if is_cgb else fbCyc.gt(0), lambda w: (w.call("tickHW", fbCyc), w.set_var("fbCyc", 0))),
                    w.set_var("chkBB", 1),
                    w.call("fastWaitIRQ"),
                ),
                lambda w: w.if_else(op_and(chkBB.eq(1), rPC.lt(32768)),
                    lambda w: w.call("dispatchStatic"),
                    lambda w: w.call("execFallback"))),
            w.change_var("rf.st", 1),
        ))
        w.if_(op_and(fbCyc.gt(0), hdmaRem.eq(0)) if is_cgb else fbCyc.gt(0), lambda w: (w.call("tickHW", fbCyc), w.set_var("fbCyc", 0)))
        if mbc_id == 3:
            rt_d = L("rt.d")
            w.if_((eng.item("RTC", 5) % 128).lt(64), lambda w: (
                w.change_var("rtcFrm", 1),
                w.if_(rtcFrm.gt(59), lambda w: (
                    w.set_var("rtcFrm", 0),
                    w.replace_item("RTC", 1, eng.item("RTC", 1) + 1),
                    w.if_(eng.item("RTC", 1).gt(59), lambda w: (
                        w.replace_item("RTC", 1, 0),
                        w.replace_item("RTC", 2, eng.item("RTC", 2) + 1),
                        w.if_(eng.item("RTC", 2).gt(59), lambda w: (
                            w.replace_item("RTC", 2, 0),
                            w.replace_item("RTC", 3, eng.item("RTC", 3) + 1),
                            w.if_(eng.item("RTC", 3).gt(23), lambda w: (
                                w.replace_item("RTC", 3, 0),
                                w.set_var("rt.d", eng.item("RTC", 4) + (eng.item("RTC", 5) % 2) * 256 + 1),
                                w.if_(rt_d.gt(511), lambda w: (
                                    w.set_var("rt.d", rt_d % 512),
                                    w.if_(eng.item("RTC", 5).lt(128), lambda w: w.replace_item("RTC", 5, eng.item("RTC", 5) + 128)),
                                )),
                                w.replace_item("RTC", 4, rt_d % 256),
                                w.replace_item("RTC", 5, floor_(eng.item("RTC", 5) / 2) * 2 + floor_(rt_d / 256)),
                            )),
                        )),
                    )),
                )),
            ))
    pb.define_proc(eng, "runFrame", def_runFrame)

    def def_tick(w: BlockWriter):
        now, raw, rf, renT0, ppuT, maxBud = [L(k) for k in ("tk.n", "tk.r", "tk.f", "tk.p0", "tk.pt", "tk.mb")]
        w.set_var("inTick", 1)
        w.set_var("tk.n", timer_()); w.set_var("frameT0", now)
        w.set_var("tk.r", now - lastT); w.set_var("lastT", now)
        w.if_(raw.gt(0), lambda w: (
            w.change_var("fpsAcc", raw), w.change_var("fpsCnt", 1),
            w.if_(fpsAcc.gt(0.4999), lambda w: (w.set_var("fps", fpsCnt / fpsAcc), w.set_var("fpsAcc", 0), w.set_var("fpsCnt", 0))),
        ))
        w.call("pollInput")
        # Non-Stalling Closed-Loop 30 FPS Frame Governor
        w.if_else(spdMode.eq(0), lambda w: w.set_var("tk.mb", 0.011),
            lambda w: w.if_else(spdMode.eq(1), lambda w: w.set_var("tk.mb", 0.011), lambda w: w.set_var("tk.mb", 0.013)))
        w.set_var("cpuBud", 0.019 - emaPpu)
        w.if_(cpuBud.gt(maxBud), lambda w: w.set_var("cpuBud", maxBud))
        w.if_(cpuBud.lt(0.005), lambda w: w.set_var("cpuBud", 0.005))
        w.call("runFrame")
        w.if_(spdMode.gt(0), lambda w: w.repeat(spdMode, lambda w: (
            w.if_((timer_() - frameT0).lt(cpuBud - 0.008), lambda w: w.call("runFrame")),
        )))
        w.if_else(op_or(op_or(scrValid.eq(0), skippedPpu.eq(1)), (timer_() - frameT0).lt(0.0305 - emaPpu)),
            lambda w: (
                w.set_var("skippedPpu", 0),
                w.set_var("tk.p0", timer_()),
                w.call("renderFrame"),
                w.set_var("tk.pt", timer_() - renT0),
                w.if_(ppuT.lt(0.001), lambda w: w.set_var("tk.pt", 0.001)),
                w.if_(ppuT.gt(0.025), lambda w: w.set_var("tk.pt", 0.025)),
                w.set_var("emaPpu", emaPpu * 0.65 + ppuT * 0.35),
            ),
            lambda w: w.set_var("skippedPpu", 1))
        w.set_var("tk.f", op_round(fps))
        w.if_(op_or(needHud.eq(1), rf.ne(prevFps)), lambda w: (
            w.clear_effects(), w.set_size(100), w.point_in_direction(90),
            w.switch_costume(cmap["hud_bg"]), w.goto(-212, 101), w.pen_stamp(),
            w.call("drawHudTxt", op_join("F:", rf), -226, 101),
            w.set_var("prevFps", rf),
        ))
        w.if_(op_or(needHud.eq(1), spdMode.ne(prevSpd)), lambda w: (
            w.clear_effects(), w.set_size(100), w.point_in_direction(90),
            w.switch_costume(cmap["hud_bg"]), w.goto(-212, 25), w.pen_stamp(),
            w.call("drawHudTxt", op_join(spdMode + 1, "X"), -222, 25),
            w.set_var("prevSpd", spdMode),
        ))
        w.set_var("needHud", 0)
        w.set_var("inTick", 0)
    pb.define_proc(eng, "tick", def_tick)

    pb.when_flag_clicked(eng, lambda w: (
        w.hide(), w.pen_up(), w.pen_clear(), w.reset_timer(),
        w.set_var("lastT", timer_()), w.set_var("prevClick", 1),
        w.call("resetGB"),
        w.forever(lambda w: w.call("tick")),
    ))

    # =========================================================================
    # 12. FRONT-LAYER HANDHELD BEZEL SPRITE (GPU CLIPS OVERSCAN!) & COVER ART
    # =========================================================================
    bezel = pb.add_sprite("Bezel")
    bezel.visible = True
    bezel.add_costume_svg("bezel", build_bezel_svg(info.title, info.mbc, is_cgb), 240, 180)
    pb.when_flag_clicked(bezel, lambda w: (w.goto(0, 0), w.show(), w.go_front_layer()))

    cover = pb.add_sprite("Thumbnail")
    cover.visible = True
    cover.add_costume_svg("cover", build_cover_svg(info.title, stats, is_cgb), 240, 180)
    pb.when_flag_clicked(cover, lambda w: (w.goto(0, 0), w.go_front_layer(), w.set_effect("GHOST", 100), w.show()))

    pb.save_sb3(out_sb3, check_size=check_size)
    return pb
