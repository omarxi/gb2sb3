"""
SM83 (Game Boy / Game Boy Color) Instruction Set Architecture, Header Parser,
Static Disassembler, Basic-Block CFG Builder, Dead-Flag Liveness Optimizer,
and VBlank Busy-Wait Loop Detector for gb2sb3 (Native Scratch 3.0 Recompiler).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

# Flag bit masks for backward liveness analysis
FZ = 1
FN = 2
FH = 4
FC = 8
FALL = FZ | FN | FH | FC

REG8 = ["B", "C", "D", "E", "H", "L", "(HL)", "A"]
RP = ["BC", "DE", "HL", "SP"]
RP2 = ["BC", "DE", "HL", "AF"]
CC = ["NZ", "Z", "NC", "C"]

# Cartridge type -> (mbc_name, has_ram, has_battery)
CART_TYPES: Dict[int, Tuple[str, bool, bool]] = {
    0x00: ("ROM", False, False),
    0x01: ("MBC1", False, False),
    0x02: ("MBC1", True, False),
    0x03: ("MBC1", True, True),
    0x08: ("ROM", True, False),
    0x09: ("ROM", True, True),
    0x0F: ("MBC3", False, True),
    0x10: ("MBC3", True, True),
    0x11: ("MBC3", False, False),
    0x12: ("MBC3", True, False),
    0x13: ("MBC3", True, True),
    0x19: ("MBC5", False, False),
    0x1A: ("MBC5", True, False),
    0x1B: ("MBC5", True, True),
    0x1C: ("MBC5", False, False),
    0x1D: ("MBC5", True, False),
    0x1E: ("MBC5", True, True),
}

# Base opcode byte lengths (1, 2, or 3)
OP_LEN = [
    #0 1 2 3 4 5 6 7 8 9 A B C D E F
    1,3,1,1,1,1,2,1,3,1,1,1,1,1,2,1, # 0x00
    2,3,1,1,1,1,2,1,2,1,1,1,1,1,2,1, # 0x10
    2,3,1,1,1,1,2,1,2,1,1,1,1,1,2,1, # 0x20
    2,3,1,1,1,1,2,1,2,1,1,1,1,1,2,1, # 0x30
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, # 0x40
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, # 0x50
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, # 0x60
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, # 0x70
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, # 0x80
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, # 0x90
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, # 0xA0
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, # 0xB0
    1,1,3,3,3,1,2,1,1,1,3,2,3,3,2,1, # 0xC0
    1,1,3,1,3,1,2,1,1,1,3,1,3,1,2,1, # 0xD0
    2,1,1,1,1,1,2,1,2,1,3,1,1,1,2,1, # 0xE0
    2,1,1,1,1,1,2,1,2,1,3,1,1,1,2,1, # 0xF0
]

# Base opcode T-cycles (not-taken branch cycles; taken adds extra in runtime)
OP_CYC = [
    4,12,8,8,4,4,8,4,20,8,8,8,4,4,8,4,       # 0x00
    4,12,8,8,4,4,8,4,12,8,8,8,4,4,8,4,       # 0x10
    8,12,8,8,4,4,8,4,8,8,8,8,4,4,8,4,        # 0x20
    8,12,8,8,12,12,12,4,8,8,8,8,4,4,8,4,     # 0x30
    4,4,4,4,4,4,8,4,4,4,4,4,4,4,8,4,         # 0x40
    4,4,4,4,4,4,8,4,4,4,4,4,4,4,8,4,         # 0x50
    4,4,4,4,4,4,8,4,4,4,4,4,4,4,8,4,         # 0x60
    8,8,8,8,8,8,4,8,4,4,4,4,4,4,8,4,         # 0x70
    4,4,4,4,4,4,8,4,4,4,4,4,4,4,8,4,         # 0x80
    4,4,4,4,4,4,8,4,4,4,4,4,4,4,8,4,         # 0x90
    4,4,4,4,4,4,8,4,4,4,4,4,4,4,8,4,         # 0xA0
    4,4,4,4,4,4,8,4,4,4,4,4,4,4,8,4,         # 0xB0
    8,12,12,16,12,16,8,16,8,16,12,4,12,24,8,16, # 0xC0
    8,12,12,4,12,16,8,16,8,16,12,4,12,4,8,16,   # 0xD0
    12,12,8,4,4,16,8,16,16,4,16,4,4,4,8,16,     # 0xE0
    12,12,8,4,4,16,8,16,12,8,16,4,4,4,8,16,     # 0xF0
]

ILLEGAL_OPS = {0xD3, 0xDB, 0xDD, 0xE3, 0xE4, 0xEB, 0xEC, 0xED, 0xF4, 0xFC, 0xFD}


@dataclass
class RomInfo:
    title: str
    cgb_flag: int
    is_cgb: bool
    cart_type: int
    mbc: str
    has_ram: bool
    rom_bytes: int
    rom_banks: int
    ram_bytes: int
    header_checksum_ok: bool


def parse_rom_header(rom: bytes) -> RomInfo:
    if len(rom) < 0x150:
        raise ValueError(f"ROM too small ({len(rom)} bytes; minimum 336 bytes)")
    cgb_flag = rom[0x0143]
    is_cgb = cgb_flag in (0x80, 0xC0)
    raw_title = rom[0x0134:0x0143 if is_cgb else 0x0144]
    title = "".join(chr(b) if 32 <= b < 127 else "" for b in raw_title).strip() or "GB_ROM"
    cart_type = rom[0x0147]
    mbc, has_ram, _ = CART_TYPES.get(cart_type, ("MBC5" if len(rom) > 0x8000 else "ROM", True, False))
    rom_banks = max(2, len(rom) // 0x4000)
    ram_code = rom[0x0149]
    ram_map = {0: 0, 1: 2048, 2: 8192, 3: 32768, 4: 131072, 5: 65536}
    ram_bytes = ram_map.get(ram_code, 8192 if has_ram else 0)
    chk = 0
    for a in range(0x0134, 0x014D):
        chk = (chk - rom[a] - 1) & 0xFF
    return RomInfo(
        title=title,
        cgb_flag=cgb_flag,
        is_cgb=is_cgb,
        cart_type=cart_type,
        mbc=mbc,
        has_ram=has_ram,
        rom_bytes=len(rom),
        rom_banks=rom_banks,
        ram_bytes=ram_bytes,
        header_checksum_ok=(chk == rom[0x014D]),
    )


def flag_effects(op: int, cb: int = -1) -> Tuple[int, int]:
    """Return (flags_read, flags_written) bitmasks for an SM83 instruction."""
    if op == 0xCB:
        grp = cb >> 6
        if grp == 0:  # RLC, RRC, RL, RR, SLA, SRA, SWAP, SRL
            sub = (cb >> 3) & 7
            rd = FC if sub in (2, 3) else 0
            return (rd, FALL)
        if grp == 1:  # BIT
            return (0, FZ | FN | FH)
        return (0, 0)  # RES / SET

    # Base opcodes
    if op in (0x04, 0x0C, 0x14, 0x1C, 0x24, 0x2C, 0x34, 0x3C):  # INC r8
        return (0, FZ | FN | FH)
    if op in (0x05, 0x0D, 0x15, 0x1D, 0x25, 0x2D, 0x35, 0x3D):  # DEC r8
        return (0, FZ | FN | FH)
    if op in (0x07, 0x0F):  # RLCA, RRCA
        return (0, FALL)
    if op in (0x17, 0x1F):  # RLA, RRA
        return (FC, FALL)
    if op in (0x09, 0x19, 0x29, 0x39):  # ADD HL, rr
        return (0, FN | FH | FC)
    if op == 0x27:  # DAA
        return (FN | FH | FC, FZ | FH | FC)
    if op == 0x2F:  # CPL
        return (0, FN | FH)
    if op == 0x37:  # SCF
        return (0, FN | FH | FC)
    if op == 0x3F:  # CCF
        return (FC, FN | FH | FC)
    if 0x80 <= op <= 0xBF:
        grp = (op >> 3) & 7
        rd = FC if grp in (1, 3) else 0  # ADC / SBC read C
        return (rd, FALL)
    if op in (0xC6, 0xD6, 0xE6, 0xF6, 0xEE, 0xFE):  # ALU A, d8 (non-carry)
        return (0, FALL)
    if op in (0xCE, 0xDE):  # ADC / SBC A, d8
        return (FC, FALL)
    if op in (0xE8, 0xF8):  # ADD SP, r8 / LD HL, SP+r8
        return (0, FALL)
    if op == 0xF5:  # PUSH AF reads all flags!
        return (FALL, 0)
    if op == 0xF1:  # POP AF overwrites all flags!
        return (0, FALL)
    # Conditional branches / calls / rets
    if op in (0x20, 0x28, 0xC0, 0xC2, 0xC4, 0xC8, 0xCA, 0xCC):
        return (FZ, 0)
    if op in (0x30, 0x38, 0xD0, 0xD2, 0xD4, 0xD8, 0xDA, 0xDC):
        return (FC, 0)
    # Unconditional CALL / RST / RET / JP may read flags in callee/caller
    if op in (0xC3, 0xC9, 0xCD, 0xD9, 0xE9) or (op & 0xC7) == 0xC7:
        return (FALL, 0)
    return (0, 0)


@dataclass
class Instr:
    addr: int
    bank: int
    op: int
    cb: int = -1
    imm8: int = 0
    imm16: int = 0
    rel8: int = 0
    length: int = 1
    cycles: int = 4
    flags_read: int = 0
    flags_written: int = 0
    live_flags_after: int = FALL


def _read_rom_byte(rom: bytes, bank: int, addr: int) -> int:
    if addr < 0x4000:
        off = addr
    else:
        off = bank * 0x4000 + (addr - 0x4000)
    return rom[off] if 0 <= off < len(rom) else 0x00


def decode_instr(rom: bytes, bank: int, addr: int) -> Instr:
    op = _read_rom_byte(rom, bank, addr)
    ln = OP_LEN[op]
    cyc = OP_CYC[op]
    cb = -1
    imm8 = 0
    imm16 = 0
    rel8 = 0
    if op == 0xCB:
        cb = _read_rom_byte(rom, bank, addr + 1)
        cyc = 12 if ((cb & 7) == 6 and (cb >> 6) == 1) else (16 if (cb & 7) == 6 else 8)
    elif ln == 2:
        imm8 = _read_rom_byte(rom, bank, addr + 1)
        rel8 = imm8 - 256 if imm8 >= 128 else imm8
    elif ln == 3:
        lo = _read_rom_byte(rom, bank, addr + 1)
        hi = _read_rom_byte(rom, bank, addr + 2)
        imm16 = lo | (hi << 8)
    fr, fw = flag_effects(op, cb)
    return Instr(
        addr=addr, bank=bank, op=op, cb=cb,
        imm8=imm8, imm16=imm16, rel8=rel8,
        length=ln, cycles=cyc, flags_read=fr, flags_written=fw,
    )


def instr_control_flow(ins: Instr) -> Tuple[bool, List[int]]:
    """Return (ends_block, static_target_addrs_within_rom)."""
    op = ins.op
    nxt = (ins.addr + ins.length) & 0xFFFF
    # Unconditional jumps / returns / halt / illegal
    if op == 0xC3:  # JP a16
        return True, [ins.imm16]
    if op == 0x18:  # JR r8
        return True, [(nxt + ins.rel8) & 0xFFFF]
    if op in (0xC9, 0xD9, 0xE9) or op in ILLEGAL_OPS:
        return True, []
    if op in (0x76, 0x10):  # HALT / STOP resume right at next instruction after IRQ wakes CPU!
        return True, [nxt]
    # Conditional JR
    if op in (0x20, 0x28, 0x30, 0x38):
        return True, [nxt, (nxt + ins.rel8) & 0xFFFF]
    # Conditional JP
    if op in (0xC2, 0xCA, 0xD2, 0xDA):
        return True, [nxt, ins.imm16]
    # CALL / RST / conditional CALL / conditional RET -> end block so interrupts & calls stay clean!
    if op in (0xCD, 0xC4, 0xCC, 0xD4, 0xDC):
        return True, [nxt, ins.imm16]
    if op in (0xC0, 0xC8, 0xD0, 0xD8):
        return True, [nxt]
    if (op & 0xC7) == 0xC7:  # RST
        return True, [nxt, op & 0x38]
    # EI / DI / potential bank-switch writes end block conservatively? No, keep straight line except EI!
    if op == 0xFB:  # EI (1-instruction delay -> easier to handle cleanly at block boundary)
        return True, [nxt]
    return False, []


@dataclass
class BasicBlock:
    key: int           # (bank << 16) | start_pc  (bank=0 for addr < 0x4000)
    bank: int
    start_pc: int
    end_pc: int
    instrs: List[Instr] = field(default_factory=list)
    is_self_loop: bool = False
    is_vblank_wait: bool = False
    is_stat_wait: bool = False
    is_irq_wait: bool = False
    heat: int = 1
    flags_eliminated: int = 0


def _detect_vblank_wait(bb: BasicBlock) -> bool:
    """Detect classic DMG/GBC VBlank busy-wait loops so Scratch fast-forwards cycles cleanly!"""
    if not bb.is_self_loop or len(bb.instrs) > 6:
        return False
    ops = [ins.op for ins in bb.instrs]
    has_ly_read = False
    has_cp_144 = False
    for ins in bb.instrs:
        if (ins.op == 0xF0 and ins.imm8 == 0x44) or (ins.op == 0xFA and ins.imm16 == 0xFF44):
            has_ly_read = True
        if ins.op == 0xFE and ins.imm8 in (0x90, 0x91):
            has_cp_144 = True
    if has_ly_read and has_cp_144 and ops[-1] in (0x38, 0x20, 0xDA, 0xC2):
        return True
    return False


def _detect_stat_wait(bb: BasicBlock) -> bool:
    """Detect STAT (0xFF41) HBlank / VRAM-safe busy-wait loops (LDH A,$41; AND 2/3; JR NZ)!"""
    if not bb.is_self_loop or len(bb.instrs) > 5:
        return False
    has_stat_rd = False
    has_mode_chk = False
    for ins in bb.instrs:
        if (ins.op == 0xF0 and ins.imm8 == 0x41) or (ins.op == 0xFA and ins.imm16 == 0xFF41):
            has_stat_rd = True
        if (ins.op == 0xE6 and ins.imm8 in (0x02, 0x03)) or (ins.op == 0xCB and ins.cb in (0x4F,)):
            has_mode_chk = True
    return has_stat_rd and has_mode_chk and bb.instrs[-1].op in (0x20, 0xC2)


def _detect_irq_flag_wait(bb: BasicBlock) -> bool:
    """
    Detect read-only HRAM/WRAM interrupt-flag spin loops (e.g. `LDH A,(hVBlank); AND A; JR Z,self`)
    or unconditional idle spin loops (`JR self` / `JP self` waiting for interrupts).
    Nothing inside the loop writes memory or modifies counters, so only an interrupt can wake it!
    """
    if not bb.is_self_loop or bb.is_vblank_wait or bb.is_stat_wait or len(bb.instrs) > 5:
        return False
    # Unconditional idle spin (e.g. `JR self` / `NOP; JP self`)
    if bb.instrs[-1].op in (0x18, 0xC3):
        return all(ins.op == 0x00 for ins in bb.instrs[:-1])
    if bb.instrs[-1].op not in (0x20, 0x28, 0xC2, 0xCA):
        return False
    reads_ram = False
    safe_ops = {0x00, 0xF0, 0xFA, 0xA7, 0xB7, 0xFE, 0xE6, 0xCB, 0x7E}
    for ins in bb.instrs[:-1]:
        if ins.op not in safe_ops:
            return False
        if ins.op == 0xF0 and ins.imm8 >= 0x80:
            reads_ram = True
        elif ins.op == 0xFA and ins.imm16 >= 0xC000:
            reads_ram = True
        elif ins.op == 0x7E:
            reads_ram = True
        elif ins.op == 0xCB and (ins.cb >> 6) != 1:  # Only BIT allowed, not RES/SET/rotates!
            return False
    return reads_ram


def _run_dead_flag_elim(bb: BasicBlock) -> int:
    """Backward liveness within a basic block: omit flag computations never read before overwrite!"""
    # At block exit, assume all flags live EXCEPT for tight self-loops where we know loop header reads.
    live = FALL
    if bb.is_self_loop and bb.instrs:
        # Compute flags read at loop header before being written
        header_read = 0
        header_killed = 0
        for ins in bb.instrs:
            header_read |= ins.flags_read & (~header_killed)
            header_killed |= ins.flags_written
        # For conditional self-loop, exit fallthrough still assumes FALL unless overridden;
        # internal instructions before the last still benefit hugely from backward kill!
        live = FALL

    elim = 0
    for ins in reversed(bb.instrs):
        ins.live_flags_after = live
        dead_here = ins.flags_written & (~live)
        if dead_here:
            elim += bin(dead_here).count("1")
        live = (live & (~ins.flags_written)) | ins.flags_read
    return elim


def analyze_rom(
    rom: bytes,
    info: RomInfo,
    trace_hits: Optional[Dict[Tuple[int, int], int]] = None,
    dynamic_leaders: Optional[Set[Tuple[int, int]]] = None,
    max_blocks: int = 160,
    max_block_instrs: int = 28,
) -> Tuple[List[BasicBlock], Dict[str, int]]:
    """
    Static recursive-descent disassembler + CFG basic-block analyzer.
    Discovers reachable code from 0x0100, interrupt vectors, and dynamic JP (HL) targets,
    performs dead-flag elimination, detects self-loops & VBlank spin waits, and selects the
    hottest basic blocks up to `max_blocks`.
    """
    seeds: List[Tuple[int, int]] = [
        (0, 0x0100),
        (0, 0x0040), (0, 0x0048), (0, 0x0050), (0, 0x0058), (0, 0x0060),
    ]
    if dynamic_leaders:
        for bk, pc in sorted(dynamic_leaders):
            if pc < 0x8000:
                seeds.append((0 if pc < 0x4000 else bk, pc))

    # Pass 1: Recursive descent to find all basic-block leader addresses
    visited_inst: Set[Tuple[int, int]] = set()
    leaders: Set[Tuple[int, int]] = set()
    work: List[Tuple[int, int]] = []

    def push_leader(bk: int, pc: int) -> None:
        if pc >= 0x8000:
            return
        ebk = 0 if pc < 0x4000 else bk
        if ebk >= info.rom_banks:
            return
        k = (ebk, pc)
        if k not in leaders:
            leaders.add(k)
            work.append(k)

    for bk, pc in seeds:
        push_leader(bk, pc)

    MAX_DISASM = 12000
    disasm_cnt = 0
    while work and disasm_cnt < MAX_DISASM:
        bk, pc = work.pop(0)
        cur = pc
        steps = 0
        while cur < 0x8000 and steps < 64 and disasm_cnt < MAX_DISASM:
            ebk = 0 if cur < 0x4000 else bk
            if (ebk, cur) in visited_inst:
                break
            visited_inst.add((ebk, cur))
            ins = decode_instr(rom, ebk, cur)
            disasm_cnt += 1
            steps += 1
            if ins.op in ILLEGAL_OPS:
                break
            ends, targets = instr_control_flow(ins)
            if ends:
                for tgt in targets:
                    if tgt < 0x8000:
                        tbk = 0 if tgt < 0x4000 else (bk if bk > 0 else (1 if info.rom_banks > 1 else 0))
                        push_leader(tbk, tgt)
                break
            cur = (cur + ins.length) & 0xFFFF
            if (0 if cur < 0x4000 else bk, cur) in leaders:
                break

    # Pass 2: Build clean non-overlapping basic blocks starting at each leader
    # (Also split long straight-line runs cleanly at max_block_instrs so continuations compile too!)
    blocks: Dict[int, BasicBlock] = {}
    queue = sorted(leaders)
    processed_leaders: Set[Tuple[int, int]] = set()
    while queue:
        bk, start_pc = queue.pop(0)
        ebk = 0 if start_pc < 0x4000 else bk
        if (ebk, start_pc) in processed_leaders:
            continue
        processed_leaders.add((ebk, start_pc))
        cur = start_pc
        instrs: List[Instr] = []
        valid = True
        hit_cap = False
        while cur < 0x8000 and len(instrs) < max_block_instrs:
            cbk = 0 if cur < 0x4000 else ebk
            if cbk != ebk and cur >= 0x4000:
                break
            ins = decode_instr(rom, cbk, cur)
            if ins.op in ILLEGAL_OPS:
                valid = False
                break
            instrs.append(ins)
            ends, targets = instr_control_flow(ins)
            cur = (cur + ins.length) & 0xFFFF
            if ends:
                break
            if (0 if cur < 0x4000 else ebk, cur) in leaders:
                break
        else:
            if cur < 0x8000:
                hit_cap = True
        if hit_cap:
            nbk = 0 if cur < 0x4000 else ebk
            if (nbk, cur) not in leaders:
                leaders.add((nbk, cur))
                queue.append((nbk, cur))
        if not valid or not instrs:
            continue

        # Check if last instruction branches back to start_pc (tight self-loop!)
        last = instrs[-1]
        is_self = False
        if last.op in (0x18, 0x20, 0x28, 0x30, 0x38):
            tgt = (last.addr + last.length + last.rel8) & 0xFFFF
            if tgt == start_pc and (len(instrs) <= 14):
                is_self = True
        elif last.op in (0xC2, 0xC3, 0xCA, 0xD2, 0xDA):
            if last.imm16 == start_pc and (len(instrs) <= 14):
                is_self = True

        key = (ebk << 16) | start_pc
        heat = len(instrs)
        if trace_hits:
            # PGO dynamic instruction coverage: weight by TOTAL traced instructions executed in this block!
            dyn_hits = sum(trace_hits.get((0 if ins.addr < 0x4000 else ebk, ins.addr), 0) for ins in instrs)
            heat = dyn_hits * 100 + len(instrs)
        if start_pc in (0x0100, 0x0040, 0x0048, 0x0050):
            heat += 500000
        if is_self:
            heat = heat * 2 + 2000

        bb = BasicBlock(
            key=key, bank=ebk, start_pc=start_pc, end_pc=cur,
            instrs=instrs, is_self_loop=is_self, heat=heat,
        )
        bb.is_vblank_wait = _detect_vblank_wait(bb)
        bb.is_stat_wait = _detect_stat_wait(bb)
        bb.is_irq_wait = _detect_irq_flag_wait(bb)
        if bb.is_vblank_wait or bb.is_stat_wait or bb.is_irq_wait:
            bb.heat += 1000000000
        bb.flags_eliminated = _run_dead_flag_elim(bb)
        blocks[key] = bb

    # Rank blocks by heat + instruction density and take top `max_blocks`
    ranked = sorted(blocks.values(), key=lambda b: (-b.heat, -len(b.instrs), b.key))
    selected = ranked[:max_blocks]
    selected.sort(key=lambda b: b.key)  # Sorted by key for O(log N) binary-search dispatch!

    stats = {
        "discovered_blocks": len(blocks),
        "compiled_blocks": len(selected),
        "compiled_instrs": sum(len(b.instrs) for b in selected),
        "self_loops": sum(1 for b in selected if b.is_self_loop),
        "vblank_waits": sum(1 for b in selected if b.is_vblank_wait),
        "dead_flags_elim": sum(b.flags_eliminated for b in selected),
    }
    return selected, stats
