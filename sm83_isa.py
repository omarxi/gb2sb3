"""
SM83 (Game Boy / Game Boy Color) Instruction Set Architecture, Header Parser,
Static Disassembler, Basic-Block CFG Builder, Dead-Flag Liveness Optimizer,
and VBlank Busy-Wait Loop Detector for gb2sb3 (Native Scratch 3.0 Recompiler).
"""
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Set, Tuple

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
class IRSeq:
    instrs: List[Instr]


@dataclass
class IRIf:
    br_instr: Instr
    taken_nodes: List[Any]
    fall_nodes: List[Any]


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
    vbl_cp_val: int = 0x90
    stat_mask: int = 2
    heat: int = 1
    flags_eliminated: int = 0
    ir_nodes: Optional[List[Any]] = None
    ir_tail: Optional[Instr] = None

    def all_instrs(self) -> List[Instr]:
        if self.ir_nodes is None:
            return self.instrs
        out: List[Instr] = []
        def walk(nodes: List[Any]) -> None:
            for nd in nodes:
                if isinstance(nd, IRSeq):
                    out.extend(nd.instrs)
                else:
                    walk(nd.taken_nodes)
                    walk(nd.fall_nodes)
                    out.append(nd.br_instr)
        walk(self.ir_nodes)
        if self.ir_tail is not None:
            out.append(self.ir_tail)
        return out


def _detect_vblank_wait(bb: BasicBlock) -> bool:
    """Detect classic DMG/GBC VBlank busy-wait loops so Scratch fast-forwards cycles cleanly!"""
    if not bb.is_self_loop or len(bb.instrs) > 6:
        return False
    allowed_ops = {0x00, 0xF0, 0xFA, 0xFE, 0x38, 0x20, 0xDA, 0xC2}
    if any(ins.op not in allowed_ops for ins in bb.instrs):
        return False
    ops = [ins.op for ins in bb.instrs]
    has_ly_read = False
    cp_val = 0
    for ins in bb.instrs:
        if (ins.op == 0xF0 and ins.imm8 == 0x44) or (ins.op == 0xFA and ins.imm16 == 0xFF44):
            has_ly_read = True
        if ins.op == 0xFE and ins.imm8 in (0x90, 0x91):
            cp_val = ins.imm8
    if has_ly_read and cp_val and ops[-1] in (0x38, 0x20, 0xDA, 0xC2):
        bb.vbl_cp_val = cp_val
        return True
    return False


def _detect_stat_wait(bb: BasicBlock) -> bool:
    """Detect STAT (0xFF41) HBlank / VRAM-safe busy-wait loops (LDH A,$41; AND 2/3; JR NZ)!"""
    if not bb.is_self_loop or len(bb.instrs) > 5:
        return False
    allowed_ops = {0x00, 0xF0, 0xFA, 0xE6, 0xCB, 0x20, 0xC2}
    if any(ins.op not in allowed_ops for ins in bb.instrs):
        return False
    has_stat_rd = False
    stat_mask = 0
    for ins in bb.instrs:
        if (ins.op == 0xF0 and ins.imm8 == 0x41) or (ins.op == 0xFA and ins.imm16 == 0xFF41):
            has_stat_rd = True
        if ins.op == 0xE6 and ins.imm8 in (0x02, 0x03):
            stat_mask = ins.imm8
        elif ins.op == 0xCB and ins.cb == 0x4F:
            stat_mask = 2
    if has_stat_rd and stat_mask and bb.instrs[-1].op in (0x20, 0xC2):
        bb.stat_mask = stat_mask
        return True
    return False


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
    safe_ops = {0x00, 0xF0, 0xFA, 0xA7, 0xB7, 0xFE, 0xE6, 0xCB}
    for ins in bb.instrs[:-1]:
        if ins.op not in safe_ops:
            return False
        if ins.op == 0xF0:
            if 0x80 <= ins.imm8 <= 0xFE:
                reads_ram = True
            else:
                return False
        elif ins.op == 0xFA:
            if (0xC000 <= ins.imm16 < 0xFE00) or (0xFF80 <= ins.imm16 <= 0xFFFE):
                reads_ram = True
            else:
                return False
        elif ins.op == 0xCB and ((ins.cb >> 6) != 1 or (ins.cb & 7) == 6):  # Only register BIT allowed, not (HL)/RES/SET/rotates!
            return False
    return reads_ram


def _peek_exit_liveness(rom: Optional[bytes], info: Optional[RomInfo], bank: int, pc: int) -> int:
    """Conservatively compute live-in flags along straight-line fallthrough after a conditional self-loop."""
    if rom is None or info is None or pc >= 0x8000:
        return FALL
    ex_read = 0
    ex_killed = 0
    cur = pc
    for _ in range(8):
        if cur >= 0x8000:
            return ex_read | (FALL & ~ex_killed)
        if bank == 0 and cur >= 0x4000:
            return ex_read | (FALL & ~ex_killed)
        ebk = 0 if cur < 0x4000 else bank
        if ebk >= info.rom_banks:
            return ex_read | (FALL & ~ex_killed)
        ins = decode_instr(rom, ebk, cur)
        if cur + ins.length > (0x4000 if ebk == 0 else 0x8000):
            return ex_read | (FALL & ~ex_killed)
        if ins.op in ILLEGAL_OPS:
            return ex_read | (FALL & ~ex_killed)
        ex_read |= ins.flags_read & (~ex_killed)
        ex_killed |= ins.flags_written
        if ex_killed == FALL:
            return ex_read
        ends, _ = instr_control_flow(ins)
        if ends:
            return ex_read | (FALL & ~ex_killed)
        cur = (cur + ins.length) & 0xFFFF
    return ex_read | (FALL & ~ex_killed)


def _run_dead_flag_elim(
    bb: BasicBlock,
    rom: Optional[bytes] = None,
    info: Optional[RomInfo] = None,
) -> int:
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
        last_op = bb.instrs[-1].op
        if last_op in (0x18, 0xC3):
            # Unconditional self-loop never exits via fallthrough
            live = header_read
        else:
            exit_live = _peek_exit_liveness(rom, info, bb.bank, bb.end_pc)
            live = header_read | exit_live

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
    max_block_instrs: int = 48,
    max_disasm: Optional[int] = None,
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
        dyn_norm = [
            (0 if pc < 0x4000 else bk, pc)
            for bk, pc in dynamic_leaders
            if pc < 0x8000
        ]
        if trace_hits:
            dyn_norm.sort(key=lambda k: (-trace_hits.get(k, 0), k))
        else:
            dyn_norm.sort()
        seeds.extend(dyn_norm)

    # Pass 1: Recursive descent to find all basic-block leader addresses
    visited_inst: Set[Tuple[int, int]] = set()
    leaders: Set[Tuple[int, int]] = set()
    work: deque[Tuple[int, int]] = deque()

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

    MAX_DISASM = (
        max_disasm
        if max_disasm is not None
        else max(12000, min(48000, 12000 + (info.rom_banks // 8) * 1500))
    )
    disasm_cnt = 0
    while work and disasm_cnt < MAX_DISASM:
        bk, pc = work.popleft()
        cur = pc
        steps = 0
        while cur < 0x8000 and steps < 96 and disasm_cnt < MAX_DISASM:
            if bk == 0 and cur >= 0x4000:
                if info.rom_banks > 1:
                    push_leader(1, cur)
                break
            ebk = 0 if cur < 0x4000 else bk
            if (ebk, cur) in visited_inst:
                break
            visited_inst.add((ebk, cur))
            ins = decode_instr(rom, ebk, cur)
            if cur + ins.length > (0x4000 if ebk == 0 else 0x8000):
                break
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

    # Pass 1b: Ensure hot PGO-traced banked PCs uncovered by Bank 0 BFS still get disassembled!
    if trace_hits and disasm_cnt < MAX_DISASM:
        hot_pcs = sorted(
            ((k, hits) for k, hits in trace_hits.items() if hits >= 2 and k[1] < 0x8000),
            key=lambda kv: (-kv[1], kv[0]),
        )
        for (hbk, hpc), _ in hot_pcs:
            if disasm_cnt >= MAX_DISASM:
                break
            ebk = 0 if hpc < 0x4000 else hbk
            if ebk >= info.rom_banks or (ebk, hpc) in visited_inst:
                continue
            push_leader(ebk, hpc)
            while work and disasm_cnt < MAX_DISASM:
                bk, pc = work.popleft()
                cur = pc
                steps = 0
                while cur < 0x8000 and steps < 96 and disasm_cnt < MAX_DISASM:
                    if bk == 0 and cur >= 0x4000:
                        if info.rom_banks > 1 and (1, cur) not in visited_inst:
                            push_leader(1, cur)
                        break
                    cbk = 0 if cur < 0x4000 else bk
                    if (cbk, cur) in visited_inst:
                        break
                    visited_inst.add((cbk, cur))
                    ins = decode_instr(rom, cbk, cur)
                    if cur + ins.length > (0x4000 if cbk == 0 else 0x8000):
                        break
                    disasm_cnt += 1
                    steps += 1
                    if ins.op in ILLEGAL_OPS:
                        break
                    ends, targets = instr_control_flow(ins)
                    if ends:
                        for tgt in targets:
                            if tgt < 0x8000:
                                tbk = 0 if tgt < 0x4000 else (bk if bk > 0 else (1 if info.rom_banks > 1 else 0))
                                if (tbk, tgt) not in visited_inst:
                                    push_leader(tbk, tgt)
                        break
                    cur = (cur + ins.length) & 0xFFFF
                    if (0 if cur < 0x4000 else bk, cur) in leaders:
                        break

    # Pass 2: Build clean non-overlapping basic blocks starting at each leader
    # (Also split long straight-line runs cleanly at max_block_instrs so continuations compile too!)
    blocks: Dict[int, BasicBlock] = {}
    queue: deque[Tuple[int, int]] = deque(sorted(leaders))
    processed_leaders: Set[Tuple[int, int]] = set()
    while queue:
        bk, start_pc = queue.popleft()
        ebk = 0 if start_pc < 0x4000 else bk
        if (ebk, start_pc) in processed_leaders:
            continue
        processed_leaders.add((ebk, start_pc))
        cur = start_pc
        instrs: List[Instr] = []
        valid = True
        hit_cap = False
        while cur < 0x8000 and len(instrs) < max_block_instrs:
            if ebk == 0 and cur >= 0x4000:
                break
            cbk = 0 if cur < 0x4000 else ebk
            ins = decode_instr(rom, cbk, cur)
            if cur + ins.length > (0x4000 if cbk == 0 else 0x8000):
                break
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
        if hit_cap and not (ebk == 0 and cur >= 0x4000):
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
            if tgt == start_pc and (len(instrs) <= 36):
                is_self = True
        elif last.op in (0xC2, 0xC3, 0xCA, 0xD2, 0xDA):
            if last.imm16 == start_pc and (len(instrs) <= 36):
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
        bb.flags_eliminated = _run_dead_flag_elim(bb, rom=rom, info=info)
        blocks[key] = bb

    # Pass 2.5: Fuse intra-bank forward if-else / if-skip diamonds & superblock loops!
    _FUSE_UNSAFE_OPS = {
        0x76, 0x10, 0xFB, 0xF3, 0xD9, 0xC9,
        0xC0, 0xC8, 0xD0, 0xD8, 0xCD, 0xC4, 0xCC, 0xD4, 0xDC,
        0xC7, 0xCF, 0xD7, 0xDF, 0xE7, 0xEF, 0xF7, 0xFF,
        0xE9, 0xE2, 0xF2, 0x08,
    }
    _FUSE_HW_IO = {0x02, 0x04, 0x05, 0x06, 0x07, 0x0F, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x4D, 0x55}

    def _same_region(pc: int, root_bank: int, root_low: bool) -> Optional[int]:
        if root_low:
            return pc if pc < 0x4000 else None
        return ((root_bank << 16) | pc) if 0x4000 <= pc < 0x8000 else None

    def _is_fuse_safe(b: BasicBlock, root_bank: int, root_low: bool) -> bool:
        if b.is_vblank_wait or b.is_stat_wait or b.is_irq_wait or b.is_self_loop or b.ir_nodes is not None:
            return False
        if (b.start_pc < 0x4000) != root_low:
            return False
        if not root_low and b.bank != root_bank:
            return False
        if b.end_pc > (0x4000 if root_low else 0x8000):
            return False
        for ins in b.instrs:
            if ins.op in _FUSE_UNSAFE_OPS:
                return False
            if ins.op in (0xE0, 0xF0) and (ins.imm8 in _FUSE_HW_IO or ins.imm8 == 0xFF):
                return False
            if ins.op in (0xEA, 0xFA) and (
                ins.imm16 < 0x8000
                or ins.imm16 == 0xFFFF
                or (0xFF00 <= ins.imm16 < 0xFF80 and (ins.imm16 - 0xFF00) in _FUSE_HW_IO)
            ):
                return False
        return True

    def _straight_arm_join(b: BasicBlock) -> Optional[int]:
        if not b.instrs or len(b.instrs) > 10:
            return None
        last = b.instrs[-1]
        if last.op == 0x18:
            return (last.addr + last.length + last.rel8) & 0xFFFF
        if last.op == 0xC3:
            return last.imm16
        ends, _ = instr_control_flow(last)
        if not ends:
            return b.end_pc
        return None

    # Build static predecessor sets so we only prune child blocks with no external callers
    protected_keys: Set[int] = {
        0x0100, 0x0040, 0x0048, 0x0050, 0x0058, 0x0060,
    }
    if dynamic_leaders:
        for bk, pc in dynamic_leaders:
            if pc < 0x8000:
                protected_keys.add(pc if pc < 0x4000 else ((bk << 16) | pc))

    preds: Dict[int, Set[int]] = {k: set() for k in blocks}
    for b in blocks.values():
        if not b.instrs:
            continue
        last = b.instrs[-1]
        ends, tgts = instr_control_flow(last)
        succs = tgts if ends else [b.end_pc]
        for spc in succs:
            if spc < 0x8000:
                skey = spc if spc < 0x4000 else ((b.bank << 16) | spc)
                if skey in preds:
                    preds[skey].add(b.key)

    consumed: Set[int] = set()
    fuse_order = sorted(blocks.values(), key=lambda b: (-b.heat, -len(b.instrs), b.key))
    for root in fuse_order:
        if root.key in consumed or not root.instrs:
            continue
        root_low = root.start_pc < 0x4000
        root_bank = 0 if root_low else root.bank
        if not _is_fuse_safe(root, root_bank, root_low):
            continue
        # Ensure instrs[0] is non-branching for clean EI 1-instruction delay handling
        first_ends, _ = instr_control_flow(root.instrs[0])
        if first_ends:
            continue

        cur = root
        nodes: List[Any] = []
        used_keys: Set[int] = {root.key}
        total_ins = 0
        diamonds = 0
        ir_tail: Optional[Instr] = None
        tail_end_pc = root.end_pc
        looped_to_root = False
        fused_any = False

        while True:
            last = cur.instrs[-1]
            ends, tgts = instr_control_flow(last)
            if not ends:
                nodes.append(IRSeq(cur.instrs))
                total_ins += len(cur.instrs)
                tail_end_pc = cur.end_pc
                nkey = _same_region(cur.end_pc, root_bank, root_low)
                if nkey is not None and nkey not in used_keys and nkey not in consumed:
                    nxt_bb = blocks.get(nkey)
                    if nxt_bb and _is_fuse_safe(nxt_bb, root_bank, root_low) and total_ins + len(nxt_bb.instrs) <= 36:
                        used_keys.add(nkey)
                        cur = nxt_bb
                        fused_any = True
                        continue
                break

            if last.op in (0x18, 0xC3):
                tgt = tgts[0]
                if tgt == root.start_pc and fused_any:
                    if cur.instrs[:-1]:
                        nodes.append(IRSeq(cur.instrs[:-1]))
                    ir_tail = last
                    tail_end_pc = cur.end_pc
                    looped_to_root = True
                    break
                nkey = _same_region(tgt, root_bank, root_low)
                if nkey is not None and nkey not in used_keys and nkey not in consumed:
                    nxt_bb = blocks.get(nkey)
                    if nxt_bb and _is_fuse_safe(nxt_bb, root_bank, root_low) and total_ins + len(cur.instrs) + len(nxt_bb.instrs) <= 36:
                        nodes.append(IRSeq(cur.instrs))
                        total_ins += len(cur.instrs)
                        used_keys.add(nkey)
                        cur = nxt_bb
                        fused_any = True
                        continue
                if cur.instrs[:-1]:
                    nodes.append(IRSeq(cur.instrs[:-1]))
                ir_tail = last
                tail_end_pc = cur.end_pc
                break

            if last.op in (0x20, 0x28, 0x30, 0x38, 0xC2, 0xCA, 0xD2, 0xDA):
                fall_pc, alt_pc = tgts[0], tgts[1]
                if alt_pc == root.start_pc and fused_any:
                    nodes.append(IRSeq(cur.instrs[:-1]))
                    ir_tail = last
                    tail_end_pc = cur.end_pc
                    looped_to_root = True
                    break

                # Attempt to fuse a 1-arm or 2-arm diamond (or 2-level guard skip) within same bank!
                if diamonds < 4:
                    fkey = _same_region(fall_pc, root_bank, root_low)
                    akey = _same_region(alt_pc, root_bank, root_low)
                    fbb = blocks.get(fkey) if (fkey is not None and fkey not in used_keys and fkey not in consumed) else None
                    abb = blocks.get(akey) if (akey is not None and akey not in used_keys and akey not in consumed) else None
                    f_safe = fbb is not None and _is_fuse_safe(fbb, root_bank, root_low)
                    a_safe = abb is not None and _is_fuse_safe(abb, root_bank, root_low)
                    f_join = _straight_arm_join(fbb) if f_safe else None
                    a_join = _straight_arm_join(abb) if a_safe else None

                    matched = False
                    join_pc = None
                    taken_nodes: List[Any] = []
                    fall_nodes: List[Any] = []
                    arm_keys: List[int] = []
                    arm_ins = 0

                    if f_safe and f_join == alt_pc:
                        # 1-arm skip: fall runs fbb -> alt_pc; taken jumps directly to alt_pc
                        join_pc = alt_pc
                        fall_nodes = [IRSeq(fbb.instrs)]
                        arm_keys = [fbb.key]
                        arm_ins = len(fbb.instrs)
                        matched = True
                    elif a_safe and a_join == fall_pc:
                        # 1-arm taken: taken runs abb -> fall_pc; fall runs directly at fall_pc
                        join_pc = fall_pc
                        taken_nodes = [IRSeq(abb.instrs)]
                        arm_keys = [abb.key]
                        arm_ins = len(abb.instrs)
                        matched = True
                    elif f_safe and a_safe and f_join is not None and f_join == a_join and f_join != cur.start_pc:
                        # 2-arm diamond: both arms converge at join_pc
                        join_pc = f_join
                        taken_nodes = [IRSeq(abb.instrs)]
                        fall_nodes = [IRSeq(fbb.instrs)]
                        arm_keys = [fbb.key, abb.key]
                        arm_ins = len(fbb.instrs) + len(abb.instrs)
                        matched = True
                    elif f_safe and fbb.instrs[-1].op in (0x20, 0x28, 0x30, 0x38, 0xC2, 0xCA, 0xD2, 0xDA) and len(fbb.instrs) <= 8:
                        # 2-level guard skip: fbb also jumps to alt_pc, and fbb's fallthrough reaches alt_pc!
                        _, f_tgts = instr_control_flow(fbb.instrs[-1])
                        if f_tgts[1] == alt_pc:
                            f2key = _same_region(f_tgts[0], root_bank, root_low)
                            f2bb = blocks.get(f2key) if (f2key is not None and f2key not in used_keys and f2key not in consumed and f2key != fbb.key) else None
                            if f2bb and _is_fuse_safe(f2bb, root_bank, root_low) and _straight_arm_join(f2bb) == alt_pc:
                                join_pc = alt_pc
                                fall_nodes = [
                                    IRSeq(fbb.instrs[:-1]),
                                    IRIf(fbb.instrs[-1], [], [IRSeq(f2bb.instrs)]),
                                ]
                                arm_keys = [fbb.key, f2bb.key]
                                arm_ins = len(fbb.instrs) + len(f2bb.instrs)
                                matched = True

                    if matched and total_ins + len(cur.instrs) + arm_ins <= 36:
                        jkey = _same_region(join_pc, root_bank, root_low)
                        jbb = blocks.get(jkey) if (jkey is not None and jkey not in used_keys and jkey not in consumed and jkey not in arm_keys) else None
                        if cur.instrs[:-1]:
                            nodes.append(IRSeq(cur.instrs[:-1]))
                        nodes.append(IRIf(last, taken_nodes, fall_nodes))
                        total_ins += len(cur.instrs) + arm_ins
                        diamonds += 1
                        used_keys.update(arm_keys)
                        fused_any = True
                        if jbb and _is_fuse_safe(jbb, root_bank, root_low) and total_ins + len(jbb.instrs) <= 36:
                            used_keys.add(jbb.key)
                            cur = jbb
                            continue
                        tail_end_pc = join_pc
                        break

                nodes.append(IRSeq(cur.instrs[:-1]))
                ir_tail = last
                tail_end_pc = cur.end_pc
                break
            break

        if fused_any:
            def _clone_nodes(nds: List[Any]) -> List[Any]:
                out: List[Any] = []
                for nd in nds:
                    if isinstance(nd, IRSeq):
                        out.append(IRSeq([replace(ins) for ins in nd.instrs]))
                    else:
                        out.append(IRIf(replace(nd.br_instr), _clone_nodes(nd.taken_nodes), _clone_nodes(nd.fall_nodes)))
                return out

            def _relive_nodes(nds: List[Any], live_out: int) -> Tuple[int, int]:
                live = live_out
                elim = 0
                for nd in reversed(nds):
                    if isinstance(nd, IRSeq):
                        for ins in reversed(nd.instrs):
                            ins.live_flags_after = live
                            dead_here = ins.flags_written & (~live)
                            if dead_here:
                                elim += bin(dead_here).count("1")
                            live = (live & (~ins.flags_written)) | ins.flags_read
                    else:
                        lt, et = _relive_nodes(nd.taken_nodes, live)
                        lf, ef = _relive_nodes(nd.fall_nodes, live)
                        elim += et + ef
                        br_live = lt | lf
                        nd.br_instr.live_flags_after = br_live
                        dead_here = nd.br_instr.flags_written & (~br_live)
                        if dead_here:
                            elim += bin(dead_here).count("1")
                        live = (br_live & (~nd.br_instr.flags_written)) | nd.br_instr.flags_read
                return live, elim

            nodes = _clone_nodes(nodes)
            if ir_tail is not None:
                ir_tail = replace(ir_tail)

            if looped_to_root:
                fall_live = 0 if (ir_tail is not None and ir_tail.op in (0x18, 0xC3)) else _peek_exit_liveness(rom, info, root.bank, tail_end_pc)
                loop_live = fall_live
                elim = 0
                for _ in range(5):
                    tail_in = ((loop_live & (~ir_tail.flags_written)) | ir_tail.flags_read) if ir_tail is not None else loop_live
                    in_live, elim = _relive_nodes(nodes, tail_in)
                    nxt_live = in_live | fall_live
                    if nxt_live == loop_live:
                        break
                    loop_live = nxt_live
                if ir_tail is not None:
                    ir_tail.live_flags_after = loop_live
                    dead_t = ir_tail.flags_written & (~loop_live)
                    if dead_t:
                        elim += bin(dead_t).count("1")
                root.flags_eliminated = elim
            else:
                tail_out = FALL
                if ir_tail is not None:
                    ir_tail.live_flags_after = tail_out
                    elim_t = bin(ir_tail.flags_written & (~tail_out)).count("1")
                    tail_in = (tail_out & (~ir_tail.flags_written)) | ir_tail.flags_read
                else:
                    elim_t = 0
                    tail_in = tail_out
                _, elim_n = _relive_nodes(nodes, tail_in)
                root.flags_eliminated = elim_n + elim_t

            root.ir_nodes = nodes
            root.ir_tail = ir_tail
            root.end_pc = tail_end_pc
            if looped_to_root:
                root.is_self_loop = True
                root.heat = root.heat * 2 + 2000
            for ck in used_keys:
                if ck == root.key:
                    continue
                if ck not in protected_keys and preds.get(ck, set()).issubset(used_keys):
                    consumed.add(ck)

    if consumed:
        for ck in consumed:
            blocks.pop(ck, None)

    # Rank blocks by heat + instruction density and take top `max_blocks`
    ranked = sorted(blocks.values(), key=lambda b: (-b.heat, -len(b.all_instrs()), b.key))
    selected = ranked[:max_blocks]
    selected.sort(key=lambda b: b.key)  # Sorted by key for O(log N) binary-search dispatch!

    stats = {
        "discovered_blocks": len(blocks),
        "compiled_blocks": len(selected),
        "compiled_instrs": sum(len(b.all_instrs()) for b in selected),
        "self_loops": sum(1 for b in selected if b.is_self_loop),
        "vblank_waits": sum(1 for b in selected if b.is_vblank_wait),
        "dead_flags_elim": sum(b.flags_eliminated for b in selected),
    }
    return selected, stats
