"""
Clean-room Python reference Game Boy / Game Boy Color (SM83 + MBC0/1/3/5 + DMG/CGB PPU)
emulator used by gb2sb3 for:
  1. Optional Profile-Guided Recompilation (--trace-frames): discovers dynamic jump targets
     and captures runtime-decompressed VRAM 2bpp tiles so they bake into 1-stamp Scratch costumes!
  2. Differential verification of our Scratch 3.0 static recompiler output.
"""
from typing import Dict, List, Optional, Set, Tuple
from sm83_isa import parse_rom_header, RomInfo

DMG_PALETTE = [
    (224, 248, 208),  # Shade 0 (Lightest classic DMG olive-cream)
    (136, 192, 112),  # Shade 1
    (52, 104, 86),    # Shade 2
    (8, 24, 32),      # Shade 3 (Darkest)
]


class SM83ReferenceEmu:
    def __init__(self, rom: bytes):
        self.rom = rom
        self.info: RomInfo = parse_rom_header(rom)
        self.is_cgb = self.info.is_cgb

        # Registers (exact Pan Docs post-boot-ROM DMG/CGB state!)
        self.a = 0x11 if self.is_cgb else 0x01
        self.f = 0x80 if self.is_cgb else 0xB0
        self.b = 0x00
        self.c = 0x00 if self.is_cgb else 0x13
        self.d = 0xFF if self.is_cgb else 0x00
        self.e = 0x56 if self.is_cgb else 0xD8
        self.h = 0x00 if self.is_cgb else 0x01
        self.l = 0x0D if self.is_cgb else 0x4D
        self.sp = 0xFFFE
        self.pc = 0x0100

        self.ime = False
        self.ime_delay = 0
        self.halted = False

        # Memory banks
        self.vram = bytearray(0x4000 if self.is_cgb else 0x2000)  # 2 banks for CGB
        self.vram_bank = 0
        self.wram = bytearray(0x8000 if self.is_cgb else 0x2000)  # 8 banks for CGB
        self.wram_bank = 1
        self.sram = bytearray(max(0x2000, self.info.ram_bytes))
        self.oam = bytearray(160)
        self.hram = bytearray(127)
        self.io = bytearray(128)
        self.ie = 0x00

        # Default IO registers (exact post-boot state — HDMA5=0xFF IDLE is critical on GBC!)
        self.io[0x02] = 0x7F if self.is_cgb else 0x7E  # SC (Serial)
        self.io[0x26] = 0xF1  # NR52 (APU enabled)
        self.io[0x40] = 0x91  # LCDC
        self.io[0x41] = 0x80  # STAT
        self.io[0x47] = 0xFC  # BGP
        self.io[0x48] = 0xFF  # OBP0
        self.io[0x49] = 0xFF  # OBP1
        self.io[0x55] = 0xFF  # HDMA5 (bit 7 = 1: NO active HDMA!)
        self.io[0x56] = 0x02  # RP (IR: no light received)

        # CGB Palette RAM (64 bytes BG, 64 bytes OBJ)
        self.bg_cram = bytearray(64)
        self.obj_cram = bytearray(64)
        for i in range(0, 64, 2):
            self.bg_cram[i] = 0xFF; self.bg_cram[i + 1] = 0x7F
            self.obj_cram[i] = 0xFF; self.obj_cram[i + 1] = 0x7F
        self.bcps = 0
        self.ocps = 0

        # MBC state
        self.rom_bank = 1
        self.ram_bank = 0
        self.ram_enable = False
        self.mbc1_mode = 0

        # Joypad (active-low: 0 = pressed)
        self.joy_dpad = 0x0F   # bit0:R, bit1:L, bit2:U, bit3:D
        self.joy_btn = 0x0F    # bit0:A, bit1:B, bit2:Sel, bit3:Start

        # Timing
        self.div_cnt = 0
        self.tima_cnt = 0
        self.ly_cnt = 0
        self.total_cycles = 0

        # Profiling traces
        self.trace_enabled = False
        self.trace_frame_idx = 0
        self.pc_hits: Dict[Tuple[int, int], int] = {}
        self.dynamic_leaders: Set[Tuple[int, int]] = set()
        self.seen_tiles: Set[bytes] = set()
        self.seen_tile_hits: Dict[bytes, int] = {}

    # ---- Flag helpers ----
    @property
    def fz(self) -> int: return (self.f >> 7) & 1
    @property
    def fn(self) -> int: return (self.f >> 6) & 1
    @property
    def fh(self) -> int: return (self.f >> 5) & 1
    @property
    def fc(self) -> int: return (self.f >> 4) & 1

    def set_flags(self, z: int, n: int, h: int, c: int) -> None:
        self.f = ((z & 1) << 7) | ((n & 1) << 6) | ((h & 1) << 5) | ((c & 1) << 4)

    # ---- Memory Map (MMU + MBC0/1/3/5 + CGB) ----
    def read8(self, addr: int) -> int:
        addr &= 0xFFFF
        if addr < 0x4000:
            return self.rom[addr] if addr < len(self.rom) else 0xFF
        if addr < 0x8000:
            bk = self.rom_bank % self.info.rom_banks
            off = bk * 0x4000 + (addr - 0x4000)
            return self.rom[off] if off < len(self.rom) else 0xFF
        if addr < 0xA000:
            return self.vram[self.vram_bank * 0x2000 + (addr - 0x8000)]
        if addr < 0xC000:
            if not self.ram_enable:
                return 0xFF
            off = (self.ram_bank * 0x2000 + (addr - 0xA000)) % len(self.sram)
            return self.sram[off]
        if addr < 0xD000:
            return self.wram[addr - 0xC000]
        if addr < 0xE000:
            bk = self.wram_bank if self.is_cgb else 1
            return self.wram[bk * 0x1000 + (addr - 0xD000)]
        if addr < 0xFE00:
            return self.read8(addr - 0x2000)
        if addr < 0xFEA0:
            return self.oam[addr - 0xFE00]
        if addr < 0xFF00:
            return 0x00
        if addr < 0xFF80:
            reg = addr - 0xFF00
            if reg == 0x00:  # JOYP
                sel = self.io[0x00]
                res = (sel & 0x30) | 0xC0 | 0x0F
                if not (sel & 0x10):
                    res &= 0xF0 | self.joy_dpad
                if not (sel & 0x20):
                    res &= 0xF0 | self.joy_btn
                return res
            if reg == 0x0F:
                return 0xE0 | (self.io[0x0F] & 0x1F)
            if reg == 0x41:
                return 0x80 | self.io[0x41]
            if reg == 0x4D and self.is_cgb:
                return 0x7E | (self.io[0x4D] & 0x81)
            if reg == 0x4F and self.is_cgb:
                return 0xFE | self.vram_bank
            if reg == 0x68 and self.is_cgb:
                return self.bcps
            if reg == 0x69 and self.is_cgb:
                return self.bg_cram[self.bcps & 0x3F]
            if reg == 0x6A and self.is_cgb:
                return self.ocps
            if reg == 0x6B and self.is_cgb:
                return self.obj_cram[self.ocps & 0x3F]
            if reg == 0x70 and self.is_cgb:
                return 0xF8 | self.wram_bank
            return self.io[reg]
        if addr < 0xFFFF:
            return self.hram[addr - 0xFF80]
        return self.ie

    def write8(self, addr: int, val: int) -> None:
        addr &= 0xFFFF
        val &= 0xFF
        if addr < 0x8000:
            mbc = self.info.mbc
            if mbc == "MBC1":
                if addr < 0x2000:
                    self.ram_enable = (val & 0x0F) == 0x0A
                elif addr < 0x4000:
                    lo = val & 0x1F
                    if lo == 0:
                        lo = 1
                    self.rom_bank = (self.rom_bank & 0x60) | lo
                elif addr < 0x6000:
                    if self.mbc1_mode == 0:
                        self.rom_bank = (self.rom_bank & 0x1F) | ((val & 3) << 5)
                    else:
                        self.ram_bank = val & 3
                else:
                    self.mbc1_mode = val & 1
            elif mbc == "MBC3":
                if addr < 0x2000:
                    self.ram_enable = (val & 0x0F) == 0x0A
                elif addr < 0x4000:
                    bk = val & 0x7F
                    self.rom_bank = 1 if bk == 0 else bk
                elif addr < 0x6000:
                    if val <= 3:
                        self.ram_bank = val
            elif mbc == "MBC5":
                if addr < 0x2000:
                    self.ram_enable = (val & 0x0F) == 0x0A
                elif addr < 0x3000:
                    self.rom_bank = (self.rom_bank & 0x100) | val
                elif addr < 0x4000:
                    self.rom_bank = (self.rom_bank & 0xFF) | ((val & 1) << 8)
                elif addr < 0x6000:
                    self.ram_bank = val & 0x0F
            return
        if addr < 0xA000:
            self.vram[self.vram_bank * 0x2000 + (addr - 0x8000)] = val
            return
        if addr < 0xC000:
            if self.ram_enable:
                off = (self.ram_bank * 0x2000 + (addr - 0xA000)) % len(self.sram)
                self.sram[off] = val
            return
        if addr < 0xD000:
            self.wram[addr - 0xC000] = val
            return
        if addr < 0xE000:
            bk = self.wram_bank if self.is_cgb else 1
            self.wram[bk * 0x1000 + (addr - 0xD000)] = val
            return
        if addr < 0xFE00:
            self.write8(addr - 0x2000, val)
            return
        if addr < 0xFEA0:
            self.oam[addr - 0xFE00] = val
            return
        if addr < 0xFF00:
            return
        if addr < 0xFF80:
            reg = addr - 0xFF00
            if reg == 0x02:  # SC (Serial Control): complete internal-clock link transfer cleanly!
                if (val & 0x81) == 0x81:
                    self.io[0x01] = 0xFF
                    self.io[0x02] = val & 0x7F
                    self.io[0x0F] |= 0x08
                else:
                    self.io[0x02] = val
                return
            if reg == 0x04:  # DIV reset
                self.io[0x04] = 0
                self.div_cnt = 0
                return
            if reg == 0x40:  # LCDC: turning LCD off resets LY=0 & STAT mode=0!
                self.io[0x40] = val
                if not (val & 0x80):
                    self.io[0x44] = 0
                    self.ly_cnt = 0
                    self.io[0x41] &= 0xFC
                return
            if reg == 0x41:  # STAT: bits 0..2 are hardware read-only!
                self.io[0x41] = (val & 0x78) | (self.io[0x41] & 0x07) | 0x80
                return
            if reg == 0x45:  # LYC: immediately update STAT coincidence bit 2 & LYC IRQ!
                self.io[0x45] = val
                if self.io[0x40] & 0x80:
                    if self.io[0x44] == val:
                        self.io[0x41] |= 0x04
                        if self.io[0x41] & 0x40:
                            self.io[0x0F] |= 0x02
                    else:
                        self.io[0x41] &= ~0x04
                return
            if reg == 0x46:  # OAM DMA
                src = val << 8
                for i in range(160):
                    self.oam[i] = self.read8(src + i)
                self.io[0x46] = val
                return
            if reg == 0x4D and self.is_cgb:  # KEY1 double-speed arm bit
                self.io[0x4D] = (self.io[0x4D] & 0x80) | (val & 0x01)
                return
            if reg == 0x4F and self.is_cgb:
                self.vram_bank = val & 1
                return
            if reg == 0x55 and self.is_cgb:  # CGB HDMA / GDMA copy + auto-advance HDMA1..4!
                src = ((self.io[0x51] << 8) | self.io[0x52]) & 0xFFF0
                dst = (((self.io[0x53] << 8) | self.io[0x54]) & 0x1FF0) | 0x8000
                length = ((val & 0x7F) + 1) * 16
                vbase = self.vram_bank * 0x2000
                for i in range(length):
                    self.vram[vbase + ((dst + i) & 0x1FFF)] = self.read8((src + i) & 0xFFFF)
                nsrc = (src + length) & 0xFFFF
                ndst = (dst + length) & 0x1FFF
                self.io[0x51], self.io[0x52] = (nsrc >> 8) & 0xFF, nsrc & 0xF0
                self.io[0x53], self.io[0x54] = (ndst >> 8) & 0x1F, ndst & 0xF0
                self.io[0x55] = 0xFF
                return
            if reg == 0x68 and self.is_cgb:
                self.bcps = val
                return
            if reg == 0x69 and self.is_cgb:
                self.bg_cram[self.bcps & 0x3F] = val
                if self.bcps & 0x80:
                    self.bcps = (self.bcps & 0x80) | ((self.bcps + 1) & 0x3F)
                return
            if reg == 0x6A and self.is_cgb:
                self.ocps = val
                return
            if reg == 0x6B and self.is_cgb:
                self.obj_cram[self.ocps & 0x3F] = val
                if self.ocps & 0x80:
                    self.ocps = (self.ocps & 0x80) | ((self.ocps + 1) & 0x3F)
                return
            if reg == 0x70 and self.is_cgb:
                b = val & 7
                self.wram_bank = 1 if b == 0 else b
                return
            self.io[reg] = val
            return
        if addr < 0xFFFF:
            self.hram[addr - 0xFF80] = val
            return
        self.ie = val

    def read16(self, addr: int) -> int:
        return self.read8(addr) | (self.read8((addr + 1) & 0xFFFF) << 8)

    def write16(self, addr: int, val: int) -> None:
        self.write8(addr, val & 0xFF)
        self.write8((addr + 1) & 0xFFFF, (val >> 8) & 0xFF)

    def push16(self, val: int) -> None:
        self.sp = (self.sp - 2) & 0xFFFF
        self.write16(self.sp, val)

    def pop16(self) -> int:
        val = self.read16(self.sp)
        self.sp = (self.sp + 2) & 0xFFFF
        return val

    def get_r8(self, idx: int) -> int:
        if idx == 0: return self.b
        if idx == 1: return self.c
        if idx == 2: return self.d
        if idx == 3: return self.e
        if idx == 4: return self.h
        if idx == 5: return self.l
        if idx == 6: return self.read8((self.h << 8) | self.l)
        return self.a

    def set_r8(self, idx: int, val: int) -> None:
        val &= 0xFF
        if idx == 0: self.b = val
        elif idx == 1: self.c = val
        elif idx == 2: self.d = val
        elif idx == 3: self.e = val
        elif idx == 4: self.h = val
        elif idx == 5: self.l = val
        elif idx == 6: self.write8((self.h << 8) | self.l, val)
        else: self.a = val

    def get_r16(self, idx: int) -> int:
        if idx == 0: return (self.b << 8) | self.c
        if idx == 1: return (self.d << 8) | self.e
        if idx == 2: return (self.h << 8) | self.l
        return self.sp

    def set_r16(self, idx: int, val: int) -> None:
        val &= 0xFFFF
        if idx == 0: self.b, self.c = val >> 8, val & 0xFF
        elif idx == 1: self.d, self.e = val >> 8, val & 0xFF
        elif idx == 2: self.h, self.l = val >> 8, val & 0xFF
        else: self.sp = val

    def check_cc(self, cc: int) -> bool:
        if cc == 0: return self.fz == 0
        if cc == 1: return self.fz == 1
        if cc == 2: return self.fc == 0
        return self.fc == 1

    # ---- ALU ----
    def _alu(self, grp: int, v: int) -> None:
        a = self.a
        if grp == 0:  # ADD
            r = a + v
            self.a = r & 0xFF
            self.set_flags(self.a == 0, 0, ((a & 0xF) + (v & 0xF)) > 0xF, r > 0xFF)
        elif grp == 1:  # ADC
            c = self.fc
            r = a + v + c
            self.a = r & 0xFF
            self.set_flags(self.a == 0, 0, ((a & 0xF) + (v & 0xF) + c) > 0xF, r > 0xFF)
        elif grp == 2:  # SUB
            r = a - v
            self.a = r & 0xFF
            self.set_flags(self.a == 0, 1, (a & 0xF) < (v & 0xF), r < 0)
        elif grp == 3:  # SBC
            c = self.fc
            r = a - v - c
            self.a = r & 0xFF
            self.set_flags(self.a == 0, 1, (a & 0xF) < ((v & 0xF) + c), r < 0)
        elif grp == 4:  # AND
            self.a = a & v
            self.set_flags(self.a == 0, 0, 1, 0)
        elif grp == 5:  # XOR
            self.a = a ^ v
            self.set_flags(self.a == 0, 0, 0, 0)
        elif grp == 6:  # OR
            self.a = a | v
            self.set_flags(self.a == 0, 0, 0, 0)
        else:  # CP
            r = a - v
            self.set_flags((r & 0xFF) == 0, 1, (a & 0xF) < (v & 0xF), r < 0)

    def _exec_cb(self, cb: int) -> int:
        r = cb & 7
        v = self.get_r8(r)
        grp = cb >> 6
        b = (cb >> 3) & 7
        if grp == 0:
            if b == 0:  # RLC
                c = v >> 7; v = ((v << 1) | c) & 0xFF
            elif b == 1:  # RRC
                c = v & 1; v = ((v >> 1) | (c << 7)) & 0xFF
            elif b == 2:  # RL
                c = v >> 7; v = ((v << 1) | self.fc) & 0xFF
            elif b == 3:  # RR
                c = v & 1; v = ((v >> 1) | (self.fc << 7)) & 0xFF
            elif b == 4:  # SLA
                c = v >> 7; v = (v << 1) & 0xFF
            elif b == 5:  # SRA
                c = v & 1; v = (v >> 1) | (v & 0x80)
            elif b == 6:  # SWAP
                c = 0; v = ((v & 0x0F) << 4) | (v >> 4)
            else:  # SRL
                c = v & 1; v = v >> 1
            self.set_r8(r, v)
            self.set_flags(v == 0, 0, 0, c)
            return 16 if r == 6 else 8
        elif grp == 1:  # BIT
            self.set_flags((v & (1 << b)) == 0, 0, 1, self.fc)
            return 12 if r == 6 else 8
        elif grp == 2:  # RES
            self.set_r8(r, v & ~(1 << b))
            return 16 if r == 6 else 8
        else:  # SET
            self.set_r8(r, v | (1 << b))
            return 16 if r == 6 else 8

    # ---- Step 1 SM83 Instruction ----
    def step(self) -> int:
        # Handle interrupts
        pending = self.ie & self.io[0x0F] & 0x1F
        if pending:
            self.halted = False
            if self.ime:
                for bit in range(5):
                    if pending & (1 << bit):
                        self.ime = False
                        self.io[0x0F] &= ~(1 << bit)
                        self.push16(self.pc)
                        self.pc = 0x0040 + bit * 8
                        self._tick_hw(20)
                        return 20

        if self.ime_delay:
            self.ime_delay -= 1
            if self.ime_delay == 0:
                self.ime = True

        if self.halted:
            # Cycle-exact HALT fast-forward to next PPU mode/scanline or TIMA overflow (10x faster tracing!)
            dt = 456
            if self.io[0x40] & 0x80:
                ly = self.io[0x44]
                if ly < 144 and (self.io[0x41] & 0x38):
                    if self.ly_cnt < 80:
                        dt = 80 - self.ly_cnt
                    elif self.ly_cnt < 252:
                        dt = 252 - self.ly_cnt
                    else:
                        dt = 456 - self.ly_cnt
                else:
                    dt = 456 - self.ly_cnt
            tac = self.io[0x07]
            if (tac & 0x04) and (self.ie & 0x04):
                per = (1024, 16, 64, 256)[tac & 3]
                t_dt = (256 - self.io[0x05]) * per - self.tima_cnt
                if t_dt < dt:
                    dt = t_dt
            if dt < 4:
                dt = 4
            self._tick_hw(dt)
            return dt

        if self.trace_enabled and self.pc < 0x8000:
            ebk = 0 if self.pc < 0x4000 else (self.rom_bank % self.info.rom_banks)
            k = (ebk, self.pc)
            self.pc_hits[k] = self.pc_hits.get(k, 0) + 1

        op = self.read8(self.pc)
        self.pc = (self.pc + 1) & 0xFFFF
        cyc = 4

        if op == 0x00:
            cyc = 4
        elif op == 0x10:  # STOP (toggles CGB KEY1 double-speed bit 7 if armed!)
            self.pc = (self.pc + 1) & 0xFFFF
            if self.is_cgb and (self.io[0x4D] & 0x01):
                self.io[0x4D] = (self.io[0x4D] ^ 0x80) & 0x80
            cyc = 4
        elif op == 0x76:  # HALT
            self.halted = True; cyc = 4
        elif op == 0xCB:
            cb = self.read8(self.pc); self.pc = (self.pc + 1) & 0xFFFF
            cyc = self._exec_cb(cb)
        elif (op & 0xC0) == 0x40:  # LD r, r'
            dst, src = (op >> 3) & 7, op & 7
            self.set_r8(dst, self.get_r8(src))
            cyc = 8 if (dst == 6 or src == 6) else 4
        elif (op & 0xC0) == 0x80:  # ALU A, r
            src = op & 7
            self._alu((op >> 3) & 7, self.get_r8(src))
            cyc = 8 if src == 6 else 4
        elif (op & 0xCF) == 0x01:  # LD rr, d16
            v = self.read16(self.pc); self.pc = (self.pc + 2) & 0xFFFF
            self.set_r16(op >> 4, v); cyc = 12
        elif (op & 0xCF) == 0x03:  # INC rr
            r = op >> 4; self.set_r16(r, self.get_r16(r) + 1); cyc = 8
        elif (op & 0xCF) == 0x0B:  # DEC rr
            r = op >> 4; self.set_r16(r, self.get_r16(r) - 1); cyc = 8
        elif (op & 0xCF) == 0x09:  # ADD HL, rr
            hl = (self.h << 8) | self.l
            v = self.get_r16(op >> 4)
            r = hl + v
            self.h, self.l = (r >> 8) & 0xFF, r & 0xFF
            self.set_flags(self.fz, 0, ((hl & 0xFFF) + (v & 0xFFF)) > 0xFFF, r > 0xFFFF)
            cyc = 8
        elif (op & 0xC7) == 0x04:  # INC r8
            r = (op >> 3) & 7
            v = self.get_r8(r); res = (v + 1) & 0xFF
            self.set_r8(r, res)
            self.set_flags(res == 0, 0, (v & 0xF) == 0xF, self.fc)
            cyc = 12 if r == 6 else 4
        elif (op & 0xC7) == 0x05:  # DEC r8
            r = (op >> 3) & 7
            v = self.get_r8(r); res = (v - 1) & 0xFF
            self.set_r8(r, res)
            self.set_flags(res == 0, 1, (v & 0xF) == 0, self.fc)
            cyc = 12 if r == 6 else 4
        elif (op & 0xC7) == 0x06:  # LD r8, d8
            r = (op >> 3) & 7
            v = self.read8(self.pc); self.pc = (self.pc + 1) & 0xFFFF
            self.set_r8(r, v)
            cyc = 12 if r == 6 else 8
        elif op == 0x02: self.write8((self.b << 8) | self.c, self.a); cyc = 8
        elif op == 0x12: self.write8((self.d << 8) | self.e, self.a); cyc = 8
        elif op == 0x22:
            hl = (self.h << 8) | self.l; self.write8(hl, self.a)
            hl = (hl + 1) & 0xFFFF; self.h, self.l = hl >> 8, hl & 0xFF; cyc = 8
        elif op == 0x32:
            hl = (self.h << 8) | self.l; self.write8(hl, self.a)
            hl = (hl - 1) & 0xFFFF; self.h, self.l = hl >> 8, hl & 0xFF; cyc = 8
        elif op == 0x0A: self.a = self.read8((self.b << 8) | self.c); cyc = 8
        elif op == 0x1A: self.a = self.read8((self.d << 8) | self.e); cyc = 8
        elif op == 0x2A:
            hl = (self.h << 8) | self.l; self.a = self.read8(hl)
            hl = (hl + 1) & 0xFFFF; self.h, self.l = hl >> 8, hl & 0xFF; cyc = 8
        elif op == 0x3A:
            hl = (self.h << 8) | self.l; self.a = self.read8(hl)
            hl = (hl - 1) & 0xFFFF; self.h, self.l = hl >> 8, hl & 0xFF; cyc = 8
        elif op == 0x08:  # LD (a16), SP
            ad = self.read16(self.pc); self.pc = (self.pc + 2) & 0xFFFF
            self.write16(ad, self.sp); cyc = 20
        elif op == 0x07:  # RLCA
            c = self.a >> 7; self.a = ((self.a << 1) | c) & 0xFF; self.set_flags(0, 0, 0, c)
        elif op == 0x0F:  # RRCA
            c = self.a & 1; self.a = ((self.a >> 1) | (c << 7)) & 0xFF; self.set_flags(0, 0, 0, c)
        elif op == 0x17:  # RLA
            c = self.a >> 7; self.a = ((self.a << 1) | self.fc) & 0xFF; self.set_flags(0, 0, 0, c)
        elif op == 0x1F:  # RRA
            c = self.a & 1; self.a = ((self.a >> 1) | (self.fc << 7)) & 0xFF; self.set_flags(0, 0, 0, c)
        elif op == 0x18:  # JR r8
            r8 = self.read8(self.pc); self.pc = (self.pc + 1) & 0xFFFF
            if r8 >= 128: r8 -= 256
            self.pc = (self.pc + r8) & 0xFFFF; cyc = 12
            if self.trace_enabled and r8 < 0 and 0x4000 <= self.pc < 0x8000:
                self.dynamic_leaders.add((self.rom_bank % self.info.rom_banks, self.pc))
        elif op in (0x20, 0x28, 0x30, 0x38):  # JR cc, r8
            r8 = self.read8(self.pc); self.pc = (self.pc + 1) & 0xFFFF
            if r8 >= 128: r8 -= 256
            if self.check_cc((op >> 3) & 3):
                self.pc = (self.pc + r8) & 0xFFFF; cyc = 12
                if self.trace_enabled and r8 < 0 and 0x4000 <= self.pc < 0x8000:
                    self.dynamic_leaders.add((self.rom_bank % self.info.rom_banks, self.pc))
            else:
                cyc = 8
        elif op == 0x27:  # DAA
            a, c = self.a, self.fc
            if not self.fn:
                if c or a > 0x99: a += 0x60; c = 1
                if self.fh or (a & 0x0F) > 0x09: a += 0x06
            else:
                if c: a -= 0x60
                if self.fh: a -= 0x06
            self.a = a & 0xFF
            self.set_flags(self.a == 0, self.fn, 0, c)
        elif op == 0x2F:  # CPL
            self.a ^= 0xFF; self.set_flags(self.fz, 1, 1, self.fc)
        elif op == 0x37:  # SCF
            self.set_flags(self.fz, 0, 0, 1)
        elif op == 0x3F:  # CCF
            self.set_flags(self.fz, 0, 0, 1 - self.fc)
        elif (op & 0xC7) == 0xC6:  # ALU A, d8
            v = self.read8(self.pc); self.pc = (self.pc + 1) & 0xFFFF
            self._alu((op >> 3) & 7, v); cyc = 8
        elif op == 0xC3:  # JP a16
            self.pc = self.read16(self.pc); cyc = 16
            if self.trace_enabled and 0x4000 <= self.pc < 0x8000:
                self.dynamic_leaders.add((self.rom_bank % self.info.rom_banks, self.pc))
        elif op in (0xC2, 0xCA, 0xD2, 0xDA):  # JP cc, a16
            ad = self.read16(self.pc); self.pc = (self.pc + 2) & 0xFFFF
            if self.check_cc((op >> 3) & 3):
                self.pc = ad; cyc = 16
                if self.trace_enabled and 0x4000 <= self.pc < 0x8000:
                    self.dynamic_leaders.add((self.rom_bank % self.info.rom_banks, self.pc))
            else:
                cyc = 12
        elif op == 0xE9:  # JP (HL)
            self.pc = (self.h << 8) | self.l; cyc = 4
            if self.trace_enabled and self.pc < 0x8000:
                ebk = 0 if self.pc < 0x4000 else (self.rom_bank % self.info.rom_banks)
                self.dynamic_leaders.add((ebk, self.pc))
        elif op == 0xCD:  # CALL a16
            ad = self.read16(self.pc); self.pc = (self.pc + 2) & 0xFFFF
            self.push16(self.pc); self.pc = ad; cyc = 24
            if self.trace_enabled and 0x4000 <= self.pc < 0x8000:
                self.dynamic_leaders.add((self.rom_bank % self.info.rom_banks, self.pc))
        elif op in (0xC4, 0xCC, 0xD4, 0xDC):  # CALL cc, a16
            ad = self.read16(self.pc); self.pc = (self.pc + 2) & 0xFFFF
            if self.check_cc((op >> 3) & 3):
                self.push16(self.pc); self.pc = ad; cyc = 24
                if self.trace_enabled and 0x4000 <= self.pc < 0x8000:
                    self.dynamic_leaders.add((self.rom_bank % self.info.rom_banks, self.pc))
            else:
                cyc = 12
        elif op == 0xC9:
            self.pc = self.pop16(); cyc = 16
            if self.trace_enabled and 0x4000 <= self.pc < 0x8000:
                self.dynamic_leaders.add((self.rom_bank % self.info.rom_banks, self.pc))
        elif op == 0xD9:
            self.pc = self.pop16(); self.ime = True; cyc = 16
            if self.trace_enabled and 0x4000 <= self.pc < 0x8000:
                self.dynamic_leaders.add((self.rom_bank % self.info.rom_banks, self.pc))
        elif op in (0xC0, 0xC8, 0xD0, 0xD8):
            if self.check_cc((op >> 3) & 3):
                self.pc = self.pop16(); cyc = 20
                if self.trace_enabled and 0x4000 <= self.pc < 0x8000:
                    self.dynamic_leaders.add((self.rom_bank % self.info.rom_banks, self.pc))
            else:
                cyc = 8
        elif (op & 0xC7) == 0xC7:  # RST
            self.push16(self.pc); self.pc = op & 0x38; cyc = 16
        elif (op & 0xCF) == 0xC5:  # PUSH
            r = (op >> 4) & 3
            val = ((self.a << 8) | (self.f & 0xF0)) if r == 3 else self.get_r16(r)
            self.push16(val); cyc = 16
        elif (op & 0xCF) == 0xC1:  # POP
            r = (op >> 4) & 3
            val = self.pop16()
            if r == 3: self.a, self.f = val >> 8, val & 0xF0
            else: self.set_r16(r, val)
            cyc = 12
        elif op == 0xE0:
            n = self.read8(self.pc); self.pc = (self.pc + 1) & 0xFFFF
            self.write8(0xFF00 + n, self.a); cyc = 12
        elif op == 0xF0:
            n = self.read8(self.pc); self.pc = (self.pc + 1) & 0xFFFF
            self.a = self.read8(0xFF00 + n); cyc = 12
        elif op == 0xE2:
            self.write8(0xFF00 + self.c, self.a); cyc = 8
        elif op == 0xF2:
            self.a = self.read8(0xFF00 + self.c); cyc = 8
        elif op == 0xEA:
            ad = self.read16(self.pc); self.pc = (self.pc + 2) & 0xFFFF
            self.write8(ad, self.a); cyc = 16
        elif op == 0xFA:
            ad = self.read16(self.pc); self.pc = (self.pc + 2) & 0xFFFF
            self.a = self.read8(ad); cyc = 16
        elif op == 0xE8:  # ADD SP, r8
            r8 = self.read8(self.pc); self.pc = (self.pc + 1) & 0xFFFF
            s8 = r8 - 256 if r8 >= 128 else r8
            sp = self.sp
            self.set_flags(0, 0, ((sp & 0xF) + (r8 & 0xF)) > 0xF, ((sp & 0xFF) + r8) > 0xFF)
            self.sp = (sp + s8) & 0xFFFF; cyc = 16
        elif op == 0xF8:  # LD HL, SP+r8
            r8 = self.read8(self.pc); self.pc = (self.pc + 1) & 0xFFFF
            s8 = r8 - 256 if r8 >= 128 else r8
            sp = self.sp
            self.set_flags(0, 0, ((sp & 0xF) + (r8 & 0xF)) > 0xF, ((sp & 0xFF) + r8) > 0xFF)
            r = (sp + s8) & 0xFFFF
            self.h, self.l = r >> 8, r & 0xFF; cyc = 12
        elif op == 0xF9:  # LD SP, HL
            self.sp = (self.h << 8) | self.l; cyc = 8
        elif op == 0xF3: self.ime = False; self.ime_delay = 0; cyc = 4
        elif op == 0xFB: self.ime_delay = 2; cyc = 4

        self._tick_hw(cyc)
        return cyc

    def _tick_hw(self, cyc: int) -> None:
        self.total_cycles += cyc
        # DIV (16384 Hz = every 256 T-cycles)
        self.div_cnt += cyc
        if self.div_cnt >= 256:
            self.io[0x04] = (self.io[0x04] + (self.div_cnt >> 8)) & 0xFF
            self.div_cnt &= 0xFF
        # TIMA
        tac = self.io[0x07]
        if tac & 0x04:
            period = (1024, 16, 64, 256)[tac & 3]
            self.tima_cnt += cyc
            while self.tima_cnt >= period:
                self.tima_cnt -= period
                t = self.io[0x05] + 1
                if t > 0xFF:
                    self.io[0x05] = self.io[0x06]
                    self.io[0x0F] |= 0x04  # Timer IRQ
                else:
                    self.io[0x05] = t
        # PPU LY scanlines & accurate STAT Modes 0 (HBlank), 1 (VBlank), 2 (OAM), 3 (Transfer)!
        if self.io[0x40] & 0x80:
            old_mode = self.io[0x41] & 3
            self.ly_cnt += cyc
            while self.ly_cnt >= 456:
                self.ly_cnt -= 456
                ly = (self.io[0x44] + 1) % 154
                self.io[0x44] = ly
                if ly == 144:
                    self.io[0x0F] |= 0x01  # VBlank IRQ
                if ly == self.io[0x45]:
                    self.io[0x41] |= 0x04
                    if self.io[0x41] & 0x40:
                        self.io[0x0F] |= 0x02  # STAT LYC IRQ
                else:
                    self.io[0x41] &= ~0x04
            ly = self.io[0x44]
            if ly >= 144:
                mode = 1
            elif self.ly_cnt < 80:
                mode = 2
            elif self.ly_cnt < 252:
                mode = 3
            else:
                mode = 0
            if mode != old_mode:
                stat = self.io[0x41]
                if (mode == 0 and (stat & 0x08)) or (mode == 1 and (stat & 0x10)) or (mode == 2 and (stat & 0x20)):
                    self.io[0x0F] |= 0x02
            self.io[0x41] = (self.io[0x41] & 0xFC) | mode

    def run_frame(self) -> None:
        cyc = 0
        while cyc < 70224:
            cyc += self.step()
        if self.trace_enabled:
            self.trace_frame_idx += 1
            # Weight later gameplay frames higher than early boot/logo splash screens!
            wgt = 1 + (self.trace_frame_idx // 40)
            nb = 2 if self.is_cgb else 1
            for bk in range(nb):
                base = bk * 0x2000
                for ti in range(384):
                    td = bytes(self.vram[base + ti * 16: base + (ti + 1) * 16])
                    if any(td):
                        self.seen_tiles.add(td)
                        self.seen_tile_hits[td] = self.seen_tile_hits.get(td, 0) + wgt

    def cgb_palette_is_uniform(self) -> bool:
        """True if all 32 CGB BG palette entries are identical (e.g. during initial white/black fade)."""
        if not self.is_cgb:
            return False
        first = (self.bg_cram[0], self.bg_cram[1])
        return all((self.bg_cram[i], self.bg_cram[i + 1]) == first for i in range(0, 64, 2))

    def render_rgb(self, dmg_fallback_on_uniform_pal: bool = False) -> bytearray:
        """Render current 160x144 Game Boy / GBC framebuffer to RGB bytes."""
        buf = bytearray(160 * 144 * 3)
        lcdc = self.io[0x40]
        if not (lcdc & 0x80):
            return buf
        use_cgb_pal = self.is_cgb and not (dmg_fallback_on_uniform_pal and self.cgb_palette_is_uniform())
        scx, scy = self.io[0x43], self.io[0x42]
        wx, wy = self.io[0x4B] - 7, self.io[0x4A]
        bgp = self.io[0x47] if not (self.is_cgb and dmg_fallback_on_uniform_pal) else 0xE4
        bg_map = 0x1C00 if (lcdc & 0x08) else 0x1800
        win_map = 0x1C00 if (lcdc & 0x40) else 0x1800
        unsigned_t = bool(lcdc & 0x10)
        bg_ci = bytearray(160 * 144)

        def cgb_rgb(cram: bytearray, pal: int, col: int) -> Tuple[int, int, int]:
            off = pal * 8 + col * 2
            w16 = cram[off] | (cram[off + 1] << 8)
            return ((w16 & 31) << 3, ((w16 >> 5) & 31) << 3, ((w16 >> 10) & 31) << 3)

        # 1. BG + Window
        for y in range(144):
            use_win_y = bool(lcdc & 0x20) and (y >= wy)
            for x in range(160):
                if use_win_y and x >= wx:
                    tx, ty = (x - wx) >> 3, (y - wy) >> 3
                    px, py = (x - wx) & 7, (y - wy) & 7
                    m_off = win_map + ty * 32 + tx
                else:
                    gx, gy = (x + scx) & 0xFF, (y + scy) & 0xFF
                    tx, ty = gx >> 3, gy >> 3
                    px, py = gx & 7, gy & 7
                    m_off = bg_map + ty * 32 + tx
                tid = self.vram[m_off]
                attr = self.vram[0x2000 + m_off] if self.is_cgb else 0
                vbk = ((attr >> 3) & 1) if self.is_cgb else 0
                if self.is_cgb and (attr & 0x20): px = 7 - px
                if self.is_cgb and (attr & 0x40): py = 7 - py
                if unsigned_t:
                    toff = vbk * 0x2000 + tid * 16 + py * 2
                else:
                    st = tid - 256 if tid >= 128 else tid
                    toff = vbk * 0x2000 + (0x1000 + st * 16) + py * 2
                b0, b1 = self.vram[toff], self.vram[toff + 1]
                bit = 7 - px
                ci = ((b0 >> bit) & 1) | (((b1 >> bit) & 1) << 1)
                bg_ci[y * 160 + x] = ci
                if use_cgb_pal:
                    r, g, b = cgb_rgb(self.bg_cram, attr & 7, ci)
                else:
                    r, g, b = DMG_PALETTE[(bgp >> (ci * 2)) & 3]
                p = (y * 160 + x) * 3
                buf[p] = r; buf[p + 1] = g; buf[p + 2] = b

        # 2. OAM Sprites
        if lcdc & 0x02:
            sh = 16 if (lcdc & 0x04) else 8
            for si in range(39, -1, -1):
                sy = self.oam[si * 4] - 16
                sx = self.oam[si * 4 + 1] - 8
                tid = self.oam[si * 4 + 2]
                fl = self.oam[si * 4 + 3]
                if sh == 16: tid &= 0xFE
                if sy >= 144 or sy + sh <= 0 or sx >= 160 or sx + 8 <= 0:
                    continue
                vbk = ((fl >> 3) & 1) if self.is_cgb else 0
                obp = self.io[0x49] if (fl & 0x10) else self.io[0x48]
                for row in range(sh):
                    yy = sy + row
                    if not (0 <= yy < 144): continue
                    py = (sh - 1 - row) if (fl & 0x40) else row
                    toff = vbk * 0x2000 + tid * 16 + py * 2
                    b0, b1 = self.vram[toff], self.vram[toff + 1]
                    for col in range(8):
                        xx = sx + col
                        if not (0 <= xx < 160): continue
                        px = (7 - col) if (fl & 0x20) else col
                        bit = 7 - px
                        ci = ((b0 >> bit) & 1) | (((b1 >> bit) & 1) << 1)
                        if ci == 0: continue
                        if (fl & 0x80) and bg_ci[yy * 160 + xx] != 0: continue
                        if use_cgb_pal:
                            r, g, b = cgb_rgb(self.obj_cram, fl & 7, ci)
                        else:
                            r, g, b = DMG_PALETTE[(obp >> (ci * 2)) & 3]
                        p = (yy * 160 + xx) * 3
                        buf[p] = r; buf[p + 1] = g; buf[p + 2] = b
        return buf
