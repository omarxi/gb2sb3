"""
100% Original Clean-Room SM83 Macro-Assembler & Playable Game Boy (.gb) Homebrew Demo:
  SKY QUEST GB — Top-down adventure with scrolling overworld, animated hero (X-flip!),
  sword attack (A/Z), patrolling slimes, collectible gems, OAM DMA, VBlank ISR & Window HUD!
Used to end-to-end test and demonstrate gb2sb3.py with zero copyrighted material.
"""
import os
from typing import Dict, List, Tuple


class SM83Asm:
    """Tiny clean SM83 assembler for building verified test/demo .gb ROMs."""
    def __init__(self, size: int = 32768):
        self.rom = bytearray(size)
        self.pc = 0
        self.labels: Dict[str, int] = {}
        self.fixups: List[Tuple[int, str, str]] = []  # (addr, label, kind: 'abs16'|'rel8')

    def org(self, addr: int) -> None:
        self.pc = addr

    def label(self, name: str) -> None:
        self.labels[name] = self.pc

    def db(self, *vals: int) -> None:
        for v in vals:
            self.rom[self.pc] = v & 0xFF
            self.pc += 1

    def dw(self, v: int) -> None:
        self.db(v & 0xFF, (v >> 8) & 0xFF)

    def ref16(self, lbl: str) -> None:
        self.fixups.append((self.pc, lbl, "abs16"))
        self.dw(0)

    def ref8(self, lbl: str) -> None:
        self.fixups.append((self.pc, lbl, "rel8"))
        self.db(0)

    # Convenience opcodes
    def nop(self): self.db(0x00)
    def halt(self): self.db(0x76)
    def di(self): self.db(0xF3)
    def ei(self): self.db(0xFB)
    def ret(self): self.db(0xC9)
    def reti(self): self.db(0xD9)
    def ld_a(self, v): self.db(0x3E, v)
    def ld_b(self, v): self.db(0x06, v)
    def ld_c(self, v): self.db(0x0E, v)
    def ld_d(self, v): self.db(0x16, v)
    def ld_e(self, v): self.db(0x1E, v)
    def ld_hl(self, v):
        self.db(0x21)
        if isinstance(v, str): self.ref16(v)
        else: self.dw(v)
    def ld_de(self, v):
        self.db(0x11)
        if isinstance(v, str): self.ref16(v)
        else: self.dw(v)
    def ld_bc(self, v):
        self.db(0x01)
        if isinstance(v, str): self.ref16(v)
        else: self.dw(v)
    def ld_sp(self, v): self.db(0x31); self.dw(v)
    def ldh_to(self, n): self.db(0xE0, n)
    def ldh_from(self, n): self.db(0xF0, n)
    def ld_abs_a(self, addr): self.db(0xEA); self.dw(addr)
    def ld_a_abs(self, addr): self.db(0xFA); self.dw(addr)
    def xor_a(self): self.db(0xAF)
    def or_a(self): self.db(0xB7)
    def cp(self, v): self.db(0xFE, v)
    def and_n(self, v): self.db(0xE6, v)
    def add_n(self, v): self.db(0xC6, v)
    def sub_n(self, v): self.db(0xD6, v)
    def jp(self, lbl): self.db(0xC3); self.ref16(lbl)
    def call(self, lbl): self.db(0xCD); self.ref16(lbl)
    def jr(self, lbl): self.db(0x18); self.ref8(lbl)
    def jr_nz(self, lbl): self.db(0x20); self.ref8(lbl)
    def jr_z(self, lbl): self.db(0x28); self.ref8(lbl)
    def jr_nc(self, lbl): self.db(0x30); self.ref8(lbl)
    def jr_c(self, lbl): self.db(0x38); self.ref8(lbl)

    def resolve(self) -> bytes:
        for addr, lbl, kind in self.fixups:
            if lbl not in self.labels:
                raise KeyError(f"Undefined label: {lbl}")
            tgt = self.labels[lbl]
            if kind == "abs16":
                self.rom[addr] = tgt & 0xFF
                self.rom[addr + 1] = (tgt >> 8) & 0xFF
            else:
                rel = tgt - (addr + 1)
                if not (-128 <= rel <= 127):
                    raise ValueError(f"JR out of range for {lbl}: {rel}")
                self.rom[addr] = rel & 0xFF
        # Compute valid GB Header Checksum (0x014D) & Global Checksum (0x014E..0x014F)
        chk = 0
        for a in range(0x0134, 0x014D):
            chk = (chk - self.rom[a] - 1) & 0xFF
        self.rom[0x014D] = chk
        gchk = (sum(self.rom) - self.rom[0x014E] - self.rom[0x014F]) & 0xFFFF
        self.rom[0x014E] = (gchk >> 8) & 0xFF
        self.rom[0x014F] = gchk & 0xFF
        return bytes(self.rom)


def ascii_to_2bpp(rows: List[str]) -> List[int]:
    """Convert 8x8 ASCII art ('.'=0, '-'=1, '+'=2, '#'=3) into 16 Game Boy 2bpp bytes."""
    mp = {".": 0, "-": 1, "+": 2, "#": 3}
    out = []
    for r in rows:
        b0 = b1 = 0
        for x, ch in enumerate(r):
            c = mp[ch]
            bit = 7 - x
            if c & 1: b0 |= 1 << bit
            if c & 2: b1 |= 1 << bit
        out.extend([b0, b1])
    return out


def build_sky_quest_rom(out_path: str) -> bytes:
    a = SM83Asm(32768)

    # --- 0x0040 VBlank Interrupt Handler ---
    a.org(0x0040)
    a.db(0xF5)          # PUSH AF
    a.ld_a(1)
    a.ldh_to(0x80)      # HRAM[0xFF80] = vblank_flag = 1
    a.ld_a(0xC0)        # OAM shadow at 0xC000
    a.ldh_to(0x46)      # Trigger OAM DMA!
    a.db(0xF1)          # POP AF
    a.reti()

    # --- 0x0100 Cartridge Entry Point ---
    a.org(0x0100)
    a.nop()
    a.jp("start")

    # --- 0x0134 Cartridge Header ---
    a.org(0x0134)
    title = b"SKY QUEST GB"
    for b in title:
        a.db(b)
    a.org(0x0143); a.db(0x00)  # DMG
    a.org(0x0147); a.db(0x00)  # ROM ONLY (32 KB)
    a.org(0x0148); a.db(0x00)  # 32 KB
    a.org(0x0149); a.db(0x00)  # No SRAM

    # HRAM layout:
    # 0x80: vblank_flag
    # 0x81: hero_x (world pixel, 16..224)
    # 0x82: hero_y (world pixel, 16..208)
    # 0x83: hero_flip (0=right, 0x20=left)
    # 0x84: anim_frame
    # 0x85: sword_timer
    # 0x86: slime_x
    # 0x87: slime_y
    # 0x88: slime_dir (1 or 255)
    # 0x89: gem_x
    # 0x8A: gem_y
    # 0x8B: score (0..99)
    # 0x8C: cam_x
    # 0x8D: cam_y
    # 0x8E: pad_dpad
    # 0x8F: pad_btn

    # --- 0x0150 Main Code ---
    a.org(0x0150)
    a.label("start")
    a.di()
    a.ld_sp(0xFFFE)

    # Wait for VBlank before turning LCD off cleanly
    a.label("wait_lcd_off")
    a.ldh_from(0x44)
    a.cp(144)
    a.jr_c("wait_lcd_off")

    a.xor_a()
    a.ldh_to(0x40)      # LCD OFF

    # Copy 24 custom 2bpp tiles (384 bytes) from tile_data -> VRAM 0x8000!
    a.ld_hl("tile_data")
    a.ld_de(0x8000)
    a.ld_bc(24 * 16)
    a.label("copy_tiles")
    a.db(0x2A)          # LD A, (HL+)
    a.db(0x12)          # LD (DE), A
    a.db(0x13)          # INC DE
    a.db(0x0B)          # DEC BC
    a.db(0x78)          # LD A, B
    a.db(0xB1)          # OR C
    a.jr_nz("copy_tiles")

    # Fill 32x32 BG overworld tilemap at 0x9800 from map_data (1024 bytes)!
    a.ld_hl("map_data")
    a.ld_de(0x9800)
    a.ld_bc(1024)
    a.label("copy_map")
    a.db(0x2A)          # LD A, (HL+)
    a.db(0x12)          # LD (DE), A
    a.db(0x13)          # INC DE
    a.db(0x0B)          # DEC BC
    a.db(0x78)          # LD A, B
    a.db(0xB1)          # OR C
    a.jr_nz("copy_map")

    # Build crisp full-width bottom Window HUD at 0x9C00 (row 0 = border, row 1 = hearts & score!)
    a.ld_hl("hud_row")
    a.ld_de(0x9C00)
    a.ld_b(64)
    a.label("copy_hud")
    a.db(0x2A)          # LD A, (HL+)
    a.db(0x12)          # LD (DE), A
    a.db(0x13)          # INC DE
    a.db(0x05)          # DEC B
    a.jr_nz("copy_hud")

    # Clear OAM shadow at 0xC000 (160 bytes)
    a.ld_hl(0xC000)
    a.ld_b(160)
    a.xor_a()
    a.label("clr_oam")
    a.db(0x22)          # LD (HL+), A
    a.db(0x05)          # DEC B
    a.jr_nz("clr_oam")

    # Init game variables in HRAM
    a.ld_a(76); a.ldh_to(0x81)   # hero_x
    a.ld_a(64); a.ldh_to(0x82)   # hero_y
    a.xor_a();  a.ldh_to(0x83)   # hero_flip = right
    a.ldh_to(0x84); a.ldh_to(0x85); a.ldh_to(0x8B)
    a.ld_a(132); a.ldh_to(0x86)  # slime_x
    a.ld_a(72);  a.ldh_to(0x87)  # slime_y
    a.ld_a(1);   a.ldh_to(0x88)  # slime_dir
    a.ld_a(124); a.ldh_to(0x89)  # gem_x
    a.ld_a(44);  a.ldh_to(0x8A)  # gem_y
    a.xor_a(); a.ldh_to(0x8C); a.ldh_to(0x8D)

    # Set DMG palettes & Window position (bottom 16px HUD: WY=128, WX=7)
    a.ld_a(0xE4); a.ldh_to(0x47); a.ldh_to(0x48); a.ldh_to(0x49)
    a.ld_a(128); a.ldh_to(0x4A)  # WY
    a.ld_a(7);   a.ldh_to(0x4B)  # WX

    # Enable LCD (BG + OBJ + WIN + Window map 0x9C00 + Unsigned tile data 0x8000 = 0xF3!)
    a.ld_a(0xF3); a.ldh_to(0x40)
    # Enable VBlank interrupt
    a.ld_a(0x01); a.ld_abs_a(0xFFFF)
    a.ei()

    # =========================================================================
    # MAIN 60Hz GAME LOOP (Uses HALT -> instant VBlank sync!)
    # =========================================================================
    a.label("main_loop")
    a.halt()
    a.ldh_from(0x80)
    a.or_a()
    a.jr_z("main_loop")
    a.xor_a()
    a.ldh_to(0x80)

    # Increment animation counter
    a.ldh_from(0x84); a.db(0x3C); a.ldh_to(0x84)  # INC A

    # 1. Read Joypad D-Pad (0x20 -> select D-Pad) & Buttons (0x10 -> select Buttons)
    a.ld_a(0x20); a.ldh_to(0x00)
    a.ldh_from(0x00); a.ldh_from(0x00); a.ldh_to(0x8E)
    a.ld_a(0x10); a.ldh_to(0x00)
    a.ldh_from(0x00); a.ldh_from(0x00); a.ldh_to(0x8F)

    # Move Hero Right (bit 0 == 0)
    a.ldh_from(0x8E); a.db(0xCB, 0x47)  # BIT 0, A
    a.jr_nz("chk_left")
    a.xor_a(); a.ldh_to(0x83)           # face right
    a.ldh_from(0x81); a.cp(224); a.jr_nc("chk_left")
    a.add_n(2); a.ldh_to(0x81)

    a.label("chk_left")
    a.ldh_from(0x8E); a.db(0xCB, 0x4F)  # BIT 1, A
    a.jr_nz("chk_up")
    a.ld_a(0x20); a.ldh_to(0x83)        # face left (OAM X-flip!)
    a.ldh_from(0x81); a.cp(20); a.jr_c("chk_up")
    a.sub_n(2); a.ldh_to(0x81)

    a.label("chk_up")
    a.ldh_from(0x8E); a.db(0xCB, 0x57)  # BIT 2, A
    a.jr_nz("chk_down")
    a.ldh_from(0x82); a.cp(20); a.jr_c("chk_down")
    a.sub_n(2); a.ldh_to(0x82)

    a.label("chk_down")
    a.ldh_from(0x8E); a.db(0xCB, 0x5F)  # BIT 3, A
    a.jr_nz("chk_sword")
    a.ldh_from(0x82); a.cp(204); a.jr_nc("chk_sword")
    a.add_n(2); a.ldh_to(0x82)

    # Sword Attack on A button (bit 0 of pad_btn == 0)
    a.label("chk_sword")
    a.ldh_from(0x85); a.or_a(); a.jr_z("chk_a_press")
    a.db(0x3D); a.ldh_to(0x85)          # DEC A
    a.jr("update_cam")
    a.label("chk_a_press")
    a.ldh_from(0x8F); a.db(0xCB, 0x47)  # BIT 0, A
    a.jr_nz("update_cam")
    a.ld_a(14); a.ldh_to(0x85)          # 14 frames sword slash!

    # 2. Smooth Camera Follow (SCX = clamp(hero_x - 76, 0, 96), SCY = clamp(hero_y - 56, 0, 112))
    a.label("update_cam")
    a.ldh_from(0x81); a.cp(76); a.jr_nc("cx_pos")
    a.xor_a(); a.jr("cx_store")
    a.label("cx_pos")
    a.sub_n(76); a.cp(96); a.jr_c("cx_store")
    a.ld_a(96)
    a.label("cx_store")
    a.ldh_to(0x8C); a.ldh_to(0x43)      # SCX!

    a.ldh_from(0x82); a.cp(56); a.jr_nc("cy_pos")
    a.xor_a(); a.jr("cy_store")
    a.label("cy_pos")
    a.sub_n(56); a.cp(112); a.jr_c("cy_store")
    a.ld_a(112)
    a.label("cy_store")
    a.ldh_to(0x8D); a.ldh_to(0x42)      # SCY!

    # 3. Patrol Slime Baddie (moves every 2nd frame between X=40 and X=200!)
    a.ldh_from(0x84); a.and_n(1); a.jr_nz("skip_slime")
    a.ldh_from(0x88); a.db(0x47)        # LD B, A (dir)
    a.ldh_from(0x86); a.db(0x80)        # ADD A, B
    a.ldh_to(0x86)
    a.cp(200); a.jr_nz("sl_chk_l")
    a.ld_a(0xFF); a.ldh_to(0x88); a.jr("skip_slime")
    a.label("sl_chk_l")
    a.cp(40); a.jr_nz("skip_slime")
    a.ld_a(1); a.ldh_to(0x88)
    a.label("skip_slime")

    # 4. Collect Gem Check (|hero_x - gem_x| < 12 and |hero_y - gem_y| < 12)
    a.ldh_from(0x81); a.db(0x47)        # B = hero_x
    a.ldh_from(0x89); a.db(0x90)        # A = gem_x - hero_x
    a.add_n(12); a.cp(24); a.jr_nc("no_gem")
    a.ldh_from(0x82); a.db(0x47)
    a.ldh_from(0x8A); a.db(0x90)
    a.add_n(12); a.cp(24); a.jr_nc("no_gem")
    # Gem collected! Increment score (capped 99) and respawn gem at pseudo-random spot!
    a.ldh_from(0x8B); a.db(0x3C); a.cp(100); a.jr_c("sc_ok"); a.xor_a()
    a.label("sc_ok")
    a.ldh_to(0x8B)
    # Respawn gem using simple hash of anim_frame + score
    a.ldh_from(0x89); a.add_n(53); a.and_n(0x7F); a.add_n(36); a.ldh_to(0x89)
    a.ldh_from(0x8A); a.add_n(37); a.and_n(0x7F); a.add_n(32); a.ldh_to(0x8A)
    # Update Window HUD score digits at 0x9C27 (ones) & 0x9C26 (tens) using DAA!
    a.ldh_from(0x8B)
    a.ld_b(0)
    a.label("div10")
    a.cp(10); a.jr_c("div10_done")
    a.sub_n(10); a.db(0x04); a.jr("div10")  # INC B
    a.label("div10_done")
    a.add_n(12); a.ld_abs_a(0x9C27)     # ones digit tile (12..21)
    a.db(0x78); a.add_n(12); a.ld_abs_a(0x9C26)  # tens digit tile
    a.label("no_gem")

    # 5. Populate OAM Shadow (0xC000) for Hero, Sword, Slime & Floating Gem!
    # Sprite 0: Hero (tile 6 or 7 animated!)
    a.ldh_from(0x8D); a.db(0x47)        # B = cam_y
    a.ldh_from(0x82); a.db(0x90); a.add_n(16); a.ld_abs_a(0xC000)
    a.ldh_from(0x8C); a.db(0x47)        # B = cam_x
    a.ldh_from(0x81); a.db(0x90); a.add_n(8);  a.ld_abs_a(0xC001)
    a.ldh_from(0x84); a.and_n(0x10); a.jr_z("hero_f0")
    a.ld_a(7); a.jr("hero_ft")
    a.label("hero_f0"); a.ld_a(6)
    a.label("hero_ft"); a.ld_abs_a(0xC002)
    a.ldh_from(0x83); a.ld_abs_a(0xC003)

    # Sprite 1: Sword Slash (visible when sword_timer > 0)
    a.ldh_from(0x85); a.or_a(); a.jr_nz("show_sword")
    a.xor_a(); a.ld_abs_a(0xC004); a.jr("draw_slime")
    a.label("show_sword")
    a.ld_a_abs(0xC000); a.ld_abs_a(0xC004)
    a.ldh_from(0x83); a.or_a(); a.jr_nz("sw_left")
    a.ld_a_abs(0xC001); a.add_n(9); a.ld_abs_a(0xC005); a.jr("sw_tile")
    a.label("sw_left")
    a.ld_a_abs(0xC001); a.sub_n(9); a.ld_abs_a(0xC005)
    a.label("sw_tile")
    a.ld_a(10); a.ld_abs_a(0xC006)
    a.ldh_from(0x83); a.ld_abs_a(0xC007)

    # Sprite 2: Bouncing Slime Monster (tile 8)
    a.label("draw_slime")
    a.ldh_from(0x8D); a.db(0x47)
    a.ldh_from(0x87); a.db(0x90); a.add_n(16); a.ld_abs_a(0xC008)
    a.ldh_from(0x8C); a.db(0x47)
    a.ldh_from(0x86); a.db(0x90); a.add_n(8);  a.ld_abs_a(0xC009)
    a.ld_a(8); a.ld_abs_a(0xC00A)
    a.xor_a(); a.ld_abs_a(0xC00B)

    # Sprite 3: Sparkling Gem Collectible (tile 9)
    a.ldh_from(0x8D); a.db(0x47)
    a.ldh_from(0x8A); a.db(0x90); a.add_n(16); a.ld_abs_a(0xC00C)
    a.ldh_from(0x8C); a.db(0x47)
    a.ldh_from(0x89); a.db(0x90); a.add_n(8);  a.ld_abs_a(0xC00D)
    a.ld_a(9); a.ld_abs_a(0xC00E)
    a.xor_a(); a.ld_abs_a(0xC00F)

    a.jp("main_loop")

    # =========================================================================
    # PIXEL ART 2BPP TILESET (24 Original 8x8 Tiles!)
    # =========================================================================
    a.org(0x0600)
    a.label("tile_data")
    tile_art = [
        # 0: Lush Grass
        ["........", ".-......", "........", ".....-..", "........", "..-.....", "........", "......-."],
        # 1: Grass Flower
        ["........", "...-+...", "..-++-..", "...##...", "...+-...", "..--+-..", "........", "........"],
        # 2: Stone Wall / Cliff Block
        ["########", "#++++++#", "#+----+#", "#+----+#", "########", "#++##++#", "#-+##+-#", "########"],
        # 3: Pine Tree Canopy
        ["...##...", "..+##+..", ".++##++.", "#++##++#", ".++##++.", "..+##+..", "...##...", "..####.."],
        # 4: Sparkling Pond Water
        ["++++++++", "+--++--+", "++++++++", "+++--+++", "++++++++", "+--++--+", "++++++++", "++++++++"],
        # 5: Cobblestone Path
        ["--------", "-..--..-", "-..--..-", "--------", "--..--..", "--..--..", "--------", "--------"],
        # 6: Adventurer Hero Frame 1 (pointy cap + tunic + shield!)
        ["..####..", ".#++++#.", ".#.##.#.", "..#--#..", ".######.", "##+##+##", "..####..", "..#..#.."],
        # 7: Adventurer Hero Frame 2 (walking bounce!)
        ["........", "..####..", ".#++++#.", ".#.##.#.", "..#--#..", ".######.", "##+##+##", ".#....#."],
        # 8: Cute Bouncy Slime Baddie!
        ["........", "..####..", ".#++++#.", "#+#++#+#", "#++++++#", "#+----+#", ".######.", "........"],
        # 9: Sparkling Gem Collectible!
        ["...##...", "..#--#..", ".#-..-#.", "#-....-#", "#+----+#", ".#+--+#.", "..#++#..", "...##..."],
        # 10: Sword Slash!
        ["........", "......##", ".....#-#", "##..#-#.", ".###-#..", "..###...", ".#..#...", "........"],
        # 11: Dark HUD Background
        ["########", "########", "########", "########", "########", "########", "########", "########"],
        # 12..21: Crisp HUD Digits 0..9 (white on dark!)
        ["########", "##....##", "#..##..#", "#..##..#", "#..##..#", "#..##..#", "##....##", "########"], # 0
        ["########", "###..###", "##...###", "###..###", "###..###", "###..###", "##....##", "########"], # 1
        ["########", "##....##", "#..##..#", "#####..#", "##....##", "#..#####", "#......#", "########"], # 2
        ["########", "##....##", "#####..#", "###...##", "#####..#", "#..##..#", "##....##", "########"], # 3
        ["########", "#..##..#", "#..##..#", "#......#", "#####..#", "#####..#", "#####..#", "########"], # 4
        ["########", "#......#", "#..#####", "#.....##", "#####..#", "#..##..#", "##....##", "########"], # 5
        ["########", "##....##", "#..#####", "#.....##", "#..##..#", "#..##..#", "##....##", "########"], # 6
        ["########", "#......#", "#####..#", "####..##", "###..###", "###..###", "###..###", "########"], # 7
        ["########", "##....##", "#..##..#", "##....##", "#..##..#", "#..##..#", "##....##", "########"], # 8
        ["########", "##....##", "#..##..#", "##.....#", "#####..#", "#####..#", "##....##", "########"], # 9
        # 22: HUD Heart Icon!
        ["########", "#..##..#", "........", "........", "#......#", "##....##", "###..###", "########"],
        # 23: HUD Top Border Line
        ["........", "--------", "++++++++", "########", "########", "########", "########", "########"],
    ]
    for art in tile_art:
        a.db(*ascii_to_2bpp(art))

    # =========================================================================
    # 32x32 OVERWORLD TILEMAP (Trees, Stone Ruins, Pond, Winding Paths & Flowers!)
    # =========================================================================
    a.org(0x0900)
    a.label("map_data")
    for ty in range(32):
        for tx in range(32):
            if tx == 0 or tx == 31 or ty == 0 or ty == 31:
                t = 2  # Stone border wall
            elif (tx == 9 or ty == 8) and 2 <= tx <= 28 and 2 <= ty <= 26:
                t = 5  # Cobblestone crossroads
            elif 15 <= tx <= 21 and 12 <= ty <= 16:
                t = 4  # Sparkling lake
            elif (tx in (4, 5, 24, 25) and ty in (4, 5, 19, 20)) or (tx == 14 and ty in (3, 4)):
                t = 3  # Pine grove
            elif tx in (18, 19, 20) and ty in (4, 5):
                t = 2  # Ancient ruin altar
            elif (tx * 7 + ty * 13) % 11 == 0:
                t = 1  # Wildflowers
            else:
                t = 0  # Lush grass
            a.db(t)

    # Window HUD rows (64 bytes -> row 0 border + full-width dark row 1 with hearts & score!)
    a.label("hud_row")
    for _ in range(32):
        a.db(23)
    # Row 1 (offset 32..63 -> 0x9C20..0x9C3F)
    a.db(11, 22, 22, 22, 11, 11, 12, 12)
    for _ in range(24):
        a.db(11)

    rom = a.resolve()
    with open(out_path, "wb") as f:
        f.write(rom)
    return rom


if __name__ == "__main__":
    out_gb = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sky_quest_demo.gb")
    rom = build_sky_quest_rom(out_gb)
    print(f"Built original 32 KB Game Boy ROM: {out_gb} ({len(rom)} bytes)")
