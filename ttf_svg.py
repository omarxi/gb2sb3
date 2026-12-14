"""Minimal pure-Python TrueType -> SVG <path> outline extractor (zero font-fallback bugs in Scratch!)."""
import struct
from typing import Tuple


class SimpleTTF:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            self.data = f.read()
        num_tables = struct.unpack_from(">H", self.data, 4)[0]
        self.tables = {}
        for i in range(num_tables):
            off = 12 + i * 16
            tag = self.data[off:off + 4].decode("latin1")
            _, toff, tlen = struct.unpack_from(">III", self.data, off + 4)
            self.tables[tag] = (toff, tlen)
        head_off = self.tables["head"][0]
        self.upem = struct.unpack_from(">H", self.data, head_off + 18)[0]
        self.loca_fmt = struct.unpack_from(">H", self.data, head_off + 50)[0]
        self.num_glyphs = struct.unpack_from(">H", self.data, self.tables["maxp"][0] + 4)[0]
        self.num_hmetrics = struct.unpack_from(">H", self.data, self.tables["hhea"][0] + 34)[0]
        self._parse_cmap()
        self._parse_loca()
        self._parse_hmtx()

    def _parse_cmap(self):
        off = self.tables["cmap"][0]
        nsub = struct.unpack_from(">H", self.data, off + 2)[0]
        sub_off = None
        for i in range(nsub):
            pid, eid, rel = struct.unpack_from(">HHI", self.data, off + 4 + i * 8)
            if struct.unpack_from(">H", self.data, off + rel)[0] == 4 and (pid == 3 or pid == 0):
                sub_off = off + rel
                break
        self.cmap = {}
        seg2 = struct.unpack_from(">H", self.data, sub_off + 6)[0]
        seg = seg2 // 2
        end_c = struct.unpack_from(f">{seg}H", self.data, sub_off + 14)
        start_c = struct.unpack_from(f">{seg}H", self.data, sub_off + 16 + seg2)
        id_delta = struct.unpack_from(f">{seg}h", self.data, sub_off + 16 + 2 * seg2)
        ro_base = sub_off + 16 + 3 * seg2
        id_ro = struct.unpack_from(f">{seg}H", self.data, ro_base)
        for i in range(seg):
            sc, ec, dl, ro = start_c[i], end_c[i], id_delta[i], id_ro[i]
            if sc == 0xFFFF:
                break
            for cp in range(sc, ec + 1):
                if ro == 0:
                    gid = (cp + dl) & 0xFFFF
                else:
                    addr = ro_base + i * 2 + ro + (cp - sc) * 2
                    gid = struct.unpack_from(">H", self.data, addr)[0]
                    if gid != 0:
                        gid = (gid + dl) & 0xFFFF
                self.cmap[cp] = gid

    def _parse_loca(self):
        off = self.tables["loca"][0]
        if self.loca_fmt == 0:
            self.loca = [v * 2 for v in struct.unpack_from(f">{self.num_glyphs + 1}H", self.data, off)]
        else:
            self.loca = list(struct.unpack_from(f">{self.num_glyphs + 1}I", self.data, off))

    def _parse_hmtx(self):
        off = self.tables["hmtx"][0]
        self.adv = [struct.unpack_from(">Hh", self.data, off + i * 4)[0] for i in range(self.num_hmetrics)]
        while len(self.adv) < self.num_glyphs:
            self.adv.append(self.adv[-1])

    def _glyph_contours(self, gid: int):
        g0, g1 = self.loca[gid], self.loca[gid + 1]
        if g0 == g1:
            return []
        off = self.tables["glyf"][0] + g0
        nc = struct.unpack_from(">h", self.data, off)[0]
        if nc <= 0:
            return []
        p = off + 10
        ends = list(struct.unpack_from(f">{nc}H", self.data, p))
        p += nc * 2
        p += 2 + struct.unpack_from(">H", self.data, p)[0]
        npts = ends[-1] + 1
        flags = []
        while len(flags) < npts:
            fl = self.data[p]; p += 1
            flags.append(fl)
            if fl & 8:
                rep = self.data[p]; p += 1
                flags.extend([fl] * rep)
        xs, cur = [], 0
        for fl in flags:
            if fl & 2:
                dx = self.data[p]; p += 1
                cur += dx if (fl & 16) else -dx
            elif not (fl & 16):
                cur += struct.unpack_from(">h", self.data, p)[0]; p += 2
            xs.append(cur)
        ys, cur = [], 0
        for fl in flags:
            if fl & 4:
                dy = self.data[p]; p += 1
                cur += dy if (fl & 32) else -dy
            elif not (fl & 32):
                cur += struct.unpack_from(">h", self.data, p)[0]; p += 2
            ys.append(cur)
        contours, s = [], 0
        for e in ends:
            contours.append([(xs[i], ys[i], bool(flags[i] & 1)) for i in range(s, e + 1)])
            s = e + 1
        return contours

    def text_to_path(self, text: str, size: float, x0: float = 0.0, y0: float = 0.0, tracking: float = 0.0) -> Tuple[str, float]:
        scale = size / self.upem
        cx = x0
        cmds = []
        for ch in text:
            gid = self.cmap.get(ord(ch), 0)
            for pts in self._glyph_contours(gid):
                exp = []
                n = len(pts)
                for i in range(n):
                    a, b = pts[i], pts[(i + 1) % n]
                    exp.append(a)
                    if (not a[2]) and (not b[2]):
                        exp.append(((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, True))
                si = next((i for i, pt in enumerate(exp) if pt[2]), 0)
                exp = exp[si:] + exp[:si]
                sx, sy = cx + exp[0][0] * scale, y0 - exp[0][1] * scale
                cmds.append(f"M{sx:.1f},{sy:.1f}")
                i, m = 1, len(exp)
                while i < m:
                    if exp[i][2]:
                        cmds.append(f"L{cx + exp[i][0] * scale:.1f},{y0 - exp[i][1] * scale:.1f}")
                        i += 1
                    else:
                        nxt = exp[(i + 1) % m]
                        cmds.append(f"Q{cx + exp[i][0] * scale:.1f},{y0 - exp[i][1] * scale:.1f} {cx + nxt[0] * scale:.1f},{y0 - nxt[1] * scale:.1f}")
                        i += 2
                cmds.append("Z")
            cx += self.adv[gid] * scale + tracking
        return " ".join(cmds), cx - x0 - tracking
