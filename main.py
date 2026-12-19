#!/usr/bin/env python3
"""Procedural illustration: A Friendly Robot Trying to Bake Bread.

Renders a 2048x2048 supersampled scene with pure Python standard library
primitives, box-downsamples to 1024x1024, and encodes a PNG directly using
zlib and struct.
"""

from __future__ import annotations

import math
import os
import random
import struct
import zlib

# Output dimensions and supersampling scale
OUT_W = 1024
OUT_H = 1024
SCALE = 2
CANVAS_W = OUT_W * SCALE
CANVAS_H = OUT_H * SCALE

SEED = 20261219


def clamp01(v: float) -> float:
    if v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    return v


def lerp_rgb(
    c0: tuple[float, float, float],
    c1: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    return (
        c0[0] + (c1[0] - c0[0]) * t,
        c0[1] + (c1[1] - c0[1]) * t,
        c0[2] + (c1[2] - c0[2]) * t,
    )


def sample_stops(
    stops: list[tuple[float, tuple[float, float, float]]],
    t: float,
) -> tuple[float, float, float]:
    if t <= stops[0][0]:
        return stops[0][1]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return lerp_rgb(c0, c1, u)
    return stops[-1][1]


def quad_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 24,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        pts.append((
            mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0],
            mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1],
        ))
    return pts


def cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 30,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        pts.append((
            mt2 * mt * p0[0] + 3.0 * mt2 * t * p1[0] + 3.0 * mt * t2 * p2[0] + t2 * t * p3[0],
            mt2 * mt * p0[1] + 3.0 * mt2 * t * p1[1] + 3.0 * mt * t2 * p2[1] + t2 * t * p3[1],
        ))
    return pts


def rot_pt(x: float, y: float, cx: float, cy: float, angle: float) -> tuple[float, float]:
    ca = math.cos(angle)
    sa = math.sin(angle)
    dx = x - cx
    dy = y - cy
    return (cx + dx * ca - dy * sa, cy + dx * sa + dy * ca)


def _pow_fast_18(v: float) -> float:
    # Approximate v^18 quickly via squaring
    v2 = v * v
    v4 = v2 * v2
    v8 = v4 * v4
    return v8 * v8 * v2


def _pow_fast_24(v: float) -> float:
    v2 = v * v
    v4 = v2 * v2
    v8 = v4 * v4
    return v8 * v8 * v8


# Precomputed soft-ellipse falloff LUTs (indexed 0..255 by d^2)
_FALLOFF_LUT_16 = [((1.0 - i / 255.0) ** 1.6) for i in range(256)]
_FALLOFF_LUT_20 = [(1.0 - i / 255.0) ** 2 for i in range(256)]


class Canvas:
    """Fast RGB bytearray canvas operating in logical 1024x1024 coordinates."""

    def __init__(self, width: int = CANVAS_W, height: int = CANVAS_H, scale: int = SCALE) -> None:
        self.w = width
        self.h = height
        self.scale = scale
        self.stride = width * 3
        self.buf = bytearray(width * height * 3)

    # ---- Background / rectangular gradients ----

    def fill_vgradient(
        self,
        y0_l: float,
        y1_l: float,
        stops: list[tuple[float, tuple[float, float, float]]],
        x0_l: float = 0.0,
        x1_l: float = OUT_W,
        alpha: float = 1.0,
    ) -> None:
        s = self.scale
        buf = self.buf
        stride = self.stride
        x0 = max(0, int(round(x0_l * s)))
        x1 = min(self.w, int(round(x1_l * s)))
        y0 = max(0, int(round(y0_l * s)))
        y1 = min(self.h, int(round(y1_l * s)))
        if x1 <= x0 or y1 <= y0:
            return
        span_w = x1 - x0
        inv_dy = 1.0 / max(1.0, (y1_l - y0_l) * s)
        base_y = y0_l * s
        if alpha >= 0.999:
            for y in range(y0, y1):
                r, g, b = sample_stops(stops, clamp01((y - base_y) * inv_dy))
                off = y * stride + x0 * 3
                buf[off : off + span_w * 3] = bytes((int(r + 0.5), int(g + 0.5), int(b + 0.5))) * span_w
        else:
            ai = int(alpha * 256.0)
            ia = 256 - ai
            for y in range(y0, y1):
                r, g, b = sample_stops(stops, clamp01((y - base_y) * inv_dy))
                ar = int(r * ai)
                ag = int(g * ai)
                ab = int(b * ai)
                off = y * stride + x0 * 3
                end = off + span_w * 3
                for i in range(off, end, 3):
                    buf[i] = (buf[i] * ia + ar) >> 8
                    buf[i + 1] = (buf[i + 1] * ia + ag) >> 8
                    buf[i + 2] = (buf[i + 2] * ia + ab) >> 8

    # ---- Soft radial glow / shadow / puff (LUT + integer math) ----

    def soft_ellipse(
        self,
        cx_l: float,
        cy_l: float,
        rx_l: float,
        ry_l: float,
        color: tuple[float, float, float],
        alpha: float = 0.5,
        power: float = 1.8,
        angle: float = 0.0,
    ) -> None:
        if alpha <= 0.002:
            return
        s = self.scale
        cx, cy = cx_l * s, cy_l * s
        rx, ry = max(1.0, rx_l * s), max(1.0, ry_l * s)
        buf = self.buf
        stride = self.stride
        cr, cg, cb = color
        ai_max = alpha * 256.0
        lut = _FALLOFF_LUT_20 if power >= 1.85 else _FALLOFF_LUT_16
        # Pre-multiply color & alpha in LUT for ultra-fast integer blending
        ia_lut = [256 - int(f * ai_max) for f in lut]
        cr_lut = [int(cr * int(f * ai_max)) for f in lut]
        cg_lut = [int(cg * int(f * ai_max)) for f in lut]
        cb_lut = [int(cb * int(f * ai_max)) for f in lut]

        inv_rx = 1.0 / rx
        inv_ry = 1.0 / ry
        if angle == 0.0:
            x0 = max(0, int(cx - rx))
            x1 = min(self.w, int(cx + rx) + 1)
            y0 = max(0, int(cy - ry))
            y1 = min(self.h, int(cy + ry) + 1)
            if x1 <= x0 or y1 <= y0:
                return
            dx2s = [((x - cx) * inv_rx) ** 2 for x in range(x0, x1)]
            # Subsample 2x2 writes for huge diffuse ellipses (rx > 120px) for speed with zero visible difference
            if rx > 130.0 and ry > 90.0:
                for y in range(y0, y1, 2):
                    dy = (y - cy) * inv_ry
                    dy2 = dy * dy
                    if dy2 >= 1.0:
                        continue
                    hw = math.sqrt(1.0 - dy2) * rx
                    sx0 = max(x0, int(cx - hw))
                    sx1 = min(x1, int(cx + hw) + 1)
                    if sx0 & 1 != x0 & 1:
                        sx0 += 1
                    row0 = y * stride
                    row1 = row0 + stride
                    has_r1 = y + 1 < self.h
                    for x in range(sx0, sx1, 2):
                        d2 = dx2s[x - x0] + dy2
                        if d2 < 1.0:
                            li = int(d2 * 255.0)
                            ia = ia_lut[li]
                            ra, ga, ba = cr_lut[li], cg_lut[li], cb_lut[li]
                            idx = row0 + x * 3
                            nr = (buf[idx] * ia + ra) >> 8
                            ng = (buf[idx + 1] * ia + ga) >> 8
                            nb = (buf[idx + 2] * ia + ba) >> 8
                            buf[idx] = nr
                            buf[idx + 1] = ng
                            buf[idx + 2] = nb
                            if x + 1 < self.w:
                                buf[idx + 3] = (buf[idx + 3] * ia + ra) >> 8
                                buf[idx + 4] = (buf[idx + 4] * ia + ga) >> 8
                                buf[idx + 5] = (buf[idx + 5] * ia + ba) >> 8
                            if has_r1:
                                j = row1 + x * 3
                                buf[j] = (buf[j] * ia + ra) >> 8
                                buf[j + 1] = (buf[j + 1] * ia + ga) >> 8
                                buf[j + 2] = (buf[j + 2] * ia + ba) >> 8
                                if x + 1 < self.w:
                                    buf[j + 3] = (buf[j + 3] * ia + ra) >> 8
                                    buf[j + 4] = (buf[j + 4] * ia + ga) >> 8
                                    buf[j + 5] = (buf[j + 5] * ia + ba) >> 8
                return

            for y in range(y0, y1):
                dy = (y - cy) * inv_ry
                dy2 = dy * dy
                if dy2 >= 1.0:
                    continue
                hw = math.sqrt(1.0 - dy2) * rx
                sx0 = max(x0, int(cx - hw))
                sx1 = min(x1, int(cx + hw) + 1)
                idx = y * stride + sx0 * 3
                for k in range(sx0 - x0, sx1 - x0):
                    d2 = dx2s[k] + dy2
                    if d2 < 1.0:
                        li = int(d2 * 255.0)
                        ia = ia_lut[li]
                        buf[idx] = (buf[idx] * ia + cr_lut[li]) >> 8
                        buf[idx + 1] = (buf[idx + 1] * ia + cg_lut[li]) >> 8
                        buf[idx + 2] = (buf[idx + 2] * ia + cb_lut[li]) >> 8
                    idx += 3
        else:
            ca, sa = math.cos(-angle), math.sin(-angle)
            bx = abs(rx * ca) + abs(ry * sa) + 2.0
            by = abs(rx * sa) + abs(ry * ca) + 2.0
            x0 = max(0, int(cx - bx))
            x1 = min(self.w, int(cx + bx) + 1)
            y0 = max(0, int(cy - by))
            y1 = min(self.h, int(cy + by) + 1)
            c_rx, s_rx = ca * inv_rx, -sa * inv_rx
            s_ry, c_ry = sa * inv_ry, ca * inv_ry
            for y in range(y0, y1):
                dy0 = y - cy
                row_off = y * stride
                ux_b = dy0 * s_rx
                uy_b = dy0 * c_ry
                for x in range(x0, x1):
                    dx0 = x - cx
                    ux = dx0 * c_rx + ux_b
                    uy = dx0 * s_ry + uy_b
                    d2 = ux * ux + uy * uy
                    if d2 < 1.0:
                        li = int(d2 * 255.0)
                        ia = ia_lut[li]
                        idx = row_off + x * 3
                        buf[idx] = (buf[idx] * ia + cr_lut[li]) >> 8
                        buf[idx + 1] = (buf[idx + 1] * ia + cg_lut[li]) >> 8
                        buf[idx + 2] = (buf[idx + 2] * ia + cb_lut[li]) >> 8

    def additive_glow(
        self,
        cx_l: float,
        cy_l: float,
        rx_l: float,
        ry_l: float,
        color: tuple[float, float, float],
        intensity: float = 0.4,
    ) -> None:
        s = self.scale
        cx, cy = cx_l * s, cy_l * s
        rx, ry = max(1.0, rx_l * s), max(1.0, ry_l * s)
        x0 = max(0, int(cx - rx))
        x1 = min(self.w, int(cx + rx) + 1)
        y0 = max(0, int(cy - ry))
        y1 = min(self.h, int(cy + ry) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        buf = self.buf
        stride = self.stride
        cr, cg, cb = color[0] * intensity, color[1] * intensity, color[2] * intensity
        inv_rx, inv_ry = 1.0 / rx, 1.0 / ry
        dx2s = [((x - cx) * inv_rx) ** 2 for x in range(x0, x1)]
        cr_lut = [int(cr * f + 0.5) for f in _FALLOFF_LUT_20]
        cg_lut = [int(cg * f + 0.5) for f in _FALLOFF_LUT_20]
        cb_lut = [int(cb * f + 0.5) for f in _FALLOFF_LUT_20]
        for y in range(y0, y1):
            dy = (y - cy) * inv_ry
            dy2 = dy * dy
            if dy2 >= 1.0:
                continue
            hw = math.sqrt(1.0 - dy2) * rx
            sx0 = max(x0, int(cx - hw))
            sx1 = min(x1, int(cx + hw) + 1)
            idx = y * stride + sx0 * 3
            for k in range(sx0 - x0, sx1 - x0):
                d2 = dx2s[k] + dy2
                if d2 < 1.0:
                    li = int(d2 * 255.0)
                    r = buf[idx] + cr_lut[li]
                    g = buf[idx + 1] + cg_lut[li]
                    b = buf[idx + 2] + cb_lut[li]
                    buf[idx] = 255 if r > 255 else r
                    buf[idx + 1] = 255 if g > 255 else g
                    buf[idx + 2] = 255 if b > 255 else b
                idx += 3

    # ---- Solid / shaded ellipse ----

    def fill_ellipse(
        self,
        cx_l: float,
        cy_l: float,
        rx_l: float,
        ry_l: float,
        color: tuple[float, float, float],
        alpha: float = 1.0,
        angle: float = 0.0,
    ) -> None:
        s = self.scale
        cx, cy = cx_l * s, cy_l * s
        rx, ry = max(0.5, rx_l * s), max(0.5, ry_l * s)
        buf = self.buf
        stride = self.stride
        cr, cg, cb = color
        if angle == 0.0:
            y0 = max(0, int(math.floor(cy - ry)))
            y1 = min(self.h, int(math.ceil(cy + ry)) + 1)
            inv_ry = 1.0 / ry
            if alpha >= 0.999:
                cbytes = bytes((int(cr + 0.5), int(cg + 0.5), int(cb + 0.5)))
                for y in range(y0, y1):
                    dy = (y - cy) * inv_ry
                    if dy * dy >= 1.0:
                        continue
                    hw = rx * math.sqrt(1.0 - dy * dy)
                    lx0 = max(0, int(cx - hw + 0.5))
                    lx1 = min(self.w, int(cx + hw + 0.5))
                    if lx1 > lx0:
                        off = y * stride + lx0 * 3
                        buf[off : off + (lx1 - lx0) * 3] = cbytes * (lx1 - lx0)
            else:
                ai = int(alpha * 256.0)
                ia = 256 - ai
                ar, ag, ab = int(cr * ai), int(cg * ai), int(cb * ai)
                for y in range(y0, y1):
                    dy = (y - cy) * inv_ry
                    if dy * dy >= 1.0:
                        continue
                    hw = rx * math.sqrt(1.0 - dy * dy)
                    lx0 = max(0, int(cx - hw + 0.5))
                    lx1 = min(self.w, int(cx + hw + 0.5))
                    off = y * stride + lx0 * 3
                    for i in range(off, off + (lx1 - lx0) * 3, 3):
                        buf[i] = (buf[i] * ia + ar) >> 8
                        buf[i + 1] = (buf[i + 1] * ia + ag) >> 8
                        buf[i + 2] = (buf[i + 2] * ia + ab) >> 8
        else:
            ca, sa = math.cos(-angle), math.sin(-angle)
            bx = abs(rx * ca) + abs(ry * sa) + 2.0
            by = abs(rx * sa) + abs(ry * ca) + 2.0
            x0 = max(0, int(cx - bx))
            x1 = min(self.w, int(cx + bx) + 1)
            y0 = max(0, int(cy - by))
            y1 = min(self.h, int(cy + by) + 1)
            inv_rx, inv_ry = 1.0 / rx, 1.0 / ry
            c_rx, s_rx = ca * inv_rx, -sa * inv_rx
            s_ry, c_ry = sa * inv_ry, ca * inv_ry
            solid = alpha >= 0.999
            ai = int(alpha * 256.0)
            ia = 256 - ai
            ar, ag, ab = int(cr * ai), int(cg * ai), int(cb * ai)
            ri, gi, bi = int(cr + 0.5), int(cg + 0.5), int(cb + 0.5)
            for y in range(y0, y1):
                dy0 = y - cy
                row_off = y * stride
                ux_b = dy0 * s_rx
                uy_b = dy0 * c_ry
                for x in range(x0, x1):
                    dx0 = x - cx
                    ux = dx0 * c_rx + ux_b
                    uy = dx0 * s_ry + uy_b
                    if ux * ux + uy * uy <= 1.0:
                        idx = row_off + x * 3
                        if solid:
                            buf[idx] = ri
                            buf[idx + 1] = gi
                            buf[idx + 2] = bi
                        else:
                            buf[idx] = (buf[idx] * ia + ar) >> 8
                            buf[idx + 1] = (buf[idx + 1] * ia + ag) >> 8
                            buf[idx + 2] = (buf[idx + 2] * ia + ab) >> 8

    def shaded_ellipse(
        self,
        cx_l: float,
        cy_l: float,
        rx_l: float,
        ry_l: float,
        base_col: tuple[float, float, float],
        hi_col: tuple[float, float, float],
        sh_col: tuple[float, float, float],
        rim_col: tuple[float, float, float] | None = None,
        edge_col: tuple[float, float, float] | None = None,
        edge_width: float = 0.09,
        spec_strength: float = 0.25,
        light_dir: tuple[float, float, float] = (0.58, -0.62, 0.53),
        angle: float = 0.0,
    ) -> None:
        s = self.scale
        cx, cy = cx_l * s, cy_l * s
        rx, ry = max(1.0, rx_l * s), max(1.0, ry_l * s)
        ca, sa = math.cos(-angle), math.sin(-angle)
        bx = abs(rx * ca) + abs(ry * sa) + 2.0
        by = abs(rx * sa) + abs(ry * ca) + 2.0
        x0 = max(0, int(cx - bx))
        x1 = min(self.w, int(cx + bx) + 1)
        y0 = max(0, int(cy - by))
        y1 = min(self.h, int(cy + by) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        buf = self.buf
        stride = self.stride
        lx, ly, lz = light_dir
        llen = math.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / llen, ly / llen, lz / llen
        hx, hy, hz = lx, ly, lz + 1.0
        hlen = math.sqrt(hx * hx + hy * hy + hz * hz)
        hx, hy, hz = hx / hlen, hy / hlen, hz / hlen
        inv_rx, inv_ry = 1.0 / rx, 1.0 / ry
        br, bg, bb = base_col
        hr, hg, hb = hi_col
        sr, sg, sb = sh_col
        use_rim = rim_col is not None
        rr, rg, rb = rim_col if rim_col is not None else (0.0, 0.0, 0.0)
        use_edge = edge_col is not None
        er, eg, eb = edge_col if edge_col is not None else (0.0, 0.0, 0.0)
        ew_start2 = (1.0 - edge_width) ** 2
        inv_ew = 1.0 / max(1e-4, edge_width)
        sqrt = math.sqrt

        for y in range(y0, y1):
            dy0 = y - cy
            row_off = y * stride
            if angle == 0.0:
                uy = dy0 * inv_ry
                uy2 = uy * uy
                if uy2 > 1.0:
                    continue
                hw = sqrt(1.0 - uy2) * rx
                sx0 = max(x0, int(cx - hw))
                sx1 = min(x1, int(cx + hw) + 1)
                idx = row_off + sx0 * 3
                for x in range(sx0, sx1):
                    ux = (x - cx) * inv_rx
                    d2 = ux * ux + uy2
                    if d2 > 1.0:
                        idx += 3
                        continue
                    nz = sqrt(1.0 - d2)
                    lit = (ux * lx + uy * ly + nz * lz + 0.36) * 0.735
                    if lit <= 0.0:
                        r, g, b = sr, sg, sb
                    elif lit < 0.5:
                        t = lit * 2.0
                        r, g, b = sr + (br - sr) * t, sg + (bg - sg) * t, sb + (bb - sb) * t
                    elif lit < 1.0:
                        t = (lit - 0.5) * 2.0
                        r, g, b = br + (hr - br) * t, bg + (hg - bg) * t, bb + (hb - bb) * t
                    else:
                        r, g, b = hr, hg, hb
                    if spec_strength > 0.0:
                        ndoth = ux * hx + uy * hy + nz * hz
                        if ndoth > 0.3:
                            sp = _pow_fast_18(ndoth) * spec_strength
                            r += (255.0 - r) * sp
                            g += (252.0 - g) * sp
                            b += (242.0 - b) * sp
                    if use_rim and ux < -0.15:
                        rim = (1.0 - nz) * (1.0 - nz) * min(1.0, (-ux - 0.15) * 1.45) * 0.72
                        r += (rr - r) * rim
                        g += (rg - g) * rim
                        b += (rb - b) * rim
                    if use_edge and d2 > ew_start2:
                        et = min(1.0, (sqrt(d2) - (1.0 - edge_width)) * inv_ew)
                        et = et * et * 0.62
                        r += (er - r) * et
                        g += (eg - g) * et
                        b += (eb - b) * et
                    buf[idx] = 0 if r < 0 else (255 if r > 255 else int(r + 0.5))
                    buf[idx + 1] = 0 if g < 0 else (255 if g > 255 else int(g + 0.5))
                    buf[idx + 2] = 0 if b < 0 else (255 if b > 255 else int(b + 0.5))
                    idx += 3
            else:
                for x in range(x0, x1):
                    dx0 = x - cx
                    ux = (dx0 * ca - dy0 * sa) * inv_rx
                    uy = (dx0 * sa + dy0 * ca) * inv_ry
                    d2 = ux * ux + uy * uy
                    if d2 > 1.0:
                        continue
                    nz = sqrt(1.0 - d2)
                    nx = ux * ca + uy * sa
                    ny = -ux * sa + uy * ca
                    lit = (nx * lx + ny * ly + nz * lz + 0.36) * 0.735
                    if lit <= 0.0:
                        r, g, b = sr, sg, sb
                    elif lit < 0.5:
                        t = lit * 2.0
                        r, g, b = sr + (br - sr) * t, sg + (bg - sg) * t, sb + (bb - sb) * t
                    elif lit < 1.0:
                        t = (lit - 0.5) * 2.0
                        r, g, b = br + (hr - br) * t, bg + (hg - bg) * t, bb + (hb - bb) * t
                    else:
                        r, g, b = hr, hg, hb
                    if spec_strength > 0.0:
                        ndoth = nx * hx + ny * hy + nz * hz
                        if ndoth > 0.3:
                            sp = _pow_fast_18(ndoth) * spec_strength
                            r += (255.0 - r) * sp
                            g += (252.0 - g) * sp
                            b += (242.0 - b) * sp
                    if use_rim and nx < -0.15:
                        rim = (1.0 - nz) * (1.0 - nz) * min(1.0, (-nx - 0.15) * 1.45) * 0.72
                        r += (rr - r) * rim
                        g += (rg - g) * rim
                        b += (rb - b) * rim
                    if use_edge and d2 > ew_start2:
                        et = min(1.0, (sqrt(d2) - (1.0 - edge_width)) * inv_ew)
                        et = et * et * 0.62
                        r += (er - r) * et
                        g += (eg - g) * et
                        b += (eb - b) * et
                    idx = row_off + x * 3
                    buf[idx] = 0 if r < 0 else (255 if r > 255 else int(r + 0.5))
                    buf[idx + 1] = 0 if g < 0 else (255 if g > 255 else int(g + 0.5))
                    buf[idx + 2] = 0 if b < 0 else (255 if b > 255 else int(b + 0.5))

    # ---- Rounded rectangle (solid + shaded SDF) ----

    def fill_rrect(
        self,
        cx_l: float,
        cy_l: float,
        hw_l: float,
        hh_l: float,
        rad_l: float,
        color: tuple[float, float, float],
        alpha: float = 1.0,
        angle: float = 0.0,
    ) -> None:
        s = self.scale
        cx, cy = cx_l * s, cy_l * s
        hw, hh = hw_l * s, hh_l * s
        rad = min(rad_l * s, hw, hh)
        buf = self.buf
        stride = self.stride
        cr, cg, cb = color
        ihw, ihh = hw - rad, hh - rad
        r2 = rad * rad
        if angle == 0.0:
            y0 = max(0, int(cy - hh))
            y1 = min(self.h, int(cy + hh) + 1)
            if alpha >= 0.999:
                cbytes = bytes((int(cr + 0.5), int(cg + 0.5), int(cb + 0.5)))
                for y in range(y0, y1):
                    ay = abs(y - cy)
                    if ay > hh:
                        continue
                    if ay <= ihh:
                        ex = hw
                    else:
                        dy = ay - ihh
                        if dy * dy > r2:
                            continue
                        ex = ihw + math.sqrt(r2 - dy * dy)
                    lx0, lx1 = max(0, int(cx - ex + 0.5)), min(self.w, int(cx + ex + 0.5))
                    if lx1 > lx0:
                        off = y * stride + lx0 * 3
                        buf[off : off + (lx1 - lx0) * 3] = cbytes * (lx1 - lx0)
            else:
                ai = int(alpha * 256.0)
                ia = 256 - ai
                ar, ag, ab = int(cr * ai), int(cg * ai), int(cb * ai)
                for y in range(y0, y1):
                    ay = abs(y - cy)
                    if ay > hh:
                        continue
                    if ay <= ihh:
                        ex = hw
                    else:
                        dy = ay - ihh
                        if dy * dy > r2:
                            continue
                        ex = ihw + math.sqrt(r2 - dy * dy)
                    lx0, lx1 = max(0, int(cx - ex + 0.5)), min(self.w, int(cx + ex + 0.5))
                    off = y * stride + lx0 * 3
                    for i in range(off, off + (lx1 - lx0) * 3, 3):
                        buf[i] = (buf[i] * ia + ar) >> 8
                        buf[i + 1] = (buf[i + 1] * ia + ag) >> 8
                        buf[i + 2] = (buf[i + 2] * ia + ab) >> 8
            return

        ca, sa = math.cos(-angle), math.sin(-angle)
        bx = abs(hw * ca) + abs(hh * sa) + 2.0
        by = abs(hw * sa) + abs(hh * ca) + 2.0
        x0 = max(0, int(cx - bx))
        x1 = min(self.w, int(cx + bx) + 1)
        y0 = max(0, int(cy - by))
        y1 = min(self.h, int(cy + by) + 1)
        solid = alpha >= 0.999
        ai = int(alpha * 256.0)
        ia = 256 - ai
        ar, ag, ab = int(cr * ai), int(cg * ai), int(cb * ai)
        ri, gi, bi = int(cr + 0.5), int(cg + 0.5), int(cb + 0.5)
        for y in range(y0, y1):
            dy0 = y - cy
            row_off = y * stride
            lx_b = -dy0 * sa
            ly_b = dy0 * ca
            for x in range(x0, x1):
                dx0 = x - cx
                px = abs(dx0 * ca + lx_b)
                if px > hw:
                    continue
                py = abs(dx0 * sa + ly_b)
                if py > hh:
                    continue
                qx = px - ihw
                qy = py - ihh
                if qx > 0.0 and qy > 0.0 and qx * qx + qy * qy > r2:
                    continue
                idx = row_off + x * 3
                if solid:
                    buf[idx] = ri
                    buf[idx + 1] = gi
                    buf[idx + 2] = bi
                else:
                    buf[idx] = (buf[idx] * ia + ar) >> 8
                    buf[idx + 1] = (buf[idx + 1] * ia + ag) >> 8
                    buf[idx + 2] = (buf[idx + 2] * ia + ab) >> 8

    def shaded_rrect(
        self,
        cx_l: float,
        cy_l: float,
        hw_l: float,
        hh_l: float,
        rad_l: float,
        base_col: tuple[float, float, float],
        hi_col: tuple[float, float, float],
        sh_col: tuple[float, float, float],
        rim_col: tuple[float, float, float] | None = None,
        edge_col: tuple[float, float, float] | None = None,
        edge_px_l: float = 4.5,
        bulge: float = 0.72,
        spec_strength: float = 0.24,
        angle: float = 0.0,
        light_dir: tuple[float, float, float] = (0.58, -0.62, 0.53),
    ) -> None:
        """Sculpted pillowy rounded rectangle using SDF-based 3D shading."""
        s = self.scale
        cx, cy = cx_l * s, cy_l * s
        hw, hh = hw_l * s, hh_l * s
        rad = min(rad_l * s, hw, hh)
        ca, sa = math.cos(-angle), math.sin(-angle)
        bx = abs(hw * ca) + abs(hh * sa) + 2.0
        by = abs(hw * sa) + abs(hh * ca) + 2.0
        x0 = max(0, int(cx - bx))
        x1 = min(self.w, int(cx + bx) + 1)
        y0 = max(0, int(cy - by))
        y1 = min(self.h, int(cy + by) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        buf = self.buf
        stride = self.stride
        ihw, ihh = hw - rad, hh - rad
        r2 = rad * rad
        lx, ly, lz = light_dir
        llen = math.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / llen, ly / llen, lz / llen
        hx, hy, hz = lx, ly, lz + 1.0
        hlen = math.sqrt(hx * hx + hy * hy + hz * hz)
        hx, hy, hz = hx / hlen, hy / hlen, hz / hlen
        br, bg, bb = base_col
        hr, hg, hb = hi_col
        sr, sg, sb = sh_col
        use_rim = rim_col is not None
        rr, rg, rb = rim_col if rim_col is not None else (0.0, 0.0, 0.0)
        use_edge = edge_col is not None
        er, eg, eb = edge_col if edge_col is not None else (0.0, 0.0, 0.0)
        edge_px = max(1.0, edge_px_l * s)
        inv_edge = 1.0 / edge_px
        inv_bevel = 1.0 / max(8.0, min(hw, hh) * bulge)
        inv_hw, inv_hh = 1.0 / hw, 1.0 / hh
        sqrt = math.sqrt

        for y in range(y0, y1):
            dy0 = y - cy
            row_off = y * stride
            lx_b = -dy0 * sa
            ly_b = dy0 * ca
            for x in range(x0, x1):
                dx0 = x - cx
                if angle == 0.0:
                    lx_p, ly_p = dx0, dy0
                else:
                    lx_p = dx0 * ca + lx_b
                    ly_p = dx0 * sa + ly_b
                px, py = abs(lx_p), abs(ly_p)
                if px > hw or py > hh:
                    continue
                qx, qy = px - ihw, py - ihh
                if qx > 0.0 and qy > 0.0:
                    q2 = qx * qx + qy * qy
                    if q2 > r2:
                        continue
                    il = sqrt(q2)
                    d_in = rad - il
                    inv_il = 1.0 / il
                    gx, gy = qx * inv_il, qy * inv_il
                elif qx > qy:
                    d_in = hw - px
                    gx, gy = 1.0, 0.0
                else:
                    d_in = hh - py
                    gx, gy = 0.0, 1.0
                if lx_p < 0.0:
                    gx = -gx
                if ly_p < 0.0:
                    gy = -gy
                t_b = 1.0 - min(1.0, d_in * inv_bevel)
                tb_w = t_b * t_b * 0.65
                nx = gx * tb_w + lx_p * inv_hw * 0.35
                ny = gy * tb_w + ly_p * inv_hh * 0.35
                nz2 = 1.0 - nx * nx - ny * ny
                nz = sqrt(nz2) if nz2 > 0.04 else 0.2
                nl = 1.0 / sqrt(nx * nx + ny * ny + nz * nz)
                nx *= nl
                ny *= nl
                nz *= nl
                if angle != 0.0:
                    wx = nx * ca + ny * sa
                    wy = -nx * sa + ny * ca
                else:
                    wx, wy = nx, ny
                lit = (wx * lx + wy * ly + nz * lz + 0.38) * 0.725
                if lit <= 0.0:
                    r, g, b = sr, sg, sb
                elif lit < 0.5:
                    t = lit * 2.0
                    r, g, b = sr + (br - sr) * t, sg + (bg - sg) * t, sb + (bb - sb) * t
                elif lit < 1.0:
                    t = (lit - 0.5) * 2.0
                    r, g, b = br + (hr - br) * t, bg + (hg - bg) * t, bb + (hb - bb) * t
                else:
                    r, g, b = hr, hg, hb
                if spec_strength > 0.0:
                    ndoth = wx * hx + wy * hy + nz * hz
                    if ndoth > 0.35:
                        sp = _pow_fast_24(ndoth) * spec_strength
                        r += (255.0 - r) * sp
                        g += (252.0 - g) * sp
                        b += (240.0 - b) * sp
                if use_rim and wx < -0.15:
                    rim = (1.0 - nz) * (1.0 - nz) * min(1.0, (-wx - 0.15) * 1.45) * 0.74
                    r += (rr - r) * rim
                    g += (rg - g) * rim
                    b += (rb - b) * rim
                if use_edge and d_in < edge_px:
                    et = 1.0 - d_in * inv_edge
                    et = et * et * 0.64
                    r += (er - r) * et
                    g += (eg - g) * et
                    b += (eb - b) * et
                idx = row_off + x * 3
                buf[idx] = 0 if r < 0 else (255 if r > 255 else int(r + 0.5))
                buf[idx + 1] = 0 if g < 0 else (255 if g > 255 else int(g + 0.5))
                buf[idx + 2] = 0 if b < 0 else (255 if b > 255 else int(b + 0.5))

    # ---- Polygon scanline fill ----

    def fill_polygon(
        self,
        pts_l: list[tuple[float, float]],
        color: tuple[float, float, float],
        alpha: float = 1.0,
    ) -> None:
        if len(pts_l) < 3:
            return
        s = self.scale
        pts = [(x * s, y * s) for x, y in pts_l]
        ys = [p[1] for p in pts]
        y0 = max(0, int(math.floor(min(ys))))
        y1 = min(self.h, int(math.ceil(max(ys))) + 1)
        if y1 <= y0:
            return
        n = len(pts)
        buf = self.buf
        stride = self.stride
        cr, cg, cb = color
        solid = alpha >= 0.999
        cbytes = bytes((int(cr + 0.5), int(cg + 0.5), int(cb + 0.5))) if solid else b""
        ai = int(alpha * 256.0)
        ia = 256 - ai
        ar, ag, ab = int(cr * ai), int(cg * ai), int(cb * ai)
        for y in range(y0, y1):
            yf = y + 0.5
            xs: list[float] = []
            j = n - 1
            for i in range(n):
                xi, yi = pts[i]
                xj, yj = pts[j]
                if (yi <= yf < yj) or (yj <= yf < yi):
                    xs.append(xi + (yf - yi) * (xj - xi) / (yj - yi))
                j = i
            if len(xs) < 2:
                continue
            xs.sort()
            row_off = y * stride
            for k in range(0, len(xs) - 1, 2):
                lx0 = max(0, int(xs[k] + 0.5))
                lx1 = min(self.w, int(xs[k + 1] + 0.5))
                if lx1 <= lx0:
                    continue
                off = row_off + lx0 * 3
                if solid:
                    buf[off : off + (lx1 - lx0) * 3] = cbytes * (lx1 - lx0)
                else:
                    for idx in range(off, off + (lx1 - lx0) * 3, 3):
                        buf[idx] = (buf[idx] * ia + ar) >> 8
                        buf[idx + 1] = (buf[idx + 1] * ia + ag) >> 8
                        buf[idx + 2] = (buf[idx + 2] * ia + ab) >> 8

    def fill_polygon_vgradient(
        self,
        pts_l: list[tuple[float, float]],
        stops: list[tuple[float, tuple[float, float, float]]],
        y_top_l: float | None = None,
        y_bot_l: float | None = None,
        alpha: float = 1.0,
    ) -> None:
        if len(pts_l) < 3:
            return
        s = self.scale
        pts = [(x * s, y * s) for x, y in pts_l]
        ys = [p[1] for p in pts]
        min_y = min(ys) if y_top_l is None else y_top_l * s
        max_y = max(ys) if y_bot_l is None else y_bot_l * s
        inv_dy = 1.0 / max(1.0, max_y - min_y)
        y0 = max(0, int(math.floor(min(ys))))
        y1 = min(self.h, int(math.ceil(max(ys))) + 1)
        if y1 <= y0:
            return
        n = len(pts)
        buf = self.buf
        stride = self.stride
        solid = alpha >= 0.999
        ai = int(alpha * 256.0)
        ia = 256 - ai
        for y in range(y0, y1):
            yf = y + 0.5
            xs: list[float] = []
            j = n - 1
            for i in range(n):
                xi, yi = pts[i]
                xj, yj = pts[j]
                if (yi <= yf < yj) or (yj <= yf < yi):
                    xs.append(xi + (yf - yi) * (xj - xi) / (yj - yi))
                j = i
            if len(xs) < 2:
                continue
            xs.sort()
            cr, cg, cb = sample_stops(stops, clamp01((yf - min_y) * inv_dy))
            row_off = y * stride
            if solid:
                cbytes = bytes((int(cr + 0.5), int(cg + 0.5), int(cb + 0.5)))
                for k in range(0, len(xs) - 1, 2):
                    lx0 = max(0, int(xs[k] + 0.5))
                    lx1 = min(self.w, int(xs[k + 1] + 0.5))
                    if lx1 > lx0:
                        off = row_off + lx0 * 3
                        buf[off : off + (lx1 - lx0) * 3] = cbytes * (lx1 - lx0)
            else:
                ar, ag, ab = int(cr * ai), int(cg * ai), int(cb * ai)
                for k in range(0, len(xs) - 1, 2):
                    lx0 = max(0, int(xs[k] + 0.5))
                    lx1 = min(self.w, int(xs[k + 1] + 0.5))
                    off = row_off + lx0 * 3
                    for idx in range(off, off + (lx1 - lx0) * 3, 3):
                        buf[idx] = (buf[idx] * ia + ar) >> 8
                        buf[idx + 1] = (buf[idx + 1] * ia + ag) >> 8
                        buf[idx + 2] = (buf[idx + 2] * ia + ab) >> 8

    # ---- Capsules / single-pass smooth translucent curves ----

    def fill_capsule(
        self,
        p0_l: tuple[float, float],
        p1_l: tuple[float, float],
        radius_l: float,
        color: tuple[float, float, float],
        alpha: float = 1.0,
    ) -> None:
        s = self.scale
        x0p, y0p = p0_l[0] * s, p0_l[1] * s
        x1p, y1p = p1_l[0] * s, p1_l[1] * s
        rad = max(0.5, radius_l * s)
        r2 = rad * rad
        bx0 = max(0, int(min(x0p, x1p) - rad - 1))
        bx1 = min(self.w, int(max(x0p, x1p) + rad + 2))
        by0 = max(0, int(min(y0p, y1p) - rad - 1))
        by1 = min(self.h, int(max(y0p, y1p) + rad + 2))
        if bx1 <= bx0 or by1 <= by0:
            return
        dx, dy = x1p - x0p, y1p - y0p
        seg_len2 = dx * dx + dy * dy
        inv_len2 = 0.0 if seg_len2 <= 1e-6 else 1.0 / seg_len2
        buf = self.buf
        stride = self.stride
        cr, cg, cb = color
        solid = alpha >= 0.999
        ri, gi, bi = int(cr + 0.5), int(cg + 0.5), int(cb + 0.5)
        ai = int(alpha * 256.0)
        ia = 256 - ai
        ar, ag, ab = int(cr * ai), int(cg * ai), int(cb * ai)
        for y in range(by0, by1):
            py = y + 0.5
            row_off = y * stride
            pdy = py - y0p
            for x in range(bx0, bx1):
                px = x + 0.5
                pdx = px - x0p
                t = (pdx * dx + pdy * dy) * inv_len2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                ddx = pdx - t * dx
                ddy = pdy - t * dy
                if ddx * ddx + ddy * ddy <= r2:
                    idx = row_off + x * 3
                    if solid:
                        buf[idx] = ri
                        buf[idx + 1] = gi
                        buf[idx + 2] = bi
                    else:
                        buf[idx] = (buf[idx] * ia + ar) >> 8
                        buf[idx + 1] = (buf[idx + 1] * ia + ag) >> 8
                        buf[idx + 2] = (buf[idx + 2] * ia + ab) >> 8

    def stroke_curve_smooth(
        self,
        pts_l: list[tuple[float, float]],
        radius_l: float,
        color: tuple[float, float, float],
        alpha: float = 1.0,
    ) -> None:
        """Single-pass distance-to-polyline stroke (no beaded overlap artifacts!)."""
        if len(pts_l) < 2:
            return
        s = self.scale
        pts = [(x * s, y * s) for x, y in pts_l]
        rad = max(0.7, radius_l * s)
        r_outer = rad + 1.0
        r_outer2 = r_outer * r_outer
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        bx0 = max(0, int(min(xs) - r_outer - 1))
        bx1 = min(self.w, int(max(xs) + r_outer + 2))
        by0 = max(0, int(min(ys) - r_outer - 1))
        by1 = min(self.h, int(max(ys) + r_outer + 2))
        if bx1 <= bx0 or by1 <= by0:
            return
        segs = []
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            dx, dy = x1 - x0, y1 - y0
            l2 = dx * dx + dy * dy
            segs.append((x0, y0, dx, dy, 0.0 if l2 <= 1e-6 else 1.0 / l2))
        buf = self.buf
        stride = self.stride
        cr, cg, cb = color
        for y in range(by0, by1):
            py = y + 0.5
            row_off = y * stride
            for x in range(bx0, bx1):
                px = x + 0.5
                min_d2 = r_outer2 + 1.0
                for x0, y0, dx, dy, inv_l2 in segs:
                    pdx = px - x0
                    pdy = py - y0
                    t = (pdx * dx + pdy * dy) * inv_l2
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    ddx = pdx - t * dx
                    ddy = pdy - t * dy
                    d2 = ddx * ddx + ddy * ddy
                    if d2 < min_d2:
                        min_d2 = d2
                if min_d2 <= r_outer2:
                    d = math.sqrt(min_d2)
                    cov = clamp01(r_outer - d)
                    a = cov * alpha
                    ia = 1.0 - a
                    idx = row_off + x * 3
                    buf[idx] = int(buf[idx] * ia + cr * a + 0.5)
                    buf[idx + 1] = int(buf[idx + 1] * ia + cg * a + 0.5)
                    buf[idx + 2] = int(buf[idx + 2] * ia + cb * a + 0.5)

    def shaded_capsule(
        self,
        p0_l: tuple[float, float],
        p1_l: tuple[float, float],
        radius_l: float,
        base_col: tuple[float, float, float],
        hi_col: tuple[float, float, float],
        sh_col: tuple[float, float, float],
        edge_col: tuple[float, float, float] | None = None,
        light_dir: tuple[float, float, float] = (0.58, -0.62, 0.53),
        spec_strength: float = 0.22,
    ) -> None:
        s = self.scale
        x0p, y0p = p0_l[0] * s, p0_l[1] * s
        x1p, y1p = p1_l[0] * s, p1_l[1] * s
        rad = max(1.0, radius_l * s)
        r2 = rad * rad
        inv_r = 1.0 / rad
        bx0 = max(0, int(min(x0p, x1p) - rad - 1))
        bx1 = min(self.w, int(max(x0p, x1p) + rad + 2))
        by0 = max(0, int(min(y0p, y1p) - rad - 1))
        by1 = min(self.h, int(max(y0p, y1p) + rad + 2))
        if bx1 <= bx0 or by1 <= by0:
            return
        dx, dy = x1p - x0p, y1p - y0p
        seg_len2 = dx * dx + dy * dy
        inv_l2 = 0.0 if seg_len2 <= 1e-6 else 1.0 / seg_len2
        lx, ly, lz = light_dir
        llen = math.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / llen, ly / llen, lz / llen
        hx, hy, hz = lx, ly, lz + 1.0
        hlen = math.sqrt(hx * hx + hy * hy + hz * hz)
        hx, hy, hz = hx / hlen, hy / hlen, hz / hlen
        br, bg, bb = base_col
        hr, hg, hb = hi_col
        sr, sg, sb = sh_col
        use_edge = edge_col is not None
        er, eg, eb = edge_col if edge_col is not None else (0.0, 0.0, 0.0)
        buf = self.buf
        stride = self.stride
        sqrt = math.sqrt
        for y in range(by0, by1):
            py = y + 0.5
            row_off = y * stride
            pdy = py - y0p
            for x in range(bx0, bx1):
                px = x + 0.5
                pdx = px - x0p
                t = (pdx * dx + pdy * dy) * inv_l2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                ddx = (pdx - t * dx) * inv_r
                ddy = (pdy - t * dy) * inv_r
                d2 = ddx * ddx + ddy * ddy
                if d2 > 1.0:
                    continue
                nz = sqrt(1.0 - d2)
                lit = (ddx * lx + ddy * ly + nz * lz + 0.35) * 0.74
                if lit <= 0.0:
                    r, g, b = sr, sg, sb
                elif lit < 0.5:
                    u = lit * 2.0
                    r, g, b = sr + (br - sr) * u, sg + (bg - sg) * u, sb + (bb - sb) * u
                elif lit < 1.0:
                    u = (lit - 0.5) * 2.0
                    r, g, b = br + (hr - br) * u, bg + (hg - bg) * u, bb + (hb - bb) * u
                else:
                    r, g, b = hr, hg, hb
                if spec_strength > 0.0:
                    ndoth = ddx * hx + ddy * hy + nz * hz
                    if ndoth > 0.3:
                        sp = _pow_fast_18(ndoth) * spec_strength
                        r += (255.0 - r) * sp
                        g += (252.0 - g) * sp
                        b += (240.0 - b) * sp
                if use_edge and d2 > 0.72:
                    et = clamp01((sqrt(d2) - 0.85) / 0.15)
                    et = et * et * 0.58
                    r += (er - r) * et
                    g += (eg - g) * et
                    b += (eb - b) * et
                idx = row_off + x * 3
                buf[idx] = 0 if r < 0 else (255 if r > 255 else int(r + 0.5))
                buf[idx + 1] = 0 if g < 0 else (255 if g > 255 else int(g + 0.5))
                buf[idx + 2] = 0 if b < 0 else (255 if b > 255 else int(b + 0.5))

    def downsample_2x(self) -> bytearray:
        w2 = self.w
        h2 = self.h
        out_w = w2 // 2
        out_h = h2 // 2
        out = bytearray(out_w * out_h * 3)
        buf = self.buf
        stride = self.stride
        out_stride = out_w * 3
        for y in range(out_h):
            r0 = buf[y * 2 * stride : (y * 2 + 1) * stride]
            r1 = buf[(y * 2 + 1) * stride : (y * 2 + 2) * stride]
            row_out = bytearray(out_stride)
            for ch in (0, 1, 2):
                a0 = r0[ch::6]
                a1 = r0[ch + 3 :: 6]
                b0 = r1[ch::6]
                b1 = r1[ch + 3 :: 6]
                row_out[ch::3] = bytes(
                    (p0 + p1 + p2 + p3 + 2) >> 2 for p0, p1, p2, p3 in zip(a0, a1, b0, b1)
                )
            out[y * out_stride : (y + 1) * out_stride] = row_out
        return out


# ---- PNG writer (pure stdlib: zlib + struct) ----

def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def write_png_rgb(path: str, width: int, height: int, rgb: bytearray) -> None:
    stride = width * 3
    out_stride = stride + 1
    raw = bytearray(out_stride * height)
    for y in range(height):
        src_off = y * stride
        dst_off = y * out_stride
        raw[dst_off] = 1  # Sub filter
        row = rgb[src_off : src_off + stride]
        raw[dst_off + 1 : dst_off + 4] = row[:3]
        raw[dst_off + 4 : dst_off + out_stride] = bytes(
            (a - b) & 0xFF for a, b in zip(row[3:], row[:-3])
        )
    compressed = zlib.compress(bytes(raw), level=6)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", compressed) + _png_chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


# ---- Scene Layers ----

def draw_background(cv: Canvas, rng: random.Random) -> None:
    # Slightly richer warm cream-to-peach wall so sunlit window halo & white flour POP
    cv.fill_vgradient(
        0,
        720,
        [
            (0.0, (246, 224, 194)),
            (0.38, (238, 200, 162)),
            (0.75, (226, 170, 128)),
            (1.0, (210, 146, 104)),
        ],
    )
    # Soft warm plaster variation
    for _ in range(14):
        x = rng.uniform(0, 1024)
        y = rng.uniform(0, 680)
        rx = rng.uniform(95, 225)
        ry = rng.uniform(65, 155)
        col = (255, 236, 205) if rng.random() > 0.48 else (202, 142, 98)
        cv.soft_ellipse(x, y, rx, ry, col, alpha=rng.uniform(0.06, 0.12), power=1.7)

    # Soft warm halo behind arched window
    cv.soft_ellipse(478, 415, 365, 345, (255, 238, 192), alpha=0.52, power=2.0)

    # Arched window frame (subtle warm plaster bevel)
    wx, wy_top, ww, wy_bot = 478.0, 96.0, 464.0, 720.0
    arch_r = ww * 0.5
    arch_cy = wy_top + arch_r
    cv.fill_ellipse(wx, arch_cy, arch_r + 16, arch_r + 16, (200, 146, 108), alpha=0.68)
    cv.fill_rrect(wx, (arch_cy + wy_bot) * 0.5, arch_r + 16, (wy_bot - arch_cy) * 0.5, 4, (200, 146, 108), alpha=0.68)

    # Bright sunlit arched glass area
    arch_poly: list[tuple[float, float]] = []
    for i in range(41):
        ang = math.pi + (math.pi * i) / 40.0
        arch_poly.append((wx + math.cos(ang) * arch_r, arch_cy + math.sin(ang) * arch_r))
    arch_poly.append((wx + arch_r, wy_bot))
    arch_poly.append((wx - arch_r, wy_bot))
    cv.fill_polygon_vgradient(
        arch_poly,
        [
            (0.0, (255, 249, 224)),
            (0.35, (255, 236, 186)),
            (0.75, (252, 214, 148)),
            (1.0, (244, 192, 128)),
        ],
        y_top_l=wy_top,
        y_bot_l=wy_bot,
    )
    # Soft golden sun bloom inside upper right of window
    cv.soft_ellipse(602, 235, 230, 195, (255, 253, 238), alpha=0.64, power=2.0)

    # Subtle low-contrast window mullions
    mullion_col = (238, 196, 148)
    cv.fill_rrect(wx, 412, 5.5, 315, 2, mullion_col, alpha=0.44)
    cv.fill_rrect(wx, 345, arch_r, 5.5, 2, mullion_col, alpha=0.40)
    cv.fill_rrect(wx, 540, arch_r, 5.5, 2, mullion_col, alpha=0.38)

    # Soft diagonal light beams from upper right
    cv.fill_polygon([(715, 0), (885, 0), (470, 720), (305, 720)], (255, 246, 212), alpha=0.10)
    cv.fill_polygon([(598, 0), (682, 0), (242, 720), (150, 720)], (255, 244, 206), alpha=0.07)


def draw_background_hints(cv: Canvas) -> None:
    """Two minimal, low-contrast kitchen props kept soft and quiet."""
    # Left floating shelf + two simple ceramic jars
    shelf_col = (192, 138, 102)
    cv.soft_ellipse(134, 290, 88, 16, (166, 112, 80), alpha=0.24, power=1.8)
    cv.fill_rrect(134, 276, 82, 8.5, 4, shelf_col, alpha=0.76)
    cv.fill_rrect(134, 270, 82, 3.0, 2, (232, 190, 152), alpha=0.58)

    # Jar 1 (muted terracotta with cream lid)
    cv.fill_rrect(100, 232, 22, 36, 10, (206, 148, 114), alpha=0.72)
    cv.fill_rrect(100, 195, 16, 6, 3, (236, 216, 188), alpha=0.74)
    cv.soft_ellipse(107, 226, 8, 20, (248, 218, 188), alpha=0.28, power=1.6)

    # Jar 2 (shorter, muted sage with warm wood lid)
    cv.fill_rrect(156, 244, 24, 24, 11, (176, 176, 142), alpha=0.66)
    cv.fill_rrect(156, 219, 17, 5.5, 3, (172, 132, 98), alpha=0.68)
    cv.soft_ellipse(163, 240, 8, 12, (232, 228, 198), alpha=0.26, power=1.6)

    # Right hanging utensils silhouette (spoon + whisk)
    rail_col = (184, 134, 100)
    cv.fill_rrect(900, 198, 66, 4.5, 2, rail_col, alpha=0.58)
    cv.fill_ellipse(882, 198, 6, 6, (172, 122, 90), alpha=0.62)
    cv.fill_ellipse(918, 198, 6, 6, (172, 122, 90), alpha=0.62)
    sp_col = (188, 134, 98)
    cv.fill_capsule((882, 202), (882, 316), 4.5, sp_col, alpha=0.54)
    cv.fill_ellipse(882, 338, 17, 25, sp_col, alpha=0.54)
    cv.fill_capsule((918, 202), (918, 286), 3.8, (178, 130, 100), alpha=0.44)
    for ox in (-10, 0, 10):
        pts = quad_bezier((918, 286), (918 + ox * 1.9, 326), (918, 344), 16)
        cv.stroke_curve_smooth(pts, 1.8, (178, 130, 100), alpha=0.42)


def draw_counter(cv: Canvas, rng: random.Random) -> None:
    # Subtle warm backsplash molding strip
    cv.fill_vgradient(
        696,
        718,
        [
            (0.0, (226, 176, 134)),
            (0.25, (240, 198, 156)),
            (1.0, (172, 114, 74)),
        ],
    )
    # Rich roasted honey-walnut wooden counter surface
    cv.fill_vgradient(
        718,
        1024,
        [
            (0.0, (186, 124, 74)),
            (0.20, (170, 108, 62)),
            (0.58, (142, 84, 46)),
            (1.0, (98, 56, 30)),
        ],
    )
    # Subtle warm edge bounce highlight
    cv.fill_vgradient(718, 728, [(0.0, (232, 176, 116)), (1.0, (186, 124, 74))], alpha=0.48)

    # Organic horizontal wood grain streaks (single-pass smooth strokes)
    for i in range(24):
        y_base = 730 + i * 12.2 + rng.uniform(-2.5, 2.5)
        amp = rng.uniform(1.4, 4.0)
        phase = rng.uniform(0.0, math.tau)
        pts = [(-20 + k * 76, y_base + math.sin((-20 + k * 76) * 0.008 + phase) * amp) for k in range(15)]
        col = (90, 48, 24) if i % 2 == 0 else (210, 148, 92)
        cv.stroke_curve_smooth(pts, rng.uniform(0.9, 2.2), col, alpha=rng.uniform(0.08, 0.14))

    # Plank seam
    cv.stroke_curve_smooth([(0, 856), (1024, 862)], 1.5, (76, 40, 20), alpha=0.22)
    cv.stroke_curve_smooth([(0, 858.5), (1024, 864.5)], 1.0, (214, 156, 102), alpha=0.14)

    # Sunlit patch on counter
    cv.soft_ellipse(630, 785, 290, 90, (255, 218, 154), alpha=0.24, power=2.0)

    # Grounding contact shadows
    cv.soft_ellipse(456, 892, 184, 34, (64, 32, 14), alpha=0.50, power=1.7)
    cv.soft_ellipse(456, 894, 120, 20, (50, 22, 10), alpha=0.38, power=1.9)
    cv.soft_ellipse(822, 850, 128, 28, (64, 32, 14), alpha=0.48, power=1.8)


def draw_flour_spill_and_sack(cv: Canvas, rng: random.Random) -> None:
    """Organic cloth flour sack lying on its side with a generous powdery spill."""
    fl_hi = (255, 251, 242)
    fl_mid = (242, 232, 214)
    fl_sh = (206, 188, 166)

    # Soft feathered dusty halo stretching from sack mouth across to the robot's boots
    cv.soft_ellipse(640, 870, 250, 56, fl_mid, alpha=0.42, power=1.6)
    cv.soft_ellipse(540, 888, 168, 40, fl_hi, alpha=0.46, power=1.6)

    # Sculpted organic spilled flour pile polygon (layered soft ridges, NOT a shiny disk)
    spill_pts = (
        cubic_bezier((748, 822), (710, 808), (668, 822), (636, 842), 18)[:-1]
        + cubic_bezier((636, 842), (602, 858), (578, 874), (620, 882), 18)[:-1]
        + cubic_bezier((620, 882), (674, 890), (748, 884), (772, 856), 18)[:-1]
        + quad_bezier((772, 856), (768, 832), (748, 822), 10)[:-1]
    )
    cv.fill_polygon_vgradient(
        spill_pts,
        [(0.0, fl_hi), (0.55, fl_mid), (1.0, fl_sh)],
        y_top_l=814,
        y_bot_l=886,
        alpha=0.92,
    )
    cv.soft_ellipse(706, 846, 56, 22, fl_hi, alpha=0.82, power=1.6)
    cv.soft_ellipse(650, 864, 48, 18, fl_hi, alpha=0.72, power=1.6)
    cv.soft_ellipse(696, 874, 62, 10, (192, 172, 148), alpha=0.35, power=1.8)

    # Scattered flour specks & tiny powder clumps across counter
    for _ in range(135):
        fx = rng.uniform(195, 920)
        fy = rng.uniform(795, 950)
        if abs(fx - 595) > 250 and rng.random() > 0.35:
            continue
        rad = rng.uniform(1.1, 3.8)
        cv.fill_ellipse(fx, fy, rad, rad * 0.52, fl_hi, alpha=rng.uniform(0.32, 0.84))

    # ---- Soft lumpy cloth flour sack (flattened resting bottom, pleated mouth!) ----
    sack_outline = (
        # Top curved back from open mouth rightwards
        cubic_bezier((748, 790), (772, 744), (864, 728), (918, 746), 24)[:-1]
        # Right pinched bottom corner ear
        + cubic_bezier((918, 746), (944, 756), (948, 780), (932, 798), 16)[:-1]
        + cubic_bezier((932, 798), (944, 816), (936, 840), (906, 848), 16)[:-1]
        # Flattened heavy bottom pressed along the counter
        + cubic_bezier((906, 848), (852, 858), (778, 858), (742, 842), 20)[:-1]
        # Left cuff closing back to top
        + cubic_bezier((742, 842), (728, 824), (732, 800), (748, 790), 14)[:-1]
    )
    # Shadow tucked directly under sack
    cv.soft_ellipse(836, 852, 98, 18, (62, 30, 14), alpha=0.45, power=1.7)

    cv.fill_polygon_vgradient(
        sack_outline,
        [
            (0.0, (242, 226, 198)),
            (0.45, (224, 202, 170)),
            (0.82, (186, 158, 126)),
            (1.0, (148, 120, 92)),
        ],
        y_top_l=730,
        y_bot_l=858,
    )
    # Subtle soft volume highlight on upper plump side + fabric sag crease
    cv.soft_ellipse(856, 770, 62, 26, (254, 244, 224), alpha=0.45, power=1.8, angle=-0.12)
    cv.stroke_curve_smooth(
        quad_bezier((798, 752), (812, 788), (804, 826), 16),
        3.2, (158, 128, 98), alpha=0.36,
    )
    cv.stroke_curve_smooth(
        quad_bezier((846, 796), (882, 806), (918, 796), 16),
        3.0, (150, 120, 90), alpha=0.32,
    )
    # Muted coral woven bakery stripe band following the cloth curve (NO text!)
    stripe_top = cubic_bezier((812, 742), (828, 740), (836, 739), (848, 739), 8)
    stripe_bot = cubic_bezier((848, 854), (836, 854), (826, 854), (814, 854), 8)
    stripe_l = quad_bezier((812, 742), (824, 798), (814, 854), 16)
    stripe_r = quad_bezier((848, 739), (862, 796), (848, 854), 16)
    stripe_poly = stripe_l + stripe_bot[1:] + list(reversed(stripe_r[:-1])) + list(reversed(stripe_top[1:-1]))
    cv.fill_polygon(stripe_poly, (194, 96, 76), alpha=0.56)

    # Subtle seam stitch near bottom right corner
    for k in range(5):
        sy = 758 + k * 14
        cv.fill_capsule((912, sy), (916, sy + 7), 1.2, (156, 128, 98), alpha=0.55)

    # Soft cloth rim contour
    cv.stroke_curve_smooth(sack_outline + [sack_outline[0]], 1.8, (124, 94, 68), alpha=0.45)

    # Folded pleated open cloth mouth facing the spill
    cuff_outer = (
        cubic_bezier((746, 782), (766, 774), (778, 796), (768, 822), 14)[:-1]
        + cubic_bezier((768, 822), (758, 844), (734, 848), (728, 828), 14)[:-1]
        + cubic_bezier((728, 828), (722, 804), (730, 788), (746, 782), 12)[:-1]
    )
    cv.fill_polygon_vgradient(
        cuff_outer,
        [(0.0, (240, 224, 198)), (0.6, (212, 188, 158)), (1.0, (168, 140, 110))],
        y_top_l=774,
        y_bot_l=848,
    )
    cv.stroke_curve_smooth(cuff_outer + [cuff_outer[0]], 1.6, (128, 98, 72), alpha=0.42)
    # Dark interior bag opening + heaped flour pouring out
    cv.fill_ellipse(744, 814, 13, 22, (126, 98, 72), alpha=0.92, angle=0.18)
    cv.soft_ellipse(734, 822, 22, 18, fl_hi, alpha=0.96, power=1.4)
    cv.soft_ellipse(716, 834, 24, 16, fl_hi, alpha=0.92, power=1.4)


def draw_robot_legs_and_body(cv: Canvas, cx: float) -> None:
    enamel_hi = (255, 252, 244)
    enamel_base = (242, 230, 212)
    enamel_sh = (196, 174, 150)
    enamel_edge = (146, 118, 94)
    rim_warm = (255, 244, 218)

    teal_hi = (98, 186, 178)
    teal_base = (50, 130, 128)
    teal_sh = (26, 80, 84)
    teal_edge = (20, 56, 60)

    # Short chubby legs & rounded boots
    for side in (-1, 1):
        lx = cx + side * 66
        cv.shaded_rrect(
            lx, 834, 24, 28, 18,
            base_col=enamel_base, hi_col=enamel_hi, sh_col=enamel_sh,
            rim_col=rim_warm, edge_col=enamel_edge, edge_px_l=3.5, spec_strength=0.22,
        )
        cv.shaded_ellipse(
            lx + side * 8, 870, 44, 24,
            base_col=teal_base, hi_col=teal_hi, sh_col=teal_sh,
            rim_col=(186, 230, 220), edge_col=teal_edge, edge_width=0.11,
            spec_strength=0.26, angle=side * 0.06,
        )
        cv.fill_ellipse(lx + side * 8, 882, 38, 10, enamel_base, alpha=0.90, angle=side * 0.06)

    # Chubby pear-shaped torso
    cv.shaded_ellipse(
        cx, 708, 138, 128,
        base_col=enamel_base, hi_col=enamel_hi, sh_col=enamel_sh,
        rim_col=rim_warm, edge_col=enamel_edge, edge_width=0.075,
        spec_strength=0.28,
    )
    # Shoulder joint sockets
    for side in (-1, 1):
        cv.shaded_ellipse(
            cx + side * 124, 636, 30, 30,
            base_col=enamel_base, hi_col=enamel_hi, sh_col=enamel_sh,
            rim_col=rim_warm, edge_col=enamel_edge, edge_width=0.12,
            spec_strength=0.24,
        )

    # Teal apron straps curving cleanly over shoulders
    for side in (-1, 1):
        strap = quad_bezier((cx + side * 66, 628), (cx + side * 96, 598), (cx + side * 116, 622), 18)
        cv.stroke_curve_smooth(strap, 9.5, teal_base)
        cv.stroke_curve_smooth(strap, 3.0, teal_hi, alpha=0.45)

    # Soft draped coral waist ribbon ties curving gently along belly sides
    for side in (-1, 1):
        tie_loop = quad_bezier((cx + side * 98, 694), (cx + side * 126, 686), (cx + side * 128, 706), 14)
        tie_tail = quad_bezier((cx + side * 102, 698), (cx + side * 122, 718), (cx + side * 118, 738), 14)
        cv.stroke_curve_smooth(tie_tail, 7.2, (206, 86, 66))
        cv.stroke_curve_smooth(tie_loop, 7.8, (234, 118, 92))
        cv.stroke_curve_smooth(tie_loop, 2.5, (255, 174, 144), alpha=0.42)

    # Teal kitchen apron across the front belly
    cv.shaded_rrect(
        cx, 728, 104, 92, 54,
        base_col=teal_base, hi_col=teal_hi, sh_col=teal_sh,
        rim_col=(188, 232, 222), edge_col=teal_edge, edge_px_l=4.0,
        bulge=0.62, spec_strength=0.15,
    )
    # Apron bib upper rounded flap
    cv.shaded_rrect(
        cx, 654, 68, 44, 22,
        base_col=teal_base, hi_col=teal_hi, sh_col=teal_sh,
        rim_col=(188, 232, 222), edge_col=teal_edge, edge_px_l=3.2,
        bulge=0.65, spec_strength=0.16,
    )

    # Front apron pocket (lowered slightly so flour handprint gets clean breathing room above!)
    cv.shaded_rrect(
        cx, 766, 56, 33, 14,
        base_col=(42, 114, 114), hi_col=(74, 158, 154), sh_col=(24, 70, 74),
        edge_col=teal_edge, edge_px_l=2.8, spec_strength=0.10,
    )
    # Clean cream stitching dashes along pocket rim
    for i in range(11):
        sx = cx - 46 + i * 9.2
        cv.fill_capsule((sx, 740), (sx + 4.4, 740), 1.3, (242, 224, 188), alpha=0.84)
    cv.fill_rrect(cx + 42, 739, 9, 4, 2, (242, 128, 96), alpha=0.92)

    # Glowing warm heart status light on apron bib
    hx, hy = cx, 650.0
    cv.additive_glow(hx, hy, 52, 46, (255, 160, 88), intensity=0.32)
    heart_outer: list[tuple[float, float]] = []
    heart_inner: list[tuple[float, float]] = []
    for i in range(48):
        t = (i / 48.0) * math.tau
        px = 16.0 * (math.sin(t) ** 3)
        py = -(13.0 * math.cos(t) - 5.0 * math.cos(2.0 * t) - 2.0 * math.cos(3.0 * t) - math.cos(4.0 * t))
        heart_outer.append((hx + px * 1.48, hy + py * 1.48))
        heart_inner.append((hx + px * 1.18, hy + py * 1.18))
    cv.fill_polygon(heart_outer, (248, 234, 210), alpha=0.96)
    cv.fill_polygon(heart_inner, (255, 130, 82), alpha=1.0)
    cv.soft_ellipse(hx + 5, hy - 5, 8, 7, (255, 228, 174), alpha=0.85, power=1.8)
    cv.fill_ellipse(hx + 6, hy - 7, 3.8, 2.8, (255, 250, 236), alpha=0.92)

    # Neck collar ring
    cv.shaded_rrect(
        cx, 594, 72, 16, 12,
        base_col=(222, 206, 186), hi_col=(248, 238, 222), sh_col=(168, 146, 122),
        edge_col=enamel_edge, edge_px_l=2.5, spec_strength=0.20,
    )


def draw_robot_arms(cv: Canvas, cx: float, tray_cx: float, tray_cy: float, tray_hw: float, tray_angle: float) -> None:
    enamel_hi = (255, 252, 244)
    enamel_base = (242, 230, 212)
    enamel_sh = (196, 174, 150)
    enamel_edge = (148, 120, 96)
    teal_hi = (98, 186, 178)
    teal_base = (50, 130, 128)
    teal_sh = (26, 80, 84)

    l_hand = rot_pt(tray_cx - tray_hw + 18, tray_cy + 16, tray_cx, tray_cy, tray_angle)
    r_hand = rot_pt(tray_cx + tray_hw - 18, tray_cy + 16, tray_cx, tray_cy, tray_angle)

    # Left arm (wide joyful curve opening breathing room around antenna!)
    l_shoulder = (cx - 126.0, 628.0)
    l_elbow = (cx - 228.0, 492.0)
    cv.shaded_capsule(l_shoulder, l_elbow, 26.0, enamel_base, enamel_hi, enamel_sh, enamel_edge)
    cv.shaded_capsule(l_elbow, l_hand, 23.0, enamel_base, enamel_hi, enamel_sh, enamel_edge)
    cv.shaded_ellipse(l_elbow[0], l_elbow[1], 26, 26, enamel_base, enamel_hi, enamel_sh, edge_col=enamel_edge, edge_width=0.12)
    cv.fill_capsule((l_hand[0] - 8, l_hand[1] + 24), (l_hand[0] + 10, l_hand[1] + 22), 14, teal_base)

    # Right arm (slightly lower/wider bracing the heavy ballooned side!)
    r_shoulder = (cx + 126.0, 628.0)
    r_elbow = (cx + 226.0, 510.0)
    cv.shaded_capsule(r_shoulder, r_elbow, 26.0, enamel_base, enamel_hi, enamel_sh, enamel_edge)
    cv.shaded_capsule(r_elbow, r_hand, 23.0, enamel_base, enamel_hi, enamel_sh, enamel_edge)
    cv.shaded_ellipse(r_elbow[0], r_elbow[1], 26, 26, enamel_base, enamel_hi, enamel_sh, edge_col=enamel_edge, edge_width=0.12)
    cv.fill_capsule((r_hand[0] - 10, r_hand[1] + 22), (r_hand[0] + 8, r_hand[1] + 24), 14, teal_base)

    for hx, hy in (l_hand, r_hand):
        cv.shaded_ellipse(
            hx, hy + 2, 26, 22,
            base_col=teal_base, hi_col=teal_hi, sh_col=teal_sh,
            rim_col=(186, 230, 220), edge_col=(20, 56, 60), edge_width=0.13,
            spec_strength=0.22,
        )


def draw_tray_and_loaf(
    cv: Canvas,
    rng: random.Random,
    tray_cx: float,
    tray_cy: float,
    tray_hw: float,
    tray_angle: float,
) -> None:
    """Hilariously lopsided authentic sourdough loaf on a tilted baking tray."""
    def tpt(lx: float, ly: float) -> tuple[float, float]:
        return rot_pt(tray_cx + lx, tray_cy + ly, tray_cx, tray_cy, tray_angle)

    # Ruffled parchment paper peeking beneath the loaf
    parch_local = [
        (-176, -4), (-198, -22), (-154, -30), (148, -28), (196, -18), (176, -4),
    ]
    cv.fill_polygon([tpt(x, y) for x, y in parch_local], (248, 236, 210), alpha=0.94)
    cv.stroke_curve_smooth([tpt(-196, -21), tpt(-152, -29)], 1.4, (206, 182, 148), alpha=0.68)
    cv.stroke_curve_smooth([tpt(146, -27), tpt(194, -17)], 1.4, (206, 182, 148), alpha=0.68)

    # ---- Authentic lopsided sourdough boule/batard contour ----
    # Left side = collapsed pancake slouch; Right side = wildly over-proofed towering dome!
    c1 = cubic_bezier((-194, -12), (-206, -54), (-166, -80), (-118, -78), 22)
    c2 = cubic_bezier((-118, -78), (-82, -76), (-62, -108), (-34, -158), 20)
    c3 = cubic_bezier((-34, -158), (14, -248), (168, -264), (212, -162), 34)
    c4 = cubic_bezier((212, -162), (242, -96), (218, -24), (178, -10), 24)
    c5 = quad_bezier((178, -10), (0, -2), (-194, -12), 20)
    loaf_local = c1[:-1] + c2[:-1] + c3[:-1] + c4[:-1] + c5[:-1]
    loaf_world = [tpt(x, y) for x, y in loaf_local]

    # Rich matte golden-brown crust gradient
    cv.fill_polygon_vgradient(
        loaf_world,
        [
            (0.0, (238, 174, 86)),
            (0.32, (208, 128, 54)),
            (0.68, (162, 84, 34)),
            (1.0, (104, 48, 20)),
        ],
        y_top_l=tray_cy - 256,
        y_bot_l=tray_cy + 16,
    )

    # Volumetric golden dome shading (MATTE bread, soft warm lighting!)
    cv.soft_ellipse(*tpt(88, -126), 138, 124, (214, 132, 54), alpha=0.52, power=1.6, angle=tray_angle + 0.12)
    cv.soft_ellipse(*tpt(112, -172), 94, 72, (248, 194, 108), alpha=0.60, power=1.9, angle=tray_angle + 0.22)
    # Soft matte warm-golden light on slumped left shoulder (NO glossy plastic highlight!)
    cv.soft_ellipse(*tpt(-132, -56), 54, 24, (232, 166, 86), alpha=0.40, power=1.8, angle=tray_angle - 0.10)
    # Deep toasted belly/underside near tray
    cv.soft_ellipse(*tpt(20, -28), 178, 34, (88, 38, 16), alpha=0.48, power=1.7, angle=tray_angle)
    # Soft slump crease folds between flat side and ballooned side
    cv.stroke_curve_smooth([tpt(-114, -74), tpt(-88, -56), tpt(-68, -28)], 4.2, (102, 46, 18), alpha=0.46)
    cv.stroke_curve_smooth([tpt(-80, -82), tpt(-54, -64), tpt(-38, -36)], 3.2, (112, 52, 22), alpha=0.38)
    # Gentle warm rim light along slumped left edge
    cv.stroke_curve_smooth([tpt(-192, -32), tpt(-176, -62), tpt(-138, -74)], 4.0, (255, 214, 146), alpha=0.38)

    # Diagonal classic sourdough scored "ear" slash (definitely NOT a frown/face!)
    s_top = [tpt(x, y) for x, y in cubic_bezier((2, -98), (38, -162), (104, -206), (170, -196), 24)]
    s_bot = [tpt(x, y) for x, y in cubic_bezier((12, -88), (52, -138), (112, -176), (168, -184), 24)]
    s_mid = [tpt(x, y) for x, y in cubic_bezier((8, -94), (46, -150), (108, -190), (168, -190), 24)]
    # Dark toasted crevice beneath ear lip
    cv.stroke_curve_smooth(s_bot, 5.2, (98, 44, 18), alpha=0.58)
    cv.fill_polygon(s_top + list(reversed(s_bot)), (248, 226, 174), alpha=0.95)
    cv.stroke_curve_smooth(s_mid, 3.8, (232, 192, 122), alpha=0.68)
    # Crispy golden curled ear edge on top lip
    cv.stroke_curve_smooth(s_top, 3.4, (132, 66, 26), alpha=0.52)
    cv.stroke_curve_smooth([tpt(x, y - 3.5) for x, y in cubic_bezier((10, -104), (44, -166), (108, -208), (168, -198), 20)], 2.2, (255, 236, 194), alpha=0.72)

    # Delicate diagonal wheat-stalk scoring tick on the slumped left lobe
    cv.stroke_curve_smooth([tpt(-160, -64), tpt(-126, -54)], 4.0, (242, 214, 158), alpha=0.78)
    cv.stroke_curve_smooth([tpt(-162, -60), tpt(-128, -50)], 2.0, (116, 56, 24), alpha=0.42)

    # Asymmetrical slightly over-toasted dark spots (NOT symmetrical eyes!)
    for lx, ly, rx, ry, al in (
        (162, -214, 24, 10, 0.42),
        (194, -184, 15, 11, 0.36),
        (114, -230, 14, 7, 0.30),
        (206, -110, 14, 22, 0.28),
        (146, -98, 12, 8, 0.22),
    ):
        cv.soft_ellipse(*tpt(lx, ly), rx, ry, (88, 34, 12), alpha=al, power=1.8, angle=tray_angle + 0.42)

    # Crust blister bubbles & bread crumb speckles
    for _ in range(54):
        lx = rng.uniform(-176, 198)
        ly = rng.uniform(-210, -28)
        if lx < -42 and ly < -72:
            continue
        if lx > -10 and ((lx - 90) / 122.0) ** 2 + ((ly + 128) / 118.0) ** 2 > 0.86:
            continue
        px, py = tpt(lx, ly)
        rad = rng.uniform(1.8, 5.0)
        col = (244, 200, 128) if rng.random() > 0.46 else (112, 52, 20)
        cv.soft_ellipse(px, py, rad, rad * 0.72, col, alpha=rng.uniform(0.20, 0.46), power=1.6)

    # Soft powdery flour dusting smeared across the crust
    for lx, ly, rx, ry, al in (
        (24, -128, 34, 14, 0.46),
        (92, -148, 36, 15, 0.42),
        (146, -122, 32, 16, 0.36),
        (-134, -64, 30, 11, 0.46),
        (68, -206, 26, 10, 0.32),
    ):
        cv.soft_ellipse(*tpt(lx, ly), rx, ry, (254, 248, 234), alpha=al, power=1.8, angle=tray_angle - 0.18)

    # ---- Baking tray (gunmetal-bronze with rolled rim & handles) ----
    cv.shaded_rrect(
        tray_cx, tray_cy, tray_hw, 14, 7,
        base_col=(82, 74, 72), hi_col=(140, 126, 116), sh_col=(42, 36, 36),
        edge_col=(28, 24, 24), edge_px_l=2.2, spec_strength=0.35, angle=tray_angle,
    )
    cv.stroke_curve_smooth([tpt(-tray_hw + 12, -5), tpt(tray_hw - 12, -5)], 2.2, (234, 216, 194), alpha=0.60)
    for sgn in (-1, 1):
        cv.fill_capsule(tpt(sgn * (tray_hw - 2), -2), tpt(sgn * (tray_hw + 16), -8), 5.5, (92, 82, 78))

    # Teal mitten fingertips curling OVER tray rim
    for sgn in (-1, 1):
        fx, fy = tpt(sgn * (tray_hw - 18), 0)
        cv.shaded_ellipse(
            fx, fy + 2, 18, 13,
            base_col=(54, 134, 132), hi_col=(108, 194, 184), sh_col=(26, 80, 84),
            edge_col=(20, 56, 60), edge_width=0.14, spec_strength=0.25, angle=tray_angle,
        )

    # ---- Crisp comic wobble arcs + tiny flying drop + soft flour puff! ----
    # Warm terracotta-caramel color reads super clearly against the cream-peach wall!
    arc1 = quad_bezier((tray_cx + 228, tray_cy - 188), (tray_cx + 252, tray_cy - 134), (tray_cx + 238, tray_cy - 84), 18)
    arc2 = quad_bezier((tray_cx + 252, tray_cy - 172), (tray_cx + 272, tray_cy - 128), (tray_cx + 260, tray_cy - 90), 18)
    cv.stroke_curve_smooth(arc1, 3.2, (196, 108, 58), alpha=0.82)
    cv.stroke_curve_smooth(arc2, 2.3, (218, 136, 74), alpha=0.68)

    # Two cute flying motion/sweat droplets near the precarious peak
    for dx, dy, r, ang in ((244, -222, 6.5, 0.58), (274, -196, 5.2, 0.85)):
        px, py = tray_cx + dx, tray_cy + dy
        cv.fill_ellipse(px, py, r * 1.45, r * 0.72, (206, 118, 66), alpha=0.82, angle=ang)
        cv.fill_ellipse(px + 1.5, py - 1.5, r * 0.55, r * 0.32, (255, 240, 206), alpha=0.88, angle=ang)

    # Subtle flour puff drifting off the leaning crest (warm peach underside keeps it readable!)
    for ox, oy, rx, ry in ((204, -238, 19, 13), (222, -232, 13, 10), (192, -246, 12, 9)):
        cv.soft_ellipse(tray_cx + ox, tray_cy + oy + 3, rx, ry, (232, 198, 166), alpha=0.45, power=1.6)
        cv.soft_ellipse(tray_cx + ox, tray_cy + oy, rx * 0.92, ry * 0.88, (255, 252, 244), alpha=0.86, power=1.5)


def draw_happy_eye(
    cv: Canvas,
    cx_l: float,
    cy_l: float,
    rx_l: float,
    ry_l: float,
    angle: float,
) -> None:
    """Luminous warm-amber beaming eye clipped cleanly to a smiling upward lower arch."""
    s = cv.scale
    cx, cy = cx_l * s, cy_l * s
    rx, ry = rx_l * s, ry_l * s
    cv.additive_glow(cx_l, cy_l - 2, rx_l * 1.85, ry_l * 1.65, (255, 178, 56), intensity=0.42)

    buf = cv.buf
    stride = cv.stride
    ca, sa = math.cos(-angle), math.sin(-angle)
    bx = rx + 2.0
    by = ry + 2.0
    x0 = max(0, int(cx - bx))
    x1 = min(cv.w, int(cx + bx) + 1)
    y0 = max(0, int(cy - by))
    y1 = min(cv.h, int(cy + by) + 1)
    inv_rx, inv_ry = 1.0 / rx, 1.0 / ry

    for y in range(y0, y1):
        dy = y - cy
        row_off = y * stride
        for x in range(x0, x1):
            dx = x - cx
            ux = (dx * ca - dy * sa) * inv_rx
            uy = (dx * sa + dy * ca) * inv_ry
            d2 = ux * ux + uy * uy
            if d2 > 1.0:
                continue
            # Smiling happy lower eyelid arch (carved seamlessly with alpha AA!)
            arch_y = 0.56 + 0.16 * (1.0 - ux * ux) - 0.18 * ux * ux  # gentle upward curve across width
            # Wait: let's make an unmistakable cheerful upward smile curve at the bottom of the eye!
            smile_line = 0.52 - 0.22 * (1.0 - min(1.0, ux * ux))
            if uy > smile_line + 0.08:
                continue
            # Smooth anti-aliased edge along the smiling bottom curve
            cov = 1.0 if uy <= smile_line else clamp01((smile_line + 0.08 - uy) / 0.08)
            # Warm radial core glowing up-right directly toward the loaf!
            cu = (ux - 0.10) * 0.95
            cv_y = (uy + 0.22) * 0.95
            cd = math.sqrt(cu * cu + cv_y * cv_y)
            t = clamp01(1.0 - cd * 0.72)
            # Gradient: warm honey-orange rim -> glowing amber -> bright cream-yellow core
            if t < 0.45:
                u = t / 0.45
                r = 228.0 + (255.0 - 228.0) * u
                g = 114.0 + (186.0 - 114.0) * u
                b = 26.0 + (58.0 - 26.0) * u
            else:
                u = (t - 0.45) / 0.55
                r = 255.0
                g = 186.0 + (248.0 - 186.0) * u
                b = 58.0 + (194.0 - 58.0) * u
            idx = row_off + x * 3
            if cov >= 0.999:
                buf[idx] = int(r + 0.5)
                buf[idx + 1] = int(g + 0.5)
                buf[idx + 2] = int(b + 0.5)
            else:
                ia = 1.0 - cov
                buf[idx] = int(buf[idx] * ia + r * cov + 0.5)
                buf[idx + 1] = int(buf[idx + 1] * ia + g * cov + 0.5)
                buf[idx + 2] = int(buf[idx + 2] * ia + b * cov + 0.5)

    # Crisp white upper-right glossy catchlights looking up at the loaf!
    c1 = rot_pt(cx_l + 8, cy_l - 12, cx_l, cy_l, angle)
    c2 = rot_pt(cx_l - 7, cy_l + 1, cx_l, cy_l, angle)
    cv.fill_ellipse(c1[0], c1[1], 7.8, 9.2, (255, 254, 246), alpha=0.96, angle=angle + 0.25)
    cv.fill_ellipse(c2[0], c2[1], 3.8, 4.2, (255, 252, 232), alpha=0.88)


def draw_robot_head_and_face(cv: Canvas, head_cx: float, head_cy: float, head_angle: float) -> None:
    enamel_hi = (255, 252, 244)
    enamel_base = (244, 232, 214)
    enamel_sh = (196, 174, 150)
    enamel_edge = (146, 118, 94)
    rim_warm = (255, 244, 218)

    teal_hi = (98, 186, 178)
    teal_base = (50, 130, 128)
    teal_sh = (26, 80, 84)

    def hpt(lx: float, ly: float) -> tuple[float, float]:
        return rot_pt(head_cx + lx, head_cy + ly, head_cx, head_cy, head_angle)

    # Cute springy antenna arched with clear breathing room!
    ant_base = hpt(-106, -96)
    ant_mid = hpt(-146, -152)
    ant_tip = hpt(-166, -124)
    ant_pts = quad_bezier(ant_base, ant_mid, ant_tip, 20)
    cv.fill_ellipse(ant_base[0], ant_base[1], 15, 11, teal_base, angle=head_angle - 0.55)
    cv.stroke_curve_smooth(ant_pts, 4.2, (132, 112, 98))
    cv.stroke_curve_smooth(ant_pts, 1.8, (226, 208, 188), alpha=0.72)
    cv.additive_glow(ant_tip[0], ant_tip[1], 34, 34, (255, 198, 92), intensity=0.45)
    cv.shaded_ellipse(
        ant_tip[0], ant_tip[1], 14, 14,
        base_col=(255, 166, 78), hi_col=(255, 242, 178), sh_col=(214, 104, 42),
        spec_strength=0.45, edge_col=(168, 82, 34), edge_width=0.14,
    )

    # Side ear caps / rotary dials
    for side in (-1, 1):
        ex, ey = hpt(side * 164, 4)
        cv.shaded_rrect(
            ex, ey, 22, 42, 18,
            base_col=teal_base, hi_col=teal_hi, sh_col=teal_sh,
            rim_col=(188, 232, 222), edge_col=(20, 56, 60), edge_px_l=3.0,
            spec_strength=0.26, angle=head_angle,
        )
        kx, ky = hpt(side * 182, 4)
        cv.shaded_ellipse(
            kx, ky, 10, 22,
            base_col=(244, 134, 98), hi_col=(255, 198, 160), sh_col=(184, 82, 56),
            edge_col=(138, 60, 42), edge_width=0.15, spec_strength=0.30, angle=head_angle,
        )

    # Big pillowy rounded head
    cv.shaded_rrect(
        head_cx, head_cy, 158, 118, 82,
        base_col=enamel_base, hi_col=enamel_hi, sh_col=enamel_sh,
        rim_col=rim_warm, edge_col=enamel_edge, edge_px_l=5.0,
        bulge=0.72, spec_strength=0.30, angle=head_angle,
    )

    # Soft shadow cast by overhead baking tray onto robot forehead
    cv.soft_ellipse(*hpt(4, -98), 128, 30, (148, 118, 92), alpha=0.26, power=1.7, angle=head_angle + 0.06)

    # Dark glossy recessed visor face screen
    fx, fy = hpt(4, 2)
    cv.fill_rrect(fx, fy, 132, 92, 62, (186, 164, 142), alpha=0.88, angle=head_angle)
    cv.shaded_rrect(
        fx, fy, 125, 86, 58,
        base_col=(40, 30, 36), hi_col=(68, 52, 60), sh_col=(22, 16, 22),
        edge_col=(18, 12, 16), edge_px_l=4.0,
        bulge=0.45, spec_strength=0.22, angle=head_angle,
    )

    # Silky single-pass glossy glass reflection arc (ZERO beading!)
    glint_pts = quad_bezier(hpt(20, -64), hpt(86, -66), hpt(110, -24), 22)
    cv.stroke_curve_smooth(glint_pts, 5.2, (255, 240, 224), alpha=0.14)
    glint_small = hpt(100, -40)
    cv.fill_ellipse(glint_small[0], glint_small[1], 10, 5.0, (255, 248, 236), alpha=0.20, angle=head_angle + 0.65)

    # Soft rosy cheek blushes inside visor corners
    for side in (-1, 1):
        cv.soft_ellipse(*hpt(6 + side * 74, 30), 28, 16, (255, 118, 132), alpha=0.62, power=1.8, angle=head_angle)

    # Big luminous warm-amber happy beaming eyes (no dark oval masks!)
    for side in (-1, 1):
        ex, ey = hpt(8 + side * 50, -8)
        draw_happy_eye(cv, ex, ey, 27, 34, head_angle - 0.05 * side)

    # Proud happy "ω" mouth glowing warm cream-amber (single-pass smooth stroke!)
    m_left = quad_bezier(hpt(-16, 26), hpt(-6, 44), hpt(6, 27), 16)
    m_right = quad_bezier(hpt(6, 27), hpt(18, 44), hpt(28, 26), 16)
    cv.additive_glow(*hpt(6, 34), 34, 22, (255, 192, 86), intensity=0.26)
    cv.stroke_curve_smooth(m_left, 4.6, (255, 228, 148), alpha=0.96)
    cv.stroke_curve_smooth(m_right, 4.6, (255, 228, 148), alpha=0.96)
    cv.stroke_curve_smooth(m_left, 2.0, (255, 252, 228), alpha=0.95)
    cv.stroke_curve_smooth(m_right, 2.0, (255, 252, 228), alpha=0.95)


def draw_flour_on_robot_and_air(cv: Canvas, rng: random.Random, cx: float) -> None:
    fl_hi = (255, 252, 245)
    fl_soft = (248, 240, 226)

    # Soft powdery flour splotches on head crown, cheeks, shoulders, elbows, and apron hem
    for dx, dy, rx, ry, al in (
        (-58, 392, 44, 18, 0.72),
        (48, 400, 32, 13, 0.54),
        (-116, 448, 24, 16, 0.52),
        (100, 464, 19, 13, 0.42),
        (-106, 610, 34, 16, 0.70),
        (110, 618, 28, 14, 0.60),
        (-224, 496, 18, 14, 0.48),
        (18, 788, 34, 13, 0.42),
    ):
        cv.soft_ellipse(cx + dx, dy, rx, ry, fl_hi, alpha=al, power=1.7, angle=rng.uniform(-0.3, 0.3))

    # Flour handprint smear placed cleanly on the solid teal apron above the pocket!
    px, py = cx - 44.0, 718.0
    cv.soft_ellipse(px, py, 14, 12, fl_hi, alpha=0.72, power=1.6, angle=-0.30)
    for dx, dy, ang in (
        (-14, -12, -0.58),
        (-6, -19, -0.26),
        (4, -20, -0.02),
        (13, -15, 0.25),
        (-18, -1, -1.05),
    ):
        cv.soft_ellipse(px + dx, py + dy, 4.2, 9.2, fl_hi, alpha=0.70, power=1.5, angle=ang)

    # Cute fluffy white flour puff clouds at the robot's boots
    puffs = [
        (cx - 122, 876, 36, 26),
        (cx - 90, 868, 26, 20),
        (cx - 146, 882, 24, 18),
        (cx + 124, 876, 38, 27),
        (cx + 156, 868, 28, 21),
        (cx + 94, 884, 22, 16),
    ]
    for fx, fy, rx, ry in puffs:
        cv.soft_ellipse(fx, fy, rx, ry, fl_soft, alpha=0.76, power=1.6)
        cv.soft_ellipse(fx - rx * 0.14, fy - ry * 0.18, rx * 0.68, ry * 0.65, fl_hi, alpha=0.84, power=1.5)

    # Delicate floating flour specks drifting in the warm window light (NO giant bubbles!)
    for _ in range(88):
        fx = rng.uniform(120, 880)
        fy = rng.uniform(80, 780)
        rad = rng.uniform(0.9, 2.8)
        cv.soft_ellipse(fx, fy, rad * 1.8, rad * 1.8, fl_hi, alpha=rng.uniform(0.24, 0.58), power=2.0)

    # Warm crisp 4-point sparkles catching the joyful loaf
    for sx, sy, sr, col in (
        (238, 198, 11, (255, 242, 196)),
        (736, 128, 14, (255, 246, 208)),
        (288, 114, 9, (255, 240, 190)),
    ):
        star = [
            (sx, sy - sr),
            (sx + sr * 0.24, sy - sr * 0.24),
            (sx + sr, sy),
            (sx + sr * 0.24, sy + sr * 0.24),
            (sx, sy + sr),
            (sx - sr * 0.24, sy + sr * 0.24),
            (sx - sr, sy),
            (sx - sr * 0.24, sy - sr * 0.24),
        ]
        cv.additive_glow(sx, sy, sr * 2.2, sr * 2.2, (255, 226, 152), intensity=0.28)
        cv.fill_polygon(star, col, alpha=0.92)


def apply_vignette_1x(rgb: bytearray, w: int = OUT_W, h: int = OUT_H) -> None:
    """Gentle warm vignette applied at final 1024x1024 resolution."""
    cx = w * 0.47
    cy = h * 0.48
    inv_rx = 1.0 / (w * 0.62)
    inv_ry = 1.0 / (h * 0.65)
    dx2s = [((x - cx) * inv_rx) ** 2 for x in range(w)]
    stride = w * 3
    for y in range(h):
        dy = (y - cy) * inv_ry
        dy2 = dy * dy
        off = y * stride
        for x in range(w):
            d2 = dx2s[x] + dy2
            if d2 <= 0.34:
                continue
            t = (d2 - 0.34) * 0.45
            if t > 0.38:
                t = 0.38
            mul = 1.0 - t
            mul_g = mul - t * 0.05
            mul_b = mul - t * 0.14
            idx = off + x * 3
            rgb[idx] = int(rgb[idx] * mul)
            rgb[idx + 1] = int(rgb[idx + 1] * mul_g)
            rgb[idx + 2] = int(rgb[idx + 2] * mul_b)


def render_entry() -> str:
    rng = random.Random(SEED)
    cv = Canvas()

    hero_cx = 456.0
    tray_cx, tray_cy, tray_hw, tray_angle = 468.0, 322.0, 196.0, 0.095

    draw_background(cv, rng)
    draw_background_hints(cv)
    draw_counter(cv, rng)
    draw_flour_spill_and_sack(cv, rng)
    draw_robot_legs_and_body(cv, hero_cx)
    draw_robot_arms(cv, hero_cx, tray_cx, tray_cy, tray_hw, tray_angle)
    draw_tray_and_loaf(cv, rng, tray_cx, tray_cy, tray_hw, tray_angle)
    draw_robot_head_and_face(cv, head_cx=hero_cx, head_cy=482.0, head_angle=0.03)
    draw_flour_on_robot_and_air(cv, rng, hero_cx)

    final_rgb = cv.downsample_2x()
    apply_vignette_1x(final_rgb)

    out_path = "/output/entry.png" if os.path.isdir("/output") else "./entry.png"
    write_png_rgb(out_path, OUT_W, OUT_H, final_rgb)
    return out_path


if __name__ == "__main__":
    render_entry()
