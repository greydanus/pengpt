import argparse
import json
import os
import subprocess
import sys
import time
import unicodedata
import urllib.request

import numpy as np

DIRECTIONS = np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)])
DOWN, UP, N_BASE = 8, 9, 10
EPS = np.finfo(np.float32).eps
REPO, RELEASE = "greydanus/pengpt", "models-2026-11-16"
FORMAT = 2
FETCHED = []


def rms(x):
    return x / np.sqrt(np.einsum("...i,...i->...", x, x)[..., None] / x.shape[-1] + EPS)


def rows(matrix, vectors):
    return np.stack([matrix @ v for v in vectors])


def strokes(points):
    edges = np.diff(np.concatenate([[0], points[:, 2], [0]]))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def corners(s, tol):
    keep, todo = {0, len(s) - 1}, [(0, len(s) - 1)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        d, p = s[j] - s[i], s[i + 1:j] - s[i]
        L2 = d[0] * d[0] + d[1] * d[1]
        t = np.clip((p[:, 0] * d[0] + p[:, 1] * d[1]) / L2, 0, 1) if L2 else np.zeros(len(p))
        ex, ey = p[:, 0] - t * d[0], p[:, 1] - t * d[1]
        far = np.sqrt(ex * ex + ey * ey)
        k = int(far.argmax())
        if far[k] > tol:
            keep.add(i + 1 + k)
            todo += [(i, i + 1 + k), (i + 1 + k, j)]
    return sorted(keep)


def chaikin(c, closed=False, times=4):
    for _ in range(times):
        if len(c) < 3:
            break
        a, b = (c, np.roll(c, -1, 0)) if closed else (c[:-1], c[1:])
        cut = np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], 1).reshape(-1, 2)
        if not closed:
            cut[0], cut[-1] = c[0], c[-1]
        c = cut
    return np.concatenate([c, c[:1]]) if closed else c


def lengths(c):
    d = np.diff(c, axis=0)
    return np.concatenate([[0], np.cumsum(np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]))])


def resample(c, n):
    L = lengths(c)
    t = L[-1] * np.arange(n + 1) / n
    i = np.minimum(np.searchsorted(L[1:], t), len(c) - 2)
    span = L[i + 1] - L[i]
    f = np.where(span > 0, np.minimum(1, (t - L[i]) / np.where(span > 0, span, 1)), 0)
    return c[i] + f[:, None] * (c[i + 1] - c[i])


def curve(s, grid):
    u = s[np.concatenate([[True], (np.diff(s, axis=0) != 0).any(1)])]
    if not grid or len(u) < 3:
        return s
    c = u[corners(u, grid / 2)]
    m = len(c)
    a, b = c[1:-1] - c[:-2], c[2:] - c[1:-1]
    sharp = lambda a, b: a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] <= -0.5 * np.sqrt((a[..., 0] * a[..., 0] + a[..., 1] * a[..., 1]) * (b[..., 0] * b[..., 0] + b[..., 1] * b[..., 1]))
    cuts = [0, *(1 + np.flatnonzero(sharp(a, b))), m - 1]
    gap = c[-1] - c[0]
    if m > 4 and len(cuts) == 2 and np.sqrt(gap[0] * gap[0] + gap[1] * gap[1]) < grid and not sharp(c[0] - c[-2], c[1] - c[0]):
        pieces = [chaikin(c[:-1], True)]
    else:
        pieces = [chaikin(c[i:j + 1]) for i, j in zip(cuts[:-1], cuts[1:])]
    ends = np.cumsum([lengths(q)[-1] for q in pieces])
    if not ends[-1]:
        return s
    n = np.maximum(np.diff(np.concatenate([[0], np.floor(ends / ends[-1] * (len(s) - 1) + 0.5)])).astype(int), 1)
    while n.sum() > len(s) - 1:
        n[n.argmax()] -= 1
    return np.concatenate([resample(q, k)[1 if i else 0:] for i, (q, k) in enumerate(zip(pieces, n))])


def curves(points, grid):
    out = np.array(points, float).reshape(-1, 3)
    edges = np.diff(np.r_[0, out[:, 2] == 1, 0])
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        out[a:b, :2] = curve(out[a:b, :2], grid)
    return out


ABOVE_MARKS = {"\u0300", "\u0301", "\u0302", "\u0303", "\u0304", "\u0306", "\u0307", "\u0308", "\u030a", "\u030b", "\u030c"}
BELOW_MARKS = {"\u0323", "\u0326", "\u0327", "\u0328"}
OVERLAY_MARKS = {"\u0335", "\u0337"}
DRAWABLE_MARKS = ABOVE_MARKS | BELOW_MARKS | OVERLAY_MARKS
INVISIBLE = {"\u00ad", "\u200b", "\u200c", "\u200d", "\ufeff"}
SPECIAL_CHARS = {
    "ø": ("o", ["\u0337"]), "Ø": ("O", ["\u0337"]), "ł": ("l", ["\u0337"]), "Ł": ("L", ["\u0337"]),
    "đ": ("d", ["\u0335"]), "Đ": ("D", ["\u0335"]), "ð": ("d", ["\u0335"]), "Ð": ("D", ["\u0335"]),
    "ħ": ("h", ["\u0335"]), "Ħ": ("H", ["\u0335"]), "ı": ("i", ["dotless"]),
    "æ": ("ae", []), "Æ": ("AE", []), "œ": ("oe", []), "Œ": ("OE", []), "ß": ("ss", []),
    "‘": ("'", []), "’": ("'", []), "‚": ("'", []), "‛": ("'", []), "′": ("'", []), "‹": ("'", []), "›": ("'", []),
    "“": ('"', []), "”": ('"', []), "„": ('"', []), "‟": ('"', []), "″": ('"', []), "«": ('"', []), "»": ('"', []),
    "–": ("-", []), "—": ("-", []), "−": ("-", []), "‐": ("-", []), "‑": ("-", []), "‒": ("-", []), "―": ("-", []),
    "…": ("...", []), "×": ("x", []), "·": (".", []), "•": (".", []), "⁄": ("/", []),
    "´": ("'", ["standalone:\u0301"]), "¨": ('"', ["standalone:\u0308"]), "¸": (",", ["standalone:\u0327"]),
    "˜": ("~", []), "ˆ": ("^", []), "¯": ("-", ["standalone:\u0304"]), "ˇ": ("^", ["standalone:\u030c"]),
    "˘": ("^", ["standalone:\u0306"]), "˙": (".", ["standalone:\u0307"]), "°": ("'", ["standalone:\u030a"]),
    "º": ("o", ["ordinal"]), "ª": ("a", ["ordinal"]),
}


def _to_pen_pts(strokes_xy):
    parts = []
    for s in strokes_xy:
        s = np.asarray(s, float)
        if len(s):
            parts.append(np.vstack([np.c_[s, np.ones(len(s))], [[s[-1, 0], s[-1, 1], 0.0]]]))
    return np.vstack(parts) if parts else np.zeros((0, 3))


def decompose_word(word, known_bytes):
    known = lambda ch: ord(ch) < 128 or all(b in known_bytes for b in ch.encode())
    if all(known(ch) for ch in word):
        return word, {}, []
    cleaned = [ch for ch in word if ch not in INVISIBLE]
    prefixes, i = [], 0
    while i < len(cleaned) and cleaned[i] in ("¿", "¡") and not known(cleaned[i]):
        prefixes.append(cleaned[i])
        i += 1
    out, marks, byte_pos = [], {}, 0
    for ch in cleaned[i:]:
        if known(ch):
            out.append(ch)
            byte_pos += len(ch.encode())
            continue
        if ch in ("¿", "¡"):
            marks.setdefault(byte_pos, []).append("flip180")
            out.append("?" if ch == "¿" else "!")
            byte_pos += 1
            continue
        if ch in SPECIAL_CHARS:
            base, m = SPECIAL_CHARS[ch]
            if m:
                marks.setdefault(byte_pos, []).extend(m)
            out.extend(base)
            byte_pos += len(base)
            continue
        if unicodedata.combining(ch):
            if out:
                marks.setdefault(byte_pos - len(out[-1].encode()), []).append(ch)
            elif ch in DRAWABLE_MARKS:
                marks.setdefault(byte_pos, []).append("standalone:" + ch)
                out.append("'")
                byte_pos += 1
            continue
        nfd = unicodedata.normalize("NFD", ch)
        bases = [c for c in nfd if not unicodedata.combining(c)]
        combs = [c for c in nfd if unicodedata.combining(c)]
        if bases and all(ord(c) < 128 for c in bases):
            if combs:
                marks.setdefault(byte_pos, []).extend(combs)
            out.extend(bases)
            byte_pos += len(bases)
            continue
        for c in unicodedata.normalize("NFKD", ch):
            if ord(c) < 128:
                out.append(c)
                byte_pos += 1
            elif c in SPECIAL_CHARS:
                base, m = SPECIAL_CHARS[c]
                if m:
                    marks.setdefault(byte_pos, []).extend(m)
                out.extend(base)
                byte_pos += len(base)
            elif unicodedata.combining(c) and out:
                marks.setdefault(byte_pos - len(out[-1].encode()), []).append(c)
    return "".join(out), marks, prefixes


def _mark_strokes(mark, cx, y_top, y_bot, x_lo, x_hi, xh):
    w = max(x_hi - x_lo, 0.55 * xh)
    mw = min(max(0.70 * w, 0.52 * xh), 1.00 * xh)
    gap = 0.22 * xh
    if mark == "\u0303":  # tilde
        t = np.linspace(0, 1, 14)
        return _to_pen_pts([np.c_[cx + (t - 0.5) * mw * 1.12, (y_top - gap - 0.11 * xh) - 0.13 * xh * np.sin(2 * np.pi * t) - 0.03 * xh * (t - 0.5)]])
    if mark == "\u0301":  # acute
        t = np.linspace(0, 1, 8)
        return _to_pen_pts([np.c_[cx + (0.26 - 0.48 * t) * xh, (y_top - gap - 0.42 * xh) + 0.36 * xh * t + 0.02 * xh * np.sin(np.pi * t)]])
    if mark == "\u0300":  # grave
        t = np.linspace(0, 1, 8)
        return _to_pen_pts([np.c_[cx + (-0.26 + 0.48 * t) * xh, (y_top - gap - 0.42 * xh) + 0.36 * xh * t + 0.02 * xh * np.sin(np.pi * t)]])
    if mark in ("\u0302", "\u030c"):  # circumflex / caron
        y0, y1 = (y_top - gap - 0.05 * xh, y_top - gap - 0.36 * xh) if mark == "\u0302" else (y_top - gap - 0.36 * xh, y_top - gap - 0.05 * xh)
        hw = 0.40 * xh
        return _to_pen_pts([np.vstack([np.c_[np.linspace(cx - hw, cx, 5), np.linspace(y0, y1, 5)],
                                       np.c_[np.linspace(cx, cx + hw, 5)[1:], np.linspace(y1, y0, 5)[1:]]])])
    if mark == "\u0308":  # diaeresis
        yd, dx = y_top - gap - 0.13 * xh, 0.23 * xh
        return _to_pen_pts([[[cx - dx, yd], [cx - dx + 0.011, yd + 0.011]], [[cx + dx, yd], [cx + dx + 0.011, yd + 0.011]]])
    if mark == "\u0307":  # dot above
        yd = y_top - gap - 0.13 * xh
        return _to_pen_pts([[[cx, yd], [cx + 0.011, yd + 0.011]]])
    if mark == "\u0304":  # macron
        xs = np.linspace(cx - 0.45 * mw, cx + 0.45 * mw, 8)
        return _to_pen_pts([np.c_[xs, np.full_like(xs, y_top - gap - 0.14 * xh)]])
    if mark == "\u0306":  # breve
        t = np.linspace(0, np.pi, 10)
        return _to_pen_pts([np.c_[cx - 0.38 * xh * np.cos(t), (y_top - gap - 0.30 * xh) + 0.22 * xh * np.sin(t)]])
    if mark == "\u030a":  # ring above
        t, r = np.linspace(0, 2 * np.pi, 13), 0.16 * xh
        return _to_pen_pts([np.c_[cx + r * np.cos(t), (y_top - gap - 0.16 * xh) + r * np.sin(t)]])
    if mark == "\u030b":  # double acute
        t = np.linspace(0, 1, 7)
        s1 = np.c_[cx - 0.13 * xh + (0.22 - 0.42 * t) * xh, (y_top - gap - 0.40 * xh) + 0.34 * xh * t]
        s2 = np.c_[cx + 0.19 * xh + (0.22 - 0.42 * t) * xh, (y_top - gap - 0.40 * xh) + 0.34 * xh * t]
        return _to_pen_pts([s1, s2])
    if mark in ("\u0327", "\u0326"):  # cedilla / comma below
        y0 = y_bot - 0.02 * xh
        t1 = np.linspace(0, 1, 4)
        stem = np.c_[cx - 0.05 * xh * t1, y0 + 0.16 * xh * t1]
        th = np.linspace(-0.75 * np.pi, 0.72 * np.pi, 12)
        hook = np.c_[(cx - 0.01 * xh) + 0.19 * xh * np.cos(th), (y0 + 0.30 * xh) + 0.16 * xh * np.sin(th)]
        return _to_pen_pts([np.vstack([stem, hook])])
    if mark == "\u0328":  # ogonek
        y0, th = y_bot - 0.02 * xh, np.linspace(1.15 * np.pi, 0.25 * np.pi, 10)
        return _to_pen_pts([np.c_[(cx + 0.16 * xh) + 0.18 * xh * np.cos(th), (y0 + 0.15 * xh) + 0.16 * xh * np.sin(th)]])
    if mark == "\u0323":  # dot below
        yd = y_bot + 0.22 * xh
        return _to_pen_pts([[[cx, yd], [cx + 0.011, yd + 0.011]]])
    if mark == "\u0337":  # diagonal slash (ø, ł)
        ym, t = 0.5 * (y_top + y_bot), np.linspace(0, 1, 8)
        hw, hh = max(0.55 * (x_hi - x_lo), 0.42 * xh), min(0.55 * (y_bot - y_top), 0.60 * xh)
        return _to_pen_pts([np.c_[cx + (-hw + 2 * hw * t), ym + (hh - 2 * hh * t)]])
    if mark == "\u0335":  # horizontal bar (đ, ħ)
        xs = np.linspace(cx - 0.42 * xh, cx + 0.42 * xh, 7)
        return _to_pen_pts([np.c_[xs, np.full_like(xs, y_top + 0.25 * (y_bot - y_top))]])
    return None


def _prefix_glyph(ch, x_right, y_bot, xh):
    if ch == "¡":
        cx = x_right - 0.35 * xh
        dot = [[cx, y_bot - 1.25 * xh], [cx + 0.01, y_bot - 1.24 * xh]]
        stem = np.c_[np.linspace(cx, cx - 0.04 * xh, 8), np.linspace(y_bot - 0.90 * xh, y_bot + 0.35 * xh, 8)]
        return _to_pen_pts([dot, stem])
    if ch == "¿":
        cx = x_right - 0.55 * xh
        dot = [[cx + 0.05 * xh, y_bot - 1.25 * xh], [cx + 0.06 * xh, y_bot - 1.24 * xh]]
        ctrl = np.array([
            [cx + 0.04 * xh, y_bot - 0.90 * xh], [cx - 0.02 * xh, y_bot - 0.55 * xh],
            [cx - 0.28 * xh, y_bot - 0.22 * xh], [cx - 0.34 * xh, y_bot + 0.14 * xh],
            [cx - 0.12 * xh, y_bot + 0.36 * xh], [cx + 0.20 * xh, y_bot + 0.32 * xh],
            [cx + 0.30 * xh, y_bot + 0.10 * xh],
        ])
        return _to_pen_pts([dot, chaikin(ctrl, False, 3)])
    return None


def _char_box(stroke_list, w_char, ci, exclude_dots, word_xh):
    if not len(w_char) or ci >= w_char.shape[1]:
        return None
    pts_list, wts_list = [], []
    for s_xy, s_own in stroke_list:
        if not len(s_xy) or (s_own < 0).any():
            continue
        if exclude_dots and np.ptp(s_xy, axis=0).max() < 0.55 * word_xh and s_xy[:, 1].mean() < -0.5 * word_xh:
            continue
        w = w_char[s_own, ci]
        arg = w_char[s_own].argmax(-1)
        mask = (arg == ci) & ((s_own > 0) | (ci == 0)) & (w >= 0.35)
        if mask.any():
            pts_list.append(s_xy[mask])
            wts_list.append(w[mask] ** 2)
    if not pts_list:
        return None
    pts, wts = np.vstack(pts_list), np.concatenate(wts_list)
    order = np.argsort(pts[:, 0])
    cum = np.cumsum(wts[order]) / max(wts.sum(), 1e-12)
    xm = float(pts[order[min(int(np.searchsorted(cum, 0.5)), len(order) - 1)], 0])
    keep = np.abs(pts[:, 0] - xm) <= max(1.1 * word_xh, 0.14)
    if keep.sum() >= 2:
        pts, wts = pts[keep], wts[keep]
    x_lo, x_hi = float(np.quantile(pts[:, 0], 0.08)), float(np.quantile(pts[:, 0], 0.92))
    y_top, y_bot = float(np.quantile(pts[:, 1], 0.05)), float(np.quantile(pts[:, 1], 0.95))
    ymid = 0.5 * (y_top + y_bot)
    top_m, bot_m = pts[:, 1] <= ymid, pts[:, 1] >= ymid
    cx_top = float(np.average(pts[top_m, 0], weights=wts[top_m])) if top_m.any() else float(np.average(pts[:, 0], weights=wts))
    cx_bot = float(np.average(pts[bot_m, 0], weights=wts[bot_m])) if bot_m.any() else float(np.average(pts[:, 0], weights=wts))
    return cx_top, cx_bot, y_top, y_bot, x_lo, x_hi


def apply_marks(pts, owners, word_att, ascii_word, marks, prefixes=()):
    if not len(pts):
        return pts
    down_pts = pts[pts[:, 2] == 1]
    if not len(down_pts):
        return pts
    word_xh = float(np.clip(np.quantile(down_pts[:, 1], 0.95) - np.quantile(down_pts[:, 1], 0.15), 0.08, 0.20))

    if len(word_att) and word_att.shape[-1] > 0:
        T, L, H, nc = word_att.shape
        mass = word_att.sum(-1).mean(0)
        sharp = word_att.max(-1).mean(0)
        order = word_att.argmax(-1)
        mono = (np.diff(order, axis=0) >= 0).mean(0) if T > 1 else np.ones((L, H))
        cov = np.array([[len(set(order[:, l, h])) / max(nc, 1) for h in range(H)] for l in range(L)])
        k1 = max(1, T // 6)
        s0, el = (order[:k1] == 0).mean(0), (order[-k1:] == nc - 1).mean(0)
        sc = (sharp * mass * mono * (0.2 + cov) * (0.3 + 0.35 * s0 + 0.35 * el)).ravel()
        top = np.argsort(sc)[-min(3, len(sc)):]
        sw = sc[top] ** 2
        sw = sw / max(sw.sum(), 1e-9)
        w_char = np.tensordot(sw, word_att.reshape(T, L * H, nc)[:, top, :], axes=([0], [1]))
        tok_char = w_char.argmax(-1)
    else:
        w_char, tok_char = np.zeros((0, 0)), np.zeros(0, dtype=int)

    stroke_list = [(pts[a:b, :2].copy(), owners[a:b].copy()) for a, b in strokes(pts)]
    drop_strokes, extra_parts, w_bytes = set(), [], ascii_word.encode()

    for ci, mlist in marks.items():
        if ci < len(w_bytes) and w_bytes[ci] in (ord("i"), ord("j")) and (any(m in ABOVE_MARKS for m in mlist) or "dotless" in mlist):
            box = _char_box(stroke_list, w_char, ci, True, word_xh)
            stem_cx, stem_top = (box[0], box[2]) if box else (None, -0.05)
            best_dot, best_d = None, 1e9
            for si, (s_xy, s_own) in enumerate(stroke_list):
                if np.ptp(s_xy, axis=0).max() < 0.55 * word_xh and s_xy[:, 1].max() < stem_top + 0.35 * word_xh:
                    owned = len(tok_char) and (tok_char[s_own] == ci).mean() > 0.3
                    dist = abs(float(s_xy[:, 0].mean()) - stem_cx) if stem_cx is not None else 0.0
                    if ((owned and dist < 1.2 * word_xh) or (stem_cx is not None and dist < 0.7 * word_xh)) and dist < best_d:
                        best_dot, best_d = si, dist
            if best_dot is not None:
                drop_strokes.add(best_dot)

        if "flip180" in mlist and len(tok_char):
            owned_si = [si for si, (_, s_own) in enumerate(stroke_list) if (tok_char[s_own] == ci).mean() >= 0.45]
            if owned_si:
                all_xy = np.vstack([stroke_list[si][0] for si in owned_si])
                center = (all_xy.min(0) + all_xy.max(0)) / 2
                for si in owned_si:
                    s_xy, s_own = stroke_list[si]
                    stroke_list[si] = (2 * center - s_xy + [0, 0.35 * word_xh], s_own)

        if "ordinal" in mlist and len(tok_char):
            owned_si = [si for si, (_, s_own) in enumerate(stroke_list) if (tok_char[s_own] == ci).mean() >= 0.45]
            if owned_si:
                all_xy = np.vstack([stroke_list[si][0] for si in owned_si])
                center = (all_xy.min(0) + all_xy.max(0)) / 2
                target_y = -1.05 * word_xh
                for si in owned_si:
                    s_xy, s_own = stroke_list[si]
                    scaled = (s_xy - center) * 0.62 + [center[0], target_y]
                    stroke_list[si] = (scaled, s_own)
                sc_all = np.vstack([stroke_list[si][0] for si in owned_si])
                ux = np.linspace(sc_all[:, 0].min(), sc_all[:, 0].max(), 6)
                extra_parts.append(_to_pen_pts([np.c_[ux, np.full_like(ux, sc_all[:, 1].max() + 0.16 * word_xh)]]))

        standalone = [m[11:] for m in mlist if m.startswith("standalone:")]
        if standalone:
            owned_si = [si for si, (_, s_own) in enumerate(stroke_list) if len(tok_char) and (tok_char[s_own] == ci).mean() >= 0.45]
            if owned_si:
                all_xy = np.vstack([stroke_list[si][0] for si in owned_si])
                cx = float(0.5 * (all_xy[:, 0].min() + all_xy[:, 0].max()))
                for si in owned_si:
                    drop_strokes.add(si)
            else:
                frac = (ci + 0.5) / max(len(ascii_word), 1)
                cx = float(down_pts[:, 0].min() + frac * (down_pts[:, 0].max() - down_pts[:, 0].min()))
            for sm in standalone:
                y_ref = -0.95 * word_xh if sm in ABOVE_MARKS else 0.0
                st = _mark_strokes(sm, cx, y_ref, 0.0, cx - 0.35 * word_xh, cx + 0.35 * word_xh, word_xh)
                if st is not None:
                    extra_parts.append(st)

    kept_parts = [_to_pen_pts([s_xy]) for si, (s_xy, _) in enumerate(stroke_list) if si not in drop_strokes and len(s_xy)]

    x_left, y_base = float(down_pts[:, 0].min()), float(np.quantile(down_pts[:, 1], 0.90))
    for p_ch in reversed(prefixes):
        target, cloned = ("?" if p_ch == "¿" else "!"), None
        if ascii_word.endswith(target) and len(tok_char):
            ti = len(ascii_word) - 1
            owned_si = [si for si, (_, s_own) in enumerate(stroke_list) if si not in drop_strokes and (tok_char[s_own] == ti).mean() >= 0.45]
            if owned_si:
                all_xy = np.vstack([stroke_list[si][0] for si in owned_si])
                if all_xy[:, 1].max() - all_xy[:, 1].min() > 0.6 * word_xh:
                    center = (all_xy.min(0) + all_xy.max(0)) / 2
                    flipped = [2 * center - stroke_list[si][0] for si in owned_si]
                    f_all = np.vstack(flipped)
                    dx = (x_left - 0.25 * word_xh) - f_all[:, 0].max()
                    dy = (y_base + 0.30 * word_xh) - f_all[:, 1].max()
                    cloned = _to_pen_pts([s + [dx, dy] for s in flipped])
                    x_left = float(f_all[:, 0].min() + dx)
        if cloned is None:
            cloned = _prefix_glyph(p_ch, x_left, y_base, word_xh)
            if cloned is not None:
                x_left = float(cloned[:, 0].min())
        if cloned is not None:
            extra_parts.append(cloned)

    x_word_lo, x_word_hi = float(down_pts[:, 0].min()), float(down_pts[:, 0].max())
    for ci, mlist in marks.items():
        drawable = [m for m in mlist if m in DRAWABLE_MARKS]
        if not drawable:
            continue
        box = _char_box(stroke_list, w_char, ci, True, word_xh)
        if box is not None:
            cx_top, cx_bot, y_top, y_bot, x_lo, x_hi = box
        elif len(w_bytes) == 1:
            x_lo, x_hi = x_word_lo, x_word_hi
            y_top, y_bot = float(down_pts[:, 1].min()), float(down_pts[:, 1].max())
            cx_top = cx_bot = 0.5 * (x_lo + x_hi)
        else:
            frac = (ci + 0.5) / max(len(w_bytes), 1)
            cx_top = cx_bot = float(x_word_lo + frac * (x_word_hi - x_word_lo))
            x_lo, x_hi = cx_top - 0.4 * word_xh, cx_top + 0.4 * word_xh
            y_top, y_bot = -word_xh, 0.0
        above_stack = below_stack = 0
        for m in drawable:
            if m in ABOVE_MARKS:
                st = _mark_strokes(m, cx_top, y_top - above_stack * 0.45 * word_xh, y_bot, x_lo, x_hi, word_xh)
                if st is not None:
                    extra_parts.append(st)
                    above_stack += 1
            elif m in BELOW_MARKS:
                st = _mark_strokes(m, cx_bot, y_top, y_bot + below_stack * 0.45 * word_xh, x_lo, x_hi, word_xh)
                if st is not None:
                    extra_parts.append(st)
                    below_stack += 1
            elif m in OVERLAY_MARKS:
                st = _mark_strokes(m, 0.5 * (x_lo + x_hi), y_top, y_bot, x_lo, x_hi, word_xh)
                if st is not None:
                    extra_parts.append(st)

    all_parts = kept_parts + extra_parts
    return np.vstack(all_parts) if all_parts else np.zeros((0, 3))


def export(checkpoint, out, bits=8):
    import torch
    c = torch.load(checkpoint, map_location="cpu", weights_only=True)
    m, d = c["model_config"], c["data_config"]
    assert DIRECTIONS.tolist() == c["model"]["pen_deltas"][:8].tolist()
    assert not m.get("pen_pos_word") and not m.get("vision") and m.get("context_slots", 0) <= 1 and (m.get("context_slots") or not m.get("context_dim"))
    arrays = {}
    for name, w in c["model"].items():
        b = bits.get(name, 8) if isinstance(bits, dict) else bits
        name, w = name.replace("source_emb.", "writer_emb."), w.numpy()
        if w.ndim == 2 and w.dtype == np.float32:
            scale = np.maximum(np.abs(w).max(1, keepdims=True), 1e-12) / (2 ** (b - 1) - 1)
            arrays[name], arrays[name + ".scale"] = np.rint(w / scale).astype(np.int8), scale.astype(np.float32)
        elif name != "pen_deltas":
            arrays[name] = w
    meta = dict(format=2 if m.get("context_slots") else 1, vector=m.get("context_width", 0), vectors=d.get("vectors", ""), n_layer=m["n_layer"], n_head=m["n_head"], bands=m["pen_pos_bands"], block_size=m["block_size"],
                pen_rotary=bool(m.get("pen_rotary", False)),
                grid=d["grid"], max_text_length=d["max_text_length"], text_end=bool(d.get("text_end", False)),
                max_seq_length=d["max_seq_length"], step=c["step"], label_drop=float(d.get("label_drop", 0)), hint=float(d.get("hint", 0)))
    np.savez_compressed(out, meta=json.dumps(meta), merges=np.array(c["merges"], dtype=np.int16).reshape(-1, 3),
                        writers=np.array(c.get("sources", c.get("writers"))), **arrays)


def fetch(path, name=None):
    if not os.path.exists(path):
        name = name or os.path.basename(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not FETCHED:
            print("model weights are missing, so this run downloads them first: expect 30 to 60 seconds more, depending on your connection")
        FETCHED.append(name)
        print(f"{path} not found: downloading it from {REPO} release {RELEASE}")
        try:
            urllib.request.urlretrieve(f"https://github.com/{REPO}/releases/download/{RELEASE}/{name}", f"{path}.part")
        except OSError:
            subprocess.run(["gh", "release", "download", RELEASE, "--repo", REPO, "--pattern", name, "--output", f"{path}.part", "--clobber"], check=True)
        os.replace(f"{path}.part", path)
    return path


class Pen:

    def __init__(self, path):
        z = np.load(fetch(path))
        self.pen_rotary, self.label_drop, self.hint, self.format, self.vector, self.encoder = False, 0.0, 0.0, 1, 0, None
        self.__dict__.update(json.loads(str(z["meta"])))
        if self.format > FORMAT:
            raise SystemExit(f"{path} is in format {self.format} and this file reads up to format {FORMAT}; use the pen.py that came with the model")
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        self.w = {k: z[k].astype(np.float32) * z[k + ".scale"] if k + ".scale" in z else z[k].astype(np.float32)
                  for k in z.files if k not in ("meta", "merges", "writers") and not k.endswith(".scale")}
        self.writers, self.merges = [str(x) for x in z["writers"]], z["merges"].tolist()
        n = N_BASE + len(z["merges"])
        self.PAD, self.END, self.WORD, self.BOS = n, n + 1, n + 2, n + 3
        self.paths = [DIRECTIONS[i:i + 1] for i in range(8)] + [np.zeros((0, 2), int)] * (n + 4 - 8)
        for a, b, merged in z["merges"]:
            self.paths[merged] = np.concatenate([self.paths[a], self.paths[b]])
        self.deltas = np.array([p.sum(0) for p in self.paths])
        self.paths = [p.cumsum(0) for p in self.paths]
        self.hd = self.w["tok_emb.weight"].shape[1] // self.n_head
        angles = np.outer(np.arange(self.block_size), 10_000 ** -(np.arange(0, self.hd, 2) / self.hd)).astype(np.float32)
        self.cos, self.sin = np.cos(angles), np.sin(angles)
        self.freq = (np.pi / 2 ** (np.arange(self.bands) + 1)).astype(np.float32)
        n = self.hd // 4
        m = (self.hd // 2 - n) // 2
        self.seq_freq = (10_000 ** -(np.arange(n) / n)).astype(np.float32)
        self.pen_freq = (2 * np.pi / (4.0 * 128.0 ** (np.arange(m) / max(m - 1, 1)))).astype(np.float32)
        self.layers = [{k: self.w[f"blocks.{i}.{k}.weight"] for k in
                        ("attn.q", "attn.kv", "attn.proj", "attn.q_norm", "attn.k_norm", "cross_attn.q", "cross_attn.kv",
                         "cross_attn.proj", "cross_attn.q_norm", "cross_attn.k_norm", "fc", "fc_out")} for i in range(self.n_layer)]
        if not self.vector and "ctx_emb.weight" in self.w and len(self.w["ctx_emb.weight"]) >= 257:
            norms = np.linalg.norm(self.w["ctx_emb.weight"], axis=1)
            ctrl, asc = float(np.median(norms[2:32])), float(np.median(norms[33:128]))
            self.known_bytes = set(range(128)) | ({b for b in range(128, 256) if norms[b + 1] > ctrl + 0.35 * (asc - ctrl)}
                                                  if asc > 1.5 * ctrl else set())
        else:
            self.known_bytes = set(range(256))

    def heads(self, x):
        return x.reshape(-1, self.n_head, self.hd).swapaxes(0, 1)

    def attend(self, q, k, v):
        a = (k @ q[..., None])[..., 0] * self.hd ** -0.5
        a = np.exp(a - a.max(-1, keepdims=True))
        return ((a / a.sum(-1, keepdims=True))[..., None, :] @ v).reshape(*q.shape[:-2], -1)

    def told(self, text):
        if not isinstance(text, str):
            return np.asarray(text, np.float32)
        if not text:
            return np.zeros(self.vector, np.float32)
        if self.encoder is None:
            from words import Words
            self.encoder = Words()
        return self.encoder(text)

    def rotary(self, t, pen):
        if not self.pen_rotary:
            return self.cos[t], self.sin[t]
        angles = np.concatenate([t * self.seq_freq, (pen[:, None].astype(np.float32) * self.pen_freq).ravel()])
        return np.cos(angles), np.sin(angles)

    def tokens(self, text, writer="", prefix=(), temperature=0.0, top_k=None, rng=None):
        new, done = self.raw(text, writer, prefix, temperature, top_k, rng)
        words = [u[u != self.WORD] for u in np.split(new[:-1] if done else new, np.flatnonzero((new[:-1] if done else new) == self.WORD))]
        return [u for u in words if len(u)][:None if done else -1]

    def raw(self, text, writer="", prefix=(), temperature=0.0, top_k=None, rng=None, guidance=None, ink=None, strokes=None, attn=None):
        w, C, H, hd = self.w, self.w["tok_emb.weight"].shape[1], self.n_head, self.hd
        guidance = (2.0 if self.label_drop else 1.0) if guidance is None else guidance
        if guidance != 1 and not self.label_drop:
            raise ValueError("guidance needs a model trained with --label_drop; this one was not")
        v = w["writer_emb.weight"][self.writers.index(writer)] if isinstance(writer, str) else np.asarray(writer, np.float32)

        asked = [None if n is None else int(np.clip(n, 0, 99)) for n in (None if ink is None else round(2 * ink), strokes)] if self.hint else []
        hints = [(self.max_text_length + self.text_end - 4 + k, 258 + 10 * k + d) for k, d in
                 enumerate(d for n in asked for d in ((None, None) if n is None else divmod(n, 10))) if d is not None]

        def context(text):
            if self.vector:
                told, flags = self.told(text), np.zeros(40, np.float32)
                flags[[i - 258 for _, i in hints]] = 1
                c = np.concatenate([rms(v)[None], *[rms((w["ctx_proj.weight"] @ told + w["ctx_slot.weight"][0]).reshape(4, -1))] * bool(told.any()),
                                    *[rms(w["hint_proj.weight"] @ flags)[None]] * bool(flags.any())])
            else:
                ids = [b + 1 for b in text.encode()][:self.max_text_length - 4 * bool(self.hint)] + [257] * self.text_end
                at, ids = [*range(len(ids)), *(p for p, _ in hints)], ids + [i for _, i in hints]
                c = np.concatenate([rms(v)[None], rms(w["ctx_emb.weight"][ids] + w["ctx_pos_emb.weight"][at])])
            return [(rms(self.heads(kv[:, :C])) * L["cross_attn.k_norm"], self.heads(kv[:, C:])) for L in self.layers
                    for kv in [c @ L["cross_attn.kv"].T]]

        seq = [self.BOS] + [int(t) for word in prefix for t in [*word, self.WORD, self.WORD]]
        n = min(self.max_seq_length, self.block_size)
        cross = [context(t) for t in ([text] if guidance == 1 else [text, ""])]
        S = len(cross)
        K, V, pen = np.zeros((self.n_layer, S, H, n, hd), np.float32), np.zeros((self.n_layer, S, H, n, hd), np.float32), np.zeros(2, int)
        for t in range(n - 1):
            pen = pen + self.deltas[seq[t]]
            angles = pen[:, None].astype(np.float32) * self.freq
            x0 = rms(w["tok_emb.weight"][seq[t]] + (w["pen_pos_proj.weight"] @ np.concatenate([np.sin(angles), np.cos(angles)], 1).ravel()
                                                    if self.bands else 0))
            cos, sin = self.rotary(t, pen)
            x = np.repeat(x0[None], S, 0)
            step_att = [] if attn is not None and t >= len(seq) - 1 else None
            for i, L in enumerate(self.layers):
                x = w["resid_scale"][i] * x + w["x0_scale"][i] * x0
                a = rms(x)
                kv = rows(L["attn.kv"], a)
                q, k = rms(rows(L["attn.q"], a).reshape(S, H, hd)) * L["attn.q_norm"], rms(kv[:, :C].reshape(S, H, hd)) * L["attn.k_norm"]
                q, k = (np.concatenate([u[..., :hd // 2] * cos + u[..., hd // 2:] * sin, u[..., hd // 2:] * cos - u[..., :hd // 2] * sin], -1)
                        for u in (q, k))
                K[i, :, :, t], V[i, :, :, t] = k, kv[:, C:].reshape(S, H, hd)
                x = x + rows(L["attn.proj"], self.attend(q, K[i, :, :, :t + 1], V[i, :, :, :t + 1]))
                q = rms(rows(L["cross_attn.q"], rms(x)).reshape(S, H, hd)) * L["cross_attn.q_norm"]
                if step_att is not None:
                    ck, cv = cross[0][i]
                    sc = (ck @ q[0][..., None])[..., 0] * hd ** -0.5
                    sc = np.exp(sc - sc.max(-1, keepdims=True))
                    pr = sc / sc.sum(-1, keepdims=True)
                    step_att.append(pr)
                    outs = [L["cross_attn.proj"] @ (pr[..., None, :] @ cv).reshape(-1)] + [L["cross_attn.proj"] @ self.attend(q[s], *cross[s][i]) for s in range(1, S)]
                    x = x + np.stack(outs)
                else:
                    x = x + np.stack([L["cross_attn.proj"] @ self.attend(q[s], *cross[s][i]) for s in range(S)])
                x = x + rows(L["fc_out"], np.maximum(rows(L["fc"], rms(x)), 0) ** 2)
            if t < len(seq) - 1:
                continue
            if step_att is not None:
                attn.append(step_att)
            logits = 15 * np.tanh(rows(w["head.weight"], rms(x)) / 15)
            logits = logits - logits.max(1, keepdims=True)
            logits = logits - np.log(np.exp(logits).sum(1, keepdims=True))
            mixed = logits[0] if S == 1 else logits[1] + guidance * (logits[0] - logits[1])
            if temperature > 0:
                mixed = mixed / temperature
                if top_k:
                    mixed[mixed < np.sort(mixed)[-top_k]] = -np.inf
                p = np.exp(mixed - mixed.max())
                seq.append(int((rng or np.random.default_rng()).choice(len(p), p=p / p.sum())))
            else:
                seq.append(int(mixed.argmax()))
            if seq[-1] == self.END:
                break
        return np.array(seq[1 + sum(len(word) + 2 for word in prefix):], dtype=int), seq[-1] == self.END

    def decode(self, tokens, owners=False):
        points, own, xy, down = [], [], np.zeros(2, int), False
        for idx, t in enumerate(tokens):
            if t == DOWN:
                down = True
                points.append([*xy, 1])
                own.append(idx)
            elif t == UP:
                if down:
                    points.append([*xy, 0])
                    own.append(idx)
                down = False
            elif len(self.paths[t]):
                if down:
                    for p in xy + self.paths[t]:
                        points.append([*p, 1])
                        own.append(idx)
                xy = xy + self.paths[t][-1]
        out = np.array(points, dtype=float).reshape(-1, 3)
        out[:, :2] *= self.grid
        for a, b in strokes(out):
            if b - a >= 3:
                out[a + 1:b - 1, :2] = (out[a:b - 2, :2] + out[a + 1:b - 1, :2] + out[a + 2:b, :2]) / 3
        curved = curves(out, self.grid)
        return (curved, np.array(own, dtype=int)) if owners else curved

    def draw(self, text, source="", temperature=0.6, top_k=None, rng=None, guidance=None, ink=None, strokes=None):
        new, _ = self.raw(text, source, (), temperature, top_k, rng, guidance, ink, strokes)
        return self.decode(new[new < self.PAD])

    def _split_words(self, new, done, atts=None):
        body = new[:-1] if done else new
        splits = np.flatnonzero(body == self.WORD)
        parts = np.split(body, splits)
        if atts is None:
            words = [u[u != self.WORD] for u in parts]
            return [u for u in words if len(u)][:None if done else -1]
        ab = np.asarray(atts[:-1] if done else atts)
        aparts = np.split(ab, splits, axis=0)
        words, watt = [], []
        for u, a in zip(parts, aparts):
            keep = u != self.WORD
            if keep.any():
                words.append(u[keep])
                watt.append(a[keep])
        return (words, watt) if done else (words[:-1], watt[:-1])

    def write(self, text, writer="", temperature=0.0, top_k=None, seed=0, n_at_a_time=2):
        rng, words, prior, prior_tokens = np.random.default_rng(seed), [], [], []
        parsed = [(a, m, pr) for a, m, pr in (decompose_word(w, self.known_bytes) for w in text.split()) if a or pr]
        if not any(m or pr for _, m, pr in parsed):
            texts = [a for a, _, _ in parsed]
            for i in range(0, len(texts), n_at_a_time):
                chunk = texts[i:i + n_at_a_time]
                if len(" ".join(prior + chunk).encode()) > self.max_text_length:
                    prior, prior_tokens = [], []
                tokens = self.tokens(" ".join(prior + chunk), writer, prior_tokens, temperature, top_k, rng)
                for word in chunk[len(tokens):]:
                    tokens += self.tokens(word, writer, (), temperature, top_k, rng)[:1] or [np.zeros(0, int)]
                words += [self.decode(t) for t in tokens[:len(chunk)]]
                prior, prior_tokens = (chunk[-1:], tokens[:len(chunk)][-1:]) if all(len(t) for t in tokens[:len(chunk)]) else ([], [])
            return words

        i = 0
        while i < len(parsed):
            if not parsed[i][0]:
                parts, x_r = [], 0.0
                for p_ch in reversed(parsed[i][2]):
                    g = _prefix_glyph(p_ch, x_r, 0.0, 0.123)
                    if g is not None:
                        parts.append(g)
                        x_r = float(g[:, 0].min())
                words.append(np.vstack(parts) if parts else np.zeros((0, 3)))
                prior, prior_tokens, i = [], [], i + 1
                continue
            chunk_items = []
            while i < len(parsed) and len(chunk_items) < n_at_a_time and parsed[i][0]:
                if chunk_items and len(" ".join([x[0] for x in chunk_items] + [parsed[i][0]]).encode()) > self.max_text_length:
                    break
                chunk_items.append(parsed[i])
                i += 1
            chunk = [x[0] for x in chunk_items]
            if len(" ".join(prior + chunk).encode()) > self.max_text_length:
                prior, prior_tokens = [], []
            need_att = any(m or pr for _, m, pr in chunk_items)
            prompt = " ".join(prior + chunk)
            atts = [] if need_att else None
            new, done = self.raw(prompt, writer, prior_tokens, temperature, top_k, rng, attn=atts)
            if need_att:
                wtoks, watts = self._split_words(new, done, atts)
            else:
                wtoks, watts = self._split_words(new, done), []
            offset, offsets = len(" ".join(prior).encode()) + (1 if prior else 0), []
            for w_str in chunk:
                n_b = len(w_str.encode())
                offsets.append((offset, offset + n_b))
                offset += n_b + 1
            final_toks = []
            for j, (w_str, w_marks, w_prefs) in enumerate(chunk_items):
                if j < len(wtoks):
                    t_w = wtoks[j]
                    c0, c1 = offsets[j]
                    a_slice = watts[j][:, :, :, 1 + c0:min(1 + c1, watts[j].shape[-1])] if need_att and j < len(watts) else np.zeros((0, 0, 0, 0))
                else:
                    ra = [] if (w_marks or w_prefs) else None
                    rn, rd = self.raw(w_str, writer, (), temperature, top_k, rng, attn=ra)
                    if ra is not None:
                        rt, rw = self._split_words(rn, rd, ra)
                        t_w = rt[0] if rt else np.zeros(0, int)
                        a_slice = rw[0][:, :, :, 1:min(1 + len(w_str.encode()), rw[0].shape[-1])] if rw else np.zeros((0, 0, 0, 0))
                    else:
                        rt = self._split_words(rn, rd)
                        t_w, a_slice = (rt[0] if rt else np.zeros(0, int)), np.zeros((0, 0, 0, 0))
                final_toks.append(t_w)
                if (w_marks or w_prefs) and len(t_w):
                    pts, own = self.decode(t_w, owners=True)
                    words.append(apply_marks(pts, own, a_slice, w_str, w_marks, w_prefs))
                else:
                    words.append(self.decode(t_w))
            prior, prior_tokens = (chunk[-1:], final_toks[-1:]) if all(len(t) for t in final_toks) else ([], [])
        return words


def layout(words, line_width=8.0, line_height=0.55, space=0.16):
    placed, x, y = [], 0.0, 0.0
    for p in words:
        if not len(p):
            continue
        p = p - [p[:, 0].min(), 0, 0]
        if x > 0 and x + p[:, 0].max() > line_width:
            x, y = 0.0, y + line_height
        placed.append(p + [x, y, 0])
        x += p[:, 0].max() + space
    return placed


def sheet(drawings, cols, gap=0.3):
    placed = []
    for k, p in enumerate(drawings):
        if len(p):
            centre = (p[:, :2].min(0) + p[:, :2].max(0)) / 2
            placed.append(p - [*centre, 0] + [(k % cols) * (1 + gap), (k // cols) * (1 + gap), 0])
    return placed


def svg(words, path, scale=160, pad=0.3, stroke=2.2, color="#1a237e"):
    words = [w for w in words if len(w)]
    if not words:
        with open(path, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1" width="1" height="1"/>')
        return
    pts = np.concatenate(words)
    lo, hi = pts[:, :2].min(0) - pad, pts[:, :2].max(0) + pad
    lines = []
    for p in words:
        for a, b in strokes(p):
            xy = (p[a:b, :2] - lo) * scale
            xy = xy if b - a > 1 else np.concatenate([xy, xy + 0.01])
            lines.append('<path d="M' + " L".join(f"{u:.1f} {v:.1f}" for u, v in xy) + '"/>')
    w, h = (hi - lo) * scale
    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" width="{w:.0f}" height="{h:.0f}">'
                f'<rect width="100%" height="100%" fill="white"/><g fill="none" stroke="{color}" stroke-width="{stroke}" '
                f'stroke-linecap="round" stroke-linejoin="round">' + "".join(lines) + "</g></svg>")


def main():
    p = argparse.ArgumentParser(description="a small pen: numpy only, and nothing from the rest of this repository. `write` writes text by hand and "
                                            "`draw` draws labels, each with a packed model, and saves an SVG; `export` packs a checkpoint")
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--out", default="hand.npz")
    e.add_argument("--bits", type=int, default=8, help="8 for a handwriting model, 6 for a drawing model")
    w = sub.add_parser("write")
    w.add_argument("text", nargs="?", default="The quick brown fox jumps over the lazy dog")
    w.add_argument("--model", default="hand.npz", help="downloaded from the GitHub release if it is not there")
    w.add_argument("--writer", default="", help="a known writer, or a style vector saved by hand.py (me.npy)")
    w.add_argument("--temperature", type=float, default=None, help="0 writes the most likely ink (the default, unless the style file carries its own)")
    w.add_argument("--writers", action="store_true", help="list the writers and exit")
    w.add_argument("--out", default="hand.svg")
    d = sub.add_parser("draw")
    d.add_argument("text", nargs="?", default="cat", help="labels separated by |")
    d.add_argument("--model", default="sketch.npz", help="downloaded from the GitHub release if it is not there")
    d.add_argument("--n", type=int, default=6, help="drawings of each label")
    d.add_argument("--source", default="", help="draw in the manner of this source; empty for any")
    d.add_argument("--temperature", type=float, default=0.6, help="0 draws the most likely strokes")
    d.add_argument("--guidance", type=float, default=None, help="how hard a drawing is pushed towards its label; 1 is not at all")
    d.add_argument("--ink", type=float, default=None, help="ask for this much ink, in lengths of the longer side")
    d.add_argument("--strokes", type=int, default=None, help="ask for this many strokes")
    d.add_argument("--sources", action="store_true", help="list the sources and exit")
    d.add_argument("--out", default="sketch.svg")
    for q in (w, d):
        q.add_argument("--top_k", type=int, default=None)
        q.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.command == "export":
        export(args.checkpoint, args.out, args.bits)
        return print(f"-> {args.out}")
    pen, t = Pen(args.model), time.time()
    if getattr(args, "writers", False) or getattr(args, "sources", False):
        return print("\n".join(pen.writers[1:]))
    if args.command == "draw":
        rng = np.random.default_rng(args.seed)
        drawings = [pen.draw(text, args.source, args.temperature, args.top_k, rng, args.guidance, args.ink, args.strokes)
                    for text in args.text.split("|") for _ in range(args.n)]
        svg(sheet(drawings, args.n), args.out, stroke=1.6, color="#111")
        return print(f"{len(drawings)} drawings in {time.time() - t:.1f}s -> {args.out}")
    if args.writer.endswith(".npy"):
        style = np.load(args.writer)
        args.writer, args.top_k = style[:-1], args.top_k or 5
        args.temperature = args.temperature if args.temperature is not None else float(style[-1])
    words = pen.write(args.text, args.writer, args.temperature or 0.0, args.top_k, args.seed)
    svg(layout(words), args.out)
    print(f"{len(words)} words in {time.time() - t:.2f}s -> {args.out}")


if __name__ == "__main__":
    main()
