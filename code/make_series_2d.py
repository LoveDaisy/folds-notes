#!/usr/bin/env python3
"""
Wonderloom-style editorial 2D mathematical diagrams & data figures
for《万物成形 · 褶皱》(Episodes 1–4).

Outputs 11 220-DPI PNG figures to an explicit --out-dir.
Use --only to generate one plate; --folds-root selects read-only research data.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, Polygon
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FOLDS_ROOT: Path | None = None
OUT_DIR: Path | None = None

# ---------------------------------------------------------------------------
# Wonderloom Editorial Palette & Typography
# ---------------------------------------------------------------------------
PAPER = "#f8f6f1"          # primary museum paper
PAPER_ALT = "#f1eee7"      # subtle inset panel paper
PAPER_WARM = "#ede8dc"     # deeper warm paper shade
INK = "#1a2230"            # primary ink
MUTED = "#57606e"          # secondary muted ink
FAINT = "#8a857b"          # subtle caption ink
LINE = "#d6d0c4"           # soft hairline guides
LINE_FAINT = "#e5e0d5"     # very light grid

PRUSSIAN = "#1d3a5c"       # deep Prussian blue
PRUSSIAN_MID = "#2b547e"   # lighter Prussian blue
PRUSSIAN_WASH = "#dce5ef"  # soft blue wash

VERMILION = "#b5412f"      # vermilion 朱红
VERMILION_MID = "#cf5c48"
VERMILION_WASH = "#f4dfd9"

OCHRE = "#b88228"          # warm ochre gold
OCHRE_WASH = "#f2e7cf"

SAGE = "#3b6e68"           # soft sage/teal
SAGE_WASH = "#dce9e6"

DPI = 220

FONT_SERIF = ["Songti SC", "Hiragino Mincho ProN", "STIXGeneral", "DejaVu Serif"]
FONT_SANS = ["Hiragino Sans GB", "PingFang HK", "Helvetica Neue", "DejaVu Sans"]


def setup_rc():
    plt.rcParams.update({
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "savefig.edgecolor": "none",
        "font.family": "serif",
        "font.serif": FONT_SERIF,
        "font.sans-serif": FONT_SANS,
        "mathtext.fontset": "stix",
        "axes.edgecolor": LINE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.unicode_minus": False,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    })


def style_minimal_axes(ax, left=True, bottom=True, grid=False, set_sans_ticks=True):
    ax.set_facecolor(PAPER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bdb6a8")
        ax.spines[sp].set_linewidth(0.85)
    ax.tick_params(
        direction="out",
        length=3.5,
        width=0.75,
        colors=MUTED,
        labelsize=8.5,
    )
    if set_sans_ticks:
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontfamily(FONT_SANS)
    if grid:
        ax.grid(True, color=LINE_FAINT, linewidth=0.65, linestyle="-", zorder=0)


def add_header(fig, title: str, subtitle: str | None = None, y_title: float = 0.962):
    fig.text(
        0.045, y_title, title,
        fontsize=13.5, fontweight="bold", color=INK,
        va="top", ha="left", fontfamily=FONT_SERIF,
    )
    if subtitle:
        fig.text(
            0.045, y_title - 0.052, subtitle,
            fontsize=8.7, color=MUTED,
            va="top", ha="left", fontfamily=FONT_SANS,
        )
        rule_y = y_title - 0.095
    else:
        rule_y = y_title - 0.052
    line = matplotlib.lines.Line2D(
        [0.045, 0.955], [rule_y, rule_y],
        transform=fig.transFigure, color=LINE, linewidth=0.75,
    )
    fig.add_artist(line)
    return rule_y


def save_fig(fig, name: str):
    out = OUT_DIR / name
    fig.savefig(out, dpi=DPI, facecolor=PAPER)
    plt.close(fig)
    print(f"Saved {out.name}")


# ===========================================================================
# 1. ep1_paper_folds.png
# ===========================================================================
def make_ep1_paper_folds():
    fig = plt.figure(figsize=(8.0, 4.65))
    add_header(
        fig,
        "在单位正方形内折叠无限长的纸条",
        "俯视 1×1 正方体顶面：不改变占地，也不扰动其余部分，单在一条竖带里就能添进任意长的纸",
        y_title=0.958,
    )

    axes = [
        fig.add_axes([0.075, 0.145, 0.375, 0.64]),
        fig.add_axes([0.555, 0.145, 0.375, 0.64]),
    ]

    xs10 = np.linspace(0.0, 1.0, 11)
    ys10 = np.array([0.0 if i % 2 == 0 else 1.0 for i in range(11)])

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(-0.12, 1.12)
        ax.set_ylim(-0.24, 1.16)
        ax.axis("off")

        sq = patches.Rectangle((0, 0), 1, 1, facecolor=PAPER_ALT, edgecolor=INK, linewidth=1.2, zorder=1)
        ax.add_patch(sq)
        for x in xs10[1:-1]:
            ax.plot([x, x], [0, 1], color=LINE, linewidth=0.75, linestyle="-", zorder=2)

        ax.text(0.0, -0.055, "0", fontsize=8, color=MUTED, ha="center", va="top", fontfamily=FONT_SANS)
        ax.text(1.0, -0.055, "1", fontsize=8, color=MUTED, ha="center", va="top", fontfamily=FONT_SANS)
        ax.text(-0.045, 0.0, "0", fontsize=8, color=MUTED, ha="right", va="center", fontfamily=FONT_SANS)
        ax.text(-0.045, 1.0, "1", fontsize=8, color=MUTED, ha="right", va="center", fontfamily=FONT_SANS)

    # Left panel
    ax0 = axes[0]
    ax0.set_title("等分 10 条竖带", fontsize=11, fontweight="bold", color=INK, pad=6, fontfamily=FONT_SERIF)
    ax0.plot(xs10, ys10, color=PRUSSIAN, linewidth=2.2, zorder=4)
    ax0.scatter(xs10, ys10, s=16, color=PRUSSIAN, zorder=5)
    ax0.scatter([0.0, 1.0], [0.0, 0.0], s=38, facecolor=PAPER, edgecolor=PRUSSIAN, linewidth=1.6, zorder=6)

    ax0.annotate("", xy=(0.0, 1.055), xytext=(0.1, 1.055),
                 arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.85, shrinkA=0, shrinkB=0))
    ax0.text(0.05, 1.085, "0.1", fontsize=8, color=MUTED, ha="center", va="bottom", fontfamily=FONT_SANS)

    ax0.text(0.5, -0.19,
             r"每段长 $\sqrt{1 + 0.1^2} \approx 1.005$，共 10 段，总长 $> 10$",
             fontsize=8.8, color=PRUSSIAN, ha="center", va="top", fontfamily=FONT_SANS)

    # Right panel
    ax1 = axes[1]
    ax1.set_title("只把第 5 条再拆成 9 趟", fontsize=11, fontweight="bold", color=INK, pad=6, fontfamily=FONT_SERIF)

    hl = patches.Rectangle((0.4, 0.0), 0.1, 1.0, facecolor=VERMILION_WASH, edgecolor=VERMILION_MID,
                           linewidth=0.8, linestyle="--", alpha=0.85, zorder=2)
    ax1.add_patch(hl)

    ax1.plot(xs10[:5], ys10[:5], color=PRUSSIAN_MID, linewidth=1.9, zorder=4)
    ax1.plot(xs10[5:], ys10[5:], color=PRUSSIAN_MID, linewidth=1.9, zorder=4)
    ax1.scatter(xs10[:5], ys10[:5], s=14, color=PRUSSIAN_MID, zorder=5)
    ax1.scatter(xs10[5:], ys10[5:], s=14, color=PRUSSIAN_MID, zorder=5)

    ax1.plot([0.4, 0.5], [0.0, 1.0], color=FAINT, linewidth=1.0, linestyle=":", zorder=3)

    xs9 = np.linspace(0.4, 0.5, 10)
    ys9 = np.array([0.0 if i % 2 == 0 else 1.0 for i in range(10)])
    ax1.plot(xs9, ys9, color=VERMILION, linewidth=1.35, zorder=6)

    ax1.scatter([0.4, 0.5], [0.0, 1.0], s=44, facecolor=PAPER, edgecolor=VERMILION, linewidth=1.8, zorder=7)

    ax1.annotate("原入口", xy=(0.395, -0.01), xytext=(0.20, -0.085),
                 fontsize=8.2, color=VERMILION, fontweight="bold", fontfamily=FONT_SANS,
                 ha="center", va="top",
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9, connectionstyle="arc3,rad=-0.12"))
    ax1.annotate("原出口仍在对边", xy=(0.505, 1.01), xytext=(0.75, 1.085),
                 fontsize=8.2, color=VERMILION, fontweight="bold", fontfamily=FONT_SANS,
                 ha="center", va="bottom",
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9, connectionstyle="arc3,rad=-0.12"))

    ax1.text(0.5, -0.19,
             "奇数趟（9 趟）：出口仍在对边，不扰动其余部分",
             fontsize=8.8, color=VERMILION, ha="center", va="top", fontfamily=FONT_SANS)

    save_fig(fig, "ep1_paper_folds.png")


# ===========================================================================
# 2. ep1_koch_wall.png
# ===========================================================================
def koch_points(level: int) -> np.ndarray:
    pts = np.array([[0.0, 0.0], [1.0, 0.0]])
    rot60 = np.array([[0.5, -math.sqrt(3) / 2], [math.sqrt(3) / 2, 0.5]])
    for _ in range(level):
        new_pts = []
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            v = (b - a) / 3.0
            p1 = a + v
            p2 = p1 + rot60 @ v
            p3 = a + 2.0 * v
            new_pts.extend([a, p1, p2, p3])
        new_pts.append(pts[-1])
        pts = np.array(new_pts)
    return pts


def make_ep1_koch_wall():
    fig = plt.figure(figsize=(8.2, 5.75))
    add_header(
        fig,
        "科赫曲线与无限面积的纸墙",
        "每次把每段中间三分之一换成等边三角形的两边，线长乘 4/3；沿折线立起高为 1 的纸墙，占地有限，面积却趋向无穷",
        y_title=0.962,
    )

    labels = [
        (r"$n = 0$", r"$L = 1$"),
        (r"$n = 1$", r"$L = 4/3 \approx 1.33$"),
        (r"$n = 2$", r"$L = 16/9 \approx 1.78$"),
        (r"$n = 3$", r"$L = 64/27 \approx 2.37$"),
    ]
    w_panel = 0.21
    gap = 0.023
    x0 = 0.045
    for lvl in range(4):
        ax = fig.add_axes([x0 + lvl * (w_panel + gap), 0.655, w_panel, 0.19])
        ax.set_aspect("equal")
        ax.set_xlim(-0.06, 1.06)
        ax.set_ylim(-0.08, 0.39)
        ax.axis("off")

        card = FancyBboxPatch(
            (-0.04, -0.05), 1.08, 0.42,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor=PAPER_ALT, edgecolor=LINE, linewidth=0.65, zorder=0,
        )
        ax.add_patch(card)

        pts = koch_points(lvl)
        if lvl == 0:
            ax.plot(pts[:, 0], pts[:, 1], color=PRUSSIAN, lw=2.0, zorder=3)
        else:
            for k in range(0, len(pts) - 1, 4):
                ax.plot(pts[k:k+2, 0], pts[k:k+2, 1], color=PRUSSIAN, lw=1.65 - 0.18 * lvl, zorder=3)
                ax.plot(pts[k+1:k+4, 0], pts[k+1:k+4, 1], color=VERMILION, lw=1.75 - 0.18 * lvl, zorder=4)
                ax.plot(pts[k+3:k+5, 0], pts[k+3:k+5, 1], color=PRUSSIAN, lw=1.65 - 0.18 * lvl, zorder=3)

        ax.text(0.5, -0.105, f"{labels[lvl][0]}   ({labels[lvl][1]})",
                fontsize=8.3, color=INK, ha="center", va="top", fontfamily=FONT_SANS)

    # Bottom panel: Isometric 3D extruded paper wall along n = 2 with peaks facing forward (-y)
    # so the dramatic central triangular folds project TOWARD the viewer!
    ax3d = fig.add_axes([0.045, 0.045, 0.91, 0.545])
    ax3d.set_aspect("equal")
    ax3d.axis("off")

    pts = koch_points(2)
    pts[:, 1] = -pts[:, 1]  # peaks project forward toward the viewer (-y)!

    az = math.radians(-24.0)
    el = math.radians(26.0)

    def proj(x, y, z):
        xr = x * math.cos(az) - y * math.sin(az)
        yr = x * math.sin(az) + y * math.cos(az)
        u = xr
        v = yr * math.sin(el) + z * math.cos(el)
        depth = -yr * math.cos(el) + z * math.sin(el)  # larger depth = closer to viewer
        return u, v, depth

    # Ground footprint rectangle [0, 1] x [-0.34, 0.08]
    gx = [0.0, 1.0, 1.0, 0.0]
    gy = [-0.35, -0.35, 0.08, 0.08]
    gp = [proj(x, y, 0.0)[:2] for x, y in zip(gx, gy)]
    ax3d.add_patch(Polygon(gp, closed=True, facecolor=PAPER_ALT, edgecolor=LINE, linewidth=0.9, zorder=1))

    for t in np.linspace(0.1, 0.9, 9):
        p0, p1 = proj(t, -0.35, 0.0)[:2], proj(t, 0.08, 0.0)[:2]
        ax3d.plot([p0[0], p1[0]], [p0[1], p1[1]], color=LINE_FAINT, lw=0.6, zorder=1.2)
    for t in np.linspace(-0.30, 0.0, 4):
        p0, p1 = proj(0.0, t, 0.0)[:2], proj(1.0, t, 0.0)[:2]
        ax3d.plot([p0[0], p1[0]], [p0[1], p1[1]], color=LINE_FAINT, lw=0.6, zorder=1.2)

    H = 0.44
    light_dir = np.array([-0.55, -0.78, 0.30])
    light_dir /= np.linalg.norm(light_dir)

    quads = []
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        dx, dy = x2 - x1, y2 - y1
        seg_len = math.hypot(dx, dy)
        nx, ny = dy / seg_len, -dx / seg_len
        nvec = np.array([nx, ny, 0.0])
        lam = float(np.dot(nvec, light_dir))
        shade = 0.5 + 0.5 * lam
        c_dark = np.array([0.78, 0.83, 0.89])
        c_light = np.array([0.985, 0.975, 0.95])
        rgb = c_dark * (1 - shade) + c_light * shade

        p00 = proj(x1, y1, 0.0)
        p10 = proj(x2, y2, 0.0)
        p11 = proj(x2, y2, H)
        p01 = proj(x1, y1, H)
        avg_depth = 0.25 * (p00[2] + p10[2] + p11[2] + p01[2])
        quads.append((avg_depth, [p00[:2], p10[:2], p11[:2], p01[:2]], rgb))

    quads.sort(key=lambda item: item[0])

    for rank, (_, poly_pts, rgb) in enumerate(quads):
        poly = Polygon(poly_pts, closed=True, facecolor=rgb, edgecolor=PRUSSIAN,
                       linewidth=0.72, alpha=0.97, zorder=10 + rank * 0.1)
        ax3d.add_patch(poly)
        ax3d.plot([poly_pts[3][0], poly_pts[2][0]], [poly_pts[3][1], poly_pts[2][1]],
                  color=PRUSSIAN, lw=1.7, zorder=10 + rank * 0.1 + 0.04)
        ax3d.plot([poly_pts[0][0], poly_pts[1][0]], [poly_pts[0][1], poly_pts[1][1]],
                  color=VERMILION, lw=1.55, zorder=10 + rank * 0.1 + 0.03)

    # Height bracket at left end (0, 0)
    b0 = proj(-0.045, 0.0, 0.0)[:2]
    b1 = proj(-0.045, 0.0, H)[:2]
    ax3d.annotate("", xy=b1, xytext=b0,
                  arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0, shrinkA=0, shrinkB=0), zorder=40)
    ax3d.text(b0[0] - 0.03, 0.5 * (b0[1] + b1[1]), "高 = 1",
              fontsize=9.2, color=INK, fontweight="bold", ha="right", va="center", fontfamily=FONT_SANS, zorder=40)

    # Footprint span bracket along front edge y = -0.39
    f0 = proj(0.0, -0.40, 0.0)[:2]
    f1 = proj(1.0, -0.40, 0.0)[:2]
    ax3d.annotate("", xy=f1, xytext=f0,
                  arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.0, shrinkA=0, shrinkB=0), zorder=40)
    ax3d.text(0.5 * (f0[0] + f1[0]) - 0.04, 0.5 * (f0[1] + f1[1]) - 0.065,
              "底边跨度 = 1（占地始终有限）",
              fontsize=8.8, color=MUTED, ha="center", va="top", fontfamily=FONT_SANS, zorder=40)

    note_x = 1.05
    ax3d.text(note_x, 0.34, "沿科赫折线立起的纸墙",
              fontsize=10.8, fontweight="bold", color=INK, ha="left", va="top", fontfamily=FONT_SERIF)
    ax3d.text(note_x, 0.25, "图例为 $n = 2$（16 面折墙）",
              fontsize=8.6, color=MUTED, ha="left", va="top", fontfamily=FONT_SANS)
    ax3d.text(note_x, 0.15,
              "墙高恒为 1，底面始终落在\n有限的矩形占地之内；\n随着阶数 $n$ 增大，纸墙面积\n按 $(4/3)^n \\to \\infty$ 无限增长。",
              fontsize=8.8, color=VERMILION, ha="left", va="top", linespacing=1.6, fontfamily=FONT_SANS)

    ax3d.plot([note_x, note_x + 0.075], [-0.11, -0.11], color=VERMILION, lw=1.8)
    ax3d.text(note_x + 0.095, -0.11, "地面折线迹（科赫曲线）", fontsize=8.0, color=MUTED, va="center", fontfamily=FONT_SANS)
    ax3d.plot([note_x, note_x + 0.075], [-0.175, -0.175], color=PRUSSIAN, lw=1.8)
    ax3d.text(note_x + 0.095, -0.175, "纸墙顶缘（面积 = 折线长 × 1）", fontsize=8.0, color=MUTED, va="center", fontfamily=FONT_SANS)

    ax3d.set_xlim(-0.24, 1.56)
    ax3d.set_ylim(-0.46, 0.48)

    save_fig(fig, "ep1_koch_wall.png")


# ===========================================================================
# 3. ep2_ring_reach.png
# ===========================================================================
def make_ep2_ring_reach():
    r_in = 0.4
    r_out = 1.0
    g = 0.18
    L_strip, _ = quad(lambda rho: math.exp(g * rho**3), 0.0, 1.0)
    L_strip *= (r_out - r_in)
    r_reach = r_in + L_strip
    r_target = math.exp(g)
    gap = r_target - r_reach

    fig = plt.figure(figsize=(8.5, 4.85))
    add_header(
        fig,
        "圆环花边为何既铺不平，也做不成对称的碗？",
        r"内圈 $r_{\mathrm{in}}=0.4$ 固定，生长倍率 $\lambda(\rho)=e^{0.18\rho^3}$；径向细条拉直最远仅到 1.0284，仍够不到外缘目标圆 1.197",
        y_title=0.958,
    )

    # Aligned editorial panel titles
    fig.text(0.265, 0.822, "俯视圆环：拉直也够不到", fontsize=10.8, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)
    fig.text(0.750, 0.822, "竖直剖面：做成碗反而更短", fontsize=10.8, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)

    # Left panel: top-down ring
    axL = fig.add_axes([0.035, 0.055, 0.455, 0.72])
    axL.set_aspect("equal")
    axL.set_xlim(-1.38, 1.56)
    axL.set_ylim(-1.42, 1.45)
    axL.axis("off")

    ring_outer = Circle((0, 0), r_out, facecolor=PAPER_ALT, edgecolor=FAINT,
                        linewidth=0.95, linestyle=":", zorder=1)
    axL.add_patch(ring_outer)

    target_c = Circle((0, 0), r_target, facecolor="none", edgecolor=VERMILION,
                      linewidth=1.7, linestyle="--", zorder=3)
    axL.add_patch(target_c)

    inner_c = Circle((0, 0), r_in, facecolor=PAPER_WARM, edgecolor=PRUSSIAN,
                     linewidth=1.4, hatch="///", zorder=4)
    axL.add_patch(inner_c)
    axL.text(0.0, 0.0, "固定内圈\n$r=0.4$", fontsize=7.6, color=INK, ha="center", va="center",
             fontfamily=FONT_SANS,
             bbox=dict(boxstyle="round,pad=0.18", facecolor=PAPER, edgecolor="none", alpha=0.90), zorder=7)

    strip_h = 0.075
    axL.add_patch(patches.Rectangle(
        (r_in, -strip_h / 2), L_strip, strip_h,
        facecolor=PRUSSIAN_WASH, edgecolor=PRUSSIAN, linewidth=1.6, zorder=5,
    ))
    for rho in np.linspace(0.0, 1.0, 7)[1:-1]:
        pos = r_in + (r_out - r_in) * quad(lambda t: math.exp(g * t**3), 0.0, rho)[0]
        axL.plot([pos, pos], [-strip_h / 2, strip_h / 2], color=PRUSSIAN, lw=0.75, zorder=5.5)

    axL.add_patch(patches.Rectangle(
        (r_reach, -strip_h / 2), gap, strip_h,
        facecolor=VERMILION_WASH, edgecolor=VERMILION, linewidth=0.9, linestyle=":", zorder=4.5,
    ))

    axL.plot([r_reach, r_reach], [-0.12, 0.14], color=PRUSSIAN, lw=1.0, zorder=6)
    axL.plot([r_target, r_target], [-0.12, 0.14], color=VERMILION, lw=1.0, zorder=6)
    axL.annotate("", xy=(r_target, -0.15), xytext=(r_reach, -0.15),
                 arrowprops=dict(arrowstyle="<->", color=VERMILION, lw=1.1, shrinkA=0, shrinkB=0), zorder=7)
    axL.annotate(f"缺口 {gap:.3f}", xy=(0.5 * (r_reach + r_target), -0.17), xytext=(1.22, -0.58),
                 fontsize=8.3, color=VERMILION, fontweight="bold", ha="center", va="top", fontfamily=FONT_SANS,
                 bbox=dict(boxstyle="round,pad=0.16", facecolor=PAPER, edgecolor="none", alpha=0.9),
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9, connectionstyle="arc3,rad=-0.12"), zorder=8)

    axL.annotate(f"拉直最远 {r_reach:.4f}", xy=(r_reach, 0.05), xytext=(0.64, 0.48),
                 fontsize=8.5, color=PRUSSIAN, fontweight="bold", fontfamily=FONT_SANS, ha="center",
                 arrowprops=dict(arrowstyle="->", color=PRUSSIAN, lw=0.95, connectionstyle="arc3,rad=-0.15"))

    axL.annotate(r"外缘目标圆 $r \approx 1.197$",
                 xy=(r_target * math.cos(math.radians(58)), r_target * math.sin(math.radians(58))),
                 xytext=(-0.06, 1.32),
                 fontsize=8.5, color=VERMILION, fontweight="bold", fontfamily=FONT_SANS, ha="center",
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.95, connectionstyle="arc3,rad=-0.12"))

    # Cleanly placed original rim label inside the light ring wash
    axL.annotate("原外缘 $r=1.0$", xy=(-0.707, -0.707), xytext=(-0.95, -1.26),
                 fontsize=7.9, color=MUTED, ha="center", va="top", fontfamily=FONT_SANS,
                 arrowprops=dict(arrowstyle="->", color=FAINT, lw=0.85))

    # Right panel: vertical cross-section
    axR = fig.add_axes([0.555, 0.145, 0.405, 0.625])
    style_minimal_axes(axR, left=True, bottom=True, grid=False)
    axR.set_aspect("equal")
    axR.set_xlim(-0.04, 1.34)
    axR.set_ylim(-0.21, 0.70)
    axR.set_xlabel("距圆心水平距离 $r$", fontsize=8.8, color=MUTED, fontfamily=FONT_SANS)
    axR.set_ylabel("高度 $z$", fontsize=8.8, color=MUTED, fontfamily=FONT_SANS)

    axR.axvline(0.0, color=LINE, lw=1.0, ls="-.", zorder=1)
    axR.text(0.03, 0.65, "对称轴", fontsize=7.8, color=FAINT, fontfamily=FONT_SANS, va="top")

    axR.plot([0.0, r_in], [0.0, 0.0], color=LINE, lw=2.2, ls=":", zorder=2)
    axR.scatter([r_in], [0.0], s=32, color=INK, zorder=7)
    axR.text(0.20, -0.055, "内圈固定\n$r=0.4$", fontsize=7.6, color=MUTED, ha="center", va="top", fontfamily=FONT_SANS)

    axR.plot([r_in, r_reach], [0.0, 0.0], color=PRUSSIAN, lw=2.8, zorder=5)
    axR.scatter([r_reach], [0.0], s=36, color=PRUSSIAN, zorder=7)

    axR.axvline(r_target, color=VERMILION, lw=1.3, ls="--", zorder=2)
    axR.text(r_target + 0.025, 0.64, "目标\n$1.197$", fontsize=8.0, color=VERMILION, fontweight="bold",
             ha="left", va="top", fontfamily=FONT_SANS)

    # Shallow bowl (exact arc length L_strip)
    R_b1 = 0.68
    th1 = np.linspace(0.0, L_strip / R_b1, 120)
    bx1 = r_in + R_b1 * np.sin(th1)
    bz1 = R_b1 * (1.0 - np.cos(th1))
    axR.plot(bx1, bz1, color=VERMILION, lw=2.5, zorder=6)
    axR.scatter([bx1[-1]], [bz1[-1]], s=38, color=VERMILION, zorder=7)
    axR.plot([bx1[-1], bx1[-1]], [0.0, bz1[-1]], color=VERMILION, lw=1.0, ls=":", zorder=4)
    axR.scatter([bx1[-1]], [0.0], s=20, facecolor=PAPER, edgecolor=VERMILION, lw=1.2, zorder=7)

    # Deeper bowl (exact arc length L_strip)
    R_b2 = 0.42
    th2 = np.linspace(0.0, L_strip / R_b2, 120)
    bx2 = r_in + R_b2 * np.sin(th2)
    bz2 = R_b2 * (1.0 - np.cos(th2))
    axR.plot(bx2, bz2, color=OCHRE, lw=1.9, ls="--", zorder=5)
    axR.scatter([bx2[-1]], [bz2[-1]], s=28, color=OCHRE, zorder=7)
    axR.plot([bx2[-1], bx2[-1]], [0.0, bz2[-1]], color=OCHRE, lw=0.9, ls=":", zorder=4)

    # Clean non-overlapping bowl annotations
    axR.annotate("浅碗壁\n(同长 0.6284)", xy=(bx1[-1], bz1[-1]), xytext=(0.98, 0.46),
                 fontsize=8.0, color=VERMILION, fontweight="bold", fontfamily=FONT_SANS, ha="center",
                 bbox=dict(boxstyle="round,pad=0.14", facecolor=PAPER, edgecolor="none", alpha=0.88),
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9))
    axR.annotate("更深的碗\n投影更短", xy=(bx2[-1], bz2[-1]), xytext=(0.44, 0.51),
                 fontsize=8.0, color=OCHRE, fontweight="bold", fontfamily=FONT_SANS, ha="center",
                 arrowprops=dict(arrowstyle="->", color=OCHRE, lw=0.9))

    axR.annotate("", xy=(bx1[-1], -0.075), xytext=(r_reach, -0.075),
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.15, shrinkA=0, shrinkB=0))
    axR.text(0.84, -0.115, "碗越深，水平投影越短",
             fontsize=8.4, color=VERMILION, fontweight="bold", ha="center", va="top", fontfamily=FONT_SANS)

    axR.text(r_reach + 0.01, 0.038, "1.0284", fontsize=7.6, color=PRUSSIAN, ha="center", va="bottom", fontfamily=FONT_SANS)
    axR.set_xticks([0.0, 0.4, 0.8, 1.0, 1.2])
    axR.set_yticks([0.0, 0.2, 0.4, 0.6])

    save_fig(fig, "ep2_ring_reach.png")


# ===========================================================================
# 4. ep2_photocopier_wire.png
# ===========================================================================
def solve_sine_amplitude_for_arclength(width: float = 10.0, target_len: float = 11.0) -> float:
    k = 2.0 * math.pi / width
    def arc_len(A: float) -> float:
        val, _ = quad(lambda x: math.sqrt(1.0 + (A * k * math.cos(k * x))**2), 0.0, width)
        return val
    return brentq(lambda A: arc_len(A) - target_len, 0.1, 5.0)


def make_ep2_photocopier_wire():
    W = 10.0
    L_wire = 11.0
    A1 = solve_sine_amplitude_for_arclength(W, L_wire)
    k1 = 2.0 * math.pi / W
    R1 = 1.0 / (A1 * k1**2)

    for m in (1, 2, 4):
        Am = A1 / m
        km = m * k1
        Lm, _ = quad(lambda x: math.sqrt(1.0 + (Am * km * math.cos(km * x))**2), 0.0, W)
        assert abs(Lm - L_wire) < 1e-6

    fig = plt.figure(figsize=(8.6, 6.65))
    add_header(
        fig,
        "复印机里的铁丝与花边：弯曲账 vs 拉伸账",
        r"上排：横向均为 10 cm、弧长恒为 11.00 cm 的正弦铁丝等比缩印；下排：花边宽度固定为 1 cm，大波浪却把连接线扯长得多",
        y_title=0.968,
    )

    xs = np.linspace(0.0, W, 600)
    top_specs = [
        (1, "1 个波（原图）", r"曲率半径 $R$", r"弯曲能 $\times 1$"),
        (2, "缩印一半拼 2 个波", r"曲率半径 $R/2$", r"弯曲能 $\times 4$"),
        (4, "缩至 1/4 拼 4 个波", r"曲率半径 $R/4$", r"弯曲能 $\times 16$"),
    ]
    pw = 0.285
    pgap = 0.027
    px0 = 0.052
    for idx, (m, ptitle, r_lbl, e_lbl) in enumerate(top_specs):
        ax = fig.add_axes([px0 + idx * (pw + pgap), 0.525, pw, 0.305])
        ax.set_aspect("equal")
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-4.05, 2.35)
        style_minimal_axes(ax, left=(idx == 0), bottom=True, grid=False)
        ax.set_xticks([0, 5, 10])
        ax.set_xticklabels(["0", "5", "10 cm"])
        if idx == 0:
            ax.set_yticks([-4, -2, 0, 2])
            ax.set_ylabel("高度 (cm)", fontsize=8.2, color=MUTED, fontfamily=FONT_SANS)
        else:
            ax.set_yticks([])

        ax.axhline(0.0, color=LINE, lw=0.75, ls=":", zorder=1)

        Am = A1 / m
        km = m * k1
        ys = Am * np.sin(km * xs)
        ax.plot(xs, ys, color=PRUSSIAN, lw=2.1, zorder=4)

        xc = W / (4.0 * m)
        yc = Am
        Rm = R1 / m
        ax.add_patch(Circle((xc, yc - Rm), Rm, facecolor=VERMILION_WASH, edgecolor="none", alpha=0.55, zorder=2))
        ax.add_patch(Circle((xc, yc - Rm), Rm, facecolor="none", edgecolor=VERMILION,
                            linewidth=1.25, linestyle="--", zorder=3))
        ax.scatter([xc], [yc], s=20, color=VERMILION, zorder=6)
        ax.plot([xc, xc], [yc - Rm, yc], color=VERMILION, lw=1.0, zorder=5)
        ax.scatter([xc], [yc - Rm], s=12, color=VERMILION, zorder=6)

        # Clean non-overlapping radius labels well below the sine waves
        if m == 1:
            ax.annotate(f"{r_lbl}\n({Rm:.2f} cm)", xy=(xc + Rm * 0.78, yc - Rm * 1.45), xytext=(5.55, -2.95),
                        fontsize=7.8, color=VERMILION, va="center", ha="left", fontfamily=FONT_SANS,
                        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.85))
        elif m == 2:
            ax.annotate(f"{r_lbl} ({Rm:.2f} cm)", xy=(xc + Rm * 0.75, yc - Rm * 1.15), xytext=(3.6, -2.75),
                        fontsize=7.8, color=VERMILION, ha="left", va="center", fontfamily=FONT_SANS,
                        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.85))
        else:
            ax.annotate(f"{r_lbl} ({Rm:.2f} cm)", xy=(xc + Rm * 0.55, yc - Rm * 1.15), xytext=(2.8, -2.55),
                        fontsize=7.8, color=VERMILION, ha="left", va="center", fontfamily=FONT_SANS,
                        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.85))

        ax.set_title(ptitle, fontsize=10.0, fontweight="bold", color=INK, pad=6, fontfamily=FONT_SERIF)
        ax.text(9.8, 2.05, e_lbl, fontsize=8.3, color=VERMILION if m == 4 else (OCHRE if m == 2 else PRUSSIAN),
                fontweight="bold", ha="right", va="top", fontfamily=FONT_SANS,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=PAPER_ALT, edgecolor=LINE, lw=0.7))

    fig.text(0.5, 0.452, "把铁丝放回宽度恒为 1 cm 的花边前沿（后沿固定平直）：缩印波浪时，花边宽度没有一起缩小",
             fontsize=9.0, fontweight="bold", color=INK, ha="center", va="center", fontfamily=FONT_SERIF)

    def proj_ribbon(x, y, z):
        u = 0.96 * x - 1.15 * y
        v = -0.14 * x - 0.55 * y + 1.15 * z
        return u, v

    bot_specs = [
        (1, 1.00, "1 个大波浪 · 花边宽 1 cm", VERMILION,
         r"波峰抬高 $1.0\ \mathrm{cm}$" + "\n" + r"斜线长 $\sqrt{2}\approx 1.41\ \mathrm{cm}$（多拉 +41%）"),
        (4, 0.25, "4 个小波浪 · 花边宽 1 cm", PRUSSIAN,
         r"波峰仅 $0.25\ \mathrm{cm}$" + "\n" + r"斜线长 $\approx 1.03\ \mathrm{cm}$（仅多拉 +3.1%）"),
    ]
    bw = 0.435
    bgap = 0.04
    for idx, (m, A_rib, btitle, accent, note_txt) in enumerate(bot_specs):
        ax = fig.add_axes([0.045 + idx * (bw + bgap), 0.032, bw, 0.375])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(btitle, fontsize=10.2, fontweight="bold", color=INK, pad=2, fontfamily=FONT_SERIF)

        nx = 120
        xr = np.linspace(0.0, W, nx)
        zf = A_rib * np.sin(2.0 * math.pi * m * xr / W)

        polys, colors = [], []
        for i in range(nx - 1):
            p00 = proj_ribbon(xr[i], 0.0, 0.0)
            p10 = proj_ribbon(xr[i + 1], 0.0, 0.0)
            p11 = proj_ribbon(xr[i + 1], 1.0, zf[i + 1])
            p01 = proj_ribbon(xr[i], 1.0, zf[i])
            polys.append([p00, p10, p11, p01])
            slope = (zf[i + 1] - zf[i]) / (xr[i + 1] - xr[i])
            s = np.clip(0.55 + 0.25 * slope, 0.25, 0.92)
            colors.append(np.array([0.84, 0.88, 0.92]) * (1 - s) + np.array([0.97, 0.96, 0.93]) * s)

        ax.add_collection(PolyCollection(polys, facecolors=colors, edgecolors="none", alpha=0.92, zorder=2))

        for xk in np.linspace(0.0, W, 21):
            zk = A_rib * np.sin(2.0 * math.pi * m * xk / W)
            p0 = proj_ribbon(xk, 0.0, 0.0)
            p1 = proj_ribbon(xk, 1.0, zk)
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=LINE, lw=0.55, zorder=2.5)

        p_flat = [proj_ribbon(x, 1.0, 0.0) for x in xr]
        ax.plot([p[0] for p in p_flat], [p[1] for p in p_flat], color=LINE, lw=0.9, ls=":", zorder=2.2)

        p_back = [proj_ribbon(x, 0.0, 0.0) for x in (0.0, W)]
        ax.plot([p[0] for p in p_back], [p[1] for p in p_back], color=INK, lw=1.7, zorder=4)

        p_front = [proj_ribbon(x, 1.0, z) for x, z in zip(xr, zf)]
        ax.plot([p[0] for p in p_front], [p[1] for p in p_front], color=PRUSSIAN, lw=2.0, zorder=5)

        xc = W / (4.0 * m)
        t_back = proj_ribbon(xc, 0.0, 0.0)
        t_flat = proj_ribbon(xc, 1.0, 0.0)
        t_crest = proj_ribbon(xc, 1.0, A_rib)

        ax.plot([t_back[0], t_flat[0]], [t_back[1], t_flat[1]], color=MUTED, lw=1.1, ls="--", zorder=5.5)
        ax.plot([t_flat[0], t_crest[0]], [t_flat[1], t_crest[1]], color=accent, lw=1.0, ls=":", zorder=5.5)
        ax.plot([t_back[0], t_crest[0]], [t_back[1], t_crest[1]], color=accent, lw=2.8, zorder=7)
        ax.scatter([t_back[0], t_crest[0]], [t_back[1], t_crest[1]], s=28, color=accent, zorder=8)

        b_lbl = proj_ribbon(8.4, 0.0, 0.0)
        ax.text(b_lbl[0], b_lbl[1] + 0.35, "固定平直后沿", fontsize=7.8, color=MUTED,
                ha="center", va="bottom", fontfamily=FONT_SANS)

        # Place note box cleanly below the lowest trough (y ~ -2.85) with zero overlap!
        ax.annotate(
            note_txt,
            xy=((t_back[0] + t_crest[0]) * 0.5, (t_back[1] + t_crest[1]) * 0.5),
            xytext=(4.3, -3.15),
            fontsize=8.2, color=accent, fontweight="bold", fontfamily=FONT_SANS,
            ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=PAPER_ALT, edgecolor=accent, lw=0.75, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=accent, lw=1.0, connectionstyle="arc3,rad=-0.16"),
            zorder=10,
        )

        ax.set_xlim(-1.6, 10.2)
        ax.set_ylim(-4.65, 1.55)

    save_fig(fig, "ep2_photocopier_wire.png")


# ===========================================================================
# 5. ep2_fork_sections.png
# ===========================================================================
def make_ep2_fork_sections():
    fork_root = FOLDS_ROOT / "experiments/fork/data/v1"
    index = json.loads((fork_root / "index.json").read_text())
    data = {
        name: np.load(fork_root / f"runs/{name}/history.npz")
        for name in ("edge", "broad")
    }

    f_ref = next(f for f in index["runs"]["edge"]["frames"] if f["q"] == 0.06)
    j_inner = f_ref["inner_index"]
    n_circ = 192
    r_inner = float(np.mean(np.hypot(data["edge"]["X"][j_inner*n_circ:(j_inner+1)*n_circ, 0],
                                     data["edge"]["X"][j_inner*n_circ:(j_inner+1)*n_circ, 1])))

    fig = plt.figure(figsize=(8.8, 5.4))
    add_header(
        fig,
        "宽带生长 vs 窄边生长：沿同心材料圆的截面高度",
        f"实测存档数据（q = 6% 起分叉）：内圈（r ≈ {r_inner:.2f}）保持 4 个大波，窄边生长（ρ³²）在最外缘叠出 16 个局部峰",
        y_title=0.964,
    )

    # Dedicated clean legend strip BELOW the header hairline and ABOVE the plots!
    leg_ax = fig.add_axes([0.24, 0.818, 0.54, 0.04])
    leg_ax.axis("off")
    leg_ax.plot([0.04, 0.14], [0.5, 0.5], color=PRUSSIAN, lw=2.1)
    leg_ax.scatter([0.09], [0.5], s=24, color=PRUSSIAN, edgecolor=PAPER, lw=0.7, zorder=4)
    leg_ax.text(0.16, 0.5, r"窄边生长（$\rho^{32}$，圆点为显著度 $\geq 0.005$ 局部峰）",
                fontsize=8.3, color=PRUSSIAN, fontweight="bold", va="center", fontfamily=FONT_SANS)
    leg_ax.plot([0.70, 0.80], [0.5, 0.5], color=VERMILION, lw=1.9)
    leg_ax.scatter([0.75], [0.5], s=24, color=VERMILION, edgecolor=PAPER, lw=0.7, zorder=4)
    leg_ax.text(0.82, 0.5, r"宽带生长（$\rho^{3}$）",
                fontsize=8.3, color=VERMILION, fontweight="bold", va="center", fontfamily=FONT_SANS)
    leg_ax.set_xlim(0, 1.05)
    leg_ax.set_ylim(0, 1)

    gs = GridSpec(2, 4, figure=fig, left=0.088, right=0.965, top=0.778, bottom=0.115,
                  wspace=0.11, hspace=0.28)
    qs = (0.06, 0.08, 0.10, 0.12)
    axes = np.empty((2, 4), dtype=object)

    for col, q in enumerate(qs):
        for row in range(2):
            ax = fig.add_subplot(gs[row, col])
            axes[row, col] = ax
            style_minimal_axes(ax, left=(col == 0), bottom=(row == 1), grid=True)
            ax.set_facecolor("#f5f2eb")
            ax.axhline(0.0, color="#a8a093", lw=0.85, ls="--", zorder=1)

            for name, color, lw, z_ord in [
                ("broad", VERMILION, 1.4, 2),
                ("edge", PRUSSIAN, 1.55, 3),
            ]:
                f = next(fr for fr in index["runs"][name]["frames"] if fr["q"] == q)
                a = data[name]
                P = a["P"][f["frame"]]
                j = f["inner_index"] if row == 0 else 40
                ids = np.arange(j * n_circ, (j + 1) * n_circ)
                theta = a["material_angles"][ids]
                z = P[ids, 2]
                ax.plot(np.r_[theta, 2 * math.pi], np.r_[z, z[0]],
                        color=color, lw=lw, alpha=0.93 if name == "edge" else 0.85, zorder=z_ord)
                offsets = f["radial"][j]["local_maxima"]["0.005"]["vertex_offsets"]
                ax.scatter(theta[offsets], z[offsets], s=16, color=color,
                           edgecolor=PAPER, linewidth=0.5, zorder=z_ord + 2)

            ax.set_xlim(0, 2 * math.pi)
            if row == 0:
                ax.set_ylim(-0.23, 0.23)
                ax.set_xticks([0, math.pi / 2, math.pi, 1.5 * math.pi, 2 * math.pi])
                ax.set_xticklabels([])
                ax.tick_params(axis="x", bottom=False)
            else:
                ax.set_ylim(-0.305, 0.245)  # extra clean margin at bottom for callout box
                ax.set_xticks([0, math.pi / 2, math.pi, 1.5 * math.pi, 2 * math.pi])
                ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"], fontsize=8.0)

            ax.set_yticks([-0.2, -0.1, 0.0, 0.1, 0.2])
            if col > 0:
                ax.set_yticklabels([])

            q_pct = int(round(q * 100))
            row_tag = f"内圈（r ≈ {r_inner:.2f}）" if row == 0 else "最外缘（r = 1.00）"
            ax.set_title(f"$q = {q_pct}\\%$ · {row_tag}",
                         fontsize=8.6, fontweight="bold", color=INK, pad=5, fontfamily=FONT_SERIF)

    # Bottom-right panel callout sitting cleanly below the troughs
    ax_br = axes[1, 3]
    f12 = next(fr for fr in index["runs"]["edge"]["frames"] if fr["q"] == 0.12)
    ids12 = np.arange(40 * n_circ, 41 * n_circ)
    th12 = data["edge"]["material_angles"][ids12]
    z12 = data["edge"]["P"][f12["frame"]][ids12, 2]
    off12 = f12["radial"][40]["local_maxima"]["0.005"]["vertex_offsets"]
    neg_peaks = [(th12[o], z12[o]) for o in off12 if z12[o] < 0.0]
    px, py = neg_peaks[1]
    ax_br.scatter([px], [py], s=48, facecolor="none", edgecolor=VERMILION, lw=1.4, zorder=8)
    ax_br.annotate(
        "海拔为负，两边仍是下坡\n（共 16 峰，主频仍为 4）",
        xy=(px, py - 0.012),
        xytext=(3.2, -0.292),
        fontsize=7.3, color=PRUSSIAN, fontweight="bold", fontfamily=FONT_SANS,
        ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAPER, edgecolor=PRUSSIAN, lw=0.72, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=PRUSSIAN, lw=0.95, connectionstyle="arc3,rad=-0.15"),
        zorder=9,
    )

    fig.text(0.525, 0.030, "初始材料方位角（弧度）", fontsize=9.4, color=INK, ha="center", fontfamily=FONT_SANS)
    fig.text(0.022, 0.455, "顶点高度（初始外半径 = 1）", fontsize=9.4, color=INK, va="center",
             rotation=90, fontfamily=FONT_SANS)

    save_fig(fig, "ep2_fork_sections.png")


# ===========================================================================
# 6. ep2_soft_core_photocopier.png
# ===========================================================================
def make_ep2_soft_core_photocopier():
    fig = plt.figure(figsize=(8.4, 4.8))
    add_header(
        fig,
        "软核上的缩印：皮层与白质的波长拔河",
        "同样宽度、皮层厚度 h 不变：把波浪等比缩印一半拼两份，皮层弯曲更费劲，但底下受牵连变形的白质层浅了一半",
        y_title=0.958,
    )

    panels = [
        (1, "波长 $\\lambda$：底下跟着变形很深", "受累深度 $\\sim \\lambda$", "白质受累深，核心应变能大"),
        (2, "波长 $\\lambda/2$：缩印两份，受累层浅一半", "受累深度 $\\sim \\lambda/2$", "受累白质剖面积减半 $\\to$ 核心应变能减半"),
    ]

    cmap = LinearSegmentedColormap.from_list(
        "wonder_strain",
        [PAPER_ALT, "#e3eaf1", "#b8cde0", "#7da2c4"],
    )

    pw = 0.415
    for idx, (m, ptitle, depth_lbl, foot_lbl) in enumerate(panels):
        ax = fig.add_axes([0.055 + idx * 0.475, 0.105, pw, 0.675])
        ax.set_aspect("equal")
        ax.set_xlim(-0.08, 1.30)
        ax.set_ylim(-1.12, 0.34)
        ax.axis("off")
        ax.set_title(ptitle, fontsize=10.5, fontweight="bold", color=INK, pad=8, fontfamily=FONT_SERIF)

        lam = 1.0 / m
        k = 2.0 * math.pi / lam
        A = 0.085 / m
        h_cortex = 0.068

        def disp(x, y):
            d = -y
            v = A * (1.0 + k * d) * np.exp(-k * d) * np.cos(k * x)
            u = A * (k * d) * np.exp(-k * d) * np.sin(k * x)
            return x + u, y + v

        xg = np.linspace(0.0, 1.0, 90)
        yg = np.linspace(-1.0, 0.0, 70)
        XG, YG = np.meshgrid(xg, yg)
        XD, YD = disp(XG, YG)
        kd = -k * YG
        strain = np.clip(np.exp(-kd) * np.sqrt((1.0 + kd)**2 * 0.35 + kd**2 * 0.65) / 0.85, 0.0, 1.0)
        ax.pcolormesh(XD, YD, strain, cmap=cmap, shading="gouraud", vmin=0.0, vmax=1.0, zorder=1)

        x_line = np.linspace(0.0, 1.0, 180)
        for y0 in np.linspace(-1.0, 0.0, 11):
            xd, yd = disp(x_line, np.full_like(x_line, y0))
            ax.plot(xd, yd, color=PRUSSIAN_MID, lw=0.65, alpha=0.48, zorder=2)
        y_line = np.linspace(-1.0, 0.0, 120)
        for x0 in np.linspace(0.0, 1.0, 13):
            xd, yd = disp(np.full_like(y_line, x0), y_line)
            ax.plot(xd, yd, color=PRUSSIAN_MID, lw=0.65, alpha=0.48, zorder=2)

        cx0, cx1 = 0.167 / m, 0.25 / m
        cy0, cy1 = -0.20 / m, -0.10 / m
        t_seg = np.linspace(0, 1, 20)
        bx = np.concatenate([cx0 + (cx1 - cx0) * t_seg, np.full_like(t_seg, cx1),
                             cx1 - (cx1 - cx0) * t_seg, np.full_like(t_seg, cx0)])
        by = np.concatenate([np.full_like(t_seg, cy0), cy0 + (cy1 - cy0) * t_seg,
                             np.full_like(t_seg, cy1), cy1 - (cy1 - cy0) * t_seg])
        bxd, byd = disp(bx, by)
        ax.fill(bxd, byd, facecolor=OCHRE_WASH, edgecolor=OCHRE, lw=1.35, alpha=0.88, zorder=3.5)

        xc = np.linspace(0.0, 1.0, 240)
        x_bot, y_bot = disp(xc, np.zeros_like(xc))
        dx, dy = np.gradient(x_bot), np.gradient(y_bot)
        mag = np.hypot(dx, dy)
        x_top = x_bot + h_cortex * (-dy / mag)
        y_top = y_bot + h_cortex * (dx / mag)

        cortex_poly = np.vstack([
            np.column_stack([x_bot, y_bot]),
            np.column_stack([x_top[::-1], y_top[::-1]]),
        ])
        ax.add_patch(Polygon(cortex_poly, closed=True, facecolor=VERMILION_WASH,
                             edgecolor=VERMILION, lw=1.55, zorder=5))
        ax.plot(x_top, y_top, color=VERMILION, lw=1.55, zorder=5.5)
        ax.plot(x_bot, y_bot, color=VERMILION, lw=1.3, zorder=5.5)

        xb_l, yb_l = disp(np.zeros_like(y_line), y_line)
        xb_r, yb_r = disp(np.ones_like(y_line), y_line)
        ax.plot(xb_l, yb_l, color=INK, lw=0.9, zorder=4)
        ax.plot(xb_r, yb_r, color=INK, lw=0.9, zorder=4)
        ax.plot([0.0, 1.0], [-1.0, -1.0], color=LINE, lw=0.9, ls="--", zorder=4)

        d_eff = 0.68 * lam
        ax.plot([0.0, 1.04], [-d_eff, -d_eff], color=PRUSSIAN, lw=0.95, ls="--", alpha=0.8, zorder=4)
        ax.annotate("", xy=(1.06, 0.0), xytext=(1.06, -d_eff),
                    arrowprops=dict(arrowstyle="<->", color=PRUSSIAN, lw=1.15, shrinkA=0, shrinkB=0), zorder=6)
        ax.text(1.09, -0.5 * d_eff, depth_lbl, fontsize=8.4, color=PRUSSIAN, fontweight="bold",
                ha="left", va="center", fontfamily=FONT_SANS)

        if idx == 0:
            ax.text(0.5, 0.22, "皮层（厚度 $h$ 不变）", fontsize=8.4, color=VERMILION, fontweight="bold",
                    ha="center", va="bottom", fontfamily=FONT_SANS)
            ax.text(0.5, -0.85, "柔软白质核", fontsize=8.3, color=MUTED, ha="center", va="center", fontfamily=FONT_SANS)
        else:
            ax.text(0.5, 0.22, "皮层厚度仍为 $h$ $\\to$ 弯曲更费劲", fontsize=8.4, color=VERMILION, fontweight="bold",
                    ha="center", va="bottom", fontfamily=FONT_SANS)
            ax.text(0.5, -0.84, "深处几乎不受牵连", fontsize=8.3, color=MUTED, ha="center", va="center", fontfamily=FONT_SANS)

        ax.text(0.5, -1.07, foot_lbl, fontsize=8.6, color=PRUSSIAN if idx == 1 else MUTED,
                fontweight="bold" if idx == 1 else "normal", ha="center", va="top", fontfamily=FONT_SANS)

    save_fig(fig, "ep2_soft_core_photocopier.png")


# ===========================================================================
# 7. ep3_sampling_sine.png
# ===========================================================================
def make_ep3_sampling_sine():
    fig = plt.figure(figsize=(8.0, 5.05))
    add_header(
        fig,
        "粗网格上的采样盲区：半周期取点",
        "同一条两个周期的正弦波，同样每隔半个周期采一个点，起点错开四分之一周期，结果截然不同",
        y_title=0.958,
    )

    gs = GridSpec(2, 1, figure=fig, left=0.10, right=0.955, top=0.805, bottom=0.13, hspace=0.38)
    th = np.linspace(0.0, 2.0 * math.pi, 600)
    y_true = np.sin(2.0 * th)
    xpad = 0.16

    ax0 = fig.add_subplot(gs[0, 0])
    style_minimal_axes(ax0, left=True, bottom=True, grid=False)
    ax0.axhline(0.0, color=LINE, lw=0.8, ls=":", zorder=1)
    ax0.plot(th, y_true, color="#b8b2a6", lw=1.6, zorder=2)

    s0_x = np.array([math.pi / 4, 3 * math.pi / 4, 5 * math.pi / 4, 7 * math.pi / 4])
    s0_y = np.sin(2.0 * s0_x)
    ax0.plot([0.0, s0_x[0]], [0.0, s0_y[0]], color=PRUSSIAN, lw=1.6, ls="--", alpha=0.6, zorder=3)
    ax0.plot([s0_x[-1], 2 * math.pi], [s0_y[-1], 0.0], color=PRUSSIAN, lw=1.6, ls="--", alpha=0.6, zorder=3)
    ax0.plot(s0_x, s0_y, color=PRUSSIAN, lw=2.3, zorder=4)
    ax0.scatter(s0_x, s0_y, s=48, color=PRUSSIAN, edgecolor=PAPER, lw=1.0, zorder=5)

    for sx, sy in zip(s0_x, s0_y):
        ax0.plot([sx, sx], [0.0, sy], color=PRUSSIAN_WASH, lw=1.1, ls="-", zorder=1.5)

    ax0.annotate("", xy=(s0_x[1], 1.22), xytext=(s0_x[0], 1.22),
                 arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.9, shrinkA=0, shrinkB=0))
    ax0.text(0.5 * (s0_x[0] + s0_x[1]), 1.29, "半个周期", fontsize=8.0, color=MUTED,
             ha="center", va="bottom", fontfamily=FONT_SANS)

    ax0.set_xlim(-xpad, 2.0 * math.pi + xpad)
    ax0.set_ylim(-1.35, 1.62)
    ax0.set_yticks([-1, 0, 1])
    ax0.set_xticks([0, math.pi / 2, math.pi, 1.5 * math.pi, 2 * math.pi])
    ax0.set_xticklabels([])
    ax0.set_ylabel("高度", fontsize=8.8, color=MUTED, fontfamily=FONT_SANS)
    ax0.set_title("从波峰起每半周期采一点 $\\to$ 折成一排锯齿",
                  fontsize=10.2, fontweight="bold", color=PRUSSIAN, loc="left", pad=5, fontfamily=FONT_SERIF)

    ax1 = fig.add_subplot(gs[1, 0])
    style_minimal_axes(ax1, left=True, bottom=True, grid=False)
    ax1.axhline(0.0, color=LINE, lw=0.8, ls=":", zorder=1)
    ax1.plot(th, y_true, color="#b8b2a6", lw=1.6, zorder=2)

    s1_x = np.array([0.0, math.pi / 2, math.pi, 1.5 * math.pi, 2.0 * math.pi])
    s1_y = np.zeros_like(s1_x)
    ax1.plot(s1_x, s1_y, color=VERMILION, lw=2.6, zorder=4)
    ax1.scatter(s1_x, s1_y, s=52, color=VERMILION, edgecolor=PAPER, lw=1.0, zorder=5)

    # Box sits cleanly ABOVE the y=1.0 crest!
    ax1.annotate(
        "点恰好全落在零点，波浪凭空消失",
        xy=(1.5 * math.pi, 0.08),
        xytext=(1.36 * math.pi, 1.18),
        fontsize=8.6, color=VERMILION, fontweight="bold", fontfamily=FONT_SANS,
        ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.26", facecolor=PAPER_ALT, edgecolor=VERMILION, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.0, connectionstyle="arc3,rad=-0.16"),
        zorder=7,
    )

    ax1.set_xlim(-xpad, 2.0 * math.pi + xpad)
    ax1.set_ylim(-1.35, 1.68)
    ax1.set_yticks([-1, 0, 1])
    ax1.set_xticks([0, math.pi / 2, math.pi, 1.5 * math.pi, 2 * math.pi])
    ax1.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"], fontsize=8.8)
    ax1.set_ylabel("高度", fontsize=8.8, color=MUTED, fontfamily=FONT_SANS)
    ax1.set_xlabel("原圆环方位角（弧度）", fontsize=9.2, color=INK, fontfamily=FONT_SANS)
    ax1.set_title("从过零处起每半周期采一点 $\\to$ 好平的一条直线",
                  fontsize=10.2, fontweight="bold", color=VERMILION, loc="left", pad=5, fontfamily=FONT_SERIF)

    save_fig(fig, "ep3_sampling_sine.png")


# ===========================================================================
# 8. ep4_ring_ruler.png
# ===========================================================================
def make_ep4_ring_ruler():
    ring_path = FOLDS_ROOT / "experiments/ring/data/v1/runs/map-b50u-s7/history.npz"
    rd = np.load(ring_path)
    rX, rF, rP, rlam = rd["X"], rd["F"], rd["P"], rd["face_lambda"]
    r_rad = np.hypot(rX[:, 0], rX[:, 1])
    r_uniq = np.unique(np.round(r_rad, 6))
    r2 = r_uniq[-2]

    ring_verts = np.where(np.abs(r_rad - r2) < 1e-4)[0]
    ring_verts = ring_verts[np.argsort(np.arctan2(rX[ring_verts, 1], rX[ring_verts, 0]))]

    edge_faces = defaultdict(list)
    for fi, (a, b, c) in enumerate(rF):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_faces[(min(u, v), max(u, v))].append(fi)

    step = 6
    orig_len = actual_len = inner_nat = outer_nat = 0.0
    for i in range(len(ring_verts)):
        u = ring_verts[i]
        v = ring_verts[(i + 1) % len(ring_verts)]
        e = (min(u, v), max(u, v))
        L0 = float(np.linalg.norm(rX[u] - rX[v]))
        L1 = float(np.linalg.norm(rP[step, u] - rP[step, v]))
        orig_len += L0
        actual_len += L1
        for fi in edge_faces[e]:
            cr = float(np.mean(r_rad[rF[fi]]))
            if cr < r2:
                inner_nat += L0 * float(rlam[step, fi])
            else:
                outer_nat += L0 * float(rlam[step, fi])

    fig = plt.figure(figsize=(8.8, 5.05))
    add_header(
        fig,
        "倒数第二圈的针脚：实长夹在两排自然长之间",
        "存档数据 map-b50u-s7（g = 0.18）：软线只能量到缝合后的实长 6.613，拆开两排三角形后各自的目标长度并不相同",
        y_title=0.958,
    )

    fig.text(0.245, 0.822, "平圆环与倒数第二圈放大", fontsize=10.6, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)
    fig.text(0.740, 0.822, "80 段拉直左端对齐：右端局部放大", fontsize=10.6, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)

    # Left panel: flat annulus + magnified loupe
    axL = fig.add_axes([0.025, 0.055, 0.445, 0.73])
    axL.set_aspect("equal")
    axL.set_xlim(-1.12, 1.56)
    axL.set_ylim(-1.15, 1.30)
    axL.axis("off")

    pc = PolyCollection(rX[rF], facecolors=PAPER_ALT, edgecolors=LINE, linewidths=0.35, zorder=1)
    axL.add_collection(pc)

    rv_closed = np.r_[ring_verts, ring_verts[0]]
    axL.plot(rX[rv_closed, 0], rX[rv_closed, 1], color=OCHRE, lw=1.8, zorder=3)

    angles_rv = np.arctan2(rX[ring_verts, 1], rX[ring_verts, 0])
    e_idx = int(np.argmin(np.abs(angles_rv - math.radians(32))))
    u = ring_verts[e_idx]
    v = ring_verts[(e_idx + 1) % len(ring_verts)]
    adj_faces = edge_faces[(min(u, v), max(u, v))]
    f_in = next(fi for fi in adj_faces if np.mean(r_rad[rF[fi]]) < r2)
    f_out = next(fi for fi in adj_faces if np.mean(r_rad[rF[fi]]) > r2)

    axL.add_patch(Polygon(rX[rF[f_in]], closed=True, facecolor=PRUSSIAN_WASH, edgecolor=PRUSSIAN, lw=0.9, zorder=4))
    axL.add_patch(Polygon(rX[rF[f_out]], closed=True, facecolor=VERMILION_WASH, edgecolor=VERMILION, lw=0.9, zorder=4))
    axL.plot([rX[u, 0], rX[v, 0]], [rX[u, 1], rX[v, 1]], color=INK, lw=1.6, zorder=5)

    emid = 0.5 * (rX[u] + rX[v])
    axL.add_patch(Circle(emid, 0.105, facecolor="none", edgecolor=INK, lw=0.95, ls="--", zorder=6))

    # Bigger loupe cleanly shifted up-right so it never crowds the annulus
    loupe_c = np.array([1.02, 0.78])
    loupe_R = 0.46
    axL.add_patch(Circle(loupe_c, loupe_R, facecolor=PAPER, edgecolor=INK, lw=1.15, zorder=7))
    dir_vec = loupe_c - emid
    dir_u = dir_vec / np.linalg.norm(dir_vec)
    p_start = emid + dir_u * 0.105
    p_end = loupe_c - dir_u * loupe_R
    axL.plot([p_start[0], p_end[0]], [p_start[1], p_end[1]], color=INK, lw=0.85, ls="--", zorder=6.5)

    scale = 4.2
    def to_loupe(pt):
        return loupe_c + (pt - emid) * scale

    tri_in_l = np.array([to_loupe(p) for p in rX[rF[f_in]]])
    tri_out_l = np.array([to_loupe(p) for p in rX[rF[f_out]]])
    clip_circ = Circle(loupe_c, loupe_R - 0.01, transform=axL.transData)

    p_in = Polygon(tri_in_l, closed=True, facecolor=PRUSSIAN_WASH, edgecolor=PRUSSIAN, lw=1.45, zorder=8)
    p_out = Polygon(tri_out_l, closed=True, facecolor=VERMILION_WASH, edgecolor=VERMILION, lw=1.45, zorder=8)
    p_in.set_clip_path(clip_circ)
    p_out.set_clip_path(clip_circ)
    axL.add_patch(p_in)
    axL.add_patch(p_out)

    cin_l = tri_in_l.mean(axis=0)
    cout_l = tri_out_l.mean(axis=0)
    axL.scatter([cin_l[0]], [cin_l[1]], s=22, color=PRUSSIAN, zorder=9)
    axL.scatter([cout_l[0]], [cout_l[1]], s=22, color=VERMILION, zorder=9)

    lu, lv = to_loupe(rX[u]), to_loupe(rX[v])
    axL.plot([lu[0], lv[0]], [lu[1], lv[1]], color=INK, lw=2.8, zorder=10)

    # Clean labels inside/below the loupe with zero line crossings
    axL.text(loupe_c[0] - 0.15, loupe_c[1] - 0.25, "内排三角形", fontsize=7.5, color=PRUSSIAN,
             fontweight="bold", ha="center", va="center", fontfamily=FONT_SANS, zorder=11)
    axL.annotate("外排\n三角形", xy=(cout_l[0] + 0.05, cout_l[1] + 0.02),
                 xytext=(loupe_c[0] + 0.24, loupe_c[1] - 0.14),
                 fontsize=7.5, color=VERMILION, fontweight="bold", ha="center", va="center",
                 fontfamily=FONT_SANS, zorder=11,
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.8))
    axL.text(loupe_c[0] + 0.12, loupe_c[1] - loupe_R - 0.08, "共用同一条缝合边", fontsize=7.9, color=INK,
             fontweight="bold", ha="center", va="top", fontfamily=FONT_SANS,
             bbox=dict(boxstyle="round,pad=0.14", facecolor=PAPER, edgecolor="none", alpha=0.92), zorder=11)

    axL.text(0.0, 0.0, "倒数第二圈\n80 条边", fontsize=8.2, color=OCHRE, fontweight="bold",
             ha="center", va="center", fontfamily=FONT_SANS)

    # Right top overview bar
    axOver = fig.add_axes([0.525, 0.675, 0.43, 0.108])
    style_minimal_axes(axOver, left=False, bottom=True, grid=False)
    axOver.set_xlim(0.0, 7.05)
    axOver.set_ylim(0.0, 1.0)
    axOver.set_yticks([])
    axOver.set_xticks([0, 2, 4, 6])

    axOver.add_patch(patches.Rectangle((0.0, 0.30), orig_len, 0.40, facecolor=PAPER_WARM, edgecolor=FAINT, lw=0.8, zorder=2))
    axOver.add_patch(patches.Rectangle((orig_len, 0.30), outer_nat - orig_len, 0.40, facecolor=VERMILION_WASH, edgecolor=VERMILION, lw=0.8, zorder=2))
    zoom_l, zoom_r = 5.75, 6.92
    axOver.add_patch(patches.Rectangle((zoom_l, 0.10), zoom_r - zoom_l, 0.80,
                                       facecolor="none", edgecolor=INK, lw=1.05, ls="--", zorder=4))
    axOver.text(2.9, 0.50, "← 80 段首尾接直（左端对齐于 0）→", fontsize=7.8, color=MUTED,
                ha="center", va="center", fontfamily=FONT_SANS, zorder=3)

    # Right bottom magnified ruler bars
    axBar = fig.add_axes([0.525, 0.13, 0.43, 0.455])
    style_minimal_axes(axBar, left=False, bottom=True, grid=True)
    axBar.set_xlim(zoom_l, zoom_r)
    axBar.set_ylim(-0.62, 3.80)
    axBar.set_xlabel("整圈 80 条边总长度（初始外半径 = 1）", fontsize=8.8, color=INK, fontfamily=FONT_SANS)

    rows = [
        (3, orig_len, "未生长原长", "#7b756a", "#dcd6ca", False),
        (2, inner_nat, "内排自然长（拆散）", PRUSSIAN, PRUSSIAN_WASH, True),
        (1, actual_len, "缝合实长（软线量得）", OCHRE, OCHRE_WASH, False),
        (0, outer_nat, "外排自然长（拆散）", VERMILION, VERMILION_WASH, False),
    ]

    axBar.axvline(actual_len, color=OCHRE, lw=1.2, ls="--", alpha=0.88, zorder=2)

    for y_pos, val, lbl, ec, fc, inside_val in rows:
        bar_h = 0.46
        axBar.add_patch(patches.Rectangle(
            (zoom_l, y_pos - bar_h / 2), val - zoom_l, bar_h,
            facecolor=fc, edgecolor=ec, lw=1.4, zorder=3,
        ))
        axBar.plot([val, val], [y_pos - bar_h / 2, y_pos + bar_h / 2], color=ec, lw=2.4, zorder=4)
        if inside_val:
            # Place 6.550 cleanly INSIDE the right end of the bar so gap to 6.613 is completely unobstructed!
            axBar.text(val - 0.018, y_pos, f"{val:.3f}", fontsize=8.8, color=ec, fontweight="bold",
                       ha="right", va="center", fontfamily=FONT_SANS, zorder=5)
        else:
            axBar.text(val + 0.018, y_pos, f"{val:.3f}", fontsize=8.8, color=ec, fontweight="bold",
                       ha="left", va="center", fontfamily=FONT_SANS, zorder=5)
        axBar.text(zoom_l + 0.025, y_pos + 0.29, lbl, fontsize=8.0, color=INK,
                   ha="left", va="bottom", fontfamily=FONT_SANS, zorder=5)

    # Clean difference arrows + non-overlapping callouts
    axBar.annotate("", xy=(actual_len, 2.0), xytext=(inner_nat, 2.0),
                   arrowprops=dict(arrowstyle="<->", color=PRUSSIAN, lw=1.1, shrinkA=1, shrinkB=1), zorder=6)
    axBar.text(actual_len + 0.022, 2.0, "内排被拉长 (+0.063)", fontsize=7.6, color=PRUSSIAN,
               fontweight="bold", ha="left", va="center", fontfamily=FONT_SANS)

    axBar.annotate("", xy=(actual_len, 0.0), xytext=(outer_nat, 0.0),
                   arrowprops=dict(arrowstyle="<->", color=VERMILION, lw=1.1, shrinkA=1, shrinkB=1), zorder=6)
    axBar.text(0.5 * (actual_len + outer_nat), 0.30, "外排受压 (-0.147)", fontsize=7.6, color=VERMILION,
               fontweight="bold", ha="center", va="bottom", fontfamily=FONT_SANS)

    axBar.set_yticks([])
    axBar.set_xticks([5.8, 6.0, 6.2, 6.4, 6.6, 6.8])

    for x_ov, x_ax in [(zoom_l, 0.0), (zoom_r, 1.0)]:
        con = patches.ConnectionPatch(
            xyA=(x_ov, 0.10), coordsA=axOver.transData,
            xyB=(x_ax, 1.0), coordsB=axBar.transAxes,
            color=LINE, lw=0.85, ls=":",
        )
        fig.add_artist(con)

    save_fig(fig, "ep4_ring_ruler.png")


# ===========================================================================
# 9. ep4_orange_saddle.png
# ===========================================================================
def make_ep4_orange_saddle():
    fig = plt.figure(figsize=(9.0, 4.35))
    add_header(
        fig,
        "正曲率裂口，负曲率起皱：两种铺不平的曲面",
        r"半径相同的等距圈：橙子皮上赤道短于 $2\pi r$（$K>0$），摊平必裂口；马鞍面上周长富余（$K<0$），摁平必起皱",
        y_title=0.958,
    )

    # Razor-aligned editorial panel titles at one baseline
    fig.text(0.175, 0.812, "橙子北半球 · $K > 0$", fontsize=10.6, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)
    fig.text(0.500, 0.812, "切瓣摊平：赤道裂开缺口", fontsize=10.6, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)
    fig.text(0.825, 0.812, "圆周富余 $\\to$ 马鞍面 · $K < 0$", fontsize=10.6, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)

    axes = [
        fig.add_axes([0.025, 0.055, 0.295, 0.70]),
        fig.add_axes([0.352, 0.055, 0.295, 0.70]),
        fig.add_axes([0.678, 0.055, 0.295, 0.70]),
    ]

    # --- Panel 1: Orange Northern Hemisphere (K > 0) ---
    ax0 = axes[0]
    ax0.set_aspect("equal")
    ax0.set_xlim(-1.35, 1.38)
    ax0.set_ylim(-1.12, 1.28)
    ax0.axis("off")

    el0 = math.radians(28.0)
    def proj_sph(x, y, z):
        return x, y * math.sin(el0) + z * math.cos(el0)

    th_sil = np.linspace(0.0, math.pi, 180)
    sil_x, sil_y = np.cos(th_sil), np.sin(th_sil)
    eq_front_x = np.cos(np.linspace(math.pi, 2 * math.pi, 180))
    eq_front_y = np.sin(np.linspace(math.pi, 2 * math.pi, 180)) * math.sin(el0)

    hemi_poly = np.vstack([np.column_stack([sil_x, sil_y]), np.column_stack([eq_front_x, eq_front_y])])
    ax0.add_patch(Polygon(hemi_poly, closed=True, facecolor="#f4e6cc", edgecolor="none", zorder=1))
    ax0.add_patch(Circle((-0.24, 0.42), 0.45, facecolor="#fbf6eb", edgecolor="none", alpha=0.55, zorder=1.2))
    ax0.plot(sil_x, sil_y, color=OCHRE, lw=1.1, zorder=2.5)

    phi_b = np.linspace(0.0, math.pi, 120)
    ax0.plot(np.cos(phi_b), np.sin(phi_b) * math.sin(el0), color=VERMILION, lw=1.2, ls="--", alpha=0.45, zorder=2)

    lats = np.linspace(0.0, math.pi / 2, 80)
    hl_pt = None
    for k in range(10):
        az = k * 2.0 * math.pi / 10.0 + math.radians(12.0)
        mx = np.sin(lats) * math.cos(az)
        my = np.sin(lats) * math.sin(az)
        mz = np.cos(lats)
        px, py = proj_sph(mx, my, mz)
        vis = -my * math.cos(el0) + mz * math.sin(el0) >= -0.02
        is_hl = (k == 8)  # front-right meridian!
        lw = 2.2 if is_hl else 0.95
        col = PRUSSIAN if is_hl else PRUSSIAN_MID
        ax0.plot(px[vis], py[vis], color=col, lw=lw, alpha=1.0 if is_hl else 0.65, zorder=4 if is_hl else 3)
        if is_hl:
            hl_pt = (px[44], py[44])

    ax0.plot(eq_front_x, eq_front_y, color=VERMILION, lw=2.3, zorder=5)

    np_x, np_y = proj_sph(0.0, 0.0, 1.0)
    ax0.scatter([np_x], [np_y], s=30, color=INK, zorder=6)
    ax0.text(np_x, np_y + 0.16, "北极", fontsize=8.4, color=INK, fontweight="bold", ha="center", fontfamily=FONT_SANS)

    ax0.annotate("经线 6.28 cm", xy=hl_pt, xytext=(0.94, 0.88),
                 fontsize=8.3, color=PRUSSIAN, fontweight="bold", ha="center", fontfamily=FONT_SANS,
                 arrowprops=dict(arrowstyle="->", color=PRUSSIAN, lw=0.95))

    ax0.text(0.0, -0.66, "赤道 25.13 cm", fontsize=8.5, color=VERMILION, fontweight="bold", ha="center", fontfamily=FONT_SANS)
    ax0.text(0.0, -0.94, r"球半径 $R = 4\ \mathrm{cm}$", fontsize=8.3, color=MUTED, ha="center", fontfamily=FONT_SANS)

    # --- Panel 2: Peeled flat lunes ---
    ax1 = axes[1]
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.36, 1.36)
    ax1.set_ylim(-1.38, 1.34)
    ax1.axis("off")

    ax1.add_patch(Circle((0, 0), 1.0, facecolor=VERMILION_WASH, edgecolor="none", alpha=0.42, zorder=1))
    ax1.add_patch(Circle((0, 0), 1.0, facecolor="none", edgecolor=MUTED, lw=1.1, ls="--", zorder=2))

    N_lune = 8
    s_grid = np.linspace(0.0, 1.0, 60)
    half_w = (2.0 / N_lune) * np.sin(0.5 * math.pi * s_grid)
    for k in range(N_lune):
        phi0 = k * 2.0 * math.pi / N_lune
        c0, s0 = math.cos(phi0), math.sin(phi0)
        nx, ny = -s0, c0
        left_x = s_grid * c0 + half_w * nx
        left_y = s_grid * s0 + half_w * ny
        right_x = s_grid[::-1] * c0 - half_w[::-1] * nx
        right_y = s_grid[::-1] * s0 - half_w[::-1] * ny
        lune_poly = np.column_stack([np.r_[left_x, right_x], np.r_[left_y, right_y]])
        ax1.add_patch(Polygon(lune_poly, closed=True, facecolor="#f4e6cc", edgecolor=OCHRE, lw=0.85, zorder=3))
        ax1.plot([0.0, c0], [0.0, s0], color=PRUSSIAN, lw=1.05, alpha=0.85, zorder=4)
        ax1.plot([left_x[-1], right_x[0]], [left_y[-1], right_y[0]], color=VERMILION, lw=2.2, zorder=5)

    ax1.scatter([0], [0], s=22, color=INK, zorder=6)
    ax1.text(0.0, 1.15, "平圆周长 39.48 cm（r = 6.28 cm）", fontsize=8.0, color=MUTED, ha="center", fontfamily=FONT_SANS)
    ax1.text(0.0, -1.24, "赤道总缺口 14.35 cm（摊平必裂口）", fontsize=8.4, color=VERMILION, fontweight="bold",
             ha="center", fontfamily=FONT_SANS)

    # --- Panel 3: Clean unobstructed saddle (K < 0) ---
    ax2 = axes[2]
    ax2.set_aspect("equal")
    ax2.set_xlim(-1.32, 1.32)
    ax2.set_ylim(-1.24, 1.24)
    ax2.axis("off")

    az2 = math.radians(-26.0)
    el2 = math.radians(36.0)
    def proj_sad(x, y, z):
        xr = x * math.cos(az2) - y * math.sin(az2)
        yr = x * math.sin(az2) + y * math.cos(az2)
        u = xr
        v = yr * math.sin(el2) + z * math.cos(el2)
        depth = -yr * math.cos(el2) + z * math.sin(el2)
        return u, v, depth

    def sad_z(x, y):
        return 0.42 * (x**2 - y**2)

    nr_s, nt_s = 14, 48
    rs = np.linspace(0.0, 1.04, nr_s)
    ts = np.linspace(0.0, 2.0 * math.pi, nt_s + 1)
    quads_s = []
    ld = np.array([-0.45, -0.55, 0.70])
    ld /= np.linalg.norm(ld)
    for ir in range(nr_s - 1):
        for it in range(nt_s):
            corners = [
                (rs[ir], ts[it]),
                (rs[ir + 1], ts[it]),
                (rs[ir + 1], ts[it + 1]),
                (rs[ir], ts[it + 1]),
            ]
            pts2d = []
            dsum = xm = ym = 0.0
            for rr, tt in corners:
                x, y = rr * math.cos(tt), rr * math.sin(tt)
                z = sad_z(x, y)
                u, v, dp = proj_sad(x, y, z)
                pts2d.append((u, v))
                dsum += dp
                xm += x; ym += y
            xm *= 0.25; ym *= 0.25
            n = np.array([-0.84 * xm, 0.84 * ym, 1.0])
            n /= np.linalg.norm(n)
            sh = 0.5 + 0.5 * float(np.dot(n, ld))
            rgb = np.array([0.81, 0.85, 0.90]) * (1 - sh) + np.array([0.98, 0.97, 0.94]) * sh
            quads_s.append((dsum * 0.25, pts2d, rgb))

    quads_s.sort(key=lambda item: item[0])
    for rank, (_, poly2d, rgb) in enumerate(quads_s):
        ax2.add_patch(Polygon(poly2d, closed=True, facecolor=rgb, edgecolor="#c9c2b5",
                              lw=0.22, zorder=2 + rank * 0.002))

    r_geo_target = 0.86
    loop_pts_3d = []
    n_spokes = 12
    for k in range(120):
        ang = k * 2.0 * math.pi / 120.0
        c2 = math.cos(2.0 * ang)
        def ray_len(rmax):
            val, _ = quad(lambda r: math.sqrt(1.0 + (0.84 * r * c2)**2), 0.0, rmax)
            return val
        r_end = brentq(lambda r: ray_len(r) - r_geo_target, 0.1, 1.2)
        xe, ye = r_end * math.cos(ang), r_end * math.sin(ang)
        ze = sad_z(xe, ye)
        loop_pts_3d.append((xe, ye, ze))
        if k % (120 // n_spokes) == 0:
            rr = np.linspace(0.0, r_end, 30)
            xs_r, ys_r = rr * math.cos(ang), rr * math.sin(ang)
            zs_r = sad_z(xs_r, ys_r)
            pu, pv, _ = proj_sad(xs_r, ys_r, zs_r)
            ax2.plot(pu, pv, color=PRUSSIAN, lw=1.05, alpha=0.82, zorder=10)

    loop_pts_3d.append(loop_pts_3d[0])
    lx = np.array([p[0] for p in loop_pts_3d])
    ly = np.array([p[1] for p in loop_pts_3d])
    lz = np.array([p[2] for p in loop_pts_3d])
    lu, lv, _ = proj_sad(lx, ly, lz)
    ax2.plot(lu, lv, color=VERMILION, lw=2.35, zorder=12)

    cu, cv, _ = proj_sad(0.0, 0.0, 0.0)
    ax2.scatter([cu], [cv], s=26, color=INK, zorder=13)

    ax2.text(0.0, 1.04, "等距圈（沿曲面到中心均为 $r$）", fontsize=8.0, color=VERMILION, fontweight="bold",
             ha="center", fontfamily=FONT_SANS, zorder=14)
    ax2.text(0.0, -1.10, r"$C > 2\pi r$，摁平必起皱", fontsize=8.5, color=VERMILION, fontweight="bold",
             ha="center", fontfamily=FONT_SANS)

    save_fig(fig, "ep4_orange_saddle.png")


# ===========================================================================
# 10. ep4_hyperbolic_cloth.png
# ===========================================================================
def make_ep4_hyperbolic_cloth():
    R = brentq(lambda r: 2.0 * math.pi * r * math.sinh(1.0 / r) - 7.0, 0.5, 5.0)
    r_cm = np.linspace(1.0, 20.0, 300)
    A_flat_m2 = math.pi * r_cm**2 / 1e4
    A_hyp_m2 = 2.0 * math.pi * R**2 * (np.cosh(r_cm / R) - 1.0) / 1e4

    C10_m = 2.0 * math.pi * R * math.sinh(10.0 / R) / 100.0
    A10_m2 = 2.0 * math.pi * R**2 * (math.cosh(10.0 / R) - 1.0) / 1e4
    C20_km = 2.0 * math.pi * R * math.sinh(20.0 / R) / 1e5
    A20_m2 = 2.0 * math.pi * R**2 * (math.cosh(20.0 / R) - 1.0) / 1e4

    fig = plt.figure(figsize=(8.8, 4.85))
    add_header(
        fig,
        "装进 20 厘米球壳里的 5553 平方米双曲桌布",
        r"双曲尺子 $R = 1.22884\ \mathrm{cm}$（半径 1 cm 处周长 7 cm）：布面面积呈指数暴涨，却永远逃不出以布心为中心的 20 cm 球",
        y_title=0.958,
    )

    fig.text(0.245, 0.822, "20 cm 球壳里的双曲桌布", fontsize=10.6, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)
    fig.text(0.750, 0.822, "面积暴涨：平圆 vs 双曲圆盘（对数坐标）", fontsize=10.4, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)

    # Left panel
    axL = fig.add_axes([0.035, 0.065, 0.415, 0.72])
    axL.set_aspect("equal")
    axL.set_xlim(-1.26, 1.26)
    axL.set_ylim(-1.28, 1.18)
    axL.axis("off")

    axL.add_patch(Circle((0, 0), 1.0, facecolor=PAPER_ALT, edgecolor=INK,
                         linewidth=1.35, linestyle="--", zorder=1))

    th_c = np.linspace(0.0, 2.0 * math.pi, 900)
    layers = [
        (0.24, 0.045, 5,  "#d5dee7", 0.9),
        (0.46, 0.075, 10, "#b9cade", 1.0),
        (0.68, 0.095, 18, "#93b0cb", 1.05),
        (0.86, 0.088, 30, "#6f93b5", 1.0),
    ]
    for r0, amp, freq, col, lw in layers:
        rr = r0 + amp * np.sin(freq * th_c + 0.4 * freq) + 0.35 * amp * np.sin((freq * 2) * th_c)
        axL.plot(rr * np.cos(th_c), rr * np.sin(th_c), color=col, lw=lw, alpha=0.85, zorder=2)

    ang_p = math.radians(30.0)
    r_p = 0.86
    t_path = np.linspace(0.0, 1.0, 400)
    s_radial = r_p * t_path
    wiggle = 0.14 * np.sin(5.5 * math.pi * t_path) * (t_path**0.7) * (1.0 - 0.85 * t_path**6)
    c_a, s_a = math.cos(ang_p), math.sin(ang_p)
    px = s_radial * c_a - wiggle * s_a
    py = s_radial * s_a + wiggle * c_a
    axL.plot(px, py, color=VERMILION, lw=2.3, zorder=6)

    end_x, end_y = px[-1], py[-1]
    axL.plot([0.0, end_x], [0.0, end_y], color=PRUSSIAN, lw=2.1, ls="-", zorder=5)
    axL.scatter([0.0], [0.0], s=36, color=INK, zorder=7)
    axL.scatter([end_x], [end_y], s=42, color=VERMILION, edgecolor=PAPER, lw=0.9, zorder=7)

    ang_r = math.radians(-142.0)
    axL.annotate("", xy=(math.cos(ang_r), math.sin(ang_r)), xytext=(0.0, 0.0),
                 arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.05, shrinkA=3, shrinkB=0), zorder=4)
    axL.text(0.55 * math.cos(ang_r) - 0.04, 0.55 * math.sin(ang_r) + 0.12,
             "球半径 20 cm", fontsize=8.0, color=MUTED, ha="right", va="bottom", fontfamily=FONT_SANS,
             bbox=dict(boxstyle="round,pad=0.14", facecolor=PAPER_ALT, edgecolor="none", alpha=0.88))

    axL.text(-0.08, 0.07, "布心", fontsize=8.2, color=INK, fontweight="bold", ha="right", va="bottom",
             fontfamily=FONT_SANS,
             bbox=dict(boxstyle="round,pad=0.12", facecolor=PAPER, edgecolor="none", alpha=0.88), zorder=8)
    axL.annotate("贴面路径 = 20 cm", xy=(px[230], py[230]), xytext=(-0.22, 0.72),
                 fontsize=8.2, color=VERMILION, fontweight="bold", ha="center", fontfamily=FONT_SANS,
                 bbox=dict(boxstyle="round,pad=0.18", facecolor=PAPER, edgecolor=VERMILION, lw=0.68, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.95), zorder=9)
    axL.annotate("空间直线 < 20 cm", xy=(0.55 * end_x, 0.55 * end_y), xytext=(0.35, -0.45),
                 fontsize=8.2, color=PRUSSIAN, fontweight="bold", ha="center", fontfamily=FONT_SANS,
                 bbox=dict(boxstyle="round,pad=0.18", facecolor=PAPER, edgecolor=PRUSSIAN, lw=0.68, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=PRUSSIAN, lw=0.95), zorder=9)

    axL.text(0.0, -1.16, "5500+ m² 的布全被锁在 33.5 升的球里", fontsize=8.7, color=VERMILION,
             fontweight="bold", ha="center", va="top", fontfamily=FONT_SANS)

    # Right panel: semi-log area plot with clean readable ticks (ZERO Unicode minus glyph issue!)
    axR = fig.add_axes([0.555, 0.135, 0.405, 0.635])
    axR.set_yscale("log")
    style_minimal_axes(axR, left=True, bottom=True, grid=True, set_sans_ticks=False)
    axR.set_xlim(1.0, 20.8)
    axR.set_ylim(2e-4, 3.5e4)
    axR.set_xlabel("沿布面测量的半径 $r$（厘米）", fontsize=9.0, color=INK, fontfamily=FONT_SANS)
    axR.set_ylabel("圆盘面积（平方米，对数刻度）", fontsize=9.0, color=INK, fontfamily=FONT_SANS)

    axR.axvline(10.0, color=LINE, lw=0.9, ls=":", zorder=1)
    axR.axvline(20.0, color=LINE, lw=0.9, ls=":", zorder=1)

    axR.plot(r_cm, A_flat_m2, color=PRUSSIAN, lw=2.1, zorder=3)
    axR.plot(r_cm, A_hyp_m2, color=VERMILION, lw=2.3, zorder=4)

    axR.text(16.3, 0.028, r"平圆 $\pi r^2$" + "\n(20 cm 仅 0.126 m²)",
             fontsize=8.0, color=PRUSSIAN, fontweight="bold", ha="center", va="top", fontfamily=FONT_SANS)
    axR.text(6.0, 12.0, "双曲圆盘\n$2\\pi R^2(\\cosh(r/R)-1)$",
             fontsize=8.0, color=VERMILION, fontweight="bold", ha="center", va="bottom", fontfamily=FONT_SANS)

    axR.scatter([10.0, 20.0], [A10_m2, A20_m2], s=48, color=VERMILION, edgecolor=PAPER, lw=1.1, zorder=6)

    # Cleanly placed r=10 box well above the blue flat-disk curve!
    axR.annotate(
        f"$r = 10$ cm\n周长 {C10_m:.0f} m · 面积 {A10_m2:.2f} m²",
        xy=(10.0, A10_m2), xytext=(12.2, 1.35),
        fontsize=8.0, color=INK, fontweight="bold", ha="left", va="center", fontfamily=FONT_SANS,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PAPER_ALT, edgecolor=VERMILION, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.95, connectionstyle="arc3,rad=0.10"),
        zorder=7,
    )
    axR.annotate(
        f"$r = 20$ cm\n周长 {C20_km:.0f} km · 面积 {A20_m2:.0f} m²",
        xy=(20.0, A20_m2), xytext=(10.0, 4600.0),
        fontsize=8.0, color=VERMILION, fontweight="bold", ha="center", va="center", fontfamily=FONT_SANS,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=VERMILION_WASH, edgecolor=VERMILION, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.0, connectionstyle="arc3,rad=-0.10"),
        zorder=7,
    )

    axR.set_xticks([1, 5, 10, 15, 20])
    axR.set_xticklabels(["1", "5", "10", "15", "20"], fontfamily=FONT_SANS)
    axR.set_yticks([1e-3, 1e-1, 1.0, 1e1, 1e3])
    axR.set_yticklabels(["0.001", "0.1", "1", "10", "1000"], fontfamily=FONT_SANS)
    axR.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    save_fig(fig, "ep4_hyperbolic_cloth.png")


# ===========================================================================
# 11. ep4_brain_cubes.png
# ===========================================================================
def draw_iso_box(ax, cx, cy, z0, wx, wy, h, top_c, left_c, right_c, edge_c=INK, lw=0.95, zbase=10,
                 top_circle_r=None, bot_circle_r=None, circle_color=INK):
    cos30 = math.sqrt(3) / 2.0
    sin30 = 0.5

    def iso(x, y, z):
        return (x - y) * cos30, (x + y) * sin30 + z

    x0, x1 = cx - wx / 2, cx + wx / 2
    y0, y1 = cy - wy / 2, cy + wy / 2
    z1 = z0 + h

    p_top = [iso(x0, y0, z1), iso(x1, y0, z1), iso(x1, y1, z1), iso(x0, y1, z1)]
    p_left = [iso(x0, y0, z0), iso(x0, y1, z0), iso(x0, y1, z1), iso(x0, y0, z1)]
    p_right = [iso(x0, y0, z0), iso(x1, y0, z0), iso(x1, y0, z1), iso(x0, y0, z1)]

    ax.add_patch(Polygon(p_left, closed=True, facecolor=left_c, edgecolor=edge_c, lw=lw, zorder=zbase))
    ax.add_patch(Polygon(p_right, closed=True, facecolor=right_c, edgecolor=edge_c, lw=lw, zorder=zbase + 0.1))
    ax.add_patch(Polygon(p_top, closed=True, facecolor=top_c, edgecolor=edge_c, lw=lw, zorder=zbase + 0.2))

    if top_circle_r is not None:
        th = np.linspace(0, 2 * math.pi, 80)
        pts = [iso(cx + top_circle_r * math.cos(t), cy + top_circle_r * math.sin(t), z1) for t in th]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=circle_color, lw=1.45, zorder=zbase + 0.4)

    if bot_circle_r is not None:
        th = np.linspace(0, 2 * math.pi, 80)
        pts = [iso(cx + bot_circle_r * math.cos(t), cy + bot_circle_r * math.sin(t), z0) for t in th]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=circle_color, lw=1.25, ls="--", alpha=0.85, zorder=zbase + 0.35)


def make_ep4_brain_cubes():
    fig = plt.figure(figsize=(9.0, 4.75))
    add_header(
        fig,
        "把大脑切成小方块：三维几何不相容",
        "先沿深度切开并在切面上印圈，拆散后各层自由生长，再把上下两层的圆圈拿来对一对——已经套不回去了",
        y_title=0.958,
    )

    # Razor-aligned step headers
    fig.text(0.175, 0.818, "1. 切开画圆", fontsize=10.8, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)
    fig.text(0.500, 0.818, "2. 拆散自由长", fontsize=10.8, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)
    fig.text(0.825, 0.818, "3. 粘回对圈：一个套在另一个里面", fontsize=10.4, fontweight="bold",
             color=INK, ha="center", va="center", fontfamily=FONT_SERIF)

    axes = [
        fig.add_axes([0.025, 0.045, 0.295, 0.725]),
        fig.add_axes([0.352, 0.045, 0.295, 0.725]),
        fig.add_axes([0.678, 0.045, 0.295, 0.725]),
    ]

    wm_cols = ("#eef2f6", "#d7e0ea", "#c5d2e0")
    tr_cols = ("#f5ebd9", "#e6d4b7", "#d8c19e")
    cx_cols = ("#f3d5ce", "#dfaaa0", "#cc8c80")

    # --- Step 1 ---
    ax0 = axes[0]
    ax0.set_aspect("equal")
    ax0.set_xlim(-1.55, 1.50)
    ax0.set_ylim(-0.88, 2.95)
    ax0.axis("off")

    draw_iso_box(ax0, 0, 0, 0.00, 0.92, 0.92, 0.46, *wm_cols, edge_c=PRUSSIAN, zbase=10,
                 top_circle_r=0.30, circle_color=PRUSSIAN)
    draw_iso_box(ax0, 0, 0, 0.78, 0.92, 0.92, 0.46, *tr_cols, edge_c=OCHRE, zbase=20,
                 top_circle_r=0.30, bot_circle_r=0.30, circle_color=INK)
    draw_iso_box(ax0, 0, 0, 1.56, 0.92, 0.92, 0.44, *cx_cols, edge_c=VERMILION, zbase=30,
                 bot_circle_r=0.30, circle_color=VERMILION)

    ax0.annotate("", xy=(-1.05, 1.98), xytext=(-1.05, 0.08),
                 arrowprops=dict(arrowstyle="<-", color=MUTED, lw=0.95))
    ax0.text(-1.12, 1.03, "沿深度\n切开", fontsize=8.0, color=MUTED, ha="right", va="center", fontfamily=FONT_SANS)

    ax0.text(0.92, 1.82, "皮层", fontsize=8.4, color=VERMILION, fontweight="bold", ha="left", va="center", fontfamily=FONT_SANS)
    ax0.text(0.92, 1.04, "过渡层", fontsize=8.2, color=OCHRE, fontweight="bold", ha="left", va="center", fontfamily=FONT_SANS)
    ax0.text(0.92, 0.25, "白质", fontsize=8.4, color=PRUSSIAN, fontweight="bold", ha="left", va="center", fontfamily=FONT_SANS)

    ax0.text(0.0, -0.68, "相对切面印上完全相同的圆圈", fontsize=8.4, color=MUTED, ha="center", va="top", fontfamily=FONT_SANS)

    # --- Step 2 ---
    ax1 = axes[1]
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.60, 1.65)
    ax1.set_ylim(-0.88, 2.95)
    ax1.axis("off")

    draw_iso_box(ax1, 0, 0, 0.00, 0.92, 0.92, 0.46, *wm_cols, edge_c=PRUSSIAN, zbase=10,
                 top_circle_r=0.30, circle_color=PRUSSIAN)
    draw_iso_box(ax1, 0, 0, 0.78, 1.06, 1.06, 0.46, *tr_cols, edge_c=OCHRE, zbase=20,
                 top_circle_r=0.345, bot_circle_r=0.345, circle_color=OCHRE)
    draw_iso_box(ax1, 0, 0, 1.56, 1.28, 1.28, 0.44, *cx_cols, edge_c=VERMILION, zbase=30,
                 top_circle_r=0.415, bot_circle_r=0.415, circle_color=VERMILION)

    ax1.annotate("", xy=(-1.42, 2.02), xytext=(-1.02, 2.02),
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.25))
    ax1.annotate("", xy=(1.42, 2.02), xytext=(1.02, 2.02),
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.25))
    ax1.text(0.0, 2.74, "切向放大（厚薄不变）", fontsize=8.3, color=VERMILION, fontweight="bold",
             ha="center", va="bottom", fontfamily=FONT_SANS)

    ax1.text(0.92, 0.22, "深处几乎不长", fontsize=8.0, color=PRUSSIAN, fontweight="bold",
             ha="left", va="center", fontfamily=FONT_SANS)
    ax1.text(0.0, -0.68, "每一小块各自舒展，毫无应力", fontsize=8.4, color=MUTED, ha="center", va="top", fontfamily=FONT_SANS)

    # --- Step 3 ---
    ax2 = axes[2]
    ax2.set_aspect("equal")
    ax2.set_xlim(-1.45, 1.52)
    ax2.set_ylim(-1.82, 1.58)
    ax2.axis("off")

    yc_top = 0.72
    ax2.add_patch(Circle((0, yc_top), 0.60, facecolor=VERMILION_WASH, edgecolor=VERMILION,
                         lw=1.8, alpha=0.75, zorder=2))
    ax2.add_patch(Circle((0, yc_top), 0.40, facecolor=PRUSSIAN_WASH, edgecolor=PRUSSIAN,
                         lw=1.8, alpha=0.92, zorder=3))
    ax2.text(0.0, yc_top, "深层小圈", fontsize=7.8, color=PRUSSIAN, fontweight="bold",
             ha="center", va="center", fontfamily=FONT_SANS, zorder=5)
    ax2.annotate("外层大圈", xy=(0.43, yc_top + 0.41), xytext=(0.98, yc_top + 0.56),
                 fontsize=8.0, color=VERMILION, fontweight="bold", ha="center", fontfamily=FONT_SANS,
                 arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9))

    # Clean well-spaced down arrow
    ax2.annotate("", xy=(0.0, -0.18), xytext=(0.0, 0.04),
                 arrowprops=dict(arrowstyle="->", color=INK, lw=1.25))
    ax2.text(0.10, -0.07, "强行粘回", fontsize=7.9, color=INK, fontweight="bold",
             ha="left", va="center", fontfamily=FONT_SANS)

    yc_bot = -0.92
    r_free_out = 0.56
    r_free_in = 0.37
    r_shared = 0.47
    ax2.add_patch(Circle((0, yc_bot), r_free_out, facecolor="none", edgecolor=VERMILION, lw=0.95, ls=":", alpha=0.7, zorder=2))
    ax2.add_patch(Circle((0, yc_bot), r_free_in, facecolor="none", edgecolor=PRUSSIAN, lw=0.95, ls=":", alpha=0.7, zorder=2))
    ax2.add_patch(Circle((0, yc_bot), r_shared, facecolor=OCHRE_WASH, edgecolor=INK, lw=1.9, alpha=0.75, zorder=3))

    for ang_deg in (0, 90, 180, 270):
        a = math.radians(ang_deg)
        c, s = math.cos(a), math.sin(a)
        ax2.annotate("", xy=(r_shared * c, yc_bot + r_shared * s),
                     xytext=((r_free_out + 0.14) * c, yc_bot + (r_free_out + 0.14) * s),
                     arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.2, shrinkA=0, shrinkB=2), zorder=5)
        ax2.annotate("", xy=(r_shared * c, yc_bot + r_shared * s),
                     xytext=((r_free_in - 0.14) * c, yc_bot + (r_free_in - 0.14) * s),
                     arrowprops=dict(arrowstyle="->", color=PRUSSIAN, lw=1.1, shrinkA=0, shrinkB=2), zorder=5)

    ax2.text(0.80, yc_bot + 0.22, "外层受压", fontsize=7.8, color=VERMILION, fontweight="bold",
             ha="left", va="center", fontfamily=FONT_SANS)
    ax2.text(0.80, yc_bot - 0.22, "深处受拉", fontsize=7.8, color=PRUSSIAN, fontweight="bold",
             ha="left", va="center", fontfamily=FONT_SANS)
    ax2.text(0.0, -1.68, "强行粘回 $\\to$ 几何不相容", fontsize=8.5, color=VERMILION, fontweight="bold",
             ha="center", va="top", fontfamily=FONT_SANS)

    save_fig(fig, "ep4_brain_cubes.png")


def main():
    global FOLDS_ROOT, OUT_DIR, FONT_SERIF, FONT_SANS
    dispatch = {
        "ep1_paper_folds": make_ep1_paper_folds,
        "ep1_koch_wall": make_ep1_koch_wall,
        "ep2_ring_reach": make_ep2_ring_reach,
        "ep2_photocopier_wire": make_ep2_photocopier_wire,
        "ep2_fork_sections": make_ep2_fork_sections,
        "ep2_soft_core_photocopier": make_ep2_soft_core_photocopier,
        "ep3_sampling_sine": make_ep3_sampling_sine,
        "ep4_ring_ruler": make_ep4_ring_ruler,
        "ep4_orange_saddle": make_ep4_orange_saddle,
        "ep4_hyperbolic_cloth": make_ep4_hyperbolic_cloth,
        "ep4_brain_cubes": make_ep4_brain_cubes,
    }
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=dispatch, help="Generate one plate (default: all 11)")
    p.add_argument("--folds-root", type=Path, help="Read-only folds research checkout")
    p.add_argument("--out-dir", type=Path, required=True, help="New output directory outside research data")
    p.add_argument("--serif-family", help="Installed CJK serif font family")
    p.add_argument("--sans-family", help="Installed CJK sans font family")
    args = p.parse_args()
    selected = [args.only] if args.only else list(dispatch)
    if any(n in selected for n in ("ep2_fork_sections", "ep4_ring_ruler")) and args.folds_root is None:
        p.error("--folds-root is required for data figures")
    FOLDS_ROOT = args.folds_root.resolve() if args.folds_root else None
    OUT_DIR = args.out_dir.resolve()
    if FOLDS_ROOT and (OUT_DIR == FOLDS_ROOT or FOLDS_ROOT in OUT_DIR.parents):
        p.error("--out-dir must be outside the read-only research checkout")
    if OUT_DIR.exists():
        p.error("--out-dir must not already exist; keep published figures and previous runs intact")
    if args.serif_family:
        FONT_SERIF = [args.serif_family, *FONT_SERIF]
    if args.sans_family:
        FONT_SANS = [args.sans_family, *FONT_SANS]
    OUT_DIR.mkdir(parents=True)
    setup_rc()
    for name in selected:
        dispatch[name]()
    print(f"Generated {len(selected)} figure(s).")


if __name__ == "__main__":
    main()
