# -*- coding: utf-8 -*-
"""Corrected specimen drawing (thickness 4 mm, uncoated, central through-hole).
Geometry follows the author's original drawing; only thickness, coating note and the
hole were changed; C1 chamfers confirmed by the author. Hole diameter 0.43 mm = CT-measured median (no nominal value available)."""
import math
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Arc, Circle

if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
    print(__doc__ + "\n\nusage: specimen_drawing.py [cn|en] [output name without extension]")
    raise SystemExit
LANG = sys.argv[1] if len(sys.argv) > 1 else "cn"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"specimen_drawing_{LANG}"

cjk = [f for f in font_manager.findSystemFonts() if "NotoSansCJK" in f.replace(" ", "") or "NotoSansCJK" in f]
if cjk:
    font_manager.fontManager.addfont(cjk[0])
    plt.rcParams["font.family"] = [font_manager.FontProperties(fname=cjk[0]).get_name(), "DejaVu Sans"]
plt.rcParams["font.size"] = 8
plt.rcParams["svg.fonttype"] = "none"

T = {
    "cn": dict(front="主视图", side="侧视图", detail="A处局部放大（2.5:1）", unit="单位：mm",
               notes_title="绘图说明",
               notes=["1. 轮廓来自实际CAD参数。",
                      "2. 中央6为轴向过渡范围。",
                      "3. 厚度4，试样无涂层。",
                      "4. 四处C1倒角，已按实物确认。",
                      "5. 标距中心厚度方向贯通孔，孔径为CT实测值。"],
               c1="4×C1", hole="通孔 Ø0.43"),
    "en": dict(front="Front view", side="Side view", detail="Detail A (2.5:1)", unit="Unit: mm",
               notes_title="Notes",
               notes=["1. Outline from the CAD model of the specimen.",
                      "2. The central 6 mm is the axial transition range.",
                      "3. Thickness 4 mm; the specimen is uncoated.",
                      "4. Four C1 chamfers (confirmed on the specimen).",
                      "5. Through-thickness hole at the gauge centre; diameter measured by CT."],
               c1="4×C1", hole="through-hole Ø0.43"),
}[LANG]

LW = 1.0      # outline
LT = 0.45     # thin lines
HOLE_R = 0.175  # drawn radius only (symbolic); value not dimensioned


def right_profile():
    """Right half of the outline from the bottom (y=0) to the top (y=50), x>=0."""
    pts = [(0.0, 0.0), (6.0, 0.0), (7.0, 1.0), (7.0, 4.0)]
    # R4 fillet, centre (7, 8), from (7,4) to (3,8) through the lower-left quadrant
    a = np.linspace(-math.pi / 2, -math.pi, 40)
    pts += list(zip(7 + 4 * np.cos(a), 8 + 4 * np.sin(a)))[1:]
    pts += [(3.0, 22.0)]
    # 45 deg slope from (3,22) toward (2,23); R1.5 fillet at the inner corner
    R = 1.5
    t = R * math.tan(math.radians(22.5))
    p1 = (2 + t / math.sqrt(2), 23 - t / math.sqrt(2))
    p2 = (2.0, 23 + t)
    c = (2 + R, 23 + t)
    pts += [p1]
    a0 = math.atan2(p1[1] - c[1], p1[0] - c[0])
    a1 = math.atan2(p2[1] - c[1], p2[0] - c[0])
    if a1 - a0 > math.pi:          # take the short arc
        a1 -= 2 * math.pi
    elif a0 - a1 > math.pi:
        a1 += 2 * math.pi
    a = np.linspace(a0, a1, 20)
    pts += list(zip(c[0] + R * np.cos(a), c[1] + R * np.sin(a)))[1:]
    lower = pts[:]
    upper = [(x, 50 - y) for (x, y) in reversed(lower)]
    return lower + upper[1:]


def outline():
    r = right_profile()
    l = [(-x, y) for (x, y) in reversed(r)]
    return np.array(r + l[1:])


def dim(ax, p, q, text, off, side=1, txt_off=0.6, fs=8, rot=None, ext=True):
    """Linear dimension between points p and q, offset perpendicular by off."""
    p, q = np.array(p, float), np.array(q, float)
    d = q - p
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d) * side
    a, b = p + n * off, q + n * off
    if ext:
        for s, e in ((p, a), (q, b)):
            ax.plot([s[0], e[0] + n[0] * 0.6], [s[1], e[1] + n[1] * 0.6], color="k", lw=LT)
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="<|-|>", lw=LT, color="k",
                                                    shrinkA=0, shrinkB=0, mutation_scale=6))
    m = (a + b) / 2 + n * txt_off
    ang = math.degrees(math.atan2(d[1], d[0])) if rot is None else rot
    if ang > 90 or ang < -90:
        ang += 180
    ax.text(m[0], m[1], text, ha="center", va="center", rotation=ang, fontsize=fs)


def leader(ax, tip, end, text, ha="left"):
    ax.annotate(text, xy=tip, xytext=end, fontsize=8, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-|>", lw=LT, color="k", mutation_scale=6, shrinkA=1, shrinkB=0))


fig, ax = plt.subplots(figsize=(7.2, 6.4))
ax.set_aspect("equal"); ax.axis("off")

# ---------------- front view (origin at bottom centre) ----------------
o = outline()
ax.plot(o[:, 0], o[:, 1], color="k", lw=LW)
ax.plot([0, 0], [-1.5, 51.5], color="k", lw=LT, ls=(0, (8, 2, 1, 2)))     # centre line
ax.add_patch(Circle((0, 25), HOLE_R, fill=False, lw=LT))
ax.add_patch(Circle((0, 25), 3.0, fill=False, lw=LT, ls=(0, (3, 2))))     # detail-A marker
ax.text(3.4, 27.6, "A", fontsize=9)
dim(ax, (-7, 50), (7, 50), r"$14^{\ -0.006}_{\ -0.033}$", off=3.0, side=1, txt_off=1.2)
dim(ax, (-7, 50), (-7, 46), r"$4^{\ -0.004}_{\ -0.022}$", off=2.0, side=-1, txt_off=1.9)
dim(ax, (-7, 0), (-7, 50), "50", off=7.0, side=1, txt_off=0.9, ext=False)
ax.plot([-6, -14.6], [0, 0], color="k", lw=LT); ax.plot([-7, -14.6], [50, 50], color="k", lw=LT)
dim(ax, (-3, 15), (3, 15), "6", off=0, side=1, txt_off=0.8, ext=False)
leader(ax, (-7 + 4 * math.cos(math.radians(45)), 42 + 4 * math.sin(math.radians(45))),
       (-9.5, 38.0), "4×R4", ha="right")
leader(ax, (-6.5, 0.5), (-10.5, -2.2), T["c1"], ha="right")
ax.text(0, -4.2, T["front"], ha="center", fontsize=9)

# ---------------- side view ----------------
sx = 16
ax.plot([sx, sx + 4, sx + 4, sx, sx], [0, 0, 50, 50, 0], color="k", lw=LW)
for yy in (25 - HOLE_R, 25 + HOLE_R):                                       # hidden hole
    ax.plot([sx, sx + 4], [yy, yy], color="k", lw=LT, ls=(0, (2, 1.2)))
ax.plot([sx - 0.8, sx + 4.8], [25, 25], color="k", lw=LT, ls=(0, (8, 2, 1, 2)))
dim(ax, (sx, 50), (sx + 4, 50), "4", off=2.0, side=1, txt_off=0.9)
ax.text(sx + 2, -4.2, T["side"], ha="center", fontsize=9)

# ---------------- detail A, scale 2.5 ----------------
S, dx, dy = 2.5, 38.0, 25.0 - 25.0 * 2.5 + 8.0     # maps y=25 to y=33
pr = np.array(right_profile())
seg = pr[(pr[:, 1] >= 22.0) & (pr[:, 1] <= 28.0)]
seg = np.vstack([[3.0, 20.5], seg, [3.0, 29.5]])
for sgn in (1, -1):
    ax.plot(dx + sgn * seg[:, 0] * S, dy + seg[:, 1] * S, color="k", lw=LW)
ax.plot([dx, dx], [dy + 20 * S, dy + 30 * S], color="k", lw=LT, ls=(0, (8, 2, 1, 2)))
ax.add_patch(Circle((dx, dy + 25 * S), HOLE_R * S, fill=False, lw=LT))
dim(ax, (dx - 2 * S, dy + 23.9 * S), (dx + 2 * S, dy + 23.9 * S), "4", off=0, txt_off=-0.9, ext=False)
dim(ax, (dx - 3 * S, dy + 22 * S), (dx - 3 * S, dy + 28 * S), "6", off=2.5, side=1, txt_off=0.9)
c_up = (2 + 1.5, 27 - 1.5 * math.tan(math.radians(22.5)))
tip = (dx + (c_up[0] - 1.5 * math.cos(math.radians(22.5))) * S, dy + (c_up[1] + 1.5 * math.sin(math.radians(22.5))) * S)
leader(ax, tip, (dx + 6.5, dy + 30.6 * S), "4×R1.5")
leader(ax, (dx + HOLE_R * S * 0.7, dy + 25 * S + HOLE_R * S * 0.7), (dx + 6.5, dy + 25 * S + 3.2), T["hole"])
ax.text(dx, dy + 19.2 * S, T["detail"], ha="center", fontsize=9)

# ---------------- notes ----------------
nx, ny = 29.5, 12.0
ax.text(nx, ny + 2.2, T["unit"], fontsize=8)
ax.text(nx, ny, T["notes_title"], fontsize=8)
for k, s in enumerate(T["notes"]):
    ax.text(nx, ny - 1.9 * (k + 1), s, fontsize=7.5)

ax.set_xlim(-17, 58); ax.set_ylim(-6, 56)
fig.tight_layout()
for ext in ("png", "svg", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
print("saved", OUT)
