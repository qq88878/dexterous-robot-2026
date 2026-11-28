# -*- coding: utf-8 -*-
"""报告配图: 系统架构图 / 策略决策流程图 / 三指夹持几何示意图"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

C_LAYER = {"per": "#2f7ed8", "dec": "#f28e2b", "exe": "#3fae4e", "rec": "#d94040"}
C_EDGE = "#555555"


def box(ax, x, y, w, h, text, color, fs=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                fc=color, ec="none", alpha=0.88))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color="white", fontweight="bold")


def arrow(ax, p1, p2, color=C_EDGE, style="-|>", lw=1.8, conn=None, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=16,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=conn or "arc3,rad=0"))


# ============ 图 1: 系统总体架构 ============
fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
ax.set_xlim(0, 10)
ax.set_ylim(0, 6.4)
ax.axis("off")

box(ax, 0.4, 5.2, 3.2, 0.9, "随机撒点\n(±3cm, 种子可控)", "#8a8a8a", 10)
box(ax, 4.6, 5.2, 5.0, 0.9, "感知层\n离屏渲染 → HSV分割 → 高度过滤 → 深度反投影", C_LAYER["per"])
box(ax, 4.6, 3.7, 5.0, 0.9, "决策层\n形状可行性先验 → 选策略(夹持搬运/抓推结合/兜推)", C_LAYER["dec"])
box(ax, 4.6, 2.2, 5.0, 0.9, "执行层\nDLS数值IK + 稳态伺服 + 夹持原语库", C_LAYER["exe"])
box(ax, 4.6, 0.7, 5.0, 0.9, "恢复层\n抬升校验 / 脱手检测 → 重感知 → 指笼推送兜底", C_LAYER["rec"])

arrow(ax, (2.0, 5.2), (2.0, 1.15), conn="arc3,rad=0")
ax.plot([2.0, 2.0], [5.2, 1.15], color=C_EDGE, lw=1.8)
arrow(ax, (2.0, 1.15), (4.6, 1.15))
ax.text(1.75, 3.2, "物体随机\n初始位置", ha="center", fontsize=9, color="#666")

arrow(ax, (7.1, 5.2), (7.1, 4.6))
arrow(ax, (7.1, 3.7), (7.1, 3.1))
arrow(ax, (7.1, 2.2), (7.1, 1.6))
ax.text(7.45, 4.85, "定位 (x,y,z_top)\n误差 1.0mm", fontsize=8.5, color="#666")
ax.text(7.45, 3.35, "策略 + 抓取位姿", fontsize=8.5, color="#666")
ax.text(7.45, 1.85, "抓取/搬运/推送", fontsize=8.5, color="#666")

# 恢复反馈回路: 执行层/恢复层 -> 感知层 (重感知)
arrow(ax, (9.6, 1.15), (9.9, 1.15), style="-")
ax.plot([9.9, 9.9], [1.15, 5.65], color=C_LAYER["rec"], lw=1.6, ls="--")
arrow(ax, (9.9, 5.65), (9.6, 5.65), color=C_LAYER["rec"], ls="--")
ax.text(9.62, 3.4, "失败检测\n重感知", fontsize=8.5, color=C_LAYER["rec"],
        rotation=90, va="center")

ax.text(0.4, 0.25, "判定: 物体中心 ∈ 分类区中心±4cm, 判定前 500 步沉降",
        fontsize=9, color="#666")
fig.tight_layout()
fig.savefig("fig_architecture.png")
plt.close(fig)

# ============ 图 2: 策略决策流程 ============
fig, ax = plt.subplots(figsize=(11.0, 6.8), dpi=150)
ax.set_xlim(0, 12)
ax.set_ylim(0, 7.2)
ax.axis("off")

# 顶部主链
box(ax, 4.0, 6.1, 4.0, 0.75, "感知定位: 物体形状 / 位置", "#8a8a8a", 11)
box(ax, 4.0, 4.9, 4.0, 0.75, "查询可行性先验\n(40 轮抓取实验 + 本轮复测)", "#8a8a8a", 10)
arrow(ax, (6.0, 6.1), (6.0, 5.65))
arrow(ax, (6.0, 4.9), (6.0, 4.45))

# 三个策略分支: 标题框 + 框下说明, 三列等宽, 箭头直线不穿框
branches = [
    (0.4, "立方体: 抓推结合", C_LAYER["dec"],
     "短途夹持(偏航≤20°) → 落脚\n指笼推放入区\n脱手 → 重感知续推"),
    (4.3, "长方体条/圆柱: 夹持搬运", C_LAYER["exe"],
     "位置搬运 → 残差修正\n降 0.46 释放\n脱手/放偏 → 推送恢复/纠偏"),
    (8.2, "球体: 兜推", C_LAYER["per"],
     "口袋罩球(口 7.3cm)\n6cm 净空下降, 5mm 微步\n推墙底沿在球赤道上方"),
]
for x, t, c, d in branches:
    ax.add_patch(FancyBboxPatch((x, 3.0), 3.4, 1.65, boxstyle="round,pad=0.05",
                                fc=c, ec="none", alpha=0.9))
    ax.text(x + 1.7, 4.25, t, ha="center", va="center", fontsize=10.5,
            color="white", fontweight="bold")
    ax.text(x + 1.7, 3.55, d, ha="center", va="center", fontsize=8.8,
            color="#f0f0f0", linespacing=1.5)
    arrow(ax, (6.0, 4.9), (x + 1.7, 4.65))

# 汇聚到判定
box(ax, 4.0, 1.7, 4.0, 0.75, "判定: 区心±4cm 且 z<0.40\n失败/偏差 → 恢复层兜底", C_LAYER["rec"], 10)
for x, *_ in branches:
    arrow(ax, (x + 1.7, 3.0), (x + 1.7, 2.9))
    ax.plot([x + 1.7, 6.0], [2.9, 2.45], color=C_EDGE, lw=1.6)
arrow(ax, (6.0, 2.9), (6.0, 2.45))
arrow(ax, (6.0, 1.7), (6.0, 1.25))

# 未入区反馈回路: 判定 -> 感知定位 (左侧虚线)
ax.plot([4.0, 0.35], [2.07, 2.07], color=C_LAYER["rec"], lw=1.6, ls="--")
ax.plot([0.35, 0.35], [2.07, 6.47], color=C_LAYER["rec"], lw=1.6, ls="--")
arrow(ax, (0.35, 6.47), (4.0, 6.47), color=C_LAYER["rec"], ls="--")
ax.text(0.55, 4.3, "未入区 → 重感知再推", fontsize=9.5, color=C_LAYER["rec"],
        rotation=90, va="center")

fig.tight_layout()
fig.savefig("fig_strategy_flow.png")
plt.close(fig)

# ============ 图 3: 三指夹持几何 (俯视) ============
fig, ax = plt.subplots(figsize=(6.2, 6.0), dpi=150)
ax.set_aspect("equal")
ax.set_xlim(-0.065, 0.065)
ax.set_ylim(-0.065, 0.065)
ax.axis("off")

# 物体: 40mm 立方体
ax.add_patch(Rectangle((-0.02, -0.02), 0.04, 0.04, fc="#d94040", alpha=0.55,
                       ec="#a02020", lw=1.5))
ax.text(0, 0, "物体\n40mm", ha="center", va="center", fontsize=9, color="white")

# 三指 120° 布局: 预夹状态(内面距轴线 26mm, 物体外侧)
angles = [90, 210, 330]
inner_pre = 0.026
for ang in angles:
    a = np.deg2rad(ang)
    ux, uy = np.cos(a), np.sin(a)
    r = inner_pre + 0.008            # 内面 26mm + 指厚半径 8mm = 指中心
    cx, cy = ux * r, uy * r
    # 手指矩形四角: 长边 3.4cm 沿切向, 厚 1.6cm 沿径向
    tx, ty = -np.sin(a), np.cos(a)
    hx_t, hx_r = 0.017, 0.008
    corners = [(cx + tx * hx_t + ux * hx_r, cy + ty * hx_t + uy * hx_r),
               (cx - tx * hx_t + ux * hx_r, cy - ty * hx_t + uy * hx_r),
               (cx - tx * hx_t - ux * hx_r, cy - ty * hx_t - uy * hx_r),
               (cx + tx * hx_t - ux * hx_r, cy + ty * hx_t - uy * hx_r)]
    poly = plt.Polygon(corners, fc="#e6c84a", ec="#8a7a20", lw=1.2, alpha=0.95)
    ax.add_patch(poly)
    ax.text(ux * 0.052, uy * 0.052, f"指{angles.index(ang)}", ha="center",
            va="center", fontsize=9, color="#6a5a10")

# 预夹位置虚线 (26mm)
for ang in angles:
    a = np.deg2rad(ang)
    ux, uy = np.cos(a), np.sin(a)
    ax.plot([ux * inner_pre, ux * (inner_pre + 0.004)],
            [uy * inner_pre, uy * (inner_pre + 0.004)],
            color="#2f7ed8", lw=1.4, ls="--")
ax.text(0.052, 0.038, "预夹内面 26mm\n(留 6mm 间隙)", fontsize=8.5,
        color="#2f7ed8")

ax.annotate("", xy=(0.028 * np.cos(np.pi / 2), 0.028 * np.sin(np.pi / 2)),
            xytext=(-0.028 * np.cos(np.pi / 2), -0.028 * np.sin(np.pi / 2)),
            arrowprops=dict(arrowstyle="<->", color="#333"))
ax.text(0.004, -0.045, "图中手指为预夹位(内面 26mm, 对 40mm 物体留 6mm 间隙)\n"
        "全闭时内面距轴线 8mm → 对物体压入 12mm 产生夹持力。三指 120° 径向 slide, 俯视图",
        fontsize=8.5, color="#333", ha="center")

fig.tight_layout()
fig.savefig("fig_gripper_geometry.png")
plt.close(fig)

print("已生成: fig_architecture.png / fig_strategy_flow.png / fig_gripper_geometry.png")
