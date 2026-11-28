# -*- coding: utf-8 -*-
"""
实验结果可视化: 读 vision_loop_results.csv -> 三张报告配图
  1. fig_success_rate.png  各物体 抓取/放置 成功率柱状图
  2. fig_vis_error.png     每轮视觉定位误差(柱状+均值线)
  3. fig_spawn_map.png     随机撒点覆盖图(俯视, 含分类区位置)
运行: D:/develop/Python/python.exe make_results_fig.py
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "vision_loop_results.csv")

rows = []
with open(CSV, encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
        rows.append(dict(
            tag=r["tag"], obj=r["object"],
            sx=float(r["spawn_x"]), sy=float(r["spawn_y"]),
            err=float(r["vis_err_xy_m"]) * 1000 if r["vis_err_xy_m"] else np.nan,
            grasp=int(r["grasp_ok"]), place=int(r["place_ok"])))

objs = ["cube", "bar", "cyl", "sphere"]
labels = {"cube": "立方体(红)", "bar": "长方体条(绿)", "cyl": "圆柱(蓝)",
          "sphere": "球体(绿,推送)"}
ZONES = {"cube": (0.25, -0.15), "bar": (0.35, 0.0), "cyl": (0.45, 0.15),
         "sphere": (0.35, 0.0)}
COLORS = {"cube": "#d94040", "bar": "#3fae4e", "cyl": "#3b5bd9",
          "sphere": "#8bc34a"}

# ---- 图1: 成功率 ----
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
g = [np.mean([r["grasp"] for r in rows if r["obj"] == o]) * 100 for o in objs]
p = [np.mean([r["place"] for r in rows if r["obj"] == o]) * 100 for o in objs]
x = np.arange(len(objs))
w = 0.35
b1 = ax.bar(x - w / 2, g, w, label="抓取成功", color="#2f7ed8")
b2 = ax.bar(x + w / 2, p, w, label="放置成功", color="#f28e2b")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                f"{b.get_height():.0f}%", ha="center", fontsize=10)
ax.set_xticks(x, [labels[o] for o in objs])
ax.set_ylim(0, 112)
ax.set_ylabel("成功率 (%)")
ax.set_title("视觉闭环抓取-分类放置成功率（随机初始位置）")
ax.legend(loc="lower right")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(BASE, "fig_success_rate.png"))
plt.close(fig)

# ---- 图2: 视觉定位误差 ----
fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=150)
for i, o in enumerate(objs):
    errs = [r["err"] for r in rows if r["obj"] == o and not np.isnan(r["err"])]
    ax.bar([i] * len(errs), errs, 0.5, color=COLORS[o], alpha=0.75,
           label=labels[o])
    if errs:
        ax.hlines(np.mean(errs), i - 0.3, i + 0.3, color="black", lw=2)
        ax.text(i + 0.32, np.mean(errs), f"均值 {np.mean(errs):.1f}",
                va="center", fontsize=9)
ax.set_xticks(range(len(objs)), [labels[o] for o in objs])
ax.set_ylabel("视觉定位 xy 误差 (mm)")
ax.set_title("相机感知定位误差（HSV分割 + 深度反投影，黑线=均值）")
ax.set_ylim(0, max(12, np.nanmax([r["err"] for r in rows]) * 1.25))
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(BASE, "fig_vis_error.png"))
plt.close(fig)

# ---- 图3: 撒点覆盖图 ----
fig, ax = plt.subplots(figsize=(6.0, 5.6), dpi=150)
ax.add_patch(plt.Rectangle((0.3 - 0.45, -0.30), 0.90, 0.60, fill=False,
                           ec="#999", lw=1.2))
ax.text(0.3, 0.32, "桌面", ha="center", color="#999", fontsize=9)
for o in objs:
    xs = [r["sx"] for r in rows if r["obj"] == o]
    ys = [r["sy"] for r in rows if r["obj"] == o]
    ax.scatter(xs, ys, s=55, color=COLORS[o], zorder=3, label=labels[o])
    zx, zy = ZONES[o]
    ax.add_patch(plt.Rectangle((zx - 0.03, zy - 0.03), 0.06, 0.06,
                               fill=True, color=COLORS[o], alpha=0.25, zorder=2))
    ax.text(zx, zy - 0.045, "分类区", ha="center", fontsize=8,
            color=COLORS[o])
ax.plot(0, 0, "s", color="#333", ms=9)
ax.text(0.012, -0.028, "机械臂基座", fontsize=8)
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("随机初始位置撒点分布（每轮视觉重新定位）")
ax.set_xlim(-0.20, 0.60)
ax.set_ylim(-0.35, 0.38)
ax.set_aspect("equal")
ax.legend(loc="upper right", fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(BASE, "fig_spawn_map.png"))
plt.close(fig)

print("已生成: fig_success_rate.png / fig_vis_error.png / fig_spawn_map.png")
