# -*- coding: utf-8 -*-
"""比赛流程图 v2: 闭环+判断分支, 对齐评分细则"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(11, 15.5))
ax.set_xlim(0, 104)
ax.set_ylim(-10, 168)
ax.axis("off")

C_PROC = "#DCE9F7"; C_PROC_E = "#3B6EA5"
C_DEC = "#FFF3CD"; C_DEC_E = "#B8860B"
C_TERM = "#D5EFD8"; C_TERM_E = "#2E7D32"
C_RETRY = "#FDE0DC"; C_RETRY_E = "#C0392B"

MX = 34          # 主列中心
RW = 82          # 右列(重试/切换)中心
PW = 46          # 主列宽
DW = 46          # 菱形宽


def proc(cy, h, text, cx=MX, w=PW, fc=C_PROC, ec=C_PROC_E, fs=10.5):
    ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                 boxstyle="round,pad=0.3,rounding_size=1.2",
                 fc=fc, ec=ec, lw=1.6))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            linespacing=1.45)


def term(cy, text):
    ax.add_patch(FancyBboxPatch((MX - 13, cy - 3.5), 26, 7,
                 boxstyle="round,pad=0.3,rounding_size=3.0",
                 fc=C_TERM, ec=C_TERM_E, lw=2.0))
    ax.text(MX, cy, text, ha="center", va="center", fontsize=12,
            fontweight="bold")


def diamond(cy, h, text, w=DW, fs=9.6):
    pts = [(MX, cy + h/2), (MX + w/2, cy), (MX, cy - h/2), (MX - w/2, cy)]
    ax.add_patch(Polygon(pts, closed=True, fc=C_DEC, ec=C_DEC_E, lw=1.6))
    ax.text(MX, cy, text, ha="center", va="center", fontsize=fs,
            linespacing=1.4)


def arrow(x1, y1, x2, y2, label=None, lx=None, ly=None, color="#333333"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                 arrowstyle="-|>", mutation_scale=16, lw=1.5,
                 color="#333333", shrinkA=0, shrinkB=0))
    if label:
        ax.text(lx, ly, label, fontsize=10.5, color="#C0392B",
                fontweight="bold", ha="left", va="center",
                bbox=dict(fc="white", ec="none", pad=0.4))


def polyline_arrow(pts, color="#333333"):
    for i in range(len(pts) - 2):
        ax.plot([pts[i][0], pts[i+1][0]], [pts[i][1], pts[i+1][1]],
                color=color, lw=1.5)
    arrow(*pts[-2], *pts[-1], color=color)


Y = {"start": 160, "p1": 146, "p2": 130, "p3": 113, "p4": 97,
     "d1": 79, "p5": 60, "p6": 44, "d2": 27, "d3": 8, "end": -7}

term(Y["start"], "开 始")
proc(Y["p1"], 13, "① 视觉识别\n固定俯视相机采集桌面场景\n按几何/颜色特征判定物体类别")
proc(Y["p2"], 13, "② 位姿计算\n视觉反投影定位物体 (px, py)\n顶面高度取 90 分位 (z_top)")
proc(Y["p3"], 13, "③ 路径规划\n五自由度臂逆运动学求解\n高空接近 → 预夹位(tip 0.55) → 微降至顶面")
proc(Y["p4"], 11, "④ 夹爪控制\n三指同步闭合 0.571 → 0.0 环抱")
diamond(Y["d1"], 16, "⑤ 抓取成功判定\n抬升后物体离地?\n(z > 0.41 m)")
proc(Y["p5"], 14, "⑥ 搬运与放置\n按形状先验选策略: 立方体→短途夹持+指笼推送\n长方体条·圆柱→只位置环抱搬运, 球体→兜推")
proc(Y["p6"], 11, "⑦ 放置执行\n垂直降至 0.46 → 微松至 0.5 → 抬手撤离")
diamond(Y["d2"], 16, "⑧ 分类放置判定\n区内 XY 偏差 < 0.04 m\n且 z < 0.40 m ?")
diamond(Y["d3"], 13, "⑨ 三类物体\n全部完成?", w=34)
term(Y["end"], "结 束")

# 右列节点
proc(Y["d1"], 12, "重定位重抓\n调整下探深度后重试",
     cx=RW, w=32, fc=C_RETRY, ec=C_RETRY_E, fs=10)
proc(Y["d2"], 12, "推送纠偏\n重感知后从实际位置推入区",
     cx=RW, w=32, fc=C_RETRY, ec=C_RETRY_E, fs=10)
proc(Y["d3"], 12, "场景重置·切换下一物体\n(其余物体移至远端防碰撞)",
     cx=RW, w=34, fc="#E8EAF6", ec="#3949AB", fs=9.5)

# ---- 主流程 ----
arrow(MX, Y["start"] - 3.8, MX, Y["p1"] + 6.8)
arrow(MX, Y["p1"] - 6.8, MX, Y["p2"] + 6.8)
arrow(MX, Y["p2"] - 6.8, MX, Y["p3"] + 6.8)
arrow(MX, Y["p3"] - 6.8, MX, Y["p4"] + 5.8)
arrow(MX, Y["p4"] - 5.8, MX, Y["d1"] + 8.3)
arrow(MX, Y["d1"] - 8.3, MX, Y["p5"] + 7.3, "是", MX + 1.5,
      (Y["d1"] - 8.3 + Y["p5"] + 7.3) / 2)
arrow(MX, Y["p5"] - 7.3, MX, Y["p6"] + 5.8)
arrow(MX, Y["p6"] - 5.8, MX, Y["d2"] + 8.3)
arrow(MX, Y["d2"] - 8.3, MX, Y["d3"] + 6.8, "是", MX + 1.5,
      (Y["d2"] - 8.3 + Y["d3"] + 6.8) / 2)
arrow(MX, Y["d3"] - 6.8, MX, Y["end"] + 3.8, "是", MX + 1.5,
      (Y["d3"] - 6.8 + Y["end"] + 3.8) / 2)

# ---- 否 分支 ----
# D1 否 -> 重定位重抓(同行) -> 上行回到P3
arrow(MX + DW/2, Y["d1"], RW - 16.3, Y["d1"], "否",
      MX + DW/2 + 1.5, Y["d1"] + 1.6)
polyline_arrow([(RW, Y["d1"] + 6.3), (RW, Y["p3"]),
                (MX + PW/2 + 0.3, Y["p3"])])
ax.text(RW + 2, (Y["d1"] + Y["p3"]) / 2 + 6, "重试", fontsize=9,
        color="#666666", ha="left")

# D2 否 -> 微调放置(同行) -> 上行回到P5
arrow(MX + DW/2, Y["d2"], RW - 16.3, Y["d2"], "否",
      MX + DW/2 + 1.5, Y["d2"] + 1.6)
polyline_arrow([(RW, Y["d2"] + 6.3), (RW, Y["p5"]),
                (MX + PW/2 + 0.3, Y["p5"])])
ax.text(RW + 2, (Y["d2"] + Y["p5"]) / 2 + 4, "重放", fontsize=9,
        color="#666666", ha="left")

# D3 否 -> 场景重置(同行) -> 沿右缘长回路回P1
arrow(MX + 17, Y["d3"], RW - 17.3, Y["d3"], "否",
      MX + 17 + 1.5, Y["d3"] + 1.6)
polyline_arrow([(RW + 17.3, Y["d3"]), (100.5, Y["d3"]), (100.5, Y["p1"]),
                (MX + PW/2 + 0.3, Y["p1"])])
ax.text(101.5, (Y["d3"] + Y["p1"]) / 2, "下一物体", fontsize=9,
        color="#666666", ha="center", va="center", rotation=90)

plt.tight_layout()
plt.savefig("flowchart.png", dpi=200, bbox_inches="tight",
            facecolor="white")
print("flowchart.png saved")
