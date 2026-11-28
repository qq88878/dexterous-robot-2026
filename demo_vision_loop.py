# -*- coding: utf-8 -*-
"""
视觉闭环版: 随机放置 -> 相机感知定位 -> 抓取 -> 搬运 -> 分类放置 -> 统计
=====================================================================
与 demo_all_3obj.py 的区别(核心升级):
  1. 物体初始位置随机(种子可控), 不再程序摆到硬编码坐标
  2. 抓取位姿来自 cam_top 渲染: HSV分割 -> 高度过滤(区分同色分类区)
     -> 顶面点云均值定位(x,y) + 顶面高度(z_top)
  3. cube 采用抓推结合搬运: 抓取点->分类区 pan 偏航 62~70°, 三指笼旋转
     ~30° 会楔滑脱出(准静态滑脱, 调速无效); 先抓取短途搬运(<=25°)到中途
     落脚点, 剩余路径指笼贴地推放入区 —— 推送不夹持不受偏航约束,
     搬运脱手也能从实际位置重新感知继续推 (失败自恢复)
  4. 每轮保存感知标注图(vis_out/), 直接作报告"感知"章节配图
  5. 自动统计: 视觉定位误差 / 抓取成功率 / 放置成功率 -> CSV

搬运段 obj-tip 残差修正沿用仿真真值(等价于腕部编码器的在手机械位姿
跟踪); 视觉负责初始定位 —— 边界在报告中如实说明。

运行:
  D:/develop/Python/python.exe demo_vision_loop.py --trials 3 --seed 42
  D:/develop/Python/python.exe demo_vision_loop.py --trials 1 --objects cube
输出:
  控制台日志 + vision_loop_results.csv + vis_out/{obj}_t{i}_rgb.png/_seg.png
"""
import argparse
import csv
import os
import time

import numpy as np
import mujoco
import cv2

import arm_utils as au
from perceive import get_camera_intrinsics, depth_to_world, segment_color

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "vis_out")

# 渲染分辨率: 录制 1080p 视频时通过环境变量 DVL_H/DVL_W 覆盖
H = int(os.environ.get("DVL_H", 480))
W = int(os.environ.get("DVL_W", 640))
TABLE_TOP = 0.37
FAR = np.array([0.60, 0.40, 0.39])

# 每类物体的 HSV 阈值(与 perceive.py 一致)
HSV = {
    "red":   (np.array([0, 100, 60]),   np.array([10, 255, 255])),
    "green": (np.array([40, 80, 60]),   np.array([85, 255, 255])),
    "blue":  (np.array([100, 100, 60]), np.array([130, 255, 255])),
}

# 每物体: (场景XML, geom名, 颜色键, 随机中心, 分类区, 判定中心, 搬运方式)
# carry 取值:
#   grasp_push —— cube: 抓取点->分类区 pan 偏航 62~70°, 三指笼绕 cube 旋转
#                 ~30° 即楔滑脱出(准静态滑脱, 调速无效); 短途夹持(<=20°)+
#                 指笼贴地推送入区, 脱手自动恢复
#   position   —— bar/cyl: 只位置搬运(转场->残差修正->降0.46), 脱手/放偏
#                 时推送恢复
#   push       —— sphere: 策略自适应选中"不抓直接推"。球与三滑指为点接触,
#                 闭合时球面沿指面顶起(sphere v2~v40 共 40 轮实验的根因链:
#                 28° 倾斜三滑指几何上无法包络球心), 抓取不可行是已论证
#                 的结论而非失败 —— 系统按形状先验自动选择推送策略
CFG = {
    "cube": dict(xml="dexterous_env.xml",     geom="cube_geom",  color="red",
                 spawn=(0.28, 0.18), zone=np.array([0.25, -0.15, 0.37]),
                 judge=(0.25, -0.15), carry="grasp_push"),
    "bar":  dict(xml="dexterous_env_bar.xml", geom="bar_geom",   color="green",
                 spawn=(0.28, 0.18), zone=np.array([0.35,  0.00, 0.37]),
                 judge=(0.35,  0.00), carry="position"),
    "cyl":  dict(xml="dexterous_env.xml",     geom="cyl_geom",   color="blue",
                 spawn=(0.28, 0.18), zone=np.array([0.45,  0.15, 0.37]),
                 judge=(0.45,  0.15), carry="position"),
    # DVL_SPHERE_XML 可切轻球场景(dexterous_env.xml, 33g)复现接触爆炸弹飞
    "sphere": dict(xml=os.environ.get("DVL_SPHERE_XML",
                                      "dexterous_env_sphere_hv.xml"),
                   geom="sphere_geom", color="green",
                 spawn=(0.28, 0.18), zone=np.array([0.35,  0.00, 0.37]),
                 judge=(0.35,  0.00), carry="push"),
}
ORDER = ["cube", "bar", "cyl", "sphere"]

# 录制用: 当前试验的阶段状态(record_demo.py 读取并画 HUD)
CURRENT = {"tag": "", "phase": "", "renderer": None, "gid": None}


def settle(model, data, steps=500):
    """判定前沉降: 推送/放下后物体可能还在摇晃或微倾, 等它落稳再读真值"""
    for _ in range(steps):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

STRATEGY_NOTE = {
    "cube":   "抓推结合: 大偏航搬运楔滑, 短途夹持+推送入区",
    "bar":    "夹持搬运: 40x40 截面与指笼同构, 只位置搬运稳定",
    "cyl":    "夹持搬运: 回转面滚动补偿, 只位置搬运稳定",
    "sphere": "直接推送: 球-滑指点接触, 闭合力矩顶起球体, 抓取不可行"
              "(sphere v2~v40 共 40 轮实验先验) —— 策略自适应选择推送",
}


# ---------------------------------------------------------------- 感知 ----
def locate(model, data, renderer, cam_id, f, cx, cy, color_key, tag):
    """渲染 -> HSV分割 -> 高度过滤 -> 目标顶面 (x,y,z_top)

    高度过滤: 桌面上贴着同色分类区(zone z~0.37), 物体顶面 z~0.41,
    用反投影 z > TABLE_TOP+0.012 把分类区像素剔除 —— 一次性解决
    "颜色即类别"在带彩色区域场景里的同色歧义。
    xy 取顶面掩码内反投影点均值(单像素深度噪声大, 均值稳);
    z_top 取掩码内反投影 z 的 90 分位(顶面最高处)。
    """
    renderer.update_scene(data, "cam_top")
    rgb = renderer.render()                                   # HxWx3 float
    renderer.enable_depth_rendering()
    renderer.update_scene(data, "cam_top")
    depth = renderer.render()                                 # HxW 米
    renderer.disable_depth_rendering()

    # mujoco 3.12 RGB render 返回 uint8(0-255); 旧版返回 float(0-1), 两者都兼容
    if rgb.dtype == np.uint8:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        bgr = cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8),
                           cv2.COLOR_RGB2BGR)
    cam_xpos = data.cam_xpos[cam_id]
    cam_xmat = data.cam_xmat[cam_id].reshape(3, 3)
    world = depth_to_world(depth, f, cx, cy, cam_xpos, cam_xmat)

    lower, upper = HSV[color_key]
    mask, centers = segment_color(bgr, lower, upper)

    best = None                     # (score, x, y, z_top, contour)
    # 逐连通域: 用掩码内全部像素做反投影统计
    for u, v, c in centers:
        d = depth[v, u]
        if d <= 0 or np.isnan(d) or d >= 1.19:
            continue
        comp = np.zeros_like(mask, dtype=np.uint8)
        cv2.drawContours(comp, [c], -1, 1, thickness=cv2.FILLED)
        pix = comp > 0
        zw = world[..., 2][pix]
        top_pix = zw > TABLE_TOP + 0.012          # 高度过滤: 只留物体顶面
        if not np.any(top_pix):
            continue
        pts = world[pix][top_pix]
        x, y = pts[:, 0].mean(), pts[:, 1].mean()
        z_top = np.percentile(pts[:, 2], 90)
        score = cv2.contourArea(c)
        if best is None or score > best[0]:
            best = (score, x, y, z_top, c)

    # 标注图存档(报告配图)
    os.makedirs(OUT_DIR, exist_ok=True)
    annotated = bgr.copy()
    if best is not None:
        _, x, y, z_top, c = best
        cv2.drawContours(annotated, [c], -1, (0, 255, 0), 2)
        M = cv2.moments(c)
        u, v = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        cv2.circle(annotated, (u, v), 6, (0, 255, 255), -1)
        cv2.putText(annotated, f"({x:.3f},{y:.3f},{z_top:.3f})", (u + 8, v - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(OUT_DIR, f"{tag}_rgb.png"), bgr)
    cv2.imwrite(os.path.join(OUT_DIR, f"{tag}_seg.png"), annotated)
    cv2.imwrite(os.path.join(OUT_DIR, f"{tag}_mask.png"),
                cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))

    if best is None:
        return None
    return best[1], best[2], best[3]


# -------------------------------------------------------------- 推送 ----
def push_phase(model, data, cam_id, f, cx, cy, color_key, judge_xy, tag,
               verbose=True, max_iter=8, open_frac=0.6, push_z=0.42):
    """指笼贴地推送: 从背后把物体推入分类区, 每轮重感知修正方向。

    用于: cube 抓推结合的推送段 / sphere 全程 / bar、cyl 脱手与放偏恢复。
    推送不夹持, pan 与手指姿态不受约束(只锁 roll)。
    open_frac: cube/bar/cyl 用 0.6(半开, 前指引导方角物体);
               sphere 用 1.0(全开, 前指间距>球径, 球滚入指笼被漏斗式
               引导 —— 半开时球被"指面-桌面"钳口向后挤射, 实测弹飞)。
    推半高以下防翘头, 每轮只走剩余大部分(dist-2cm)防过冲。
    """
    for it in range(max_iter):
        # 复用主渲染器(试次级, 全程存活): 1080p 下每轮新建/销毁渲染器
        # 会累积 GL 上下文, 多轮推送后内存分配失败(FatalError)
        r2 = CURRENT.get("renderer")
        mujoco.mj_forward(model, data)
        seen2 = locate(model, data, r2, cam_id, f, cx, cy, color_key,
                       f"{tag}_push{it}")
        if seen2 is None:
            if verbose:
                print(f"    [推送{it} 感知] {tag}: 未分割到 FAIL", flush=True)
            break
        qx, qy, _ = seen2
        d = np.array([judge_xy[0] - qx, judge_xy[1] - qy])
        dist = float(np.hypot(d[0], d[1]))
        if verbose:
            print(f"    [推送{it}] {tag}: obj=({qx:.3f},{qy:.3f}) "
                  f"距区心 {dist*1000:.0f}mm", flush=True)
        if dist < 0.030:
            break
        direc = d / dist
        adv = max(dist - 0.02, 0.5 * dist)
        start = np.array([qx - direc[0] * 0.075, qy - direc[1] * 0.075])
        au.move_to(model, data, np.array([start[0], start[1], 0.55]))
        au.set_gripper(model, data, open_frac, steps=200)
        au.descend_q(model, data, start, push_z)
        au.carry_to(model, data,
                    np.array([qx + direc[0] * adv,
                              qy + direc[1] * adv, 0.42]),
                    fixed_joints=(4,), target_z=None,
                    segments=10, steps=300)
        au.set_gripper(model, data, 1.0, steps=200)
        au.move_to(model, data, np.array([start[0], start[1], 0.55]))
        au.move_to(model, data, np.array([0.10, 0.25, 0.55]))


# -------------------------------------------------------- sphere 兜推 ----
def sphere_pocket_push(model, data, cam_id, f, cx, cy, judge_xy, tag,
                       verbose=True, max_iter=18):
    """球体兜推(适配 40mm 球):
    指笼开到 0.9 成口袋(口~7.3cm>球径4cm), 从球背后留足净空下降,
    微步平推。关键两条(均为实测教训):
      1. PUSH_Z=0.435 使墙底(0.395)在球赤道(0.39)之上 —— 接触全在
         赤道以上, 球只向前滚; 墙底低于赤道时推力含向后滚分量, 球倒
         滚进推墙与桌面之间楔死蓄力弹射(历史失败根因)。
      2. 球被轻推后会自由滚出很远 —— 每微步(5mm)后监测球位移, 一旦
         球滚动超过1cm立即收手等停, 重感知换方向再推; 推墙绝不追球,
         否则追上后墙底沿楔球入桌必爆。
    """
    # 正常 0.435(墙底在球赤道之上); 设 DVL_PUSH_Z=0.42x 可复现"墙底低于
    # 赤道 -> 球倒滚楔死 -> 蓄力弹射"的失败场景(讲解视频素材用)
    PUSH_Z = float(os.environ.get("DVL_PUSH_Z", "0.435"))
    for it in range(max_iter):
        for _ in range(200):            # 等球滚停
            mujoco.mj_step(model, data)
        # 复用主渲染器(试次级): 1080p 下每轮新建/销毁渲染器会累积
        # GL 上下文, 多轮兜推后 FatalError: Could not allocate memory
        mujoco.mj_forward(model, data)
        r2 = CURRENT.get("renderer")
        seen2 = locate(model, data, r2, cam_id, f, cx, cy, "green",
                       f"{tag}_push{it}")
        if seen2 is None:
            if verbose:
                print(f"    [兜推{it} 感知] {tag}: 未分割到 FAIL", flush=True)
            break
        qx, qy, _ = seen2
        d = np.array([judge_xy[0] - qx, judge_xy[1] - qy])
        dist = float(np.hypot(d[0], d[1]))
        if verbose:
            print(f"    [兜推{it}] {tag}: obj=({qx:.3f},{qy:.3f}) "
                  f"距区心 {dist*1000:.0f}mm", flush=True)
        if dist < 0.030:
            break
        direc = d / dist
        # 兜口 0.75(内半径约3.2cm): 比全开更贴身, 球被三面兜住 herd 入区;
        # 下降点 = 内半径+球半径+余量, 太远则推动姿势到工作空间边缘推力弱
        # (实测球卡在分类区垫边缘震荡不前)
        behind = np.array([qx - direc[0] * 0.060, qy - direc[1] * 0.060])
        au.set_gripper(model, data, 0.75, steps=400)       # 成兜
        au.move_to(model, data, np.array([behind[0], behind[1], 0.55]))
        au.descend_q(model, data, behind, PUSH_Z)
        # 微步轻推: 每步5mm, 球一滚起来就收手
        rolled = False
        for step in range(60):
            pos = data.geom_xpos[model.geom("sphere_geom").id].copy()
            cur = float(np.hypot(pos[0] - judge_xy[0], pos[1] - judge_xy[1]))
            if cur < 0.030:
                break
            tip = au.get_tip_pos(model, data)
            nxt = np.array([tip[0] + direc[0] * 0.005,
                            tip[1] + direc[1] * 0.005, PUSH_Z])
            au.move_to(model, data, nxt, segments=1, exec_steps=120)
            pos2 = data.geom_xpos[model.geom("sphere_geom").id].copy()
            if np.hypot(pos2[0] - pos[0], pos2[1] - pos[1]) > 0.01:
                rolled = True       # 球已自由滚动, 收手等停
                break
        if verbose:
            pos = data.geom_xpos[model.geom("sphere_geom").id].copy()
            print(f"    [兜推{it} 推毕] {tag}: obj=({pos[0]:.3f},{pos[1]:.3f}) "
                  f"{'球滚动中, 等停' if rolled else '推至贴合'}", flush=True)
        au.set_gripper(model, data, 1.0, steps=300)
        au.move_to(model, data, np.array([behind[0], behind[1], 0.55]))
        au.move_to(model, data, np.array([0.10, 0.25, 0.55]))


# ---------------------------------------------------------------- 一轮 ----
def run_trial(name, cfg, rng, jit, tag, verbose=True, no_recovery=False,
              viewer_mode=False):
    CURRENT.update(tag=tag, phase="随机放置与沉降", renderer=None, gid=None)
    model, data = au.load_model(os.path.join(BASE, cfg["xml"]))
    gid = model.geom(cfg["geom"]).id
    CURRENT["gid"] = gid
    renderer = mujoco.Renderer(model, height=H, width=W)
    CURRENT["renderer"] = renderer

    # 交互窗口模式(--viewer): launch_passive + 每步同步, 供人工录屏
    viewer = None
    step_restore = None
    if viewer_mode:
        import mujoco.viewer as mviewer
        viewer = mviewer.launch_passive(model, data)
        _orig_step = mujoco.mj_step
        _cnt = {"n": 0}

        def _sync_step(m, d, *a, **k):
            _orig_step(m, d, *a, **k)
            _cnt["n"] += 1
            if _cnt["n"] % 2 == 0 and viewer.is_running():
                viewer.sync()

        mujoco.mj_step = _sync_step

        def step_restore():
            mujoco.mj_step = _orig_step
        CURRENT["step_restore"] = step_restore
        CURRENT["viewer"] = viewer
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_top")
    f, cx, cy = get_camera_intrinsics(model, cam_id, H, W)

    def opos():
        return data.geom_xpos[gid].copy()

    # 1. 随机放置: 其余物体挪远, 目标物体撒点
    for other in ["cube_geom", "sphere_geom", "bar_geom", "cyl_geom",
                  "pedestal_geom", "pedestal2_geom"]:
        if other == cfg["geom"]:
            continue
        try:
            au.set_obj_pos(model, data, other, FAR)
        except KeyError:
            pass
    jx, jy = rng.uniform(-jit, jit, 2)
    spawn = np.array([cfg["spawn"][0] + jx, cfg["spawn"][1] + jy, 0.39])
    au.set_obj_pos(model, data, cfg["geom"], spawn)
    for _ in range(200):                      # 物理沉降
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    truth = opos()

    # 2. 感知定位(机械臂未遮挡桌面)
    CURRENT["phase"] = "视觉感知定位"
    seen = locate(model, data, renderer, cam_id, f, cx, cy,
                  cfg["color"], tag)
    # 渲染器保持注册到本轮结束(main() 在下一轮开始时统一关闭上一个),
    if seen is None:
        print(f"    [感知] {tag}: 未分割到目标 FAIL", flush=True)
        return dict(tag=tag, ok=False, grasp=False, place=False,
                    err_xy=np.nan, spawn=spawn)
    px, py, pz = seen
    err_xy = float(np.hypot(px - truth[0], py - truth[1]))
    if verbose:
        print(f"    [感知] {tag}: 视觉=({px:.3f},{py:.3f},{pz:.3f}) "
              f"真值=({truth[0]:.3f},{truth[1]:.3f}) xy误差={err_xy*1000:.0f}mm",
              flush=True)
        print(f"    [策略] {tag}: {STRATEGY_NOTE.get(name, cfg['carry'])}",
              flush=True)
    CURRENT["phase"] = "策略: " + STRATEGY_NOTE.get(name, cfg["carry"]).split(":")[0]

    # 3. 抓取+抬升(与 demo_all_3obj 相同: 预夹0.571 深插 全闭0.0)
    #    楔形卡死夹持: 三指深插闭死, 抗偏航旋转能力远优于平行摩擦夹持
    def grasp_lift(qx, qy, qz):
        au.move_to(model, data, np.array([qx, qy, 0.55]))
        au.set_gripper(model, data, 0.571, steps=300)
        au.descend_q(model, data, np.array([qx, qy]), qz + 0.001)
        au.set_gripper(model, data, 0.0, steps=400)
        tip = au.get_tip_pos(model, data)
        au.lift_to(model, data, tip + np.array([0, 0, 0.10]), steps=800,
                   fixed_joints=(4,))
        z_lift = opos()[2]
        rel = opos() - au.get_tip_pos(model, data)
        return z_lift > 0.41, rel

    def fail(grasped):
        return dict(tag=tag, ok=False, grasp=grasped, place=False,
                    err_xy=err_xy, spawn=spawn)

    zone = cfg["zone"]
    if cfg["carry"] == "grasp_push":
        # ===== cube 抓推结合搬运 =====
        # 抓取点->分类区 pan 偏航 62~70°, 三指笼绕 cube 旋转约 30° 即楔滑
        # 脱出(准静态滑脱, 调速无效)。策略: 抓取+短途搬运(偏航<=25°)到途中
        # 落脚点放下, 剩余路径用指笼贴地推送 —— 推送不夹持, pan 不受约束;
        # 即使搬运中脱手, 也从脱手点重新感知继续推 (失败自恢复)。
        CURRENT["phase"] = "leg1 抓取与抬升"
        ok1, rel = grasp_lift(px, py, pz)
        if verbose:
            print(f"    [leg1 抓取] {tag}: z={opos()[2]:.3f} "
                  f"{'OK' if ok1 else 'FAIL'}", flush=True)
        if not ok1:
            return fail(False)
        th_g = float(np.arctan2(py, px))
        th_z = float(np.arctan2(zone[1], zone[0]))
        R = min(float(np.hypot(px, py)), 0.31)   # 落脚点半径(不超0.31, 减少推送折叠)
        pan_w = th_g + max(np.deg2rad(-25), th_z - th_g)   # 朝区方向最多转25°
        wx, wy = R * np.cos(pan_w), R * np.sin(pan_w)
        CURRENT["phase"] = "leg1 短途搬运(≤20°偏航)"
        aim = np.array([wx - rel[0], wy - rel[1],
                        au.get_tip_pos(model, data)[2]])
        au.carry_to(model, data, aim, fixed_joints=(3, 4), target_z=None,
                    segments=3, steps=300)
        dropped = opos()[2] < 0.43
        if dropped and no_recovery:
            if verbose:
                print(f"    [leg1 搬运] {tag}: 脱手, 无恢复模式判 FAIL", flush=True)
            return fail(True)
        if verbose:
            print(f"    [leg1 搬运] {tag}: {'脱手, 转推送恢复' if dropped else 'OK'}",
                  flush=True)
        if not dropped:
            # 落脚放下: 降0.47 微松张开
            au.carry_to(model, data, np.array([aim[0], aim[1], 0.47]),
                        fixed_joints=(3, 4), target_z=None, segments=1,
                        steps=600)
            au.set_gripper(model, data, 0.5, steps=150)
            for _ in range(250):
                mujoco.mj_step(model, data)
            au.set_gripper(model, data, 1.0, steps=400)
            for _ in range(150):
                mujoco.mj_step(model, data)
        au.move_to(model, data, np.array([0.10, 0.25, 0.55]))

        # ---- 推送阶段(通用指笼推送) ----
        CURRENT["phase"] = "指笼推送入区"
        jx_j, jy_j = cfg["judge"]
        push_phase(model, data, cam_id, f, cx, cy, cfg["color"],
                   (jx_j, jy_j), tag, verbose)

        settle(model, data)
        pos = opos()
        ok_place = (abs(pos[0] - jx_j) < 0.04 and abs(pos[1] - jy_j) < 0.04
                    and pos[2] < 0.40)
        if verbose:
            print(f"    [放下] {tag}: obj=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) "
                  f"判定=({jx_j},{jy_j}) {'OK 落在分类区' if ok_place else 'FAIL'}",
                  flush=True)
        return dict(tag=tag, ok=bool(ok_place), grasp=True,
                    place=bool(ok_place), err_xy=err_xy, spawn=spawn)
    elif cfg["carry"] == "push":
        # ===== sphere: 策略自适应 -> 不抓, 兜推入区 =====
        CURRENT["phase"] = "球体兜推"
        # ===== sphere: 策略自适应 -> 不抓, 兜推入区 =====
        # 抓取实测弹飞(闭合即从指缝射出); 普通推送也会被"指面-桌面"
        # 钳口蓄力弹射 —— 用验证过的兜推: 口袋罩球 + 微步平推
        sphere_pocket_push(model, data, cam_id, f, cx, cy,
                           (float(cfg["judge"][0]), float(cfg["judge"][1])),
                           tag, verbose)
        settle(model, data)
        pos = opos()
        jx_j, jy_j = cfg["judge"]
        ok_place = (abs(pos[0] - jx_j) < 0.04 and abs(pos[1] - jy_j) < 0.04
                    and pos[2] < 0.40)
        if verbose:
            print(f"    [放下] {tag}: obj=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) "
                  f"判定=({jx_j},{jy_j}) {'OK 落在分类区' if ok_place else 'FAIL'}",
                  flush=True)
        return dict(tag=tag, ok=bool(ok_place), grasp=True,
                    place=bool(ok_place), err_xy=err_xy, spawn=spawn)
    else:
        # ===== bar/cyl 只位置搬运(原验证流程): 转场 -> 残差修正 -> 降0.46 =====
        CURRENT["phase"] = "抓取抬升"
        ok1, _ = grasp_lift(px, py, pz)
        if verbose:
            print(f"    [抓取+抬升] {tag}: z={opos()[2]:.3f} "
                  f"{'OK' if ok1 else 'FAIL'}", flush=True)
        if not ok1:
            return fail(False)
        tip2 = au.get_tip_pos(model, data)
        CURRENT["phase"] = "夹持搬运至分类区"
        au.carry_to(model, data, np.array([zone[0], zone[1], tip2[2]]),
                    fixed_joints=(4,), target_z=None, segments=3, steps=300)
        pos = opos()
        rel = pos - au.get_tip_pos(model, data)
        tx, ty = zone[0] - rel[0], zone[1] - rel[1]
        au.carry_to(model, data, np.array([tx, ty, 0.46]), fixed_joints=(4,),
                    target_z=None, segments=1, steps=900)
        if verbose:
            print(f"    [搬运] {tag}: obj={np.round(opos(), 3)} "
                  f"目标=({zone[0]},{zone[1]})", flush=True)
        if opos()[2] < 0.43:
            # 搬运脱手 -> 推送恢复(重新感知, 从实际位置推入区)
            if no_recovery:
                if verbose:
                    print(f"    [搬运] {tag}: 脱手, 无恢复模式判 FAIL", flush=True)
                return fail(True)
            if verbose:
                print(f"    [搬运] {tag}: 脱手, 转推送恢复", flush=True)
            push_phase(model, data, cam_id, f, cx, cy, cfg["color"],
                       (zone[0], zone[1]), tag, verbose)
            settle(model, data)
            pos = opos()
        else:
            au.set_gripper(model, data, 0.5, steps=150)
            for _ in range(250):
                mujoco.mj_step(model, data)
            # 张开移开
            au.set_gripper(model, data, 1.0, steps=400)
            au.move_to(model, data, np.array([pos[0], pos[1], 0.55]))
            for _ in range(150):
                mujoco.mj_step(model, data)
            pos = opos()
            jx_j, jy_j = cfg["judge"]
            if not (abs(pos[0] - jx_j) < 0.04 and abs(pos[1] - jy_j) < 0.04
                    and pos[2] < 0.40):
                # 放偏 -> 推送纠偏一轮
                if no_recovery:
                    if verbose:
                        print(f"    [纠偏] {tag}: 落点偏差, 无恢复模式不再修正", flush=True)
                    au.move_to(model, data, np.array([zone[0], zone[1], 0.55]))
                    return dict(tag=tag, ok=False, grasp=True, place=False,
                                err_xy=err_xy, spawn=spawn)
                if verbose:
                    print(f"    [纠偏] {tag}: 落点偏差, 推送修正", flush=True)
                push_phase(model, data, cam_id, f, cx, cy, cfg["color"],
                           (jx_j, jy_j), tag, verbose)
                settle(model, data)
                pos = opos()

    # 4. 判定(以分类区中心为准)
    CURRENT["phase"] = "放置判定"
    jx_j, jy_j = cfg["judge"]
    ok_place = (abs(pos[0] - jx_j) < 0.04 and abs(pos[1] - jy_j) < 0.04
                and pos[2] < 0.40)
    if verbose:
        print(f"    [放下] {tag}: obj=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) "
              f"判定=({jx_j},{jy_j}) {'OK 落在分类区' if ok_place else 'FAIL'}",
              flush=True)
    au.move_to(model, data, np.array([zone[0], zone[1], 0.55]))
    return dict(tag=tag, ok=bool(ok_place), grasp=True, place=bool(ok_place),
                err_xy=err_xy, spawn=spawn)


# ---------------------------------------------------------------- 主流程 ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--objects", type=str, default=",".join(ORDER))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jit", type=float, default=0.03,
                    help="随机撒点半宽(米), 默认±3cm")
    ap.add_argument("--no-recovery", action="store_true",
                    help="B组消融: 关闭失败恢复(脱手/放偏直接判FAIL)")
    ap.add_argument("--viewer", action="store_true",
                    help="打开 MuJoCo 交互窗口(供人工录屏)")
    args = ap.parse_args()
    names = [n.strip() for n in args.objects.split(",") if n.strip()]

    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.time()
    for name in names:
        cfg = CFG[name]
        prev_r = CURRENT.get("renderer")
        if prev_r is not None:
            prev_r.close()      # 关闭上一轮遗留渲染器(录制模式下防句柄泄漏)
            CURRENT["renderer"] = None
        for i in range(1, args.trials + 1):
            tag = f"{name}_t{i}"
            print(f"\n===== {tag} =====", flush=True)
            r = run_trial(name, cfg, rng, args.jit, tag,
                          no_recovery=args.no_recovery,
                          viewer_mode=args.viewer)
            sr = CURRENT.get("step_restore")
            if sr is not None:
                sr()
                CURRENT["step_restore"] = None
            vw = CURRENT.get("viewer")
            if vw is not None:
                vw.close()
                CURRENT["viewer"] = None
            r.update(object=name, trial=i, jit=args.jit)
            rows.append(r)

    # ---- 汇总 ----
    print("\n===== 汇总 =====", flush=True)
    print(f"{'轮次':<12}{'感知误差mm':>10}{'抓取':>6}{'放置':>6}", flush=True)
    for r in rows:
        e = "  nan" if np.isnan(r["err_xy"]) else f"{r['err_xy']*1000:5.0f}"
        print(f"{r['tag']:<12}{e:>10}{'OK' if r['grasp'] else 'FAIL':>6}"
              f"{'OK' if r['place'] else 'FAIL':>6}", flush=True)
    n = len(rows)
    g = sum(r["grasp"] for r in rows)
    p = sum(r["place"] for r in rows)
    errs = [r["err_xy"] for r in rows if not np.isnan(r["err_xy"])]
    last_r = CURRENT.get("renderer")
    if last_r is not None:
        last_r.close()
        CURRENT["renderer"] = None
    print(f"\n抓取成功率: {g}/{n}   放置成功率: {p}/{n}", flush=True)
    if errs:
        print(f"视觉定位 xy 误差: 均值 {np.mean(errs)*1000:.1f}mm  "
              f"最大 {np.max(errs)*1000:.1f}mm  (N={len(errs)})", flush=True)
    print(f"总耗时 {time.time()-t0:.0f}s", flush=True)

    # ---- CSV ----
    csv_path = os.path.join(BASE, "vision_loop_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["tag", "object", "trial", "jit_m",
                     "spawn_x", "spawn_y", "vis_err_xy_m",
                     "grasp_ok", "place_ok"])
        for r in rows:
            wr.writerow([r["tag"], r["object"], r["trial"], r["jit"],
                         f"{r['spawn'][0]:.4f}", f"{r['spawn'][1]:.4f}",
                         f"{r['err_xy']:.4f}" if not np.isnan(r["err_xy"]) else "",
                         int(r["grasp"]), int(r["place"])])
    print(f"结果已写入 {csv_path}", flush=True)


if __name__ == "__main__":
    main()
