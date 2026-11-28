# -*- coding: utf-8 -*-
"""
W1 感知骨架：离屏渲染 + HSV 颜色分割 + 3D 定位
================================================
运行:  python perceive.py
依赖:  mujoco, numpy, opencv-python  (你机器上已装)

做什么:
  1. 从固定相机渲染 RGB + 深度图
  2. 按颜色把 3 类物体分割出来（颜色即类别）
  3. 由深度反投影出每个物体的 3D 位置
  4. 与 MuJoCo 里的"真值位置"对比, 验证视觉结果

TODO 留给你的学习任务（W1 结束前要能回答）:
  - 为什么分割用的是 HSV 而不是 RGB?
  - 相机内参 f 是怎么从 fovy 推出来的?
  - mujoco 的 depth 是"到相机的距离"还是"z 深度"? 怎么验证?
  - 若两个物体同色, 现有代码会怎么错? 怎么改?
"""
import os
import numpy as np
import mujoco
import cv2

XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dexterous_env.xml")

H, W = 480, 640  # 渲染分辨率


def get_camera_intrinsics(model, cam_id, H, W):
    """由 fovy 与图像尺寸推针孔内参: fx = fy = (H/2) / tan(fovy/2)"""
    fovy_deg = model.cam_fovy[cam_id]
    f = (H / 2.0) / np.tan(np.deg2rad(fovy_deg) / 2.0)
    return f, W / 2.0, H / 2.0


def depth_to_world(depth, f, cx, cy, cam_xpos, cam_xmat):
    """深度图 -> 世界坐标

    相机坐标系约定（MuJoCo 相机）：x 向右, y 向上, 观察方向沿相机 -z。
    图像坐标: u 向右(v 行向下)。因此:
        x_cam =  (u - cx) / f * d
        y_cam = -(v - cy) / f * d     # 图像 v 向下 = 相机 y 向下, 取负
        z_cam = -d                    # d 是沿观察方向的距离, 物体在相机 -z 前方
    世界坐标 = cam_xpos + cam_xmat @ 相机系向量
    """
    dh, dw = depth.shape[:2]          # 自适应实际渲染分辨率(录制 1080p 时跟随)
    u, v = np.meshgrid(np.arange(dw), np.arange(dh))
    d = depth.copy()
    x = (u - cx) / f * d
    y = -(v - cy) / f * d
    cam_pts = np.stack([x, y, -d], axis=-1)           # HxWx3 相机坐标系
    return cam_xpos + cam_pts @ cam_xmat.T           # 行向量右乘 R.T == 列向量左乘 R


def segment_color(bgr, lower, upper):
    """HSV 阈值分割, 返回每个连通域的中心像素 (u, v)"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)
    # 开运算去噪; 面积阈值过滤小噪点
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centers = []
    for c in cnts:
        if cv2.contourArea(c) < 30:                        # TODO: 面积阈值要调吗?
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        u, v = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        centers.append((u, v, c))
    return mask, centers


def main():
    model = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_top")
    f, cx, cy = get_camera_intrinsics(model, cam_id, H, W)

    renderer = mujoco.Renderer(model, height=H, width=W)
    # mujoco 3.12: 先用 update_scene 选相机, 再用 render() 出图
    renderer.update_scene(data, "cam_top")
    rgb = renderer.render()                                   # HxWx3
    renderer.enable_depth_rendering()
    renderer.update_scene(data, "cam_top")
    depth = renderer.render()                                 # HxW (米)
    renderer.disable_depth_rendering()

    if rgb.dtype != np.uint8:
        bgr = cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    else:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite("render_rgb.png", bgr)

    cam_xpos = data.cam_xpos[cam_id]
    cam_xmat = data.cam_xmat[cam_id].reshape(3, 3)
    world = depth_to_world(depth, f, cx, cy, cam_xpos, cam_xmat)

    # 每类的 HSV 范围: 先跑一次, 若分割不到就把 render_rgb.png 里对应色值查出来微调
    HSV_RANGES = {
        "cube":     (np.array([0, 100, 60]),   np.array([10, 255, 255])),
        "sphere":   (np.array([40, 80, 60]),   np.array([85, 255, 255])),
        "cylinder": (np.array([100, 100, 60]), np.array([130, 255, 255])),
    }

    print(f"{'类别':<9}{'像素中心':<12}{'视觉3D位置':<24}{'真值位置':<24}")
    for cls, (lower, upper) in HSV_RANGES.items():
        mask, centers = segment_color(bgr, lower, upper)
        for u, v, c in centers:
            d = depth[v, u]
            if d <= 0 or np.isnan(d):
                continue
            x, y, z = world[v, u]
            gt = data.body("obj_" + cls).xpos                 # 真值, 用于校验
            print(f"{cls:<9}({u:3d},{v:3d})   ({x:6.3f},{y:6.3f},{z:6.3f})   ({gt[0]:.3f},{gt[1]:.3f},{gt[2]:.3f})")
            cv2.drawContours(bgr, [c], -1, (0, 255, 0), 2)
            cv2.circle(bgr, (u, v), 6, (0, 255, 255), -1)

    cv2.imwrite("render_seg.png", bgr)
    print("\n已保存 render_rgb.png(原始画面) / render_seg.png(标注画面)")


if __name__ == "__main__":
    main()
