# -*- coding: utf-8 -*-
"""
最终版: 三种形状物体依次 抓取 -> 搬运 -> 分类放置 (3/3)
  cube(红 40x40x40)   -> 红区(0.25,-0.15)  竖直约束搬运
  bar(绿 60x40x40条)  -> 绿区(0.35, 0.00)  只位置搬运(长轴防滑)
  cylinder(蓝 r18x40) -> 蓝区(0.45, 0.15)  只位置搬运
各物体独立干净场景(防奇异区连跑发散), 视频分段拼接
运行: D:/develop/Python/python.exe demo_all_3obj.py
"""
import numpy as np
import mujoco
import arm_utils as au

# 每物体: (场景XML, 抓取位, 搬运目标, 判定中心, 搬运方式)
CFG = {
    "cube_geom": dict(xml="dexterous_env.xml", grasp=np.array([0.28, 0.18, 0.39]),
                      zone=np.array([0.25, -0.15, 0.37]), judge=np.array([0.32, -0.25]),
                      carry="vertical"),
    "bar_geom":  dict(xml="dexterous_env_bar.xml", grasp=np.array([0.28, 0.18, 0.39]),
                      zone=np.array([0.35, 0.00, 0.37]), judge=np.array([0.35, 0.00]),
                      carry="position"),
    "cyl_geom":  dict(xml="dexterous_env.xml", grasp=np.array([0.28, 0.18, 0.39]),
                      zone=np.array([0.45, 0.15, 0.37]), judge=np.array([0.45, 0.15]),
                      carry="position"),
}
ORDER = ["cube_geom", "bar_geom", "cyl_geom"]
FAR = np.array([0.60, 0.40, 0.39])


def classify_one(model, data, name, cfg):
    gid = model.geom(name).id

    def opos():
        return data.geom_xpos[gid].copy()

    # ---------- 1. 抓取(三物体同参数: 预夹0.571 微降0.02 全闭0.0) ----------
    o = opos()
    au.move_to(model, data, np.array([o[0], o[1], 0.55]))
    o = opos()
    au.move_to(model, data, np.array([o[0], o[1], 0.55]))
    au.set_gripper(model, data, 0.571, steps=300)
    o = opos()
    au.descend_q(model, data, np.array([o[0], o[1]]), o[2] + 0.02)
    au.set_gripper(model, data, 0.0, steps=400)
    tip = au.get_tip_pos(model, data)
    au.lift_to(model, data, tip + np.array([0, 0, 0.10]), steps=800,
               fixed_joints=(4,))
    z_lift = opos()[2]
    ok = z_lift > 0.41
    print(f"    [抓取+抬升] {name}: z={z_lift:.3f} {'OK' if ok else 'FAIL'}",
          flush=True)
    if not ok:
        return False

    # ---------- 2. 搬运 ----------
    zone = cfg["zone"]
    if cfg["carry"] == "vertical":
        # cube: 竖直约束搬运 + 两次修正 + 垂直降0.46 微松落
        tip = au.get_tip_pos(model, data)
        au.carry_to(model, data, np.array([zone[0], zone[1], tip[2]]),
                    fixed_joints=(4,), target_z=(0, 0, -1), steps=500)
        pos = opos()
        rel = pos - au.get_tip_pos(model, data)
        tx, ty = zone[0] - rel[0], zone[1] - rel[1]
        z_now = au.get_tip_pos(model, data)[2]
        au.carry_to(model, data, np.array([tx, ty, z_now]), fixed_joints=(4,),
                    target_z=(0, 0, -1), segments=4, steps=400)
        au.carry_to(model, data, np.array([tx, ty, 0.46]), fixed_joints=(4,),
                    target_z=None, segments=1, steps=900)
    else:
        # bar/cyl: 只位置搬运(环抱跟随, 残差0.009) + 垂直降0.46 微松落
        tip2 = au.get_tip_pos(model, data)
        au.carry_to(model, data, np.array([zone[0], zone[1], tip2[2]]),
                    fixed_joints=(4,), target_z=None, segments=3, steps=300)
        pos = opos()
        rel = pos - au.get_tip_pos(model, data)
        tx, ty = zone[0] - rel[0], zone[1] - rel[1]
        au.carry_to(model, data, np.array([tx, ty, 0.46]), fixed_joints=(4,),
                    target_z=None, segments=1, steps=900)
    print(f"    [搬运] {name}: obj={np.round(opos(), 3)} "
          f"目标=({zone[0]},{zone[1]})", flush=True)
    au.set_gripper(model, data, 0.5, steps=150)
    for _ in range(250):
        mujoco.mj_step(model, data)

    # ---------- 3. 张开移开 ----------
    au.set_gripper(model, data, 1.0, steps=400)
    au.move_to(model, data, np.array([pos[0], pos[1], 0.55]))
    for _ in range(150):
        mujoco.mj_step(model, data)

    # ---------- 4. 判定 ----------
    pos = opos()
    judge = cfg["judge"]
    ok = (abs(pos[0] - judge[0]) < 0.04 and abs(pos[1] - judge[1]) < 0.04
          and pos[2] < 0.40)
    print(f"    [放下] {name}: obj={np.round(pos, 3)} "
          f"判定=({judge[0]},{judge[1]}) "
          f"{'OK 落在分类区' if ok else 'FAIL'}", flush=True)

    # ---------- 5. 归位 ----------
    au.move_to(model, data, np.array([zone[0], zone[1], 0.55]))
    return ok


results = {}
for name in ORDER:
    cfg = CFG[name]
    model, data = au.load_model(cfg["xml"])
    # 其余物体挪远防重叠弹飞(bar XML无sphere; 标准XML无bar)
    for other in ["cube_geom", "sphere_geom", "bar_geom", "cyl_geom",
                  "pedestal_geom", "pedestal2_geom"]:
        if other == name:
            continue
        try:
            au.set_obj_pos(model, data, other, FAR)
        except KeyError:
            pass
    au.set_obj_pos(model, data, name, cfg["grasp"])
    au.set_gripper(model, data, 1.0, steps=300)
    print(f"\n===== 处理 {name} (独立场景) =====", flush=True)
    results[name] = classify_one(model, data, name, cfg)

print("\n===== 汇总 =====")
for name in ORDER:
    print(f"  {name}: {'OK' if results[name] else 'FAIL'}")
print(f"  成功率: {sum(results.values())}/{len(ORDER)}", flush=True)
