# -*- coding: utf-8 -*-
"""
arm_utils.py: 机械臂运动工具 —— FK + 数值IK(DLS) + 移动到点 + 夹爪控制
================================================
运行:  (被其他脚本 import, 不直接运行)
依赖:  mujoco, numpy

设计要点:
  - 全 position 控制: 给 data.ctrl 设目标关节角, mujoco 内部 PD 跟踪
  - 数值 IK 用阻尼最小二乘 (DLS): dq = J^T (J J^T + lambda^2 I)^-1 err
    相比解析 IK: 通用、无多解分支、好写进报告
  - 关节索引动态查: 物体有 3 个 freejoint 占 qpos 前 21 维, 不硬编码下标
"""
import numpy as np
import mujoco


def load_model(xml_path):
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def joint_qaddr(model, name):
    """按关节名取它在 qpos 里的起始下标 (避免硬编码)"""
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    assert jid >= 0, f"关节不存在: {name}"
    return model.jnt_qposadr[jid]


# 机械臂 5 个旋转关节 (wrist_roll 只影响姿态不影响位置, 但一并纳入)
ARM_JOINTS = ["j_pan", "j_shoulder", "j_elbow", "j_wrist_pitch", "j_wrist_roll"]


def arm_qaddr(model):
    """返回 5 个机械臂关节在 qpos 的下标数组 (IK 用)"""
    return np.array([joint_qaddr(model, n) for n in ARM_JOINTS])


def act_addr(model, joint_name):
    """关节名 -> 执行器在 ctrl 数组的下标

    注意: data.ctrl 的下标是"执行器编号", 和 qpos 下标不是一回事!
    (本 XML 有 3 个 freejoint 占 qpos 前 21 位, ctrl 却只有 7 个执行器)
    """
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    for a in range(model.nu):
        if model.actuator_trnid[a][0] == jid:
            return a
    raise ValueError(f"找不到关节 {joint_name} 对应的执行器")


def arm_ctrl_addr(model):
    """5 个机械臂执行器在 ctrl 数组的下标 (写控制量用)"""
    return np.array([act_addr(model, n) for n in ARM_JOINTS])


def free_jnt_qposadr(model, name):
    """返回 geom 名对应 body 的 freejoint 的 qpos adr (找不到抛错)"""
    bid = model.geom(name).bodyid
    j0 = int(model.body_jntadr[bid].item())
    for j in range(j0, j0 + int(model.body_jntnum[bid].item())):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            return int(model.jnt_qposadr[j])
    raise ValueError(f"{name} 没有 freejoint")


def set_obj_pos(model, data, name, pos):
    """把 freejoint 物体(geom名)放到世界 pos(含四元数复位)。

    用于独立场景: 每场景把当前物体搬到已验证的抓取位(0.28,0.18,0.39),
    其余物体挪远防重叠(freejoint 物体初始重叠会互相挤压弹飞)。
    """
    bid = model.geom(name).bodyid
    j0 = int(model.body_jntadr[bid].item())
    for j in range(j0, j0 + int(model.body_jntnum[bid].item())):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            adr = model.jnt_qposadr[j]
            data.qpos[adr:adr + 3] = pos
            data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
            data.qvel[adr:adr + 6] = 0.0
            mujoco.mj_forward(model, data)
            return
    raise ValueError(f"{name} 没有 freejoint")


def get_tip_pos(model, data):
    """夹爪抓取中心的当前世界坐标 (tip site)"""
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    return data.site_xpos[sid].copy()


def get_tip_pose(model, data):
    """当前 tip 位置 + 抓取轴 (site 局部 z 在世界系的方向)

    抓取轴 = 手指朝向, 竖直机械臂时 = (0,0,1) 向上;
    抓取/下降时希望 = (0,0,-1) 竖直向下。
    """
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    return data.site_xpos[sid].copy(), data.site_xmat[sid].reshape(3, 3)[:, 2].copy()


def forward_pose(model, data, q, arm_idx):
    """把关节角 q 写进状态, 返回 (tip 位置, 抓取轴); 算完恢复 qpos 不污染物理态"""
    saved = data.qpos[arm_idx].copy()
    data.qpos[arm_idx] = q
    mujoco.mj_forward(model, data)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    pos = data.site_xpos[sid].copy()
    z_axis = data.site_xmat[sid].reshape(3, 3)[:, 2].copy()
    data.qpos[arm_idx] = saved
    mujoco.mj_forward(model, data)
    return pos, z_axis


def numeric_jac6(model, data, q, arm_idx, eps=1e-6):
    """6D 数值雅可比: 前 3 行位置, 后 3 行抓取轴旋转 (6 x 5)"""
    f0, z0 = forward_pose(model, data, q, arm_idx)
    J = np.zeros((6, len(arm_idx)))
    for i in range(len(arm_idx)):
        qp = q.copy()
        qp[i] += eps
        fp, zp = forward_pose(model, data, qp, arm_idx)
        J[:3, i] = (fp - f0) / eps
        J[3:, i] = (zp - z0) / eps
    return J


def forward_kin(model, data, q, arm_idx):
    """把机械臂关节角 q 写进状态并刷新, 返回 tip 位置

    关键: 算完必须恢复原 qpos —— IK 只是"纸上算位置",
    不能污染物理仿真的真实状态, 否则 mj_step 从被瞬移的
    关节角积分, 会把物体撞飞 (QACC 爆炸)。
    """
    saved = data.qpos[arm_idx].copy()
    data.qpos[arm_idx] = q
    mujoco.mj_forward(model, data)
    tip = get_tip_pos(model, data)
    data.qpos[arm_idx] = saved
    mujoco.mj_forward(model, data)   # 派生量回到真实状态
    return tip


def numeric_jac(model, data, q, arm_idx, eps=1e-6):
    """有限差分法求 tip 位置对关节角的雅可比 J (3 x n)"""
    J = np.zeros((3, len(arm_idx)))
    f0 = forward_kin(model, data, q, arm_idx)
    for i in range(len(arm_idx)):
        qp = q.copy()
        qp[i] += eps
        fp = forward_kin(model, data, qp, arm_idx)
        J[:, i] = (fp - f0) / eps
    return J


def ik_solve(model, data, target, target_z=None, q0=None, lmbda=0.12, tol=2e-3,
             max_iter=600, fixed_joints=(4,)):
    """阻尼最小二乘数值 IK: 求关节角使 tip 到达 target (可带姿态约束)

    target_z: 期望抓取轴方向 (site z 轴)。None = 只约束位置 (3D);
              给 (0,0,-1) 强制手指竖直向下 (抓取/下降用, 防止手腕乱转斜切物体)。
    fixed_joints: 固定不参与优化的关节下标。默认固定 wrist_roll(下标4):
                  手指 slide 轴在 wrist_roll 局部系沿 y, wrist_roll≠0 时 slide 轴
                  被旋转偏离全局 y -> 手指滑动时 z 漂移插桌面/物体 (实测右指 z 偏 21mm)。
                  固定 wrist_roll=0 后 slide 轴恒沿全局 y, 夹持几何成立。
    返回: (q, 最终位置误差)
    """
    arm_idx = arm_qaddr(model)
    q = (q0 if q0 is not None else data.qpos[arm_idx].copy())
    mask = np.ones(len(arm_idx), bool)
    mask[list(fixed_joints)] = False
    # 关节限位约束 (和 XML jnt_range 一致)
    rng = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS])

    for _ in range(max_iter):
        p, z = forward_pose(model, data, q, arm_idx)
        err_pos = target - p
        if target_z is None:
            err = err_pos
        else:
            err_rot = np.cross(z, target_z)          # 旋转向量误差 (rank 2)
            err = np.concatenate([err_pos, err_rot])
        if np.linalg.norm(err_pos) < tol:
            break
        J = numeric_jac6(model, data, q, arm_idx)
        if target_z is None:
            J = J[:3]
        J = J[:, mask]                               # 去掉固定列
        # DLS: dq = J^T (J J^T + l^2 I)^-1 err
        dq = J.T @ np.linalg.solve(J @ J.T + lmbda ** 2 * np.eye(J.shape[0]), err)
        dq_full = np.zeros(len(arm_idx))
        dq_full[mask] = dq
        q = q + dq_full
        q = np.clip(q, rng[:, 0] + 1e-3, rng[:, 1] - 1e-3)   # 防顶限位
    p, _ = forward_pose(model, data, q, arm_idx)
    return q, np.linalg.norm(target - p)


def descend_q(model, data, target_xy, target_z, steps=200):
    """直接写 qpos 的垂直下降: 每帧 qpos = IK解(目标x/y固定+z渐变) 直接设置,
    无 position 控制滞后(q空间插值漂移), tip 轨迹强制精确直线。
    用于 sphere 微降(平行手指夹球对位置极敏感, move_to/carry_to 漂0.05夹空,
    descend(ctrl追)滞后漂; 直接设qpos每帧精确到位)。
    每帧 z 变化小(qpos连续), 不产生碰撞速度。
    """
    qpos_idx = arm_qaddr(model)
    act_idx = arm_ctrl_addr(model)
    start = get_tip_pos(model, data)
    for i in range(steps):
        frac = i / steps
        z = start[2] + (target_z - start[2]) * frac
        q, _ = ik_solve(model, data,
                        np.array([target_xy[0], target_xy[1], z]),
                        q0=data.qpos[qpos_idx].copy(), fixed_joints=())
        data.qpos[qpos_idx] = q
        data.qvel[qpos_idx] = 0.0
        data.ctrl[act_idx] = q
        data.qfrc_applied[qpos_idx] = -data.qfrc_bias[qpos_idx]
        mujoco.mj_forward(model, data)
        mujoco.mj_step(model, data)
    return get_tip_pos(model, data)


def descend_to(model, data, target_xy, target_z, settle=10, dz=0.002,
                max_rounds=600):
    """垂直下降到位: 每轮重解IK(目标 x/y=target_xy 固定, z 逐轮降 dz),
    执行 settle 步让 tip 追上再继续 -> tip 轨迹强制直线垂直, 不漂移。

    move_to/carry_to 的 ctrl 是 q 空间插值, tip 沿 q 轨迹非直线,
    sphere 位置实测水平漂 0.08 碰/推物体; 本函数每轮锁定 x/y 重解 + 追到位,
    手指从物体正上方垂直降, 到位后闭合才接触物体。
    """
    qpos_idx = arm_qaddr(model)
    act_idx = arm_ctrl_addr(model)
    z_now = get_tip_pos(model, data)[2]
    n = 0
    while z_now > target_z and n < max_rounds:
        q, _ = ik_solve(model, data,
                        np.array([target_xy[0], target_xy[1], z_now]),
                        q0=data.qpos[qpos_idx].copy(), fixed_joints=())
        data.ctrl[act_idx] = q
        data.qfrc_applied[qpos_idx] = -data.qfrc_bias[qpos_idx]
        for _ in range(settle):
            mujoco.mj_step(model, data)
        z_now = get_tip_pos(model, data)[2] - dz
        n += 1
    return get_tip_pos(model, data)


def descend(model, data, target_z, steps=300):
    """垂直下降: 逐帧保持 tip x/y + 重解 IK, z 渐变到 target_z。

    move_to/carry_to 的 ctrl 是"q 空间插值" -> tip 沿 q 轨迹走, 非直线;
    在部分工作空间(实测 sphere 位置)垂直降会水平漂 0.08 碰/推物体。
    本函数每帧固定 tip x/y 重解 IK, tip 轨迹强制直线垂直, 不漂。
    """
    qpos_idx = arm_qaddr(model)
    act_idx = arm_ctrl_addr(model)
    start = get_tip_pos(model, data)
    for i in range(steps):
        frac = i / steps
        z = start[2] + (target_z - start[2]) * frac
        q, _ = ik_solve(model, data, np.array([start[0], start[1], z]),
                        q0=data.qpos[qpos_idx].copy(), fixed_joints=())
        data.ctrl[act_idx] = q
        data.qfrc_applied[qpos_idx] = -data.qfrc_bias[qpos_idx]
        mujoco.mj_step(model, data)
    return get_tip_pos(model, data)


def move_to(model, data, target, segments=4, rounds=5, exec_steps=200, tol=1.5e-3,
            target_z=None, bias_axis='all'):
    """稳态伺服式直线运动 (笛卡尔分段)

    为什么"稳态伺服": position 控制 + 重力前馈后 qpos 仍需 ~500 步才接近 ctrl
    (前馈含速度项, 收敛缓慢, 实测 2s 后 tip 仍差 6mm)。每轮:
      解 IK -> 连续执行 exec_steps 步(等稳态) -> 实测 tip 误差 -> 反向预偏置 IK 目标
    -> 重解, 残差按 0.5 阻尼迭代, 2-3 轮到位 mm 级。
    target_z: 传给 IK 的姿态约束 (0,0,-1)=手指竖直向下。抓取/搬运必须传,
              否则 IK 只解位置, wrist_pitch 变化使手指倾斜, 夹持面与物体错开脱出。
    bias_axis: 'all'=全向残差预偏置(默认, 无接触运动用);
               'z'=只预偏置抬升轴(夹持抬升必须用: 接触力导致 tip 水平漂移是
               瞬态误差, 全向预偏置会把它当成系统误差累积 -> 目标越推越偏 ->
               物体脱手; 只修正 z 保证抬升到位, 水平方向不累积漂移);
               None=不预偏置(抬升精度要求低时)。
    返回: (到达误差, 是否到位)
    """
    qpos_idx = arm_qaddr(model)      # IK 用的 qpos 下标
    act_idx = arm_ctrl_addr(model)   # 写控制量的 ctrl 下标
    start = get_tip_pos(model, data)
    for k in range(1, segments + 1):
        tk = start + (target - start) * (k / segments)   # 直线上的中间点
        for _ in range(rounds):
            q, _ = ik_solve(model, data, tk, target_z=target_z,
                            q0=data.qpos[qpos_idx].copy())
            data.ctrl[act_idx] = q
            for _ in range(exec_steps):
                data.qfrc_applied[qpos_idx] = -data.qfrc_bias[qpos_idx]   # 重力前馈
                mujoco.mj_step(model, data)
            tip_now = get_tip_pos(model, data)
            if np.linalg.norm(tip_now - tk) < tol:
                break
            if bias_axis == 'all':
                tk = tk + 0.5 * (tk - tip_now)   # 全向残差预偏置 (阻尼 0.5)
            elif bias_axis == 'z':
                tk[2] += 0.5 * (tk[2] - tip_now[2])
    # 尾部收敛到最终目标
    for _ in range(rounds):
        q, _ = ik_solve(model, data, target, target_z=target_z,
                        q0=data.qpos[qpos_idx].copy())
        data.ctrl[act_idx] = q
        for _ in range(exec_steps):
            data.qfrc_applied[qpos_idx] = -data.qfrc_bias[qpos_idx]
            mujoco.mj_step(model, data)
        if np.linalg.norm(get_tip_pos(model, data) - target) < tol:
            break
        if bias_axis == 'all':
            target = target + 0.5 * (target - get_tip_pos(model, data))
        elif bias_axis == 'z':
            target[2] += 0.5 * (target[2] - get_tip_pos(model, data)[2])
    mujoco.mj_forward(model, data)
    err_final = np.linalg.norm(get_tip_pos(model, data) - target)
    return err_final, err_final < 3e-3


def lift_to(model, data, target, steps=600, fixed_joints=(4,)):
    """夹持抬升专用: 单次 IK + 固定 ctrl 连续执行

    move_to 的分段+多轮重解在夹持状态下会反复切换 ctrl, 接触状态跳变
    导致物体脱手(实测: 同一抬升 move_to 掉、单次执行 cube 升 65mm 稳)。
    本函数一次 IK 解目标 -> ctrl 固定 -> 连续执行 steps 步(重力前馈),
    水平漂移仅 ~2mm, 物体被夹着走。
    fixed_joints: 传给 IK 固定不动的关节下标(默认固定 wrist_roll)。
    """
    qpos_idx = arm_qaddr(model)
    act_idx = arm_ctrl_addr(model)
    q, _ = ik_solve(model, data, target, q0=data.qpos[qpos_idx].copy(),
                    fixed_joints=fixed_joints)
    data.ctrl[act_idx] = q
    for _ in range(steps):
        data.qfrc_applied[qpos_idx] = -data.qfrc_bias[qpos_idx]
        mujoco.mj_step(model, data)
    return get_tip_pos(model, data)


def carry_to(model, data, target, segments=10, steps=200, ramp=100,
             fixed_joints=(4,), target_z=(0, 0, -1)):
    """夹持移动专用: 沿直线分段, 每段 IK 一次 + ctrl 平滑伺服执行

    与 lift_to 同原理(避免 move_to 分段内多轮重解导致接触跳变脱手)。
    关键1: fixed_joints 默认固定 wrist_roll: 自由 roll 会转走夹持面
    (手指 y 面与物体 y 面错开 -> cube 从斜缝滑出)。固定 roll 后夹持面
    恒平行物体侧面, 物体不掉。
    target_z: 默认 (0,0,-1) 强制手指竖直(搬运用: 物体被竖直面夹着最稳)。
    放下段传 target_z=None (只位置 3 约束): 4 DOF 解 3 超定, 位置精确
    到位; 竖直约束会让目标位姿在手臂边缘不可达(实测残差 0.099,
    tip 偏 7cm, 落点偏)。
    关键2: ctrl 平滑伺服(前 ramp 步线性过渡): position 控制 ctrl 一步到位
    速度冲击巨大, 会把 cube 打飞(实测 cube 飞到 z=-8412); 平滑过渡
    让手指运动速度可控, 不会翻腕甩飞物体。
    """
    qpos_idx = arm_qaddr(model)
    act_idx = arm_ctrl_addr(model)
    start = get_tip_pos(model, data)
    for k in range(1, segments + 1):
        tk = start + (target - start) * (k / segments)
        q, _ = ik_solve(model, data, tk, target_z=target_z,
                        q0=data.qpos[qpos_idx].copy(), fixed_joints=fixed_joints)
        qcur = data.qpos[qpos_idx].copy()
        for i in range(steps):
            frac = min(1.0, (i + 1) / ramp)
            data.ctrl[act_idx] = qcur + (q - qcur) * frac
            data.qfrc_applied[qpos_idx] = -data.qfrc_bias[qpos_idx]
            mujoco.mj_step(model, data)
    return get_tip_pos(model, data)


def set_gripper(model, data, open_frac, steps=400):
    """夹爪开度控制: open_frac=0 完全闭合, 1 完全张开
    三指 slide 轴都指向中心: qpos range 上界=张开(远离中心), 下界=闭合(向中心)
    steps=400 慢速闭合: 快速闭合会把物体"铲推"走 (实测 cube 被推 13mm),
    慢速让物体有时间被夹住而不是被撞开。
    """
    names = ["j_finger_0", "j_finger_1", "j_finger_2"]
    addrs = [act_addr(model, n) for n in names]            # ctrl 下标 (执行器编号)
    rng = [model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
    targets = [r[0] + (r[1] - r[0]) * open_frac for r in rng]   # 0->下界(闭合), 1->上界(张开)
    for k in range(1, steps + 1):
        frac = k / steps
        for a, t in zip(addrs, targets):
            data.ctrl[a] = data.qpos[a] + (t - data.qpos[a]) * frac
        mujoco.mj_step(model, data)
    for a, t in zip(addrs, targets):
        data.ctrl[a] = t
    for _ in range(100):
        mujoco.mj_step(model, data)
