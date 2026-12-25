"""Assistive forces for learning to hold a one-leg stance.

Why: episodes that start in the one-leg keyframe pose terminate in 5-9 steps while
the policy is untrained (the stance is an inverted pendulum), so the hold reward
never pays and the policy cannot learn from it. A virtual "invisible hand" on the
trunk - a horizontal restoring force plus partial weight support - keeps the robot
inside the stance long enough to collect that signal. A curriculum fades it to zero
so the final policy stands on its own.

Applied to `xfrc_applied` on the trunk body in the world frame.
"""
from __future__ import annotations

_scale = 0.0


def set_scale(value: float) -> None:
    global _scale
    _scale = float(max(0.0, min(1.0, value)))


def current_scale() -> float:
    return _scale


def apply_assist(env, env_ids=None, asset_cfg=None,
                 k_tilt: float = 0.0, k_rate: float = 0.0, k_z: float = 25.0,
                 support: float = 0.95, max_force_n: float = 20.0,
                 k_att: float = 0.0, k_attd: float = 0.0, max_torque_nm: float = 4.0,
                 body_name: str = "robot/trunk_base", gravity: float = 9.81) -> None:
    """Carry part of the robot's weight, scaled by the curriculum (gravity curriculum).

An earlier version also pushed the trunk upright (attitude PD + horizontal restoring
force). That made episodes long, but it ALSO made standing on two feet comfortable, so
the swing foot never unloaded and the hold reward never paid - the assist was solving
the task instead of making it learnable. Now the assist only carries weight: the
effective gravity drops to (1 - support), the inverted pendulum slows down by
1/sqrt(1-support), and the policy has time to find the balance itself. The curriculum
fades `support` to zero so the final policy stands under full gravity.
"""
    if _scale <= 0.0:
        return
    import mujoco
    import torch
    name = getattr(asset_cfg, "name", "robot") if asset_cfg is not None else "robot"
    asset = env.scene[name]
    bid = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        return
    mass = float(env.sim.mj_model.body_mass[bid])
    q = asset.data.root_link_quat_w
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # world -> body rotation of the gravity vector: horizontal components = lean
    gx = 2 * (x * z - w * y)
    gy = 2 * (y * z + w * x)
    pos = asset.data.root_link_pos_w
    vel = getattr(asset.data, "root_link_lin_vel_w", None)
    terrain_z = env.scene.terrain.env_origins[:, 2]
    z = pos[:, 2] - terrain_z
    z_target = 0.137
    fx = -k_tilt * mass * gravity * gx
    fy = -k_tilt * mass * gravity * gy
    if vel is not None:
        fx = fx - k_rate * mass * vel[:, 0]
        fy = fy - k_rate * mass * vel[:, 1]
    fz = mass * gravity * (support + k_z * (z_target - z))
    f = torch.stack([fx, fy, fz], dim=-1) * _scale
    lim = max_force_n
    f = torch.clamp(f, -lim, lim)
    # Attitude: a force at the CoM cannot stop the trunk ROTATING, which is exactly how
    # the stance fails. PD on the quaternion pulls the attitude back to upright.
    qvec = q[:, 1:4]
    tq = -k_att * (mass * gravity * 0.13) * qvec * _scale
    omega = getattr(asset.data, "root_link_ang_vel_w", None)
    if omega is not None:
        tq = tq - k_attd * mass * 0.13 * omega * _scale
    tq = torch.clamp(tq, -max_torque_nm, max_torque_nm)
    # An upward force is the WRONG mechanism: it lowers the normal force (and with it
    # friction) without lowering the weight, so the support foot slides. Scale the
    # simulator's gravity instead - weight and friction scale together, which is a
    # consistent slow-motion version of the same dynamics.
    g_eff = -float(gravity) * (1.0 - _scale * support)
    try:
        env.sim.mj_model.opt.gravity[2] = g_eff
    except Exception:
        pass
