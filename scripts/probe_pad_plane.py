"""Measure the support pad's bottom-plane angle while a policy holds a lift.

Loads a checkpoint, forces the lift command like eval_single_leg.py, then
prints, for the support foot, the angle of the pad's bottom plane to the
floor (0 deg = full-face contact) and the trunk roll.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from rsl_rl.runners import OnPolicyRunner

TASK = "Mjlab-SingleLeg-Flat-XgoDuck"


def quat_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(q.shape[:-1] + (3, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--lift-scale", type=float, default=0.33)
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--hold-s", type=float, default=2.0)
    args = ap.parse_args()

    configure_torch_backends()
    env_cfg = load_env_cfg(TASK, play=True)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = args.settle_s + args.hold_s + 4.0
    agent_cfg = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(TASK) or OnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device="cuda:0")
    runner.load(args.checkpoint, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")

    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None
    obs = wrapped.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    term._lift_scale[:] = args.lift_scale
    term.vel_command_b[:, 0] = 1.0
    n = args.num_envs
    side = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    side[: n // 2] = True
    term.vel_command_b[:, 1] = side.float()

    dt = float(env.step_dt)
    for _ in range(int(round((args.settle_s + args.hold_s) / dt))):
        obs, _, _, _ = wrapped.step(policy(obs))

    asset = env.scene["robot"]
    model = env.sim.mj_model if hasattr(env.sim, "mj_model") else None
    if model is None:
        raise RuntimeError("sim has no mj_model")
    import mujoco
    import numpy as np

    body_ids, _ = asset.find_bodies(["ankle_left", "ankle_right"])
    body_ids = list(body_ids)
    trunk_q = asset.data.root_link_quat_w
    cos_tilt = 1 - 2 * (trunk_q[:, 1] ** 2 + trunk_q[:, 2] ** 2)
    tilt = torch.rad2deg(torch.acos(cos_tilt.clamp(-1, 1)))
    roll = torch.rad2deg(torch.atan2(
        2 * (trunk_q[:, 0] * trunk_q[:, 1] + trunk_q[:, 2] * trunk_q[:, 3]),
        cos_tilt))
    print("support-side aligned: trunk tilt", float(tilt.mean()),
          "signed roll", float((roll * torch.where(side, -1.0, 1.0)).mean()))

    for env_id in (0,):
        support = "right" if bool(side[env_id]) else "left"
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                f"{support}_foot_collision")
        mid = int(model.geom_dataid[gid])
        adr = int(model.mesh_vertadr[mid])
        num = int(model.mesh_vertnum[mid])
        verts = np.asarray(model.mesh_vert[adr:adr + num])
        low = verts[verts[:, 2] < -0.003]  # the four bottom-face verts
        print(f"env{env_id} support {support}: bottom verts {len(low)}")
        mpos = torch.tensor(np.asarray(model.mesh_pos[mid]),
                            device="cuda:0", dtype=torch.float32)
        mquat = torch.tensor(np.asarray(model.mesh_quat[mid]),
                             device="cuda:0", dtype=torch.float32)
        gpos = torch.tensor(np.asarray(model.geom_pos[gid]),
                            device="cuda:0", dtype=torch.float32)
        gquat = torch.tensor(np.asarray(model.geom_quat[gid]),
                             device="cuda:0", dtype=torch.float32)
        bid = body_ids[1] if support == "right" else body_ids[0]
        bpos = asset.data.body_link_pos_w[env_id, bid]
        bquat = asset.data.body_link_quat_w[env_id, bid]
        Rm = quat_to_mat(mquat)
        Rg = quat_to_mat(gquat)
        Rb = quat_to_mat(bquat)
        pts = torch.tensor(low, device="cuda:0", dtype=torch.float32)
        local = (Rg @ (mpos + (Rm @ pts.T).T).T).T + gpos
        world = bpos + (Rb @ local.T).T
        c = world - world.mean(dim=0)
        _, _, vh = torch.linalg.svd(c, full_matrices=False)
        normal = vh[-1] / vh[-1].norm()
        angle = torch.rad2deg(torch.acos(normal[2].abs()))
        print("pad bottom plane angle to floor (deg):", float(angle))
        print("world z of bottom verts (mm):",
              [round(float(v) * 1000, 2) for v in world[:, 2]])


if __name__ == "__main__":
    main()
