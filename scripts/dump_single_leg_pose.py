"""Dump the actual single-leg stance the policy settles into.

Runs the lift-and-hold, keeps the environments that really lifted the swing foot
(no ground force on it) and stayed upright, then averages their pose: root height
and attitude, the 14 joint angles, and both ankle positions in the root frame.
"""
import argparse
from dataclasses import asdict
import json
import os

# Pin the measurement conditions in-process BEFORE the task registry imports
# the env cfg, so the artifact is reproducible from this script alone (the
# shell cannot change them).
os.environ["XGODUCK_CAPTURE_OBS"] = "0"
os.environ["XGODUCK_ASSIST"] = "0"
os.environ["XGODUCK_REFERENCE_RESET"] = "0"

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from rsl_rl.runners import OnPolicyRunner

from mjlab_microduck.tasks.single_leg_helpers import load_keyframes

TASK = "Mjlab-SingleLeg-Balance-Flat-XgoDuck"
JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "neck_pitch", "head_pitch", "head_yaw", "head_roll",
          "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]


def quat_to_rpy(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return np.degrees(roll), np.degrees(pitch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--hold-s", type=float, default=4.0)
    ap.add_argument("--force-n", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42,
                    help="seed torch/numpy before construction and reset so "
                         "the reference-start sampling is reproducible")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    configure_torch_backends()
    env_cfg = load_env_cfg(args.task, play=True)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = args.settle_s + args.hold_s + 4.0
    agent_cfg = load_rl_cfg(args.task)
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task) or OnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device="cuda:0")
    runner.load(args.checkpoint, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")

    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None
    n = args.num_envs
    EMIT_RIGHT = True
    side = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    side[: n // 2] = True                     # right support for the first half
    # Reset with the same seed that seeded construction, so the sampled
    # reference starts are reproducible run to run.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    obs = wrapped.reset()
    obs = obs[0] if isinstance(obs, tuple) else obs
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = side.float()

    asset = env.scene["robot"]
    dt = float(env.step_dt)
    settle_steps = int(round(args.settle_s / dt))
    hold_steps = int(round(args.hold_s / dt))
    swing_force = torch.zeros(n, device="cuda:0")
    tilt_max = torch.zeros(n, device="cuda:0")
    steps = 0

    for i in range(settle_steps + hold_steps):
        with torch.no_grad():
            act = policy(obs)
        obs, _, _, _ = wrapped.step(act)
        if isinstance(obs, tuple):
            obs = obs[0]
        if i >= settle_steps:
            f = env.scene.sensors["feet_ground_contact"].data.force
            fn = f.reshape(n, -1, 3).norm(dim=-1)
            swing_force += torch.where(side, fn[:, 0], fn[:, 1])
            qroot = asset.data.root_link_quat_w
            tilt_max = torch.maximum(tilt_max, torch.rad2deg(torch.acos(
                torch.clamp(1.0 - 2.0 * (qroot[:, 1] ** 2 + qroot[:, 2] ** 2), -1.0, 1.0))))
            steps += 1
    swing_force /= max(1, steps)

    # one support side only, so the averaged pose is meaningful
    same_side = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    same_side[: n // 2] = True
    valid = (swing_force < args.force_n) & (tilt_max < 25.0) & same_side
    sel = valid.nonzero().flatten()
    out = {"checkpoint": args.checkpoint, "task": args.task, "seed": args.seed,
           "num_envs": n, "valid_envs": int(sel.numel()),
           "conditions": {
               "capture_obs": 0, "assist_scale": 0.0,
               "reference_reset": 0, "task": args.task,
               "settle_s": args.settle_s, "hold_s": args.hold_s,
               "force_n": args.force_n,
           },
           "swing_force_mean_valid": float(swing_force[valid].mean()) if sel.numel() else None,
           "support_side": "right" if EMIT_RIGHT else "left",
           "tilt_max_valid": float(tilt_max[valid].mean()) if sel.numel() else None}
    if sel.numel():
        q = asset.data.joint_pos[sel].mean(0).cpu().numpy()
        root = asset.data.root_link_pos_w[sel].mean(0).cpu().numpy()
        origin = env.scene.terrain.env_origins[sel].mean(0).cpu().numpy()
        default = asset.data.default_root_state[sel, :3].mean(0).cpu().numpy()
        root_rel = root - origin - default
        rq = asset.data.root_link_quat_w[sel].mean(0)
        rq = (rq / rq.norm()).cpu().numpy()
        roll, pitch = quat_to_rpy(rq)
        bpos, _ = asset.find_bodies(["ankle_left", "ankle_right"])
        bpos = list(bpos)
        ank = asset.data.body_link_pos_w[sel][:, bpos, :].mean(0).cpu().numpy()
        out.update({
            "root_pos_mm": [round(float(v) * 1000, 1) for v in root],
            "root_rel_mm": [round(float(v) * 1000, 1) for v in root_rel],
            "root_quat": [round(float(v), 4) for v in rq],
            "root_roll_deg": round(float(roll), 1),
            "root_pitch_deg": round(float(pitch), 1),
            "ankle_pos_mm": [[round(float(v) * 1000, 1) for v in row] for row in ank],
            "ankle_rel_root_mm": [[round(float(ank[k] - root[k]) * 1000, 1) for k in range(3)]
                                  for ank in ank],
            "joints_rad": {n_: round(float(v), 4) for n_, v in zip(list(asset.joint_names), q)},
            "joints_deg": {n_: round(float(np.degrees(v)), 1) for n_, v in zip(list(asset.joint_names), q)},
        })
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
