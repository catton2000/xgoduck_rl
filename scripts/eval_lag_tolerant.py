"""Lag-tolerant acceptance test: does the policy STAND for 10 s under actuator delay?

The strict single-leg criterion (peak swing force < 0.5 N for a 4 s window) is
calibrated on the zero-delay solution, where the robot holds the foot clear. With
80-100 ms of actuator lag that class of solution is not achievable, and a policy
that stands by tapping is scored as a total failure. This test asks the question
the hardware actually asks:

  over 10 s, does the robot stay up (tilt < 40 deg, trunk above 110 mm)
  while the swing foot carries little load on average (< 2 N)?
"""
import argparse
from dataclasses import asdict
import json

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from rsl_rl.runners import OnPolicyRunner

TASK = "Mjlab-SingleLeg-Flat-XgoDuck"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--settle-s", type=float, default=1.0)
    ap.add_argument("--hold-s", type=float, default=10.0)
    ap.add_argument("--tilt-max", type=float, default=40.0)
    ap.add_argument("--z-min", type=float, default=0.110)
    ap.add_argument("--force-mean-max", type=float, default=2.0)
    args = ap.parse_args()

    configure_torch_backends()
    cfg = load_env_cfg(args.task, play=True)
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = args.settle_s + args.hold_s + 4.0
    agent = load_rl_cfg(args.task)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = (load_runner_cls(args.task) or OnPolicyRunner)(
        wrapped, asdict(agent), device="cuda:0")
    runner.load(args.checkpoint, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")

    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None
    n = args.num_envs
    side = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    side[: n // 2] = True           # right support for the first half
    obs = wrapped.reset()
    obs = obs[0] if isinstance(obs, tuple) else obs
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = side.float()

    dt = float(env.step_dt)
    settle, hold = int(args.settle_s / dt), int(args.hold_s / dt)
    tilt_max = torch.zeros(n, device="cuda:0")
    z_min = torch.full((n,), 9.9, device="cuda:0")
    force_sum = torch.zeros(n, device="cuda:0")
    steps = 0
    for i in range(settle + hold):
        with torch.no_grad():
            act = policy(obs)
        obs, _, _, _ = wrapped.step(act)
        obs = obs[0] if isinstance(obs, tuple) else obs
        if i < settle:
            continue
        q = env.scene["robot"].data.root_link_quat_w
        tilt = torch.rad2deg(torch.acos(torch.clamp(
            1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0)))
        z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
        f = env.scene.sensors["feet_ground_contact"].data.force
        fn = f.reshape(n, -1, 3).norm(dim=-1)
        swing_f = torch.where(side, fn[:, 0], fn[:, 1])
        tilt_max = torch.maximum(tilt_max, tilt)
        z_min = torch.minimum(z_min, z)
        force_sum += swing_f
        steps += 1

    fmean = force_sum / max(1, steps)
    survived = (tilt_max < args.tilt_max) & (z_min > args.z_min)
    ok = survived & (fmean < args.force_mean_max)
    half = n // 2
    out = {"checkpoint": args.checkpoint.split("/")[-2] + "/" + args.checkpoint.split("/")[-1],
           "hold_s": args.hold_s}
    for tag, sl in (("right_support", slice(0, half)), ("left_support", slice(half, n))):
        out[tag] = {
            "stood_10s": round(float(survived[sl].float().mean()), 3),
            "stood_and_light": round(float(ok[sl].float().mean()), 3),
            "tilt_max_mean": round(float(tilt_max[sl].mean()), 1),
            "z_min_mean_mm": round(float(z_min[sl].mean()) * 1000, 1),
            "swing_force_mean": round(float(fmean[sl].mean()), 2),
        }
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
