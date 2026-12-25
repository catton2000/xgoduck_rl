"""Which reward term is HIGHER when the swing foot grazes?

Runs the hold, accumulates every reward term per environment, then splits the
right-support environments into "clean" (peak swing force < 0.5 N, i.e. the strict
gate passes) and "grazing" (peak >= 0.5 N) and prints each term's mean for both.
A term that pays MORE for grazing is pulling the policy away from a clean stance.
"""
import argparse
from dataclasses import asdict
import json

import numpy as np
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
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--hold-s", type=float, default=4.0)
    ap.add_argument("--clean-n", type=float, default=0.5)
    args = ap.parse_args()

    configure_torch_backends()
    env_cfg = load_env_cfg(args.task, play=True)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = args.settle_s + args.hold_s + 4.0
    agent_cfg = load_rl_cfg(args.task)
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = (load_runner_cls(args.task) or OnPolicyRunner)(
        wrapped, asdict(agent_cfg), device="cuda:0")
    runner.load(args.checkpoint, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")

    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None
    n = args.num_envs
    side = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    side[: n // 2] = True
    obs = wrapped.reset()
    obs = obs[0] if isinstance(obs, tuple) else obs
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = side.float()

    names = list(env.reward_manager._term_names)
    dt_hold = int(round(args.hold_s / float(env.step_dt)))
    settle = int(round(args.settle_s / float(env.step_dt)))
    acc = torch.zeros(n, len(names), device="cuda:0")
    fmax = torch.zeros(n, device="cuda:0")
    steps = 0
    for i in range(settle + dt_hold):
        with torch.no_grad():
            act = policy(obs)
        obs, _, _, _ = wrapped.step(act)
        obs = obs[0] if isinstance(obs, tuple) else obs
        if i < settle:
            continue
        acc += env.reward_manager._step_reward
        f = env.scene.sensors["feet_ground_contact"].data.force
        fn = f.reshape(n, -1, 3).norm(dim=-1)
        fmax = torch.maximum(fmax, torch.where(side, fn[:, 0], fn[:, 1]))
        steps += 1

    use = torch.arange(n // 2, device="cuda:0")
    mean = (acc / steps)[use].cpu().numpy()
    fm = fmax[use].cpu().numpy()
    clean = fm < args.clean_n
    out = {"envs": int(use.numel()), "clean": int(clean.sum()),
           "peak_force_clean": None if clean.sum() == 0 else round(float(fm[clean].mean()), 2),
           "peak_force_grazing": None if (~clean).sum() == 0 else round(float(fm[~clean].mean()), 2),
           "terms": {}}
    for j, nm in enumerate(names):
        a = mean[clean, j].mean() if clean.sum() else float("nan")
        b = mean[~clean, j].mean() if (~clean).sum() else float("nan")
        out["terms"][nm] = {"clean": round(float(a), 4), "grazing": round(float(b), 4),
                            "diff": round(float(b - a), 4)}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
