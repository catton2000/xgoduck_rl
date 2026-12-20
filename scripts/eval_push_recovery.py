"""Does the single-leg stance survive the environment's own pushes?

Runs the task in training mode (so `push_robot` and the fall terminations are
active), holds the lift command fixed, and counts how many environments end
their episode inside the window. The episode timeout is pushed far out, so
the only way to end early is a fall.
"""

import argparse
import json
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-SingleLeg-Balance-Flat-XgoDuck"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--push-velocity", type=float, default=0.3,
                    help="m/s kick applied every push; the curriculum starts "
                         "at (0,0), so this must be set explicitly or the test "
                         "measures standing still")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    configure_torch_backends()
    cfg = load_env_cfg(TASK, play=False)          # pushes + fall terminations on
    cfg.scene.num_envs = args.num_envs
    # Pin the push range instead of letting the curriculum start it at zero.
    cfg.curriculum.pop("push_magnitude", None)
    push_cfg = cfg.events.get("push_robot")
    if push_cfg is None:
        raise SystemExit("push_robot event missing; run with play=False")
    v = float(args.push_velocity)
    push_cfg.params["velocity_range"] = {"x": (-v, v), "y": (-v, v)}
    cfg.episode_length_s = args.settle_s + args.window_s + 30.0
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    n = args.num_envs

    from dataclasses import asdict
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.rl.runner import OnPolicyRunner
    agent_cfg = load_rl_cfg(TASK)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(TASK) or OnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device="cuda:0")
    runner.load(args.checkpoint, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")

    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None
    side = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    side[: n // 2] = True
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = side.float()

    dt = float(env.step_dt)
    for _ in range(int(round(args.settle_s / dt))):
        obs = wrapped.step(policy(obs))[0]

    died = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    for _ in range(int(round(args.window_s / dt))):
        obs = wrapped.step(policy(obs))[0]
        # A finished episode resets its length buffer; the timeout is 30 s
        # away, so any reset inside the window is a fall.
        died |= env.episode_length_buf < 5

    result = {
        "num_envs": n,
        "window_s": args.window_s,
        "survived": int((~died).sum()),
        "survival_rate": float((~died).float().mean()),
        "checkpoint": args.checkpoint,
    }
    print(json.dumps(result, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
