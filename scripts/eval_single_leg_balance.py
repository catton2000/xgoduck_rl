"""Evaluate the keyframe-free single-leg balance task.

Success is behavioural: the swing foot stays unloaded, the trunk stays up and
upright, and the head never touches the floor, for the whole hold window. No
keyframe pose is involved, so nothing here can reward matching a reference.
"""

import argparse
import json
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from mjlab_microduck.tasks.single_leg_mdp import toe_z

TASK = "Mjlab-SingleLeg-Balance-Flat-XgoDuck"

SWING_FORCE_MAX_N = 0.5
TILT_MAX_DEG = 25.0
# The single-leg stance sits lower than double support (the route-1 keyframe
# is at 0.118 m against 0.139 m standing), so this is a "did not collapse"
# floor, not a match to the stand height.
TRUNK_Z_MIN_M = 0.110
SUPPORT_TILT_WARN_DEG = 8.0


def passes(swing_force_max: torch.Tensor, tilt_max: torch.Tensor,
           trunk_z_min: torch.Tensor, head_any: torch.Tensor) -> torch.Tensor:
    """Per-env success over the hold window."""
    return (
        (swing_force_max < SWING_FORCE_MAX_N)
        & (tilt_max < TILT_MAX_DEG)
        & (trunk_z_min > TRUNK_Z_MIN_M)
        & (~head_any.bool())
    )


def support_tilt_deg(ankle_quats: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
    """Absolute support-ankle roll, degrees. Quats are (N, 2, 4) [left, right]."""
    w, x, y, z = ankle_quats.unbind(-1)
    roll = torch.rad2deg(torch.atan2(
        2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    return torch.where(side, roll[:, 1], roll[:, 0]).abs()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--hold-s", type=float, default=5.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--measure-after-s", type=float, default=0.0,
                    help="ignore this many seconds of the hold before scoring; "
                         "the lift command ramps over 2 s, and the foot is "
                         "still carrying weight until the ramp finishes")
    args = ap.parse_args()

    configure_torch_backends()
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = args.settle_s + args.hold_s + 4.0
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    n = args.num_envs

    if args.checkpoint:
        from dataclasses import asdict
        from mjlab.rl import RslRlVecEnvWrapper
        from mjlab.rl.runner import OnPolicyRunner
        agent_cfg = load_rl_cfg(TASK)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner_cls = load_runner_cls(TASK) or OnPolicyRunner
        runner = runner_cls(wrapped, asdict(agent_cfg), device="cuda:0")
        runner.load(args.checkpoint, map_location="cuda:0")
        policy = runner.get_inference_policy(device="cuda:0")
    else:
        wrapped, policy = env, None

    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]

    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None       # keep the forced command
    asset = env.scene["robot"]
    body_ids = list(asset.find_bodies(["ankle_left", "ankle_right"])[0])
    dt = float(env.step_dt)
    stand_z = float(cfg.scene.entities["robot"].init_state.pos[2])

    side = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    side[: n // 2] = True                                # right support first
    # The ankle body has a fixed world orientation in the neutral pose, so the
    # interesting number is how far the support ankle rolls away from it.
    baseline = support_tilt_deg(asset.data.body_link_quat_w[:, body_ids, :], side)

    def run(steps: int, collect: bool):
        nonlocal obs
        swing_max = torch.zeros(n, device="cuda:0")
        tilt_max = torch.zeros(n, device="cuda:0")
        z_min = torch.full((n,), 1e9, device="cuda:0")
        head_any = torch.zeros(n, dtype=torch.bool, device="cuda:0")
        sup_tilt_max = torch.zeros(n, device="cuda:0")
        force_sum = torch.zeros(n, device="cuda:0")
        clear_steps = torch.zeros(n, device="cuda:0")
        n_steps = 0
        for step_i in range(steps):
            actions = policy(obs) if policy is not None else torch.zeros(
                n, 14, device="cuda:0")
            out = (wrapped if policy is not None else env).step(actions)
            obs = out[0]
            if not collect:
                continue
            q = asset.data.root_link_quat_w
            tilt = torch.rad2deg(torch.acos(
                (1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
            forces = env.scene.sensors["feet_ground_contact"].data.force
            force_n = forces.reshape(n, -1, 3).norm(dim=-1)
            swing_f = torch.where(side, force_n[:, 0], force_n[:, 1])
            z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
            head = env.scene.sensors["head_ground_contact"].data.found
            aq = asset.data.body_link_quat_w[:, body_ids, :]
            swing_max = torch.maximum(swing_max, swing_f)
            force_sum += swing_f
            clear_steps += (swing_f < SWING_FORCE_MAX_N).float()
            n_steps += 1
            tilt_max = torch.maximum(tilt_max, tilt)
            z_min = torch.minimum(z_min, z)
            head_any |= head.reshape(n, -1).any(dim=-1)
            delta = torch.remainder(support_tilt_deg(aq, side) - baseline
                                    + 180.0, 360.0) - 180.0
            sup_tilt_max = torch.maximum(sup_tilt_max, delta.abs())
            if args.trace and step_i % max(1, int(round(0.25 / dt))) == 0:
                print(f"t={step_i * dt:4.2f}s swingF mean={swing_f.mean():6.2f} "
                      f"p90={swing_f.quantile(0.9):6.2f} max={swing_f.max():7.2f}N "
                      f"tilt={tilt.mean():5.1f}deg z={z.mean() * 1000:5.1f}mm")
        time_stats = (force_sum / max(n_steps, 1), clear_steps / max(n_steps, 1))
        return swing_max, tilt_max, z_min, head_any, sup_tilt_max, time_stats

    run(int(round(args.settle_s / dt)), collect=False)
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = side.float()
    hold_steps = int(round(args.hold_s / dt))
    pre = min(hold_steps, int(round(args.measure_after_s / dt)))
    if pre > 0:
        run(pre, collect=False)
    swing_max, tilt_max, z_min, head_any, sup_tilt, time_stats = run(
        hold_steps - pre, collect=True)
    force_time_mean, clear_fraction = time_stats

    ok = passes(swing_max, tilt_max, z_min, head_any)
    result = {
        "num_envs": n,
        "hold_s": args.hold_s,
        "stand_z": stand_z,
        "pass_rate": float(ok.float().mean()),
        "swing_force_max_mean": float(swing_max.mean()),
        "swing_force_max_p90": float(swing_max.quantile(0.9)),
        "swing_force_time_mean": float(force_time_mean.mean()),
        "swing_clear_fraction": float(clear_fraction.mean()),
        "tilt_max_mean": float(tilt_max.mean()),
        "trunk_z_min_mean": float(z_min.mean()),
        "head_contact_envs": int(head_any.sum()),
        "support_tilt_gt_warn": int((sup_tilt > SUPPORT_TILT_WARN_DEG).sum()),
        "support_tilt_mean": float(sup_tilt.mean()),
        "checkpoint": args.checkpoint,
    }
    print(json.dumps(result, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
