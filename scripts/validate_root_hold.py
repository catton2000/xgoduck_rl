"""Can model_500 hold the new measured reference root from a fresh reset?

Builds the single-leg balance env with the capture observation removed
(61-dim actor obs, so the 2026-12-17 model_500 checkpoint loads), assist off,
the reference reset enabled, and runs 2 s settle + 4 s hold with the policy
acting. The command is forced to lift=1, side = the pose side, alpha=1 after
reset.

Per reference-start env it reports the mean swing force, max tilt, support
loaded fraction and trunk z over the hold, and the hold rate
(mean swing < 1 N, max tilt < 25 deg, support loaded >= 99% of the window),
plus the time-to-first-fall (support < 1 N or tilt > 25 deg or z < 0.12 m).

Run twice: the new measured reference and the old pre-fix reference values
(control), by patching the keyframes loader between resets.

Run on the box:
    .venv/bin/python scripts/validate_root_hold.py --num-envs 128 \
        --device cuda:1 --checkpoint <run>/model_500.pt \
        --out /tmp/root_hold.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Must be set before the task registry imports the env cfg.
os.environ.setdefault("XGODUCK_CAPTURE_OBS", "0")
os.environ.setdefault("XGODUCK_ASSIST", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_reset_consistency as diag  # noqa: E402

TASK = "Mjlab-SingleLeg-Balance-Flat-XgoDuck"
SETTLE_S = 2.0
HOLD_S = 4.0
TILT_MAX = 25.0
Z_MIN = 0.12
SUPPORT_FRACTION_MIN = 0.99

OLD_REFERENCE = {
    "stand_z": 0.139158,
    "lift_mm": 10.0,
    "right": {
        "joint_overrides": {
            "0": -0.23562, "1": 0.07505, "2": 0.71733, "3": 0.00175,
            "4": -0.0925, "5": 0.4852, "6": -0.23562, "7": -0.64926,
            "8": -0.38223, "9": 0.23038, "10": -0.281, "11": 0.25656,
            "12": 0.24435, "13": 0.02094,
        },
        "root_roll_deg": 22.1, "root_pitch_deg": 0.0,
        "trunk_x_mm": 0.0, "trunk_shift_mm": -8.8, "trunk_z": 0.1371,
    },
    "left": {
        "joint_overrides": {
            "0": -0.23038, "1": 0.281, "2": 0.25656, "3": 0.24435,
            "4": 0.02094, "5": 0.4852, "6": -0.23562, "7": 0.64926,
            "8": 0.38223, "9": 0.23562, "10": -0.07505, "11": 0.71733,
            "12": 0.00175, "13": -0.0925,
        },
        "root_roll_deg": -22.1, "root_pitch_deg": 0.0,
        "trunk_x_mm": 0.0, "trunk_shift_mm": 8.8, "trunk_z": 0.1371,
    },
}


def _force_command(env, sides):
    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None
    env._single_leg_command_forced = True
    term._lift_scale[:] = 1.0
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = sides.to(torch.float32)


def _roll_deg(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.rad2deg(torch.atan2(
        2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))


def _rollout(env, wrapped, policy, obs, sides, ref, settle_s, hold_s):
    from mjlab_microduck.tasks import single_leg_mdp as mdp

    n = int(env.num_envs)
    asset = env.scene["robot"]
    dt = float(env.step_dt)
    settle_steps = int(round(settle_s / dt))
    hold_steps = int(round(hold_s / dt))
    total = settle_steps + hold_steps

    support_force = []
    swing_force = []
    tilt = []
    z = []
    for step in range(total + 1):
        # (observation handled by the caller; this loop only measures)
        force = mdp._foot_force_norm(env)
        sf, wf = diag._support_swing(force, sides)
        q = asset.data.root_link_quat_w
        t = torch.rad2deg(torch.acos(
            (1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
        zz = (asset.data.root_link_pos_w[:, 2]
              - env.scene.terrain.env_origins[:, 2])
        support_force.append(sf.detach())
        swing_force.append(wf.detach())
        tilt.append(t.detach())
        z.append(zz.detach())
        if step == total:
            break
        with torch.no_grad():
            action = policy(obs)
        obs, _, _, _ = wrapped.step(action)
        if isinstance(obs, tuple):
            obs = obs[0]
    support = torch.stack(support_force, 0)[:, ref]
    swing = torch.stack(swing_force, 0)[:, ref]
    til = torch.stack(tilt, 0)[:, ref]
    trunk = torch.stack(z, 0)[:, ref]
    support_hold = support[settle_steps:]
    swing_hold = swing[settle_steps:]
    tilt_hold = til[settle_steps:]
    z_hold = trunk[settle_steps:]
    mean_swing = swing_hold.mean(0)
    max_tilt = tilt_hold.max(0).values
    support_frac = (support_hold > 1.0).double().mean(0)
    mean_z = z_hold.mean(0)
    held = ((mean_swing < 1.0) & (max_tilt < TILT_MAX)
            & (support_frac >= SUPPORT_FRACTION_MIN))
    fail = ((support < 1.0) | (til > TILT_MAX) | (trunk < Z_MIN))
    has = fail.any(0)
    first = torch.where(
        has, fail.to(torch.long).argmax(0),
        torch.full((fail.shape[1],), fail.shape[0], dtype=torch.long,
                   device=fail.device))
    ttf = first.double() * dt
    return {
        "held": held,
        "ttf": ttf,
        "mean_swing": mean_swing,
        "max_tilt": max_tilt,
        "support_frac": support_frac,
        "mean_z": mean_z,
        "ref_ids": ref.nonzero().squeeze(1),
    }


def _side_stats(out, mask, dt, label):
    if not bool(mask.any()):
        return {"side": label, "envs": 0}
    held = out["held"][mask]
    ttf = out["ttf"][mask]
    return {
        "side": label,
        "envs": int(mask.sum()),
        "hold_rate": float(held.double().mean()),
        "held_count": int(held.sum()),
        "ttf_mean_s": float(ttf.mean()),
        "ttf_median_s": float(ttf.median()),
        "mean_swing_force": {
            "mean": float(out["mean_swing"][mask].mean()),
            "median": float(out["mean_swing"][mask].median()),
            "p90": float(torch.quantile(out["mean_swing"][mask], 0.9)),
        },
        "max_tilt_deg": {
            "mean": float(out["max_tilt"][mask].mean()),
            "p90": float(torch.quantile(out["max_tilt"][mask], 0.9)),
        },
        "support_fraction": {
            "mean": float(out["support_frac"][mask].mean()),
            "min": float(out["support_frac"][mask].min()),
        },
        "trunk_z_mean": float(out["mean_z"][mask].mean()),
    }


def run(args) -> dict:
    from dataclasses import asdict

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab_microduck import single_leg_assist
    from mjlab_microduck.tasks import single_leg_helpers
    from mjlab_microduck.tasks import single_leg_mdp as mdp
    from mjlab_microduck.tasks.single_leg_helpers import load_keyframes
    from rsl_rl.runners import OnPolicyRunner

    cfg = load_env_cfg(args.task, play=True)
    cfg.scene.num_envs = int(args.num_envs)
    cfg.episode_length_s = 60.0
    if "single_leg_assist" in cfg.curriculum:
        cfg.curriculum.pop("single_leg_assist", None)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    single_leg_assist.set_scale(0.0)
    n = int(env.num_envs)
    sides = torch.arange(n, device=env.device) < (n // 2)
    _force_command(env, sides)

    agent_cfg = load_rl_cfg(args.task)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task) or OnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=args.device)
    runner.load(args.checkpoint, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
    dt = float(env.step_dt)

    asset = env.scene["robot"]

    def run_case(keyframes, label, seed):
        # Same seed before each reset => same picked envs and reset noise, so
        # the new and old cases are paired env by env.
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        _force_command(env, sides)
        obs = wrapped.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        single_leg_assist.set_scale(0.0)
        term = env.command_manager.get_term("twist")
        term._alpha[:] = 1.0
        term._lift_scale[:] = 1.0
        term.vel_command_b[:, 0] = 1.0
        term.vel_command_b[:, 1] = sides.to(torch.float32)
        poses = diag._reference_poses(mdp, env, asset, keyframes)
        q = diag._policy_joint_pos(asset, mdp.POLICY_JOINT_NAMES)
        cls, _ = diag._classify(q, poses)
        ref = cls != diag.CLASSES.index("home")
        out = _rollout(env, wrapped, policy, obs, sides, ref,
                       SETTLE_S, HOLD_S)
        ref_only = torch.ones(int(ref.sum()), dtype=torch.bool,
                              device=env.device)
        return {
            "label": label,
            "seed": seed,
            "reference_envs": int(ref.sum()),
            "overall": _side_stats(out, ref_only, dt, "all"),
            "right": _side_stats(out, sides[ref], dt, "right"),
            "left": _side_stats(out, (~sides)[ref], dt, "left"),
            "held": out["held"],
            "ttf": out["ttf"],
            "ref_ids": out["ref_ids"],
            "sides_ref": sides[ref],
        }

    new_kf = load_keyframes()
    original = single_leg_helpers.load_keyframes
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    runs = []
    overall_pairs = []
    left_pairs = []
    for seed in seeds:
        new_case = run_case(new_kf, "new_measured_root", seed)
        single_leg_helpers.load_keyframes = lambda path=None: OLD_REFERENCE
        try:
            old_case = run_case(OLD_REFERENCE, "old_reference_control", seed)
        finally:
            single_leg_helpers.load_keyframes = original

        new_ids = {int(e): i for i, e in enumerate(
            new_case["ref_ids"].tolist())}
        old_ids = {int(e): i for i, e in enumerate(
            old_case["ref_ids"].tolist())}
        common = sorted(set(new_ids) & set(old_ids))

        def paired(mask_envs=None):
            b = c = n_common = 0
            for env in common:
                if mask_envs is not None and not mask_envs[env]:
                    continue
                hn = bool(new_case["held"][new_ids[env]])
                ho = bool(old_case["held"][old_ids[env]])
                n_common += 1
                b += int(hn and not ho)
                c += int(ho and not hn)
            if n_common == 0:
                return {"n": 0}
            delta = (b - c) / n_common
            se = ((b + c - (b - c) ** 2 / n_common) / n_common ** 2) ** 0.5
            return {"n": n_common, "new_only_held": b, "old_only_held": c,
                    "delta": delta, "ci95": 1.96 * se}

        side_by_env = {int(env): bool(side) for env, side in zip(
            new_case["ref_ids"].tolist(), new_case["sides_ref"].tolist())}
        pair_all = paired()
        pair_left = paired({e: not side_by_env[e] for e in side_by_env})
        pair_right = paired({e: side_by_env[e] for e in side_by_env})
        run = {"seed": seed, "new": _without_arrays(new_case),
               "old": _without_arrays(old_case),
               "paired": pair_all, "paired_left": pair_left,
               "paired_right": pair_right}
        runs.append(run)
        overall_pairs.append(pair_all)
        left_pairs.append(pair_left)

    aggregate = {
        "seeds": seeds,
        "overall": aggregate_pairs(overall_pairs),
        "left": aggregate_pairs(left_pairs),
    }

    return {
        "task": args.task,
        "checkpoint": args.checkpoint,
        "num_envs": n,
        "settle_s": SETTLE_S,
        "hold_s": HOLD_S,
        "criteria": {
            "mean_swing_force_lt": 1.0, "max_tilt_lt": TILT_MAX,
            "z_min": Z_MIN, "support_fraction_min": SUPPORT_FRACTION_MIN,
        },
        "runs": runs,
        "paired_aggregate": aggregate,
    }


def _without_arrays(case: dict) -> dict:
    return {k: v for k, v in case.items()
            if k not in ("held", "ttf", "ref_ids", "sides_ref")}


def aggregate_pairs(pairs) -> dict:
    """Aggregate paired counts; delta = (b - c) / n with a 95% CI.

    ``pairs`` is a list of per-seed dicts with ``n``, ``new_only_held`` and
    ``old_only_held``. The variance is the paired-binary variance
    ``(b + c - (b - c)^2 / n) / n^2``.
    """
    n = sum(int(p.get("n", 0)) for p in pairs)
    if n == 0:
        return {"n": 0}
    b = sum(int(p.get("new_only_held", 0)) for p in pairs)
    c = sum(int(p.get("old_only_held", 0)) for p in pairs)
    delta = (b - c) / n
    se = (((b + c) - (b - c) ** 2 / n) / n ** 2) ** 0.5
    return {"n": n, "new_only_held": b, "old_only_held": c,
            "delta": delta, "ci95": 1.96 * se}


def print_report(result: dict) -> None:
    print(f"checkpoint {result['checkpoint']}  envs {result['num_envs']}")
    for run in result["runs"]:
        print(f"=== seed {run['seed']} ===")
        for case in ("new", "old"):
            block = run[case]
            print(f"  [{block['label']}] refs {block['reference_envs']}")
            for side in ("overall", "right", "left"):
                row = block[side]
                if not row.get("envs"):
                    continue
                print(f"    {side:7s} n={row['envs']:3d} "
                      f"hold={row['hold_rate']:.3f} ({row['held_count']}) "
                      f"ttf={row['ttf_mean_s']:.2f}/"
                      f"{row['ttf_median_s']:.2f}s swing="
                      f"{row['mean_swing_force']['mean']:.2f}N tilt="
                      f"{row['max_tilt_deg']['mean']:.1f}deg supFrac="
                      f"{row['support_fraction']['mean']:.2f} z="
                      f"{row['trunk_z_mean']:.3f}")
        for label in ("paired", "paired_left", "paired_right"):
            print(f"  {label}: {run[label]}")
    print("paired aggregate:", result["paired_aggregate"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--seeds", default="42,43,44",
                    help="comma-separated seeds; each case reseeds before "
                         "reset so new/old are paired env by env")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default="/tmp/root_hold.json")
    args = ap.parse_args(argv)
    result = run(args)
    print_report(result)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n",
                              encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
