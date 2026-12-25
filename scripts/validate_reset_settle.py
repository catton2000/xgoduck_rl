"""Corrected settle check for the fixed single-leg reference reset.

The gate's 25/100-step check used zero actions, which in this action space are
the HOME stand targets (the BAM pulls the robot into a two-foot stand). This
script holds the REFERENCE JOINT TARGETS as the action instead, and also runs
two controls on the same fixed reset state:

  * ``reference``: raw action = (q_ref - default_joint_pos) / scale, i.e. the
    BAM target is the reference pose itself;
  * ``zero``: zero action (HOME stand targets), reproducing the old behavior;
  * ``policy``: the existing model_6000 policy (trained on the old reset).

Metrics for the reference-start envs, every step for 100 steps: support/swing
foot force, support/swing sole height, root roll error vs +/-22.1 deg, trunk z.
First failure is support < 1 N, swing > 1 N, swing sole < 10 mm,
|roll error| > 5 deg, or trunk z < 0.12 m.

Verdict: the reference start is viable if, with the reference targets held,
there are no inversions at steps 1-5 and at least ~90% of reference starts are
still support-loaded/swing-unloaded at step 25 (0.5 s). A gradual fall after
~0.5-1 s is expected and is the policy's job.

Run on the box:
    .venv/bin/python scripts/validate_reset_settle.py --num-envs 128 \
        --device cuda:1 --checkpoint <run>/model_6000.pt \
        --out /tmp/reset_settle.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_reset_consistency as diag  # noqa: E402

TASK = "Mjlab-SingleLeg-Flat-XgoDuck"
STEPS = 100
ROLL_TOL_DEG = 5.0
Z_MIN = 0.12
SOLE_MIN_MM = 10.0
VALID_AT_25 = 0.9


def _force_command(env, right_mask):
    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None
    env._single_leg_command_forced = True
    term._lift_scale[:] = 1.0
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = right_mask.to(torch.float32)


def _measure_refs(mdp, env, asset, right_cmd):
    sole = mdp.toe_z(env, asset)
    force = mdp._foot_force_norm(env)
    support_f, swing_f = diag._support_swing(force, right_cmd)
    support_s, swing_s = diag._support_swing(sole, right_cmd)
    roll = diag._roll_deg(asset.data.root_link_quat_w)
    target = torch.where(
        right_cmd, torch.full_like(roll, 21.8), torch.full_like(roll, -21.8))
    z = (asset.data.root_link_pos_w[:, 2]
         - env.scene.terrain.env_origins[:, 2])
    return {
        "support_force": support_f,
        "swing_force": swing_f,
        "support_sole": support_s,
        "swing_sole": swing_s,
        "roll_err": roll - target,
        "trunk_z": z,
    }


def _records_to_tensors(records, key):
    return torch.stack([r[key] for r in records], dim=0)  # (T+1, Nref)


def _first_failure(records) -> torch.Tensor:
    f = _records_to_tensors(records, "support_force")
    sf = _records_to_tensors(records, "swing_force")
    ws = _records_to_tensors(records, "swing_sole")
    re = _records_to_tensors(records, "roll_err")
    z = _records_to_tensors(records, "trunk_z")
    fail = ((f < 1.0) | (sf > 1.0) | (ws < SOLE_MIN_MM / 1000.0)
            | (re.abs() > ROLL_TOL_DEG) | (z < Z_MIN))
    has = fail.any(dim=0)
    first = torch.where(
        has, fail.to(torch.long).argmax(dim=0),
        torch.full((fail.shape[1],), fail.shape[0], dtype=torch.long,
                   device=fail.device))
    return first, fail


def _side_summary(records, right_cmd_ref, ref_side, dt):
    first, fail = _first_failure(records)
    mask = ref_side
    out = {"envs": int(mask.sum())}
    if not bool(mask.any()):
        return out
    t = first[mask].double() * dt
    sup = _records_to_tensors(records, "support_force")[:, mask]
    sw = _records_to_tensors(records, "swing_force")[:, mask]
    ss = _records_to_tensors(records, "support_sole")[:, mask] * 1000.0
    ws = _records_to_tensors(records, "swing_sole")[:, mask] * 1000.0
    re = _records_to_tensors(records, "roll_err")[:, mask]
    z = _records_to_tensors(records, "trunk_z")[:, mask]
    inverted = (sup < 1.0) & (sw > 1.0)
    loaded = (sup > 1.0) & (sw < 1.0)
    out.update({
        "time_to_first_failure_s": {
            "mean": float(t.mean()),
            "median": float(t.median()),
            "p90": float(torch.quantile(t, 0.9)),
        },
        "inverted_any_step_1_5": int(inverted[1:6].any(dim=0).sum()),
        "inverted_any_step_all": int(inverted.any(dim=0).sum()),
        "valid_fraction": {
            str(step): float(loaded[step].double().mean())
            for step in (10, 25, 50, 100)},
        "state": {
            str(step): {
                "support_force_mean": float(sup[step].mean()),
                "swing_force_mean": float(sw[step].mean()),
                "support_sole_mm_mean": float(ss[step].mean()),
                "swing_sole_mm_mean": float(ws[step].mean()),
                "roll_err_deg_mean": float(re[step].mean()),
                "trunk_z_mean": float(z[step].mean()),
            }
            for step in (10, 25, 50, 100)
        },
    })
    return out


def _reference_action(env, right_cmd, left_ov, right_ov, policy_names,
                      default_by_name):
    am = env.action_manager.get_term("joint_pos")
    target_names = list(am._target_names)
    n = env.num_envs
    desired = torch.zeros(n, len(target_names), device=env.device)
    left_vals = {policy_names[i]: v for i, v in left_ov.items()}
    right_vals = {policy_names[i]: v for i, v in right_ov.items()}
    for j, name in enumerate(target_names):
        lv = left_vals.get(name, default_by_name.get(name, 0.0))
        rv = right_vals.get(name, default_by_name.get(name, 0.0))
        desired[:, j] = torch.where(
            right_cmd,
            torch.full((n,), float(rv), device=env.device),
            torch.full((n,), float(lv), device=env.device))
    offset = am._offset
    scale = am._scale
    if not isinstance(offset, torch.Tensor):
        offset = torch.full_like(desired, float(offset))
    if not isinstance(scale, torch.Tensor):
        scale = float(scale)
    return (desired - offset) / scale


def run(args) -> dict:
    from dataclasses import asdict

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab_microduck import single_leg_assist
    from mjlab_microduck.tasks import single_leg_mdp as mdp
    from mjlab_microduck.tasks.single_leg_helpers import (
        load_keyframes, reference_root)
    from rsl_rl.runners import OnPolicyRunner

    cfg = load_env_cfg(args.task, play=True)
    cfg.scene.num_envs = int(args.num_envs)
    cfg.episode_length_s = 120.0
    if "single_leg_assist" in cfg.curriculum:
        cfg.curriculum.pop("single_leg_assist", None)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    single_leg_assist.set_scale(0.0)
    n = int(env.num_envs)
    right_cmd = torch.arange(n, device=env.device) < (n // 2)
    _force_command(env, right_cmd)

    agent_cfg = load_rl_cfg(args.task)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task) or OnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=args.device)
    runner.load(args.checkpoint, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
    obs_reset = wrapped.reset()
    if isinstance(obs_reset, tuple):
        obs_reset = obs_reset[0]
    single_leg_assist.set_scale(0.0)
    env._single_leg_command_forced = True
    term = env.command_manager.get_term("twist")
    term._lift_scale[:] = 1.0
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = right_cmd.to(torch.float32)

    asset = env.scene["robot"]
    kf = load_keyframes()
    poses = diag._reference_poses(mdp, env, asset, kf)
    q = diag._policy_joint_pos(asset, mdp.POLICY_JOINT_NAMES)
    class_index, _ = diag._classify(q, poses)
    reference = class_index != diag.CLASSES.index("home")
    ref_ids = torch.nonzero(reference, as_tuple=False).squeeze(1)
    ref_right = right_cmd[ref_ids]
    snap = diag._capture(asset)
    dt = float(env.step_dt)

    left_ov = reference_root(kf, False)["joint_overrides"]
    right_ov = reference_root(kf, True)["joint_overrides"]
    default_by_name = {
        name: float(mdp._servo_default_joint_pos(env, asset)[0, i])
        for i, name in enumerate(mdp.POLICY_JOINT_NAMES)}
    ref_action = _reference_action(
        env, right_cmd, left_ov, right_ov, mdp.POLICY_JOINT_NAMES,
        default_by_name)
    zero_action = torch.zeros(n, env.action_manager.total_action_dim,
                              device=env.device)

    def measure():
        full = _measure_refs(mdp, env, asset, right_cmd)
        return {k: v[ref_ids] for k, v in full.items()}

    def run_mode(name: str) -> dict:
        diag._restore(env, asset, snap)
        env.action_manager.reset()
        if name == "policy":
            obs = obs_reset
        records = [measure()]
        for _ in range(STEPS):
            if name == "policy":
                obs, _, _, _ = wrapped.step(policy(obs))
            elif name == "zero":
                env.step(zero_action)
            else:
                env.step(ref_action)
            records.append(measure())
        return {
            "right": _side_summary(records, ref_right, ref_right, dt),
            "left": _side_summary(records, ref_right, ~ref_right, dt),
        }

    modes = {}
    for name in ("reference", "zero", "policy"):
        modes[name] = run_mode(name)

    ref_ok = (
        modes["reference"]["right"].get("inverted_any_step_1_5", 1) == 0
        and modes["reference"]["left"].get("inverted_any_step_1_5", 1) == 0
        and modes["reference"]["right"].get("valid_fraction", {}).get("25", 0.0)
        >= VALID_AT_25
        and modes["reference"]["left"].get("valid_fraction", {}).get("25", 0.0)
        >= VALID_AT_25
        and modes["reference"]["right"].get(
            "time_to_first_failure_s", {}).get("mean", 0.0) >= 0.5
        and modes["reference"]["left"].get(
            "time_to_first_failure_s", {}).get("mean", 0.0) >= 0.5)

    return {
        "task": args.task,
        "device": str(args.device),
        "checkpoint": args.checkpoint,
        "num_envs": n,
        "reference_envs": int(reference.sum()),
        "reference_right": int(ref_right.sum()),
        "reference_left": int((~ref_right).sum()),
        "dt_s": dt,
        "criteria": {
            "roll_tol_deg": ROLL_TOL_DEG, "z_min_m": Z_MIN,
            "swing_sole_min_mm": SOLE_MIN_MM,
            "valid_at_25": VALID_AT_25,
        },
        "modes": modes,
        "gate": {"reference_start_viable": bool(ref_ok)},
    }


def print_report(result: dict) -> None:
    print(f"envs {result['num_envs']}, reference starts "
          f"{result['reference_envs']} (R {result['reference_right']}, "
          f"L {result['reference_left']})")
    for mode, block in result["modes"].items():
        print(f"=== {mode} ===")
        for side in ("right", "left"):
            row = block[side]
            if not row.get("envs"):
                continue
            t = row["time_to_first_failure_s"]
            print(f"  {side:5s} n={row['envs']} first-fail mean "
                  f"{t['mean']:.2f}s median {t['median']:.2f}s p90 "
                  f"{t['p90']:.2f}s; inv(1-5)={row['inverted_any_step_1_5']} "
                  f"inv(all)={row['inverted_any_step_all']}; valid "
                  f"10/25/50/100={row['valid_fraction']}")
            for step in ("10", "25", "50", "100"):
                s = row["state"][step]
                print(f"    t={step:>3}: supF={s['support_force_mean']:.2f} "
                      f"swF={s['swing_force_mean']:.2f} supSole="
                      f"{s['support_sole_mm_mean']:+.1f} swSole="
                      f"{s['swing_sole_mm_mean']:+.1f} rollErr="
                      f"{s['roll_err_deg_mean']:+.1f} z="
                      f"{s['trunk_z_mean']:.3f}")
    print("gate:", result["gate"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default="/tmp/reset_settle.json")
    args = ap.parse_args(argv)
    result = run(args)
    print_report(result)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n",
                              encoding="utf-8")
    return 0 if result["gate"]["reference_start_viable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
