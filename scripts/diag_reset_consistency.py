"""Is the single-leg reference reset physically consistent with the command?

``reset_to_single_leg_stance`` writes the measured reference joint angles with
an upright root (<=1 deg noise), dropping the measured +22.1 deg roll and
+/-8.8 mm lateral shift. It also chooses the reference side from the env index
(``arange(k) % 2``), not from the commanded support side.

This diagnostic builds the play env (assist off), resets, classifies each env's
reset pose (HOME / left-ref / right-ref) from the 14 policy-order joint
positions, and measures foot forces and sole heights at reset and after one
zero-action step.

``--repair`` re-poses only the reference-start envs on the SAME captured reset
state, one variable at a time:
  * ``none`` — baseline (no repair);
  * ``root`` — apply the measured root roll (+/-22.1 deg) and lateral shift
    (+/-8.8 mm) to the reference starts; the roll sign is swept per pose and
    the best (support loaded, swing up) is used;
  * ``side`` — keep the upright root but rewrite mismatched reference starts
    with the other reference pose (matching the command side);
  * ``both`` — side matching followed by root repair.

It changes nothing in the environment configuration.

Run on the box:
    .venv/bin/python scripts/diag_reset_consistency.py --num-envs 128 \
        --device cuda:1 --repair none|root|side|both
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

TASK = "Mjlab-SingleLeg-Flat-XgoDuck"
CLASSES = ("home", "left_ref", "right_ref")
# Current measured reference root. The repair mode only sweeps roll/shift;
# x/pitch were added after the repair matrix and are not re-posed there.
ROLL_DEG = 21.8
SHIFT_M = 0.0305


def _policy_joint_pos(asset, policy_names) -> torch.Tensor:
    names = list(asset.joint_names)
    ids = [names.index(name) for name in policy_names]
    return asset.data.joint_pos[:, ids]


def _reference_poses(mdp, env, asset, keyframes):
    """(HOME, left-ref, right-ref), each (14,) in policy order."""
    stand = mdp._servo_default_joint_pos(env, asset)[0].clone()
    poses = []
    for ref in (None, "left", "right"):
        pose = stand.clone()
        if ref is not None:
            for index, value in keyframes[ref]["joint_overrides"].items():
                pose[int(index)] = float(value)
        poses.append(pose)
    return poses


def _classify(q: torch.Tensor, poses):
    distances = torch.stack(
        [(q - pose).norm(dim=-1) for pose in poses], dim=1)
    sorted_d, order = distances.sort(dim=1)
    return order[:, 0], sorted_d[:, 1] - sorted_d[:, 0]


def _roll_deg(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.rad2deg(torch.atan2(
        2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def _roll_quat(angle_rad: torch.Tensor) -> torch.Tensor:
    half = angle_rad * 0.5
    return torch.stack([
        torch.cos(half), torch.sin(half), torch.zeros_like(half),
        torch.zeros_like(half)], dim=-1)


def _capture(asset) -> dict:
    return {
        "root": torch.cat([
            asset.data.root_link_pos_w,
            asset.data.root_link_quat_w,
            asset.data.root_link_lin_vel_w,
            asset.data.root_link_ang_vel_w,
        ], dim=-1).clone(),
        "joint_pos": asset.data.joint_pos.clone(),
        "joint_vel": asset.data.joint_vel.clone(),
    }


def _refresh(env) -> None:
    env.sim.forward()
    for sensor in env.scene.sensors.values():
        sensor.reset()


def _restore(env, asset, snap: dict, env_ids=None) -> None:
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    asset.write_root_state_to_sim(snap["root"][env_ids], env_ids=env_ids)
    asset.write_joint_state_to_sim(
        snap["joint_pos"][env_ids], snap["joint_vel"][env_ids],
        env_ids=env_ids)
    _refresh(env)


def _repair_root(env, asset, snap, env_ids, pose: str,
                 roll_deg: float) -> None:
    root = snap["root"][env_ids].clone()
    angle = torch.full((len(env_ids),), math.radians(roll_deg),
                       device=env.device)
    root[:, 3:7] = _quat_mul(_roll_quat(angle), root[:, 3:7])
    shift = SHIFT_M if pose == "left_ref" else -SHIFT_M
    root[:, 1] += shift
    asset.write_root_state_to_sim(root, env_ids=env_ids)
    _refresh(env)


def _repair_side(env, asset, snap, env_ids, poses_policy,
                 policy_to_asset, other_pose: str) -> None:
    joint_pos = snap["joint_pos"][env_ids].clone()
    joint_pos[:, policy_to_asset] = poses_policy[other_pose].unsqueeze(0)
    asset.write_joint_state_to_sim(
        joint_pos, snap["joint_vel"][env_ids], env_ids=env_ids)
    _refresh(env)


def _pitch_deg(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.rad2deg(torch.asin(
        (2.0 * (w * y - z * x)).clamp(-1.0, 1.0)))


def _measure(mdp, env, asset) -> dict:
    ids, _ = asset.find_sites(["left_foot", "right_foot"],
                              preserve_order=True)
    origin = env.scene.terrain.env_origins
    site_z = (asset.data.site_pos_w[:, list(ids), 2]
              - origin[:, None, 2])
    return {
        "site": site_z,
        "sole": mdp.toe_z(env, asset),
        "force": mdp._foot_force_norm(env),
        "roll_deg": _roll_deg(asset.data.root_link_quat_w),
        "pitch_deg": _pitch_deg(asset.data.root_link_quat_w),
        # root_link_pos_w is already in each env's local frame (the env origin
        # is added by the scene only for world-frame quantities); subtract the
        # terrain z (zero on the flat plane) for the height above ground.
        "root_x": asset.data.root_link_pos_w[:, 0],
        "root_y": asset.data.root_link_pos_w[:, 1],
        "root_z": asset.data.root_link_pos_w[:, 2] - origin[:, 2],
    }


def _support_swing(values: torch.Tensor, right_cmd: torch.Tensor):
    support_idx = right_cmd.long()
    swing_idx = 1 - support_idx
    support = values.gather(1, support_idx.view(-1, 1)).squeeze(1)
    swing = values.gather(1, swing_idx.view(-1, 1)).squeeze(1)
    return support, swing


def _cell(measure: dict, mask: torch.Tensor, right_cmd: torch.Tensor) -> dict:
    if not bool(mask.any()):
        return {"envs": 0}
    sole = measure["sole"][mask]
    site = measure["site"][mask]
    force = measure["force"][mask]
    cmd = right_cmd[mask]
    support_f, swing_f = _support_swing(force, cmd)
    support_sole, swing_sole = _support_swing(sole, cmd)
    support_site, swing_site = _support_swing(site, cmd)
    inverted = (support_f < 1.0) & (swing_f > 1.0)
    return {
        "envs": int(mask.sum()),
        "inverted": int(inverted.sum()),
        "inverted_rate": float(inverted.double().mean()),
        "support_unloaded": int((support_f < 1.0).sum()),
        "both_unloaded": int(((support_f < 1.0) & (swing_f < 1.0)).sum()),
        "support_force_mean": float(support_f.mean()),
        "swing_force_mean": float(swing_f.mean()),
        "support_sole_mm_mean": float(support_sole.mean() * 1000.0),
        "swing_sole_mm_mean": float(swing_sole.mean() * 1000.0),
        "support_site_mm_mean": float(support_site.mean() * 1000.0),
        "swing_site_mm_mean": float(swing_site.mean() * 1000.0),
        "root_roll_deg_mean": float(measure["roll_deg"][mask].mean()),
        "root_z_mean": float(measure["root_z"][mask].mean()),
    }


def _tables(measure, class_eff, right_cmd) -> dict:
    out = {}
    for name in CLASSES:
        out[name] = {}
        for side, side_mask in (
                ("left_cmd", ~right_cmd), ("right_cmd", right_cmd)):
            out[name][side] = _cell(
                measure, (class_eff == CLASSES.index(name)) & side_mask,
                right_cmd)
    return out


def _mirror_pose(right_pose: torch.Tensor) -> torch.Tensor:
    """Mirror the right-support pose to a left-support pose (policy order)."""
    mirrored = right_pose.clone()
    mirrored[0:5] = -right_pose[9:14]
    mirrored[9:14] = -right_pose[0:5]
    mirrored[5] = right_pose[5]      # neck pitch copied
    mirrored[6] = right_pose[6]      # head pitch copied
    mirrored[7] = -right_pose[7]     # head yaw negated
    mirrored[8] = -right_pose[8]     # head roll negated
    return mirrored


def _write_combo(env, asset, snap, ids, pose, policy_to_asset,
                 roll_deg: float, z_abs: float, y_shift: float) -> None:
    joint_pos = snap["joint_pos"][ids].clone()
    joint_pos[:, policy_to_asset] = pose.unsqueeze(0)
    asset.write_joint_state_to_sim(
        joint_pos, snap["joint_vel"][ids], env_ids=ids)
    root = snap["root"][ids].clone()
    angle = torch.full((len(ids),), math.radians(roll_deg),
                       device=env.device)
    root[:, 3:7] = _quat_mul(_roll_quat(angle), root[:, 3:7])
    root[:, 2] = z_abs
    root[:, 1] += y_shift
    asset.write_root_state_to_sim(root, env_ids=ids)
    _refresh(env)


def _combo_measure(mdp, env, asset, ids) -> dict:
    sole = mdp.toe_z(env, asset)[ids]
    force = mdp._foot_force_norm(env)[ids]
    return {
        "left_sole_mm": float(sole[:, 0].mean() * 1000.0),
        "right_sole_mm": float(sole[:, 1].mean() * 1000.0),
        "left_force": float(force[:, 0].mean()),
        "right_force": float(force[:, 1].mean()),
    }


def _valid_left(row: dict) -> bool:
    return (row["left_force"] > 1.0 and abs(row["left_sole_mm"]) <= 2.0
            and row["right_force"] < 1.0 and row["right_sole_mm"] > 10.0)


def _valid_right(row: dict) -> bool:
    return (row["right_force"] > 1.0 and abs(row["right_sole_mm"]) <= 2.0
            and row["left_force"] < 1.0 and row["left_sole_mm"] > 10.0)


def _sweep_left(mdp, env, asset, snap, ids, poses, policy_to_asset, ref_z):
    rolls = (-22.1, -18.0, -14.0, -10.0, 0.0, 22.1)
    z_offsets = (-20, -15, -10, -5, 0, 5, 10, 15, 20)
    shifts = (8.8, 0.0, -8.8)
    out = {}
    for pose_name, pose in poses.items():
        rows = []
        for roll in rolls:
            for z_off in z_offsets:
                for shift in shifts:
                    _write_combo(env, asset, snap, ids, pose, policy_to_asset,
                                 roll, ref_z + z_off / 1000.0,
                                 shift / 1000.0)
                    m = _combo_measure(mdp, env, asset, ids)
                    rows.append({"pose": pose_name, "roll_deg": roll,
                                 "z_off_mm": z_off, "y_shift_mm": shift,
                                 **m})
        valid = [r for r in rows if _valid_left(r)]
        near = min(rows, key=lambda r: (abs(r["left_sole_mm"]) / 1000.0
                                        + r["right_force"]))
        out[pose_name] = {
            "rows": rows,
            "valid": valid,
            "near_miss": near,
            "valid_count": len(valid),
        }
    return out


def _sweep_right(mdp, env, asset, snap, ids, pose, policy_to_asset, ref_z):
    z_offsets = (-20, -15, -10, -5, 0, 5, 10, 15, 20)
    shifts = (8.8, 0.0, -8.8)
    rows = []
    for z_off in z_offsets:
        for shift in shifts:
            _write_combo(env, asset, snap, ids, pose, policy_to_asset,
                         22.1, ref_z + z_off / 1000.0, shift / 1000.0)
            m = _combo_measure(mdp, env, asset, ids)
            rows.append({"pose": "json_right", "roll_deg": 22.1,
                         "z_off_mm": z_off, "y_shift_mm": shift, **m})
    valid = [r for r in rows if _valid_right(r)]
    near = min(rows, key=lambda r: (abs(r["right_sole_mm"]) / 1000.0
                                    + r["left_force"]))
    return {"rows": rows, "valid": valid, "near_miss": near,
            "valid_count": len(valid)}


def run_pose_sweep(args) -> dict:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from mjlab_microduck import single_leg_assist
    from mjlab_microduck.tasks import single_leg_mdp as mdp
    from mjlab_microduck.tasks.single_leg_helpers import load_keyframes

    cfg = load_env_cfg(args.task, play=True)
    cfg.scene.num_envs = int(args.num_envs)
    cfg.episode_length_s = 60.0
    if "single_leg_assist" in cfg.curriculum:
        cfg.curriculum.pop("single_leg_assist", None)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    single_leg_assist.set_scale(0.0)

    env.reset()
    single_leg_assist.set_scale(0.0)
    asset = env.scene["robot"]
    keyframes = load_keyframes()
    poses_policy = _reference_poses(mdp, env, asset, keyframes)
    asset_names = list(asset.joint_names)
    policy_to_asset = [asset_names.index(name)
                       for name in mdp.POLICY_JOINT_NAMES]

    q = _policy_joint_pos(asset, mdp.POLICY_JOINT_NAMES)
    class_index, _ = _classify(q, poses_policy)
    cmd = env.command_manager.get_command("twist")
    right_cmd = cmd[:, 1] >= 0.5
    snap = _capture(asset)

    left_ids = torch.nonzero(
        (class_index == CLASSES.index("left_ref")) & ~right_cmd,
        as_tuple=False).squeeze(1)
    right_ids = torch.nonzero(
        (class_index == CLASSES.index("right_ref")) & right_cmd,
        as_tuple=False).squeeze(1)
    if left_ids.numel() == 0 or right_ids.numel() == 0:
        raise RuntimeError(
            f"need left_ref+left and right_ref+right envs; got "
            f"{int(left_ids.numel())}/{int(right_ids.numel())}")

    json_left = poses_policy[CLASSES.index("left_ref")]
    json_right = poses_policy[CLASSES.index("right_ref")]
    mirror = _mirror_pose(json_right)
    ref_z = float(keyframes["left"]["trunk_z"])

    left = _sweep_left(mdp, env, asset, snap, left_ids,
                       {"json_left": json_left, "mirror_right": mirror},
                       policy_to_asset, ref_z)
    right = _sweep_right(mdp, env, asset, snap, right_ids, json_right,
                         policy_to_asset, ref_z)

    return {
        "task": args.task,
        "device": str(args.device),
        "num_envs": int(env.num_envs),
        "left_envs": int(left_ids.numel()),
        "right_envs": int(right_ids.numel()),
        "ref_trunk_z_m": ref_z,
        "left": left,
        "right": right,
    }


def print_pose_sweep(result: dict) -> None:
    print(f"left envs {result['left_envs']}, right envs "
          f"{result['right_envs']}, ref trunk z {result['ref_trunk_z_m']:.4f}")

    def dump(label, block):
        valid = block["valid"]
        near = block["near_miss"]
        print(f"[{label}] valid {block['valid_count']}")
        for row in valid[:8]:
            print(f"  roll {row['roll_deg']:+.1f}  dz {row['z_off_mm']:+d} mm  "
                  f"dy {row['y_shift_mm']:+.1f} mm  "
                  f"Lsole {row['left_sole_mm']:+.1f} mm Lf "
                  f"{row['left_force']:.2f} N  Rsole "
                  f"{row['right_sole_mm']:+.1f} mm Rf {row['right_force']:.2f} N")
        print(f"  near miss: roll {near['roll_deg']:+.1f} dz "
              f"{near['z_off_mm']:+d} mm dy {near['y_shift_mm']:+.1f} mm  "
              f"Lsole {near['left_sole_mm']:+.1f} mm Lf {near['left_force']:.2f} "
              f"N  Rsole {near['right_sole_mm']:+.1f} mm Rf "
              f"{near['right_force']:.2f} N")

    for name, block in result["left"].items():
        dump(f"left {name}", block)
    dump("right json_right @ +22.1", result["right"])


def run(args) -> dict:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from mjlab_microduck import single_leg_assist
    from mjlab_microduck.tasks import single_leg_mdp as mdp
    from mjlab_microduck.tasks.single_leg_helpers import load_keyframes

    cfg = load_env_cfg(args.task, play=True)
    cfg.scene.num_envs = int(args.num_envs)
    cfg.episode_length_s = 60.0
    if "single_leg_assist" in cfg.curriculum:
        cfg.curriculum.pop("single_leg_assist", None)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    single_leg_assist.set_scale(0.0)

    env.reset()
    single_leg_assist.set_scale(0.0)
    assert float(single_leg_assist.current_scale()) == 0.0

    asset = env.scene["robot"]
    n = int(env.num_envs)
    keyframes = load_keyframes()
    poses_policy = _reference_poses(mdp, env, asset, keyframes)
    pose_by_name = {"home": poses_policy[0],
                    "left_ref": poses_policy[1],
                    "right_ref": poses_policy[2]}
    asset_names = list(asset.joint_names)
    policy_to_asset = [asset_names.index(name)
                       for name in mdp.POLICY_JOINT_NAMES]

    q = _policy_joint_pos(asset, mdp.POLICY_JOINT_NAMES)
    class_index, margin = _classify(q, poses_policy)
    class_index = class_index.detach()
    cmd = env.command_manager.get_command("twist")
    right_cmd = cmd[:, 1] >= 0.5
    snap = _capture(asset)

    class_side = torch.where(
        class_index == CLASSES.index("left_ref"),
        torch.zeros(n, dtype=torch.bool, device=env.device),
        torch.ones(n, dtype=torch.bool, device=env.device))
    is_reference = class_index != CLASSES.index("home")
    mismatch = is_reference & (class_side != right_cmd)

    # Root-roll sign sweep on the ORIGINAL classes: which sign loads the
    # support foot and unloads the swing foot for each reference pose?
    sweep = {}
    for pose in ("left_ref", "right_ref"):
        ids = torch.nonzero(class_index == CLASSES.index(pose),
                            as_tuple=False).squeeze(1)
        sweep[pose] = {}
        if ids.numel() == 0:
            continue
        for sign in (+1.0, -1.0):
            _restore(env, asset, snap)
            _repair_root(env, asset, snap, ids, pose, sign * ROLL_DEG)
            m = _measure(mdp, env, asset)
            force = m["force"][ids]
            cmd_ids = right_cmd[ids]
            rows = {}
            for label, mask in (("left_cmd", ~cmd_ids),
                                ("right_cmd", cmd_ids)):
                if bool(mask.any()):
                    support, swing = _support_swing(force[mask], cmd_ids[mask])
                    rows[label] = {
                        "envs": int(mask.sum()),
                        "support_force_mean": float(support.mean()),
                        "swing_force_mean": float(swing.mean()),
                        "support_loaded": bool(float(support.mean()) > 1.0),
                    }
                else:
                    rows[label] = {"envs": 0}
            sweep[pose][f"{sign:+.0f}"] = rows
    def _sign_score(cells: dict):
        # Prefer the sign that loads the support foot for the MOST command
        # sides, then the largest total support load, then the least swing
        # load. With no loaded side it falls back to the least wrong-foot
        # load; a fully floating pose must not "win" over an inverted one.
        sides = [row for row in cells.values() if row.get("envs")]
        loaded = sum(1 for row in sides if row["support_loaded"])
        support = sum(row["support_force_mean"] for row in sides)
        swing = sum(row["swing_force_mean"] for row in sides)
        return (loaded, support, -swing)

    best_sign = {}
    for pose, signs in sweep.items():
        if signs:
            best_sign[pose] = max(signs, key=lambda key: _sign_score(signs[key]))

    def effective_classes(name: str):
        eff = class_index.clone()
        if name in ("side", "both"):
            eff[mismatch] = torch.where(
                right_cmd[mismatch],
                torch.full_like(eff[mismatch], CLASSES.index("right_ref")),
                torch.full_like(eff[mismatch], CLASSES.index("left_ref")))
        return eff

    def prepare(name: str):
        _restore(env, asset, snap)
        if name in ("side", "both") and bool(mismatch.any()):
            ids = torch.nonzero(mismatch, as_tuple=False).squeeze(1)
            other = torch.where(
                class_index[ids] == CLASSES.index("left_ref"),
                torch.full_like(class_index[ids], CLASSES.index("right_ref")),
                torch.full_like(class_index[ids], CLASSES.index("left_ref")))
            for other_index, pose_name in (
                    (CLASSES.index("left_ref"), "left_ref"),
                    (CLASSES.index("right_ref"), "right_ref")):
                sel = ids[other == other_index]
                if sel.numel():
                    _repair_side(env, asset, snap, sel, pose_by_name,
                                 policy_to_asset, pose_name)
        if name in ("root", "both"):
            eff = effective_classes(name)
            for pose in ("left_ref", "right_ref"):
                ids = torch.nonzero(eff == CLASSES.index(pose),
                                    as_tuple=False).squeeze(1)
                if ids.numel():
                    sign = float(best_sign.get(pose, "+1"))
                    _repair_root(env, asset, snap, ids, pose, sign * ROLL_DEG)

    action = torch.zeros(n, env.action_manager.total_action_dim,
                         device=env.device)
    names = (("none", "root", "side", "both")
             if args.repair == "all" else (args.repair,))
    variants = {}
    for name in names:
        prepare(name)
        reset_m = _measure(mdp, env, asset)
        eff = effective_classes(name)
        reset_tables = _tables(reset_m, eff, right_cmd)
        env.step(action)
        after_m = _measure(mdp, env, asset)
        after_tables = _tables(after_m, eff, right_cmd)
        variants[name] = {
            "reset": {
                "tables": reset_tables,
                "root_roll_deg_mean": float(reset_m["roll_deg"].mean()),
                "root_roll_deg_max_abs": float(reset_m["roll_deg"].abs().max()),
            },
            "after_one_zero_action_step": {
                "tables": after_tables,
                "root_roll_deg_mean": float(after_m["roll_deg"].mean()),
                "root_roll_deg_max_abs": float(after_m["roll_deg"].abs().max()),
            },
        }

    return {
        "task": args.task,
        "device": str(args.device),
        "num_envs": n,
        "assist_scale": 0.0,
        "roll_deg": ROLL_DEG,
        "shift_m": SHIFT_M,
        "class_counts": {
            name: int((class_index == CLASSES.index(name)).sum())
            for name in CLASSES},
        "class_x_command": {
            name: {
                "left_cmd": int(((class_index == CLASSES.index(name))
                                 & ~right_cmd).sum()),
                "right_cmd": int(((class_index == CLASSES.index(name))
                                  & right_cmd).sum()),
            }
            for name in CLASSES},
        "classification_margin_rad": {
            "mean": float(margin.mean()), "min": float(margin.min())},
        "reference_same_side_envs": int(
            (is_reference & (class_side == right_cmd)).sum()),
        "reference_opposite_side_envs": int(
            (is_reference & (class_side != right_cmd)).sum()),
        "root_sign_sweep": sweep,
        "best_sign": best_sign,
        "variants": variants,
    }


def _print_table(label: str, table: dict) -> None:
    print(f"  [{label}]")
    print("    class/cmd        n  inv supUn bothUn  supF   swF  "
          "supSole  swSole (mm)")
    for name in CLASSES:
        for side in ("left_cmd", "right_cmd"):
            row = table.get(name, {}).get(side, {"envs": 0})
            if not row.get("envs"):
                continue
            print(
                f"    {name:9s}/{side:9s} {row['envs']:4d} "
                f"{row['inverted']:4d} {row['support_unloaded']:5d} "
                f"{row['both_unloaded']:6d} {row['support_force_mean']:5.2f} "
                f"{row['swing_force_mean']:5.2f} "
                f"{row['support_sole_mm_mean']:7.1f} "
                f"{row['swing_sole_mm_mean']:7.1f}")


def print_report(result: dict) -> None:
    print(f"envs {result['num_envs']}  classes {result['class_counts']}  "
          f"margin mean {result['classification_margin_rad']['mean']:.3f} min "
          f"{result['classification_margin_rad']['min']:.3f} rad")
    print(f"reference starts same side "
          f"{result['reference_same_side_envs']}, opposite "
          f"{result['reference_opposite_side_envs']}")
    print(f"root sign sweep: {result['root_sign_sweep']}")
    print(f"best signs: {result['best_sign']}")
    for name, block in result["variants"].items():
        print(f"=== {name} ===")
        print(f" root roll mean {block['reset']['root_roll_deg_mean']:.2f} "
              f"max {block['reset']['root_roll_deg_max_abs']:.2f} deg")
        _print_table("reset", block["reset"]["tables"])
        _print_table("after 1 zero-action step",
                     block["after_one_zero_action_step"]["tables"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--repair",
                    choices=("all", "none", "root", "side", "both"),
                    default="all")
    ap.add_argument("--pose-sweep", action="store_true",
                    help="sweep left/right reference poses over root roll, z "
                         "and y to find a physically consistent start")
    ap.add_argument("--out", default="/tmp/diag_reset_consistency.json")
    args = ap.parse_args(argv)

    if args.pose_sweep:
        result = run_pose_sweep(args)
        print_pose_sweep(result)
    else:
        result = run(args)
        print_report(result)
    text = json.dumps(result, indent=2)
    print(text)
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
