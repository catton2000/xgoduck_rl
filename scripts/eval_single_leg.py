"""Evaluate a single-leg policy: stand -> lift -> hold -> return.

Loads a checkpoint through the task's runner, forces the command, and reports
per-env success, tilt, foot height, support contact and head-ground contact.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from rsl_rl.runners import OnPolicyRunner

from mjlab_microduck.tasks.single_leg_helpers import load_keyframes
from mjlab_microduck.tasks.single_leg_mdp import toe_z

TASK = "Mjlab-SingleLeg-Flat-XgoDuck"


def latest_checkpoint(task: str) -> Path:
    root = Path("logs") / "rsl_rl" / "xgoduck_single_leg"
    paths = list(root.glob("*/model_*.pt"))
    if not paths:
        raise FileNotFoundError(f"no checkpoints under {root}")
    def step(path: Path) -> int:
        return int(path.stem.split("_")[-1])
    return max(paths, key=step)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--hold-s", type=float, default=5.0)
    ap.add_argument("--return-s", type=float, default=3.0)
    ap.add_argument("--lift-scale", type=float, default=1.0,
                    help="curriculum lift scale used by the checkpoint")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--trace", action="store_true",
                    help="print per-step mean/max tilt and swing force")
    ap.add_argument("--joint-check", action="store_true",
                    help="compare the held pose with the keyframe target")
    ap.add_argument("--max-tilt-deg", type=float, default=25.0,
                    help="fall gate on trunk tilt; the CoM-over-support gate "
                         "is the physical one (the stance is ~115 mm wide, so "
                         "a correct single-leg lean is ~16-18 deg)")
    args = ap.parse_args()

    configure_torch_backends()
    env_cfg = load_env_cfg(args.task, play=True)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = args.settle_s + args.hold_s + args.return_s + 4.0
    agent_cfg = load_rl_cfg(args.task)
    checkpoint = Path(args.checkpoint) if args.checkpoint else latest_checkpoint(args.task)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task) or OnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=args.device)
    runner.load(str(checkpoint), map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)

    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None  # keep the forced command
    term._lift_scale[:] = args.lift_scale
    keyframes = load_keyframes()
    stand_z = float(keyframes["stand_z"])
    left_z = float(keyframes["left"]["trunk_z"])
    right_z = float(keyframes["right"]["trunk_z"])
    lift_mm = float(keyframes["lift_mm"])

    n = args.num_envs
    side = torch.zeros(n, dtype=torch.bool, device=args.device)
    side[: n // 2] = True  # right support for the first half
    single_z = torch.where(side, torch.full_like(side, right_z, dtype=torch.float),
                           torch.full_like(side, left_z, dtype=torch.float))
    hold_z_target = stand_z + args.lift_scale * (single_z - stand_z)
    hold_lift_mm = args.lift_scale * lift_mm

    obs = wrapped.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    # `reset()` runs the curriculum, which overwrites _lift_scale with the
    # stage value for common_step_counter=0; set it after the reset.
    term._lift_scale[:] = args.lift_scale
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = side.float()

    asset = env.scene["robot"]
    body_ids, _ = asset.find_bodies(["ankle_left", "ankle_right"])
    body_ids = list(body_ids)
    dt = float(env.step_dt)

    # Pad center in the ankle body frame. The foot SITE sits ~18 mm from the
    # pad center (longitudinally, mirrored between feet), so a site-referenced
    # CoM gate is biased; centre the gate on the real contact patch instead.
    import mujoco
    model = env.sim.mj_model

    def quat_mat(q):
        w, x, y, z = q.unbind(-1)
        return torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ], dim=-1).reshape(q.shape[:-1] + (3, 3))

    pad_local = []
    pad_axes = []
    for j, side_name in enumerate(("left", "right")):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                f"robot/{side_name}_foot_collision")
        mid = int(model.geom_dataid[gid])
        adr = int(model.mesh_vertadr[mid])
        num = int(model.mesh_vertnum[mid])
        verts = torch.tensor(model.mesh_vert[adr:adr + num], device=args.device,
                             dtype=torch.float32)
        Rg = quat_mat(torch.tensor(model.geom_quat[gid], device=args.device,
                                   dtype=torch.float32))
        local = (Rg @ verts.T).T + torch.tensor(
            model.geom_pos[gid], device=args.device, dtype=torch.float32)
        # `local` is already in the ankle body frame.
        pad_local.append(local.mean(dim=0))
        pad_axes.append(Rg)
    pad_local = torch.stack(pad_local)  # (2, 3)
    pad_axes = torch.stack(pad_axes)  # (2, 3, 3), pad axes in the ankle frame
    pad_half = (0.020, 0.027)  # 40 x 54 mm footprint
    ankle_roll_baseline = None
    if args.trace:
        bq = asset.data.body_link_quat_w[:, body_ids, :]
        rolls = []
        for j in range(2):
            q = bq[:, j]
            rolls.append(torch.rad2deg(torch.atan2(
                2 * (q[:, 0] * q[:, 1] + q[:, 2] * q[:, 3]),
                1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))))
        rolls = torch.stack(rolls, dim=1)  # (N, 2) [left, right]
        ankle_roll_baseline = torch.where(side, rolls[:, 1], rolls[:, 0])
        print("reset support-ankle roll baseline per side:",
              float(ankle_roll_baseline[side].mean()),
              float(ankle_roll_baseline[~side].mean()))

    steps_settle = int(round(args.settle_s / dt))
    steps_hold = int(round(args.hold_s / dt))
    steps_return = int(round(args.return_s / dt))

    def run_steps(count: int) -> list[dict]:
        nonlocal obs
        rows = []
        for _ in range(count):
            actions = policy(obs)
            obs, _, _, _ = wrapped.step(actions)
            z = (asset.data.root_link_pos_w[:, 2]
                 - env.scene.terrain.env_origins[:, 2])
            quat = asset.data.root_link_quat_w
            cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
            toe = toe_z(env, asset)
            swing = torch.where(side, toe[:, 0], toe[:, 1])
            support = torch.where(side, toe[:, 1], toe[:, 0])
            forces = env.scene.sensors["feet_ground_contact"].data.force
            head = env.scene.sensors["head_ground_contact"].data.found
            body_quat = asset.data.body_link_quat_w[:, body_ids, :]
            ankle_q = torch.where(side.unsqueeze(1), body_quat[:, 1],
                                  body_quat[:, 0])
            ankle_roll = torch.rad2deg(torch.atan2(
                2 * (ankle_q[:, 0] * ankle_q[:, 1]
                     + ankle_q[:, 2] * ankle_q[:, 3]),
                1 - 2 * (ankle_q[:, 1] ** 2 + ankle_q[:, 2] ** 2)))
            body_pos = asset.data.body_link_pos_w[:, body_ids, :]
            support_xy = torch.where(side.view(-1, 1), body_pos[:, 1, :2],
                                     body_pos[:, 0, :2])
            com_xy = asset.data.root_com_pos_w[:, :2]
            com_dist = (com_xy - support_xy).norm(dim=-1)
            site_ids, _ = asset.find_sites(["left_foot", "right_foot"])
            site_ids = list(site_ids)
            site_xy = asset.data.site_pos_w[:, site_ids, :2]
            support_site_xy = torch.where(side.view(-1, 1),
                                          site_xy[:, 1], site_xy[:, 0])
            com_site_dist = (com_xy - support_site_xy).norm(dim=-1)
            pad_bq = asset.data.body_link_quat_w[:, body_ids, :]
            Rb = quat_mat(pad_bq)
            pad_off = torch.einsum("nbij,bj->nbi", Rb, pad_local)
            pad_centers = (asset.data.body_link_pos_w[:, body_ids, :]
                           + pad_off)
            pad_center_xy = torch.where(
                side.unsqueeze(1),
                pad_centers[:, 1, :2], pad_centers[:, 0, :2])
            com_pad_dist = (com_xy - pad_center_xy).norm(dim=-1)
            # Is the CoM inside the support pad footprint (40 x 54 mm)?
            axes_w = torch.einsum("nbij,bjk->nbik", Rb, pad_axes)
            sup_b = side.long()
            ax = axes_w[torch.arange(axes_w.shape[0], device=axes_w.device),
                        sup_b, :2, 0]
            ay = axes_w[torch.arange(axes_w.shape[0], device=axes_w.device),
                        sup_b, :2, 1]
            ax = ax / ax.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            ay = ay / ay.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            rel = com_xy - pad_center_xy
            pad_dx = (rel * ax).sum(-1)
            pad_dy = (rel * ay).sum(-1)
            com_in_pad = ((pad_dx.abs() < pad_half[0])
                          & (pad_dy.abs() < pad_half[1]))
            # Signed lateral offset from the support ankle, positive = outward
            # (toward the support side), negative = still medial.
            com_dy = ((com_xy[:, 1] - support_xy[:, 1])
                      * torch.where(side, 1.0, -1.0))
            force_n = forces.reshape(forces.shape[0], -1, 3).norm(dim=-1)
            swing_force = torch.where(side, force_n[:, 0], force_n[:, 1])
            rows.append({
                "z": z.detach(),
                "cos_tilt": cos_tilt.detach(),
                "quat": quat.detach(),
                "swing_h": (swing - support).detach(),
                "support_xy": support_xy.detach(),
                "com_dist": com_dist.detach(),
                "com_site_dist": com_site_dist.detach(),
                "com_pad_dist": com_pad_dist.detach(),
                "com_in_pad": com_in_pad.detach(),
                "com_dy": com_dy.detach(),
                "ankle_roll": ankle_roll.detach(),
                "swing_force": swing_force.detach(),
                "support_contact": (forces > 0).any(dim=-1).detach()
                if forces.dim() > 1 else (forces > 0).detach(),
                "head_contact": head.reshape(n, -1).any(dim=-1).detach(),
            })
        return rows

    run_steps(steps_settle)
    hold_rows = run_steps(steps_hold)
    if args.trace:
        for i, row in enumerate(hold_rows):
            if i % max(1, steps_hold // 25) == 0:
                t = torch.rad2deg(torch.acos(row["cos_tilt"].clamp(-1, 1)))
                q = row["quat"]
                roll = torch.rad2deg(torch.atan2(
                    2 * (q[:, 0] * q[:, 1] + q[:, 2] * q[:, 3]),
                    1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)))
                pitch = torch.rad2deg(torch.asin(
                    (2 * (q[:, 0] * q[:, 2] - q[:, 3] * q[:, 1])).clamp(-1, 1)))
                print(f"t={i * dt:4.2f}s z={row['z'].mean():.4f} "
                      f"tilt mean/max={t.mean():5.1f}/{t.max():5.1f} "
                      f"roll={roll.mean():6.1f} pitch={pitch.mean():6.1f} "
                      f"dAnkleRoll={(row['ankle_roll'] - ankle_roll_baseline).mean():6.1f} "
                      f"comDist={row['com_dist'].mean() * 1000:5.1f}mm "
                      f"comDY={row['com_dy'].mean() * 1000:5.1f}mm "
                      f"swingF={row['swing_force'].max():.2f}N "
                      f"q0={[round(float(v), 3) for v in q[0]]}")
    if args.joint_check:
        from mjlab_microduck.tasks.mdp import (
            _servo_default_joint_pos,
            _servo_joint_pos,
        )
        names = [
            "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee",
            "left_ankle", "neck_pitch", "head_pitch", "head_yaw", "head_roll",
            "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee",
            "right_ankle",
        ]
        stand = _servo_default_joint_pos(env, asset).clone()
        qnow = _servo_joint_pos(env, asset)
        left = stand.clone()
        right = stand.clone()
        for idx, value in keyframes["left"]["joint_overrides"].items():
            left[:, int(idx)] = float(value)
        for idx, value in keyframes["right"]["joint_overrides"].items():
            right[:, int(idx)] = float(value)
        selected = torch.where(side.unsqueeze(1), right, left)
        alpha = term.alpha.clamp(0, 1) * args.lift_scale
        target = stand + alpha.unsqueeze(1) * (selected - stand)
        # Env 0 uses keyframe "left" (left support, right swing).
        print("env0 (left support): joint  now  target(scaled)  keyframe")
        for i, name in enumerate(names):
            print(f"{name:16s} {qnow[0, i]:7.3f} {target[0, i]:7.3f} "
                  f"{left[0, i]:7.3f}  err {qnow[0, i] - target[0, i]:+6.3f}")
        print("env16 (right support):")
        for i, name in enumerate(names):
            print(f"{name:16s} {qnow[16, i]:7.3f} {target[16, i]:7.3f} "
                  f"{right[16, i]:7.3f}  err {qnow[16, i] - target[16, i]:+6.3f}")

    term.vel_command_b[:, 0] = 0.0
    return_rows = run_steps(steps_return)

    def summarize(rows, target_z, want_lift: bool, target_lift_mm: float = 0.0):
        z = torch.stack([r["z"] for r in rows])
        cos = torch.stack([r["cos_tilt"] for r in rows])
        swing = torch.stack([r["swing_h"] for r in rows])
        head = torch.stack([r["head_contact"] for r in rows]).any(dim=0)
        tilt = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0))).max(dim=0).values
        last = max(1, len(rows) // 4)  # last quarter of the window
        z_last = z[-last:].mean(dim=0)
        swing_last = swing[-last:].mean(dim=0)
        z_ok = (z_last - target_z).abs() < 0.012
        tilt_ok = tilt < args.max_tilt_deg
        ok = z_ok & tilt_ok & ~head
        if want_lift:
            swing_ok = swing_last > (target_lift_mm / 1000.0) * 0.6
            com = torch.stack([r["com_in_pad"] for r in rows])[-last:]
            com_ok = com.float().mean(dim=0) > 0.5
            ok = ok & swing_ok & com_ok
        xy = torch.stack([r["support_xy"] for r in rows])[-last:]
        if xy.shape[0] > 1:
            slip = ((xy[1:] - xy[:-1]).norm(dim=-1) / dt).mean(dim=0)
        else:
            slip = torch.zeros(n, device=xy.device)
        sf = torch.stack([r["swing_force"] for r in rows])[-last:]
        sf_max = sf.max(dim=0).values
        contact_ok = sf_max < 0.5
        contact_rate = float((~contact_ok).float().mean())
        if want_lift:
            ok = ok & contact_ok
        gate_rates = {
            "z": float(z_ok.float().mean()),
            "tilt": float(tilt_ok.float().mean()),
            "head": float((~head).float().mean()),
        }
        if want_lift:
            gate_rates["swing_h"] = float(swing_ok.float().mean())
            gate_rates["contact"] = float(contact_ok.float().mean())
            gate_rates["com"] = float(com_ok.float().mean())
        sf_all = torch.stack([r["swing_force"] for r in rows])
        clear = (sf_all < 0.5).float()
        best = torch.zeros(n, device=clear.device)
        run = torch.zeros(n, device=clear.device)
        for t in range(clear.shape[0]):
            run = (run + 1.0) * clear[t]
            best = torch.maximum(best, run)
        clear_dur = best * dt
        return (ok, z_last, tilt, swing_last, slip, contact_rate,
                float(sf.mean()), float(clear_dur.mean()),
                float(clear_dur.max()), gate_rates)

    (hold_ok, hold_z, tilt, swing_h, hold_slip, hold_contact_rate,
     hold_force, hold_clear_mean, hold_clear_max, hold_gates) = summarize(
        hold_rows, hold_z_target, True, hold_lift_mm)
    (return_ok, return_z, return_tilt, _, return_slip, _, _, _, _,
     return_gates) = summarize(
        return_rows, torch.full_like(hold_z, stand_z), False)
    return_head = torch.stack(
        [r["head_contact"] for r in return_rows]).any(dim=0).float().mean()
    success = hold_ok & return_ok
    last_q = max(1, len(hold_rows) // 4)
    com_pad_last = torch.stack(
        [r["com_pad_dist"] for r in hold_rows])[-last_q:]
    com_site_last = torch.stack(
        [r["com_site_dist"] for r in hold_rows])[-last_q:]
    result = {
        "checkpoint": str(checkpoint),
        "num_envs": n,
        "hold_success": float(hold_ok.float().mean()),
        "return_success": float(return_ok.float().mean()),
        "success": float(success.float().mean()),
        "mean_hold_z": float(hold_z.mean()),
        "mean_return_z": float(return_z.mean()),
        "max_tilt_deg": float(tilt.max()),
        "return_max_tilt_deg": float(return_tilt.max()),
        "return_head_contact_rate": float(return_head),
        "mean_swing_height_mm": float(swing_h.mean() * 1000.0),
        "swing_contact_rate": hold_contact_rate,
        "mean_swing_force_n": hold_force,
        "hold_clear_duration_s": hold_clear_mean,
        "hold_clear_duration_max_s": hold_clear_max,
        "support_slip_mps": float(hold_slip.mean()),
        "return_support_slip_mps": float(return_slip.mean()),
        "head_contact_rate": float(torch.stack(
            [r["head_contact"] for r in hold_rows]).any(dim=0).float().mean()),
        "com_pad_dist_mean_mm": float(com_pad_last.mean() * 1000),
        "com_pad_dist_p90_mm": float(
            com_pad_last.flatten().quantile(0.9) * 1000),
        "com_site_dist_mean_mm": float(com_site_last.mean() * 1000),
        "hold_gate_rates": hold_gates,
        "return_gate_rates": return_gates,
        "lift_scale": args.lift_scale,
        "hold_lift_mm": hold_lift_mm,
        "target_hold_z": [float(x) for x in hold_z_target.cpu()],
        "stand_z": stand_z,
    }
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n",
                                  encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
