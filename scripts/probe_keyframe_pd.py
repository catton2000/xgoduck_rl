"""Hold a keyframe pose with PD only and report the settled tilt.

Purpose: decide whether the ~18 deg lateral lean seen in the policy is the
policy's shortcut or the only equilibrium the wedge-padded foot admits.
Feeds the keyframe joint angles straight to the actuator targets, bypassing
the action manager, and lets physics settle.
"""

import argparse
import json

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

from mjlab_microduck.tasks.mdp import (
    _servo_default_joint_pos,
    _servo_joint_ids,
)
from mjlab_microduck.tasks.single_leg_helpers import load_keyframes

TASK = "Mjlab-SingleLeg-Flat-XgoDuck"


def tilt_deg(quat):
    cos = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    return torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", choices=("stand", "left", "right"),
                    default="left")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--num-envs", type=int, default=8)
    args = ap.parse_args()

    configure_torch_backends()
    cfg = load_env_cfg(TASK, play=True)  # no DR/pushes for a clean settle
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()

    asset = env.scene["robot"]
    ids = _servo_joint_ids(env, asset)
    stand = _servo_default_joint_pos(env, asset).clone()
    q = stand.clone()
    if args.pose != "stand":
        kf = load_keyframes()[args.pose]
        for idx, value in kf["joint_overrides"].items():
            q[:, int(idx)] = float(value)

    force_sensor = env.scene.sensors["feet_ground_contact"]
    dt = env.physics_dt
    steps = int(round(args.seconds / dt))
    trace = []
    for i in range(steps):
        asset.set_joint_position_target(q, joint_ids=ids)
        env.scene.write_data_to_sim()
        env.sim.step()
        if i % int(round(0.25 / dt)) == 0:
            quat = asset.data.root_link_quat_w
            f = force_sensor.data.force
            f = f.reshape(f.shape[0], -1, 3).norm(dim=-1)
            trace.append((
                round(i * dt, 2),
                round(float(tilt_deg(quat).mean()), 1),
                round(float(asset.data.root_link_pos_w[:, 2].mean()), 4),
                [round(float(x), 2) for x in f.mean(dim=0)],
            ))
    print(json.dumps({"pose": args.pose, "trace":
                      [{"t": t, "tilt": ti, "z": z, "force": fo}
                       for t, ti, z, fo in trace]}, indent=1))


if __name__ == "__main__":
    main()
