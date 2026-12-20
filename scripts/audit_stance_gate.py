"""Audit the stance gate: standing pays the lift terms, lying pays zero.

Builds the training cfg (terminations on), resets, forces a lift command, and
prints every reward term in two states: the normal stand and a forced lying
pose. Also reports which terminations fire in each state.
"""

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-SingleLeg-Flat-XgoDuck"


def terms(env, label):
    total = env.reward_manager.compute(env.step_dt)
    print(f"--- {label}: total {total.mean().item():.4f}")
    for name, value in env.reward_manager.get_active_iterable_terms(0):
        print(f"    {name}: {value}")
    env.termination_manager.compute()
    for name, flags in env.termination_manager._term_dones.items():
        print(f"    TERM {name}: {float(flags.float().mean()):.2f}")
    return total


def main():
    configure_torch_backends()
    cfg = load_env_cfg(TASK, play=False)
    cfg.scene.num_envs = 16
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()

    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = torch.zeros(16, device=env.device)
    term.alpha[:] = 1.0  # skip the 2 s ramp for the audit
    env.sim.forward()

    force = env.scene.sensors["feet_ground_contact"].data.force
    force_n = force.reshape(force.shape[0], -1, 3).norm(dim=-1)
    asset = env.scene["robot"]
    print("stand z", float(asset.data.root_link_pos_w[:, 2].mean()))
    print("stand foot force", force_n.mean(dim=0).tolist())
    terms(env, "stand")

    # Force a lying pose: 90 deg roll, trunk 7 cm off the floor.
    n = env.num_envs
    pose = asset.data.root_link_pose_w.clone()
    pose[:, 2] = 0.07
    pose[:, 3] = 0.7071068
    pose[:, 4] = 0.7071068
    pose[:, 5] = 0.0
    pose[:, 6] = 0.0
    asset.write_root_link_pose_to_sim(pose)
    asset.write_root_link_velocity_to_sim(
        torch.zeros(n, 6, device=env.device))
    env.sim.forward()
    env.scene.update(dt=env.physics_dt)

    force = env.scene.sensors["feet_ground_contact"].data.force
    force_n = force.reshape(force.shape[0], -1, 3).norm(dim=-1)
    print("lying z", float(asset.data.root_link_pos_w[:, 2].mean()))
    print("lying foot force", force_n.mean(dim=0).tolist())
    terms(env, "lying")

    # A loaded support foot still gates on. Restore the stand pose, push the
    # trunk up while keeping the support foot planted by leaving joints alone.
    env.reset()
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = torch.zeros(n, device=env.device)
    term.alpha[:] = 1.0
    env.sim.forward()
    print("reset-again z", float(asset.data.root_link_pos_w[:, 2].mean()))
    terms(env, "stand again")


if __name__ == "__main__":
    main()
