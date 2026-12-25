"""Why do only ~10% of environments hold the one-leg stance?

Runs the lift-and-hold, accumulates transparent per-env metrics, then splits the
environments by whether the swing foot was actually unloaded (< force-n) and
prints the two group means side by side.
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


def quat_roll_deg(q):
    w, x, y, z = q.unbind(-1)
    return torch.rad2deg(torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--hold-s", type=float, default=4.0)
    ap.add_argument("--force-n", type=float, default=1.0)
    ap.add_argument("--tilt-max", type=float, default=30.0)
    ap.add_argument("--z-min", type=float, default=120.0)
    ap.add_argument("--support", default="right", choices=("right", "left"),
                    help="which half of the envs to report (side=True is right support)")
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
    side[: n // 2] = True                       # right support for the first half
    obs = wrapped.reset()
    obs = obs[0] if isinstance(obs, tuple) else obs
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = side.float()

    asset = env.scene["robot"]
    ank, _ = asset.find_bodies(["ankle_left", "ankle_right"])
    ank = list(ank)
    dt = float(env.step_dt)
    settle = int(round(args.settle_s / dt))
    hold = int(round(args.hold_s / dt))

    keys = ("swingF", "tilt", "z", "footdy", "swdz", "ankroll")
    acc = {k: torch.zeros(n, device="cuda:0") for k in ("swingF", "z", "footdy", "swdz", "ankroll")}
    mx = {k: torch.zeros(n, device="cuda:0") for k in ("tilt", "swingF")}
    steps = 0
    for i in range(settle + hold):
        with torch.no_grad():
            act = policy(obs)
        obs, _, _, _ = wrapped.step(act)
        obs = obs[0] if isinstance(obs, tuple) else obs
        if i < settle:
            continue
        f = env.scene.sensors["feet_ground_contact"].data.force
        fn = f.reshape(n, -1, 3).norm(dim=-1)
        swingF = torch.where(side, fn[:, 0], fn[:, 1])
        q = asset.data.root_link_quat_w
        tilt = torch.rad2deg(torch.acos(torch.clamp(
            1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0)))
        z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
        rp = asset.data.root_link_pos_w
        ap = asset.data.body_link_pos_w[:, ank, :]
        sup = torch.where(side, torch.ones_like(side, dtype=torch.long),
                          torch.zeros_like(side, dtype=torch.long))
        swi = 1 - sup
        footdy = (ap.gather(1, sup.view(-1, 1, 1).expand(-1, 1, 3))[:, 0, 1] - rp[:, 1])
        swdz = ap.gather(1, swi.view(-1, 1, 1).expand(-1, 1, 3))[:, 0, 2] - \
            ap.gather(1, sup.view(-1, 1, 1).expand(-1, 1, 3))[:, 0, 2]
        aq = asset.data.body_link_quat_w[:, ank, :]
        supq = aq.gather(1, sup.view(-1, 1, 1).expand(-1, 1, 4))[:, 0, :]
        ankroll = quat_roll_deg(supq).abs()
        acc["swingF"] += swingF
        acc["z"] += z
        acc["footdy"] += footdy
        acc["swdz"] += swdz
        acc["ankroll"] += ankroll
        mx["tilt"] = torch.maximum(mx["tilt"], tilt)
        mx["swingF"] = torch.maximum(mx["swingF"], swingF)
        steps += 1

    m = {k: (v / steps).cpu().numpy() for k, v in acc.items()}
    m["tilt"] = mx["tilt"].cpu().numpy()
    m["swingFmax"] = mx["swingF"].cpu().numpy()
    m["z"] = m["z"] * 1000.0
    for k in ("footdy", "swdz"):
        m[k] = m[k] * 1000.0
    m["swingF"] = m["swingF"] * 1.0

    half = n // 2
    use = (np.arange(half) if args.support == "right"
           else np.arange(half, n))            # side=True is right support
    # "unloaded" alone is NOT success: a fallen duck also has both feet in the air.
    # A real hold needs the foot clear AND the body upright and high.
    unloaded = m["swingF"][use] < args.force_n
    hold = unloaded & (m["tilt"][use] < args.tilt_max) & (m["z"][use] > args.z_min)
    out = {"envs": int(use.size),
           "hold_rate": round(float(hold.mean()), 3),
           "unloaded_rate": round(float(unloaded.mean()), 3)}
    for grp, sel in (("hold", hold), ("unloaded_but_fallen", unloaded & ~hold),
                     ("loaded", ~unloaded)):
        row = {}
        for k in ("swingF", "swingFmax", "tilt", "z", "footdy", "swdz"):
            v = m[k][use][sel]
            row[k] = None if v.size == 0 else [round(float(v.mean()), 2),
                                               round(float(v.std()), 2)]
        out[grp] = row
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
