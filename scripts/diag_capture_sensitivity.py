"""Does the actor USE the six capture-point observation dims?

The capture point is appended as the last six actor observations
``[r(3), rdot(3)]`` (``tests/test_single_leg_obs_layout.py``). This diagnostic
measures influence, not correctness: it finite-differences the actor's action
with respect to each of those six inputs and compares it with six non-capture
control inputs of comparable scale.

Method
    1. Build the play env exactly like ``eval_clean_stance.py`` (assist off,
       lift command forced), settle, then collect actor observations from the
       hold phase.
    2. For each perturbed dim, run the policy on the batch with +delta and
       -delta and report the mean L2 action change (plus, minus, and their
       average = central).
    3. Primary mode: the literal physical deltas requested by the task
       (10 mm for the three position dims, 0.1 m/s for the three velocity
       dims). When observation normalization is active, a second mode uses
       one training std per dim (normalized perturbation = 1.0), which is the
       scale at which the actor actually sees the input.
    4. Control: six joint-velocity dims (located from the observation
       manager's term offsets), same deltas.

A ratio near 1 means the capture dims influence the action about as much as
ordinary proprioception; a ratio near 0 means the actor ignores them. It does
NOT say the influence is useful.

Run on the box:
    .venv/bin/python scripts/diag_capture_sensitivity.py \
        --checkpoint <run>/model_6000.pt --num-envs 64 --device cuda:1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

TASK = "Mjlab-SingleLeg-Flat-XgoDuck"

CAPTURE_DIMS = (-6, -5, -4, -3, -2, -1)
CAPTURE_NAMES = ("r_x", "r_y", "r_z", "rdot_x", "rdot_y", "rdot_z")
# 10 mm for the position pair, 0.1 m/s for the rate pair.
CAPTURE_PHYSICAL_DELTAS = (0.01, 0.01, 0.01, 0.1, 0.1, 0.1)
CONTROL_PHYSICAL_DELTA = 0.1
FALLBACK_CONTROL_DIMS = (20, 21, 22, 23, 24, 25)  # joint_vel[0..5]


def term_offsets(term_dims) -> list[int]:
    """Cumulative offsets of concatenated observation terms."""
    offsets = []
    total = 0
    for dims in term_dims:
        offsets.append(total)
        if isinstance(dims, int):
            size = dims
        else:
            size = math.prod(int(d) for d in dims)
        total += int(size)
    return offsets


def _as_action(out):
    return out[0] if isinstance(out, tuple) else out


def finite_difference_sensitivity(act_fn, obs, dims, deltas) -> dict:
    """Mean L2 action change for +delta and -delta, per (dim, delta).

    ``act_fn(obs)`` returns an (N, A) action tensor (a tuple's first element is
    accepted). Returns ``{"plus", "minus", "central"}``, each a 1-D tensor in
    the order of ``dims``. The central value is the average of the two
    one-sided changes and cancels the first-order curvature bias.
    """
    if len(dims) != len(deltas):
        raise ValueError("dims and deltas must have the same length")
    dims = [int(d) for d in dims]
    deltas = [float(d) for d in deltas]
    def call(x):
        return _as_action(act_fn(x))

    with torch.no_grad():
        base_action = call(obs)
        plus_values = []
        minus_values = []
        for dim, delta in zip(dims, deltas):
            plus = obs.clone()
            minus = obs.clone()
            plus[:, dim] += delta
            minus[:, dim] -= delta
            plus_values.append(
                (call(plus) - base_action).norm(dim=-1).mean())
            minus_values.append(
                (call(minus) - base_action).norm(dim=-1).mean())
    plus_t = torch.stack(plus_values)
    minus_t = torch.stack(minus_values)
    return {"plus": plus_t, "minus": minus_t,
            "central": 0.5 * (plus_t + minus_t)}


def _act_tensor(policy, obs):
    return _as_action(policy(obs))


def run(args, checkpoint: Path) -> dict:
    from dataclasses import asdict

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends
    from rsl_rl.runners import OnPolicyRunner

    from mjlab_microduck import single_leg_assist

    configure_torch_backends()
    env_cfg = load_env_cfg(args.task, play=True)
    env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.episode_length_s = float(args.settle_s) + 20.0
    # Same assist handling as the evaluator: training aid off, term removed.
    if "single_leg_assist" in env_cfg.curriculum:
        env_cfg.curriculum.pop("single_leg_assist", None)
    agent_cfg = load_rl_cfg(args.task)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)

    def pin_assist() -> float:
        single_leg_assist.set_scale(float(args.assist_scale))
        active = float(single_leg_assist.current_scale())
        if abs(active - float(args.assist_scale)) > 1e-9:
            raise RuntimeError(
                f"assist scale is {active}, expected {args.assist_scale}")
        return active

    pin_assist()
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task) or OnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=args.device)
    runner.load(str(checkpoint), map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)

    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None
    n = int(args.num_envs)
    if n < 2:
        raise ValueError("--num-envs must be at least 2")
    sides = torch.zeros(n, dtype=torch.bool)
    sides[: n // 2] = True  # right support for the first half

    obs = wrapped.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    pin_assist()
    term._lift_scale[:] = float(args.lift_scale)
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = sides.to(args.device).float()

    dt = float(env.step_dt)
    for _ in range(int(round(args.settle_s / dt))):
        obs, _, _, _ = wrapped.step(policy(obs))

    def actor_obs(observation):
        # The wrapper returns a TensorDict; the actor group is the flat vector.
        if isinstance(observation, torch.Tensor):
            return observation
        return observation["actor"]

    # Observations the actor consumes during the hold phase.
    batch = []
    for _ in range(int(args.samples)):
        obs, _, _, _ = wrapped.step(policy(obs))
        batch.append(actor_obs(obs).detach().clone())
    batch = torch.concatenate(batch, dim=0)
    obs_dim = int(batch.shape[-1])
    if obs_dim < 6:
        raise ValueError(f"actor observation is only {obs_dim} wide")

    manager = env.observation_manager
    names = list(manager.active_terms["actor"])
    dims = list(manager.group_obs_term_dim["actor"])
    offsets = term_offsets(dims)
    if "joint_vel" in names:
        index = names.index("joint_vel")
        start = offsets[index]
        control_dims = tuple(range(start, start + 6))
        entry = dims[index]
        joint_vel_size = (int(entry) if isinstance(entry, int)
                          else math.prod(int(d) for d in entry))
        if joint_vel_size < 6:
            raise ValueError(f"joint_vel term is only {joint_vel_size} wide")
    else:
        control_dims = FALLBACK_CONTROL_DIMS
    if max(control_dims) >= obs_dim:
        raise ValueError(f"control dims {control_dims} exceed obs dim {obs_dim}")

    # Normalization: the actor's EmpiricalNormalization exposes `.std`.
    normalizer = getattr(policy, "obs_normalizer", None)
    std = None
    if normalizer is not None and hasattr(normalizer, "std"):
        try:
            std = normalizer.std.detach().flatten().to(batch.device)
        except Exception:
            std = None
    normalization_cfg = bool(getattr(agent_cfg.actor, "obs_normalization", False))

    from tensordict import TensorDict

    def act(x):
        # The actor consumes a TensorDict with the "actor" group, not a bare
        # tensor; rebuild it around the flattened, perturbed batch.
        td = TensorDict({"actor": x}, batch_size=[x.shape[0]],
                        device=x.device)
        return _act_tensor(policy, td)

    baseline_l2 = float(act(batch).norm(dim=-1).mean())

    dims_all = list(CAPTURE_DIMS) + list(control_dims)
    physical_deltas = list(CAPTURE_PHYSICAL_DELTAS) + \
        [CONTROL_PHYSICAL_DELTA] * 6
    modes = {
        "physical": {"deltas": physical_deltas,
                     "note": "10 mm / 0.1 m/s capture, 0.1 control"},
    }
    if std is not None:
        std_deltas = [float(std[d]) for d in dims_all]
        modes["normalized_1std"] = {
            "deltas": std_deltas,
            "note": "one training std per dim (normalized delta = 1.0)",
        }

    names_all = list(CAPTURE_NAMES) + [
        f"control_joint_vel_{i}" for i in range(6)]
    results = {}
    for mode, spec in modes.items():
        fd = finite_difference_sensitivity(
            act, batch, dims_all, spec["deltas"])
        rows = []
        for i, (dim, name, delta) in enumerate(
                zip(dims_all, names_all, spec["deltas"])):
            rows.append({
                "name": name,
                "dim": int(dim),
                "delta": float(delta),
                "delta_over_std": (float(delta / std[dim])
                                   if std is not None else None),
                "plus_l2": float(fd["plus"][i]),
                "minus_l2": float(fd["minus"][i]),
                "central_l2": float(fd["central"][i]),
            })
        capture_mean = float(fd["central"][:6].mean())
        control_mean = float(fd["central"][6:].mean())
        results[mode] = {
            "note": spec["note"],
            "rows": rows,
            "capture_mean_central_l2": capture_mean,
            "control_mean_central_l2": control_mean,
            "ratio_capture_over_control": (
                capture_mean / control_mean if control_mean > 0 else None),
        }

    return {
        "task": args.task,
        "checkpoint": str(checkpoint),
        "device": str(args.device),
        "num_envs": n,
        "samples": int(args.samples),
        "obs_dim": obs_dim,
        "obs_layout_terms": names,
        "term_offsets": {name: int(off) for name, off in zip(names, offsets)},
        "capture_dims": [int(d) for d in CAPTURE_DIMS],
        "control_dims": [int(d) for d in control_dims],
        "assist_scale": float(args.assist_scale),
        "obs_normalization_cfg": normalization_cfg,
        "normalizer_std_available": std is not None,
        "baseline_action_l2": baseline_l2,
        "caveat": "measures influence, not correctness",
        "modes": results,
    }


def print_report(result: dict) -> None:
    print(f"checkpoint: {result['checkpoint']}")
    print(f"obs dim {result['obs_dim']}; capture dims {result['capture_dims']}; "
          f"control dims {result['control_dims']} "
          f"(joint_vel offset {result['term_offsets'].get('joint_vel')})")
    print(f"obs normalization cfg={result['obs_normalization_cfg']} "
          f"std_available={result['normalizer_std_available']}; "
          f"baseline action L2={result['baseline_action_l2']:.4f}")
    print("influence only, not correctness")
    for mode, block in result["modes"].items():
        print(f"[{mode}] {block['note']}")
        for row in block["rows"]:
            extra = (f"  d/std={row['delta_over_std']:.3f}"
                     if row["delta_over_std"] is not None else "")
            print(f"  {row['name']:22s} dim {row['dim']:3d} "
                  f"delta={row['delta']:.4f}{extra}  "
                  f"central L2={row['central_l2']:.5f}")
        print(f"  capture mean={block['capture_mean_central_l2']:.5f}  "
              f"control mean={block['control_mean_central_l2']:.5f}  "
              f"ratio={block['ratio_capture_over_control']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--samples", type=int, default=50,
                    help="hold-phase steps whose observations form the batch")
    ap.add_argument("--lift-scale", type=float, default=1.0)
    ap.add_argument("--assist-scale", type=float, default=0.0)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    result = run(args, checkpoint)
    print_report(result)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
