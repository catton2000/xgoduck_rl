"""Clean-stance metric for the single-leg task.

Definition (Task 4 of the capture-point plan):

A control step is CLEAN iff, while the lift command is held,
  * the swing foot carries < 1 N (`swing_force_n < force_max_n`),
  * the trunk tilt is < 42 deg (`tilt_deg < tilt_max_deg`; the real
    natural-envelope pose leans ~28.6 deg, so the old 25 deg gate would
    mark the reference pose itself as a violation),
  * the trunk height is within 15 mm of the keyframe hold height
    (`|trunk_z - hold_z_target| <= z_tol`), and
  * the capture-point margin to the support polygon is > 0
    (the paper's world/horizontal margin, computed with the same
    ``_capture_support_frame`` + ``support_margin`` path as the rewards).

Every gate fails CLOSED on a non-finite input: NaN comparisons are all False,
so a non-finite force / tilt / height / margin marks its own gate as violated
and also records a ``nonfinite`` root-cause reason. This mirrors the reward
path (`single_leg_hold_bonus`'s ``swing_f < max`` is False for NaN).

An ENV is clean iff EVERY step of the ``--hold-s`` window is clean. The
per-side clean-stance rate is the mean over the envs forced onto that side
(the first half of the envs is right support, as ``eval_single_leg.py``).

The scoring layer at the top of this module is pure torch with no mjlab
import, so ``tests/test_clean_stance_metric.py`` can load this file on a CPU
workstation. mjlab is imported lazily inside :func:`run_rollout`.

``XGODUCK_ACTION_DELAY`` is read when the env-cfg module is imported, so the
same process cannot evaluate two delay settings. ``--both-delays`` re-executes
this script as two subprocesses (0 and 4 frames) and merges their JSON.

The training task registers a ``single_leg_assist`` curriculum term that sets
the virtual weight-relief scale to 1.0 at construction and every reset. That is
a training aid, not part of the deployed policy, so the evaluator drops the
curriculum term and pins ``--assist-scale`` (default 0.0) explicitly. Pass
``--assist-scale 1.0`` only for diagnostics.

This script is plumbing for the NEW capture-point policy. It is not a
baseline against the old ``model_500`` checkpoint (ruled out as incomparable).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

TASK = "Mjlab-SingleLeg-Flat-XgoDuck"

# Defaults are the task's acceptance thresholds; the CLI exposes all four.
FORCE_MAX_N = 1.0          # paper: a foot is in contact above 1 N net force
# The real natural-envelope pose leans ~28.6 deg; the old 25 deg gate would
# mark the reference pose itself as a tilt violation.
TILT_MAX_DEG = 42.0
Z_TOL = 0.015              # metres, around the keyframe hold height
MARGIN_MIN = 0.0           # clean requires a strictly positive margin

# Stance hip-roll geometry. The static envelope says the CoM must move toward
# the support-foot contact edge, which needs ~20-22 deg of stance hip roll.
HIP_ROLL_HARD_LIMIT = 0.38397      # rad, +/-22 deg
HIP_ROLL_SOFT_FACTOR = 0.9         # training cfg soft-limit factor
HIP_ROLL_SOFT_LIMIT = HIP_ROLL_HARD_LIMIT * HIP_ROLL_SOFT_FACTOR  # 0.345573 rad

GATE_NAMES = ("swing_contact", "tilt", "height", "margin")


def target_heights(keyframes: dict, lift_scale: float = 1.0) -> tuple[float, float]:
    """(left, right) hold heights for a reference; lift_scale blends stand -> stance."""
    stand = float(keyframes["stand_z"])
    left = stand + float(lift_scale) * (float(keyframes["left"]["trunk_z"]) - stand)
    right = stand + float(lift_scale) * (float(keyframes["right"]["trunk_z"]) - stand)
    return left, right


def resolve_reference_path(cli_reference, env_cfg, default) -> str:
    """Reference JSON for the hold metric.

    CLI ``--reference`` wins; otherwise the reset event's reference, then the
    hold reward's reference (the reset event is absent when
    ``XGODUCK_REFERENCE_RESET=0``), and only then the default.  This keeps the
    metric height on the same reference the task actually uses.
    """
    if cli_reference:
        return str(cli_reference)
    reset_event = env_cfg.events.get("reset_single_leg_stance")
    if reset_event is not None:
        path = reset_event.params.get("reference_path")
        if path:
            return str(path)
    hold = env_cfg.rewards.get("single_leg_hold")
    if hold is not None:
        path = hold.params.get("reference_path")
        if path:
            return str(path)
    return str(default)


def apply_reference_override(env_cfg, reference_path) -> None:
    """Point the env's reset pose and hold reward at the CLI reference."""
    reset_event = env_cfg.events.get("reset_single_leg_stance")
    if reset_event is not None:
        reset_event.params["reference_path"] = str(reference_path)
    hold = env_cfg.rewards.get("single_leg_hold")
    if hold is not None:
        hold.params["reference_path"] = str(reference_path)
# Root-cause reason for a non-finite input. NaN comparisons are all False, so
# without this a solver blow-up would read as "clean"; each affected gate also
# fails closed (see `step_violations`).
NONFINITE_REASON = "nonfinite"
REASON_NAMES = GATE_NAMES + (NONFINITE_REASON,)
DELAY_SETTINGS = (0, 4)


# ---------------------------------------------------------------------------
# Pure scoring layer (torch only; no mjlab import at module import time)
# ---------------------------------------------------------------------------

def side_support_mask(num_envs: int) -> torch.Tensor:
    """(N,) bool, True = right support for envs 0..n//2-1; rest left support.

    Matches how ``eval_single_leg.py`` forces the command onto half the envs
    per side.
    """
    num_envs = int(num_envs)
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    mask = torch.zeros(num_envs, dtype=torch.bool)
    mask[: num_envs // 2] = True
    return mask


def _trace(value, name: str, num_steps: int, num_envs: int) -> torch.Tensor:
    t = torch.as_tensor(value)
    if t.ndim != 2:
        raise ValueError(f"{name} must be (steps, envs); got shape {tuple(t.shape)}")
    if tuple(t.shape) != (num_steps, num_envs):
        raise ValueError(
            f"{name} has shape {tuple(t.shape)}, expected "
            f"({num_steps}, {num_envs})"
        )
    return t


def _height_target(value, num_steps: int, num_envs: int) -> torch.Tensor:
    t = torch.as_tensor(value)
    if t.ndim == 1:
        if t.numel() != num_envs:
            raise ValueError(
                f"hold_z_target has {t.numel()} entries, expected {num_envs}")
        t = t.unsqueeze(0).expand(num_steps, -1)
    elif t.ndim == 2:
        if tuple(t.shape) != (num_steps, num_envs):
            raise ValueError(
                f"hold_z_target has shape {tuple(t.shape)}, expected "
                f"({num_steps}, {num_envs})")
    else:
        raise ValueError("hold_z_target must be (envs,) or (steps, envs)")
    return t


def step_violations(
    swing_force_n,
    tilt_deg,
    trunk_z,
    hold_z_target,
    margin,
    force_max_n: float = FORCE_MAX_N,
    tilt_max_deg: float = TILT_MAX_DEG,
    z_tol: float = Z_TOL,
    margin_min: float = MARGIN_MIN,
) -> dict[str, torch.Tensor]:
    """Per-step gate violations over the hold window.

    Each argument is a (steps, envs) trace, except ``hold_z_target`` which may
    also be (envs,). Returns ``{reason: (steps, envs) bool}`` where True means
    the step violated that reason. The four gates are fail-closed: a non-finite
    force / tilt / height error / margin marks its own gate (and adds the
    ``nonfinite`` root-cause reason), because NaN comparisons are all False and
    a solver blow-up must never read as "clean". This mirrors the reward path,
    where `single_leg_hold_bonus`'s ``swing_f < max`` is False for NaN and
    ``_trunk_z`` maps NaN to 0.
    """
    n = torch.as_tensor(tilt_deg)
    if n.ndim != 2:
        raise ValueError("tilt_deg must be (steps, envs)")
    num_steps, num_envs = n.shape
    force = _trace(swing_force_n, "swing_force_n", num_steps, num_envs)
    tilt = _trace(tilt_deg, "tilt_deg", num_steps, num_envs)
    z = _trace(trunk_z, "trunk_z", num_steps, num_envs)
    marg = _trace(margin, "margin", num_steps, num_envs)
    target = _height_target(hold_z_target, num_steps, num_envs)

    # Promote to float64 so the boundary tests are not decided by float32
    # rounding of the comparison constants.
    force = force.double()
    tilt = tilt.double()
    z = z.double()
    target = target.double()
    marg = marg.double()

    z_err = z - target
    finite_force = torch.isfinite(force)
    finite_tilt = torch.isfinite(tilt)
    finite_height = torch.isfinite(z_err)
    finite_margin = torch.isfinite(marg)
    return {
        # Fail closed: a non-finite input violates its own gate.
        "swing_contact": (force >= float(force_max_n)) | ~finite_force,
        "tilt": (tilt >= float(tilt_max_deg)) | ~finite_tilt,
        "height": (z_err.abs() > float(z_tol)) | ~finite_height,
        "margin": (marg <= float(margin_min)) | ~finite_margin,
        # Root-cause reason for the breakdown. A NaN step therefore records
        # both the affected gate(s) and `nonfinite`.
        NONFINITE_REASON: ~(finite_force & finite_tilt
                            & finite_height & finite_margin),
    }


def score_hold_window(
    swing_force_n,
    tilt_deg,
    trunk_z,
    hold_z_target,
    margin,
    force_max_n: float = FORCE_MAX_N,
    tilt_max_deg: float = TILT_MAX_DEG,
    z_tol: float = Z_TOL,
    margin_min: float = MARGIN_MIN,
    sides=None,
) -> dict:
    """Score the hold window: per-env clean pass plus gate failure counts.

    ``sides`` is an optional (envs,) bool with True = right support. When
    given, the result also carries per-side rates and failure counts.

    Tensor-valued entries (``clean_mask``, ``env_failure_masks``) are for
    tests; call :func:`scalar_summary` before serialising.
    """
    violations = step_violations(
        swing_force_n, tilt_deg, trunk_z, hold_z_target, margin,
        force_max_n=force_max_n, tilt_max_deg=tilt_max_deg, z_tol=z_tol,
        margin_min=margin_min,
    )
    num_steps, num_envs = next(iter(violations.values())).shape

    # Env fails a gate if ANY step in the window violates it.
    env_failure = {name: v.any(dim=0) for name, v in violations.items()}
    any_failure = torch.stack(list(env_failure.values())).any(dim=0)
    clean_mask = ~any_failure

    result = {
        "num_envs": int(num_envs),
        "num_steps": int(num_steps),
        "clean_rate": float(clean_mask.double().mean()),
        "clean_count": int(clean_mask.sum()),
        "clean_mask": clean_mask,
        "env_failure_masks": env_failure,
        "step_violations": violations,
        "failure_counts": {
            **{name: int(env_failure[name].sum()) for name in REASON_NAMES},
            # "any" counts envs, not steps: an env may fail several reasons.
            "any": int(any_failure.sum()),
        },
    }

    if sides is not None:
        side = torch.as_tensor(sides, dtype=torch.bool,
                               device=clean_mask.device)
        if tuple(side.shape) != (num_envs,):
            raise ValueError(
                f"sides has shape {tuple(side.shape)}, expected ({num_envs},)")
        right = side
        left = ~side
        if not bool(right.any()) or not bool(left.any()):
            raise ValueError("sides must mark at least one env per side")
        result["clean_rate_by_side"] = {
            "right": float(clean_mask[right].double().mean()),
            "left": float(clean_mask[left].double().mean()),
        }
        result["clean_counts_by_side"] = {
            "right": int(clean_mask[right].sum()),
            "left": int(clean_mask[left].sum()),
            "right_envs": int(right.sum()),
            "left_envs": int(left.sum()),
        }
        result["failure_counts_by_side"] = {}
        for name, sel in (("right", right), ("left", left)):
            counts = {
                name: int(env_failure[name][sel].sum()) for name in REASON_NAMES
            }
            counts["any"] = int(any_failure[sel].sum())
            result["failure_counts_by_side"][name] = counts

    return result


def _time_stats(values: torch.Tensor) -> dict | None:
    if values.numel() == 0:
        return None
    values = values.double()
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "p90": float(torch.quantile(values, 0.9)),
    }


def _gate_counts(names: list[str]) -> dict:
    counts = {gate: 0 for gate in GATE_NAMES}
    counts["none"] = 0
    for name in names:
        counts[name] += 1
    return counts


def first_violation_analysis(violations, hold_s: float, sides=None) -> dict:
    """When does each env first fail a gate, and on which gate?

    ``violations`` is the dict returned by :func:`step_violations` (the four
    gates plus ``nonfinite``; only the four gates name the first failure — a
    non-finite step already fails its own gate). ``hold_s`` is the window
    length; envs that never fail get ``hold_s``.

    Returns a JSON-friendly dict with per-env first step/time/gate, per-side
    mean/median/p90 time-to-first-violation, per-side first-gate counts, and
    the per-step violation rate of each gate (fraction of envs failing that
    gate at step t). Gate ties are resolved in ``GATE_NAMES`` order.
    """
    for gate in GATE_NAMES:
        if gate not in violations:
            raise ValueError(f"violations missing gate {gate!r}")
    first_shape = violations[GATE_NAMES[0]].shape
    if len(first_shape) != 2:
        raise ValueError("violations must be (steps, envs)")
    num_steps, num_envs = int(first_shape[0]), int(first_shape[1])
    if num_steps < 1:
        raise ValueError("the hold window has no steps")
    hold_s = float(hold_s)
    if hold_s <= 0:
        raise ValueError("hold_s must be positive")

    gates = [torch.as_tensor(violations[g]).bool() for g in GATE_NAMES]
    for gate, value in zip(GATE_NAMES, gates):
        if tuple(value.shape) != (num_steps, num_envs):
            raise ValueError(f"{gate} has shape {tuple(value.shape)}")

    device = gates[0].device
    any_violation = torch.stack(gates).any(dim=0)          # (T, N)
    has_violation = any_violation.any(dim=0)               # (N,)
    no_step = torch.full((num_envs,), num_steps, dtype=torch.long,
                         device=device)
    first_step = torch.where(
        has_violation,
        any_violation.to(torch.long).argmax(dim=0),
        no_step,
    )

    # First failing gate per env; ties go to the earlier name in GATE_NAMES.
    gate_index = torch.full((num_envs,), -1, dtype=torch.long, device=device)
    for index, gate_mask in enumerate(gates):
        first_for_gate = torch.where(
            gate_mask.any(dim=0),
            gate_mask.to(torch.long).argmax(dim=0),
            no_step,
        )
        take = (first_for_gate == first_step) & (gate_index < 0) \
            & (first_step < num_steps)
        gate_index[take] = index
    gate_names = [
        GATE_NAMES[int(index)] if int(index) >= 0 else "none"
        for index in gate_index.tolist()
    ]
    step_seconds = hold_s / float(num_steps)
    first_time = first_step.to(torch.float64) * step_seconds

    def side_block(selector: torch.Tensor | None) -> dict:
        if selector is None:
            times = first_time
            names = gate_names
        else:
            times = first_time[selector]
            names = [n for n, keep in zip(gate_names, selector.tolist()) if keep]
        return {
            "envs": int(times.numel()),
            "time_to_first_violation_s": _time_stats(times),
            "first_gate_counts": _gate_counts(names),
        }

    result = {
        "hold_s": hold_s,
        "dt_s": step_seconds,
        "num_envs": num_envs,
        "num_steps": num_steps,
        "overall": side_block(None),
        "per_step_violation_rate": {
            **{
                gate: torch.as_tensor(violations[gate]).double()
                .mean(dim=1).tolist()
                for gate in GATE_NAMES
            },
            "any": any_violation.double().mean(dim=1).tolist(),
        },
        "per_env": {
            "first_step": [int(v) for v in first_step.tolist()],
            "first_time_s": [float(v) for v in first_time.tolist()],
            "first_gate": gate_names,
        },
    }
    if sides is not None:
        side = torch.as_tensor(sides, dtype=torch.bool, device=first_time.device)
        if tuple(side.shape) != (num_envs,):
            raise ValueError(
                f"sides has shape {tuple(side.shape)}, expected ({num_envs},)")
        if not bool(side.any()) or not bool((~side).any()):
            raise ValueError("sides must mark at least one env per side")
        result["by_side"] = {
            "right": side_block(side),
            "left": side_block(~side),
        }
    return result


def _abs_stats(values: torch.Tensor) -> dict:
    values = values.double().abs().flatten()
    if values.numel() == 0:
        return {"mean_abs_rad": None, "p90_abs_rad": None,
                "max_abs_rad": None}
    return {
        "mean_abs_rad": float(values.mean()),
        "p90_abs_rad": float(torch.quantile(values, 0.9)),
        "max_abs_rad": float(values.max()),
    }


def _window_stats(values: torch.Tensor, soft_limit: float) -> dict:
    values = values.double().flatten()
    count = int(values.numel())
    return {
        **_abs_stats(values),
        "fraction_steps_beyond_soft": (
            float((values.abs() > soft_limit).double().mean())
            if count else None),
        "steps": count,
    }


def hip_roll_analysis(
    hip_roll,
    root_roll,
    first_step,
    sides=None,
    hard_limit: float = HIP_ROLL_HARD_LIMIT,
    soft_factor: float = HIP_ROLL_SOFT_FACTOR,
) -> dict:
    """Stance hip-roll usage and root roll during the hold window.

    ``hip_roll`` / ``root_roll`` are (steps, envs) rad traces (stance leg
    selected per env); ``first_step`` is the per-env first-violation step
    (== steps for a clean env). Per side it reports |hip roll| mean/p90/max,
    the fraction of steps beyond the soft limit (``soft_factor * hard``), the
    signed hip roll at the first violation, and the same |root roll| summary.
    """
    hip = torch.as_tensor(hip_roll).double()
    root = torch.as_tensor(root_roll).double()
    if hip.ndim != 2 or root.shape != hip.shape:
        raise ValueError("hip_roll and root_roll must be matching (steps, envs)")
    num_steps, num_envs = hip.shape
    if num_steps < 1:
        raise ValueError("the hold window has no steps")
    hard_limit = float(hard_limit)
    soft_limit = hard_limit * float(soft_factor)
    steps = torch.as_tensor(first_step, dtype=torch.long, device=hip.device)
    if tuple(steps.shape) != (num_envs,):
        raise ValueError(
            f"first_step has shape {tuple(steps.shape)}, expected ({num_envs},)")
    has_violation = steps < num_steps
    gather = steps.clamp(min=0, max=num_steps - 1)
    at_first = hip[gather, torch.arange(num_envs, device=hip.device)]
    at_first = torch.where(
        has_violation, at_first, torch.full_like(at_first, float("nan")))

    beyond_soft = hip.abs() > soft_limit

    def block(selector: torch.Tensor) -> dict:
        hip_side = hip[:, selector]
        root_side = root[:, selector]
        steps_side = steps[selector]
        step_axis = torch.arange(num_steps, device=hip.device).unsqueeze(1)
        # Steps up to (not including) the first violation: the stance phase.
        # Whole-window stats after a fall are saturated poses, not stance
        # geometry, so the pre-failure window is reported separately.
        pre_mask = step_axis < steps_side.unsqueeze(0)
        hip_pre = hip_side[pre_mask]
        root_pre = root_side[pre_mask]
        first_side = at_first[selector]
        first_side = first_side[torch.isfinite(first_side)]
        out = {
            "envs": int(hip_side.shape[1]),
            "hip_roll": {
                **_abs_stats(hip_side),
                "fraction_steps_beyond_soft": float(
                    beyond_soft[:, selector].double().mean()),
            },
            "hip_roll_before_first_violation": _window_stats(
                hip_pre, soft_limit),
            "root_roll": _abs_stats(root_side),
            "root_roll_before_first_violation": _abs_stats(root_pre),
            "hip_roll_at_first_violation_rad": {
                "count": int(first_side.numel()),
                "mean": (float(first_side.mean())
                         if first_side.numel() else None),
                "median": (float(first_side.median())
                           if first_side.numel() else None),
                "p90": (float(torch.quantile(first_side, 0.9))
                        if first_side.numel() else None),
                "per_env": [float(v) for v in first_side.tolist()],
            },
        }
        return out

    if sides is not None:
        side = torch.as_tensor(sides, dtype=torch.bool, device=hip.device)
        if tuple(side.shape) != (num_envs,):
            raise ValueError(
                f"sides has shape {tuple(side.shape)}, expected ({num_envs},)")
        if not bool(side.any()) or not bool((~side).any()):
            raise ValueError("sides must mark at least one env per side")
        return {
            "hard_limit_rad": hard_limit,
            "soft_limit_rad": soft_limit,
            "soft_factor": float(soft_factor),
            "by_side": {
                "right": block(side),
                "left": block(~side),
            },
        }
    return {
        "hard_limit_rad": hard_limit,
        "soft_limit_rad": soft_limit,
        "soft_factor": hard_limit and soft_limit / hard_limit,
        "overall": block(torch.ones(num_envs, dtype=torch.bool,
                                    device=hip.device)),
    }


def print_hip_roll(block: dict) -> None:
    print("stance hip roll / root roll:")
    for label in ("right", "left"):
        if label not in block["by_side"]:
            continue
        side = block["by_side"][label]
        hip = side["hip_roll"]
        root = side["root_roll"]
        first = side["hip_roll_at_first_violation_rad"]
        pre = side["hip_roll_before_first_violation"]
        print(
            f"  {label:5s}: whole |hip| mean {hip['mean_abs_rad']:.3f} "
            f"p90 {hip['p90_abs_rad']:.3f} max {hip['max_abs_rad']:.3f} rad; "
            f"beyond soft {hip['fraction_steps_beyond_soft']:.2f}; "
            f"at first violation mean "
            f"{first['mean'] if first['mean'] is not None else float('nan'):.3f} "
            f"(n={first['count']}); |root roll| mean "
            f"{root['mean_abs_rad']:.3f} max {root['max_abs_rad']:.3f} rad "
            f"(soft limit {block['soft_limit_rad']:.4f})"
        )
        if pre["steps"]:
            print(
                f"         pre-failure |hip| mean {pre['mean_abs_rad']:.3f} "
                f"p90 {pre['p90_abs_rad']:.3f} max {pre['max_abs_rad']:.3f} "
                f"rad; beyond soft {pre['fraction_steps_beyond_soft']:.2f} "
                f"(n={pre['steps']})"
            )
        else:
            print("         pre-failure |hip|: no pre-failure steps")


def print_first_violation(first: dict) -> None:
    hold_s = first["hold_s"]

    def line(label: str, block: dict) -> str:
        stats = block["time_to_first_violation_s"]
        counts = block["first_gate_counts"]
        return (
            f"  {label:5s}: mean {stats['mean']:.2f}s "
            f"median {stats['median']:.2f}s p90 {stats['p90']:.2f}s  "
            "first gates: "
            + ", ".join(f"{name}={counts[name]}"
                        for name in (*GATE_NAMES, "none"))
        )

    print("first violation (time until an env first fails any gate):")
    print(line("all", first["overall"]))
    for name in ("right", "left"):
        if name in first.get("by_side", {}):
            print(line(name, first["by_side"][name]))
    # Compact "how long does it survive" view: any-gate violation rate at a
    # few times, so 0.2 s vs 3 s is visible at a glance.
    rates = first["per_step_violation_rate"]["any"]
    dt = first["dt_s"]
    samples = [0.0, 0.2, 0.5, 1.0, 2.0, 3.0, hold_s]
    parts = []
    seen = set()
    for t in samples:
        if t > hold_s or round(t, 6) in seen:
            continue
        seen.add(round(t, 6))
        index = min(int(round(t / dt)), len(rates) - 1) if rates else 0
        parts.append(f"{t:g}s={rates[index]:.2f}")
    print("  any-gate violation rate: " + ", ".join(parts))


def scalar_summary(score: dict) -> dict:
    """Drop the tensor-valued entries so the result is JSON-serialisable."""
    return {
        key: value for key, value in score.items()
        if key not in ("clean_mask", "env_failure_masks", "step_violations")
    }


# ---------------------------------------------------------------------------
# Rollout (mjlab / mujoco imported lazily so the tests stay CPU-only)
# ---------------------------------------------------------------------------

def _require_checkpoint(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def run_rollout(args, checkpoint: Path) -> dict:
    """Force the lift command on every env, hold, and score the hold window."""
    from dataclasses import asdict

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends
    from rsl_rl.runners import OnPolicyRunner

    from mjlab_microduck.tasks.single_leg_helpers import (
        DEFAULT_KEYFRAMES_PATH, load_keyframes)

    configure_torch_backends()
    env_cfg = load_env_cfg(args.task, play=True)
    env_cfg.scene.num_envs = int(args.num_envs)
    reference_path = resolve_reference_path(
        args.reference, env_cfg, DEFAULT_KEYFRAMES_PATH)
    if args.reference:
        # Keep the reset pose and the hold reward on the metric's reference.
        apply_reference_override(env_cfg, reference_path)
    # The hold must not be cut short by the episode clock.
    env_cfg.episode_length_s = args.settle_s + args.hold_s + 4.0
    # The training curriculum sets the assist scale to 1.0 at construction and
    # at every reset. The assist is a training aid, not part of the deployed
    # policy, so remove the term before the env is built; the requested scale
    # is pinned explicitly below (and re-pinned after reset).
    if "single_leg_assist" in env_cfg.curriculum:
        env_cfg.curriculum.pop("single_leg_assist", None)
    agent_cfg = load_rl_cfg(args.task)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    from mjlab_microduck import single_leg_assist

    wanted_assist = float(args.assist_scale)

    def pin_assist() -> float:
        """Pin the assist scale and refuse to measure an unexpected value."""
        single_leg_assist.set_scale(wanted_assist)
        active = float(single_leg_assist.current_scale())
        if abs(active - wanted_assist) > 1e-9:
            raise RuntimeError(
                f"assist scale is {active}, expected {wanted_assist}; a "
                "curriculum term may still be active")
        return active

    pin_assist()
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task) or OnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=args.device)
    runner.load(str(checkpoint), map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)

    term = env.command_manager.get_term("twist")
    term._resample_command = lambda env_ids: None  # keep the forced command
    term._lift_scale[:] = float(args.lift_scale)
    keyframes = load_keyframes(reference_path)
    left_z, right_z = target_heights(keyframes, float(args.lift_scale))

    n = int(args.num_envs)
    if n < 2:
        # n // 2 right-support envs would be zero: no per-side rate.
        raise ValueError("--num-envs must be at least 2 for a per-side metric")
    sides = side_support_mask(n).to(args.device)  # True = right support
    single_z = torch.where(
        sides,
        torch.full((n,), right_z, device=args.device),
        torch.full((n,), left_z, device=args.device),
    )
    hold_z_target = single_z

    # The reference reset reads the active command to choose the pose side, so
    # the forced command MUST be in place BEFORE reset (mjlab resets commands
    # after the reset events). `_single_leg_command_forced` tells the reset not
    # to hand a side to the (patched) resample.
    env._single_leg_command_forced = True
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = sides.float()
    obs = wrapped.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    # reset() runs the curriculum, which overwrites _lift_scale with the stage
    # value; force both the scale and the command afterwards. The assist
    # curriculum term was removed before construction, but re-pin the scale
    # after reset as well and verify it.
    active_assist = pin_assist()
    term._lift_scale[:] = float(args.lift_scale)
    term.vel_command_b[:, 0] = 1.0
    term.vel_command_b[:, 1] = sides.float()

    asset = env.scene["robot"]
    joint_names = list(asset.joint_names)
    hip_index = {
        "left": joint_names.index("left_hip_roll"),
        "right": joint_names.index("right_hip_roll"),
    }
    dt = float(env.step_dt)
    steps_settle = int(round(args.settle_s / dt))
    steps_hold = int(round(args.hold_s / dt))
    if steps_hold < 1:
        raise ValueError(f"hold-s {args.hold_s} is shorter than one step ({dt})")

    # Same margin path as the reward terms: capture_state -> world frame ->
    # paper support frame (single vs double support) -> support_margin.
    from mjlab_microduck.tasks import single_leg_mdp as mdp
    from mjlab_microduck.tasks.single_leg_capture import support_margin

    def measure() -> dict[str, torch.Tensor]:
        with torch.no_grad():
            force = mdp._foot_force_norm(env)          # (N, 2) [left, right]
            # Right support -> the LEFT foot swings (cmd[:, 1] >= 0.5).
            swing_force = torch.where(sides, force[:, 0], force[:, 1])
            quat = asset.data.root_link_quat_w
            cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
            tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
            z = (asset.data.root_link_pos_w[:, 2]
                 - env.scene.terrain.env_origins[:, 2])
            _, single = mdp._capture_gate(env, "twist")
            r_w, rd_w, w0 = mdp._capture_world_state(env, "twist")
            r_w, rd_w, half_x, half_y = mdp._capture_support_frame(
                env, "twist", r_w, rd_w, single)
            margin = support_margin(r_w, rd_w, w0, half_x, half_y)
            joint_pos = asset.data.joint_pos
            stance_hip_roll = torch.where(
                sides, joint_pos[:, hip_index["right"]],
                joint_pos[:, hip_index["left"]])
            # Root roll about the body x axis, from the wxyz quaternion.
            qw, qx, qy, qz = quat.unbind(-1)
            root_roll = torch.atan2(2.0 * (qw * qx + qy * qz),
                                    1.0 - 2.0 * (qx * qx + qy * qy))
            return {
                "swing_force_n": swing_force.detach().clone(),
                "tilt_deg": tilt_deg.detach().clone(),
                "trunk_z": z.detach().clone(),
                "margin": margin.detach().clone(),
                "stance_hip_roll": stance_hip_roll.detach().clone(),
                "root_roll": root_roll.detach().clone(),
            }

    for _ in range(steps_settle):
        obs, _, _, _ = wrapped.step(policy(obs))

    rows: dict[str, list[torch.Tensor]] = {
        name: [] for name in
        ("swing_force_n", "tilt_deg", "trunk_z", "margin",
         "stance_hip_roll", "root_roll")
    }
    for _ in range(steps_hold):
        obs, _, _, _ = wrapped.step(policy(obs))
        row = measure()
        for name, value in row.items():
            rows[name].append(value)

    traces = {name: torch.stack(values, dim=0) for name, values in rows.items()}
    score = score_hold_window(
        traces["swing_force_n"],
        traces["tilt_deg"],
        traces["trunk_z"],
        hold_z_target,
        traces["margin"],
        force_max_n=FORCE_MAX_N,
        tilt_max_deg=args.tilt_max,
        z_tol=args.z_tol,
        sides=sides.cpu(),
    )
    first = first_violation_analysis(
        score["step_violations"], args.hold_s, sides=sides.cpu())
    hip_block = hip_roll_analysis(
        traces["stance_hip_roll"], traces["root_roll"],
        first["per_env"]["first_step"], sides=sides.cpu())

    if args.diag_out:
        import numpy as np

        diag_path = Path(args.diag_out).expanduser()
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            diag_path,
            swing_force_n=traces["swing_force_n"].detach().cpu().numpy(),
            tilt_deg=traces["tilt_deg"].detach().cpu().numpy(),
            trunk_z=traces["trunk_z"].detach().cpu().numpy(),
            margin=traces["margin"].detach().cpu().numpy(),
            stance_hip_roll=traces["stance_hip_roll"].detach().cpu().numpy(),
            root_roll_rad=traces["root_roll"].detach().cpu().numpy(),
            hip_roll_beyond_soft=(
                traces["stance_hip_roll"].abs()
                > HIP_ROLL_SOFT_LIMIT).detach().cpu().numpy(),
            hip_roll_hard_limit=np.float64(HIP_ROLL_HARD_LIMIT),
            hip_roll_soft_limit=np.float64(HIP_ROLL_SOFT_LIMIT),
            sides=sides.detach().cpu().numpy(),
            hold_z_target=hold_z_target.detach().cpu().numpy(),
            hold_dt=np.float64(dt),
            hold_s=np.float64(args.hold_s),
            force_max_n=np.float64(FORCE_MAX_N),
            tilt_max_deg=np.float64(args.tilt_max),
            z_tol=np.float64(args.z_tol),
            margin_min=np.float64(MARGIN_MIN),
            checkpoint=np.array(str(checkpoint)),
            first_step=np.asarray(first["per_env"]["first_step"], dtype=np.int64),
            first_time_s=np.asarray(first["per_env"]["first_time_s"],
                                    dtype=np.float64),
            first_gate=np.array(first["per_env"]["first_gate"]),
        )
        print(f"diag npz: {diag_path} ({diag_path.stat().st_size} bytes)")

    # Report the delay the simulator actually applied. The action-delay module
    # is only installed when XGODUCK_ACTION_DELAY* was set before env-cfg import.
    active_delay = 0.0
    try:
        from mjlab_microduck import action_delay
        active_delay = float(action_delay.current_delay_steps())
    except Exception:
        pass
    requested = (None if args.delay is None
                 else int(args.delay))
    if requested is None:
        raw = os.environ.get("XGODUCK_ACTION_DELAY")
        requested = int(raw) if raw not in (None, "") else 0

    result = {
        "task": args.task,
        "checkpoint": str(checkpoint),
        "reference": str(reference_path),
        "tilt_max_deg": float(args.tilt_max),
        "device": str(args.device),
        "num_envs": n,
        "settle_s": float(args.settle_s),
        "hold_s": float(args.hold_s),
        "hold_steps": int(steps_hold),
        "lift_scale": float(args.lift_scale),
        "assist_scale": wanted_assist,
        "assist_active_scale": active_assist,
        "thresholds": {
            "force_max_n": FORCE_MAX_N,
            "tilt_max_deg": float(args.tilt_max),
            "z_tol": float(args.z_tol),
            "margin_min": MARGIN_MIN,
        },
        "action_delay": {
            "requested_frames": requested,
            "active_frames": int(active_delay) if active_delay.is_integer()
            else active_delay,
            "env_var": os.environ.get("XGODUCK_ACTION_DELAY"),
        },
        "hold_z_target_m": {
            "right": float(hold_z_target[sides].mean()),
            "left": float(hold_z_target[~sides].mean()),
        },
        "diag_out": (str(Path(args.diag_out).expanduser())
                     if args.diag_out else None),
        "first_violation": first,
        "hip_roll": hip_block,
        **scalar_summary(score),
    }
    return result


def print_result(result: dict) -> None:
    delay = result["action_delay"]["active_frames"]
    side = result.get("clean_rate_by_side", {})
    print(f"delay={delay} frames: overall clean {result['clean_rate']:.3f} "
          f"({result['clean_count']}/{result['num_envs']})  "
          f"right {side.get('right', float('nan')):.3f}  "
          f"left {side.get('left', float('nan')):.3f}  "
          f"assist={result.get('assist_scale', float('nan')):.2f}")
    counts = result["failure_counts"]
    print("  failures (envs, an env can fail several reasons): "
          + ", ".join(f"{name}={counts[name]}" for name in REASON_NAMES)
          + f", any={counts['any']}")
    if "first_violation" in result:
        print_first_violation(result["first_violation"])
    if "hip_roll" in result:
        print_hip_roll(result["hip_roll"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _child_argv(args, checkpoint: Path, frames: int, out_path: Path,
                diag_path: Path | None = None) -> list[str]:
    argv = [
        sys.executable, str(Path(__file__).resolve()),
        "--task", args.task,
        "--checkpoint", str(checkpoint),
        "--num-envs", str(args.num_envs),
        "--settle-s", str(args.settle_s),
        "--hold-s", str(args.hold_s),
        "--tilt-max", str(args.tilt_max),
        "--z-tol", str(args.z_tol),
        "--lift-scale", str(args.lift_scale),
        "--assist-scale", str(args.assist_scale),
        "--device", args.device,
        "--delay", str(frames),
        "--out", str(out_path),
    ]
    if diag_path is not None:
        argv += ["--diag-out", str(diag_path)]
    if getattr(args, "reference", None):
        argv += ["--reference", str(args.reference)]
    return argv


def _per_delay_diag_path(base: Path, frames: int) -> Path:
    """Per-delay npz path so the two children cannot overwrite each other."""
    return base.with_name(f"{base.stem}_delay{frames}{base.suffix}")


def run_both_delays(args, checkpoint: Path) -> dict:
    """Re-exec this script at 0 and 4 delay frames; merge the two JSONs."""
    runs = {}
    diag_base = (Path(args.diag_out).expanduser() if args.diag_out else None)
    diag_paths = {}
    with tempfile.TemporaryDirectory(prefix="clean_stance_delays_") as tmp:
        for frames in DELAY_SETTINGS:
            out_path = Path(tmp) / f"delay_{frames}.json"
            diag_path = (_per_delay_diag_path(diag_base, frames)
                         if diag_base is not None else None)
            if diag_path is not None:
                diag_path.parent.mkdir(parents=True, exist_ok=True)
                diag_paths[str(frames)] = str(diag_path)
            env = dict(os.environ)
            env["XGODUCK_ACTION_DELAY"] = str(frames)
            print(f"=== delay {frames} frames ===", flush=True)
            subprocess.run(
                _child_argv(args, checkpoint, frames, out_path, diag_path),
                env=env, check=True,
            )
            runs[str(frames)] = json.loads(
                out_path.read_text(encoding="utf-8"))
    merged = {
        "task": args.task,
        "checkpoint": str(checkpoint),
        "reference": runs["0"].get("reference", ""),
        "tilt_max_deg": float(args.tilt_max),
        "num_envs": int(args.num_envs),
        "settle_s": float(args.settle_s),
        "hold_s": float(args.hold_s),
        "lift_scale": float(args.lift_scale),
        "assist_scale": float(args.assist_scale),
        "thresholds": {
            "force_max_n": FORCE_MAX_N,
            "tilt_max_deg": float(args.tilt_max),
            "z_tol": float(args.z_tol),
            "margin_min": MARGIN_MIN,
        },
        "diag_out": diag_paths or None,
        "hold_z_target_m": runs["0"].get("hold_z_target_m"),
        "delays": runs,
    }
    print("=== merged ===")
    for frames, run in runs.items():
        print_result(run)
    return merged


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--reference", default=None,
                    help="single-leg reference JSON; drives both the reset "
                         "pose and hold_z_target (default: the task's file; "
                         "use single_leg_reference_xgoduck.json for the Real "
                         "task)")
    ap.add_argument("--checkpoint", required=True,
                    help="policy checkpoint (.pt); no implicit model_500")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--hold-s", type=float, default=4.0)
    ap.add_argument("--tilt-max", type=float, default=TILT_MAX_DEG,
                    help="trunk tilt gate in degrees (strict: tilt < value)")
    ap.add_argument("--z-tol", type=float, default=Z_TOL,
                    help="trunk height tolerance around the keyframe hold "
                         "height, metres (inclusive: |err| <= value)")
    ap.add_argument("--lift-scale", type=float, default=1.0)
    ap.add_argument("--assist-scale", type=float, default=0.0,
                    help="virtual weight-relief scale; evaluation defaults to "
                         "0 (assist off). 1.0 is diagnostic only")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None, help="JSON output path")
    ap.add_argument("--diag-out", default=None,
                    help="save the hold-window traces as an .npz for diagnosis "
                         "(with --both-delays: <stem>_delay<frames>.npz)")
    ap.add_argument("--delay", type=int, default=None,
                    help="pin XGODUCK_ACTION_DELAY frames in this process "
                         "(e.g. 0 or 4)")
    ap.add_argument("--both-delays", action="store_true",
                    help="evaluate 0 and 4 delay frames in subprocesses and "
                         "merge their JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    checkpoint = _require_checkpoint(args.checkpoint)

    if args.both_delays:
        merged = run_both_delays(args, checkpoint)
        text = json.dumps(merged, indent=2)
        print(text)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        return 0

    if args.delay is not None:
        # The env-cfg module reads this at import time; set it before the lazy
        # imports in run_rollout pull it in.
        os.environ["XGODUCK_ACTION_DELAY"] = str(args.delay)

    result = run_rollout(args, checkpoint)
    print_result(result)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
