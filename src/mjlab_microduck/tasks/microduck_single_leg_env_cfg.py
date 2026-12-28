"""Microduck *single-leg* task: stand -> one-leg hold -> stand.

Reuses the SitStand factory's robot, sensors, observations, domain
randomisation and regularisers, then swaps the command, posture rewards and
reset state for the single-leg sequence. XgoDuck registration lives in
`tasks/__init__.py`.
"""

from copy import deepcopy
from dataclasses import replace as _dc_replace
import math

from mjlab.envs import mdp as base_mdp
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    make_microduck_sitstand_env_cfg,
)
from mjlab_microduck.tasks import single_leg_mdp
from mjlab_microduck import single_leg_assist
from mjlab_microduck.tasks.single_leg_helpers import (
    DEFAULT_KEYFRAMES_PATH, load_keyframes)

SINGLE_LEG_DWELL_S = (6.5, 9.5)
import os as _os

# 2026-12-22: fine-tuning resets the curriculum to 0.33 lift, so a warm-started policy
# is trained at an easier task than the one it is evaluated (and deployed) on. That
# mismatch alone explains most of the "fine-tuning destroys the policy" results. Set
# XGODUCK_LIFT_SCALE_FIXED=1.0 to pin the curriculum for fine-tuning runs.
_LIFT_FIXED = _os.environ.get("XGODUCK_LIFT_SCALE_FIXED")

# 2026-12-23: soft-limit experiment. The stance hip roll saturates just under
# the 0.9 soft limit (0.3456 rad = 19.8 deg), while the static envelope needs
# ~20.5-21.1 deg to put the CoM over the support foot; XGODUCK_SOFT_LIMIT=1.0
# makes the soft limit equal the hard range for the single-leg entity only.
_SOFT_LIMIT_RAW = _os.environ.get("XGODUCK_SOFT_LIMIT")
_SOFT_LIMIT = (float(_SOFT_LIMIT_RAW)
               if _SOFT_LIMIT_RAW not in (None, "") else None)

# 2026-12-23: fine-tuning switch. XGODUCK_ASSIST=0 removes the assistive step
# event AND its curriculum, so a warm-started run is not silently re-assisted
# at step 0. Default 1 preserves the current behaviour.
_ASSIST_RAW = _os.environ.get("XGODUCK_ASSIST")
_ASSIST_ENABLED = _ASSIST_RAW not in ("0", "false", "False")

# 2026-12-23: the height rewards are local, so a sunk policy (70-95 mm) has no
# gradient back to 137 mm. The linear deficit term fixes that; default ON.
_HEIGHT_DEFICIT_RAW = _os.environ.get("XGODUCK_HEIGHT_DEFICIT")
_HEIGHT_DEFICIT_ENABLED = _HEIGHT_DEFICIT_RAW not in ("0", "false", "False")

# 2026-12-23: measurement switches for replaying the 12-17 61-dim checkpoint.
# XGODUCK_CAPTURE_OBS=0 removes the six capture-point observation entries;
# XGODUCK_REFERENCE_RESET=0 removes the 40% reference-stance reset. Defaults
# preserve the current training task.
_CAPTURE_OBS_ENABLED = _os.environ.get("XGODUCK_CAPTURE_OBS") not in ("0", "false", "False")
_REFERENCE_RESET_ENABLED = _os.environ.get("XGODUCK_REFERENCE_RESET") not in ("0", "false", "False")

# Crouch termination. 0.095 let the policy sink to ~73 mm before the Gaussian
# reward went flat; 0.115 ends the episode while the stance is still tall
# enough to recover. XGODUCK_TRUNK_MIN=0.095 restores the old behaviour.
_TRUNK_MIN = float(_os.environ.get("XGODUCK_TRUNK_MIN", 0.115))
# Fine-tuning pins: keep the push DR and the clear-time target at a fixed value
# instead of letting the run's local clock restart the curricula.
_PUSH_MAX = _os.environ.get("XGODUCK_PUSH_MAX")
_CLEAR_TARGET = _os.environ.get("XGODUCK_CLEAR_TARGET")
# 2026-12-27: per-env horizontal CoM offset randomization (mm, 0 disables).
_COM_OFFSET_M = single_leg_mdp.parse_com_offset_range(
    _os.environ.get("XGODUCK_COM_OFFSET_RANGE", "5"))
# 2026-12-27: head servo sag (deg, 'yaw,roll', '0' disables) and KP/KD DR.
_HEAD_SAG_RAD = single_leg_mdp.parse_head_sag_range(
    _os.environ.get("XGODUCK_HEAD_SAG_DEG", "17,20"))
_MOTOR_GAIN_DR = _os.environ.get("XGODUCK_MOTOR_GAIN_DR", "1") not in (
    "0", "false", "False")


def _reference_reset_fraction() -> float:
    """Fraction of episodes that start in the reference stance (0.4 default)."""
    raw = _os.environ.get("XGODUCK_REFERENCE_RESET_FRACTION")
    if raw in (None, ""):
        return 0.4
    value = float(raw)
    if not 0.0 <= value <= 1.0:
        raise ValueError("XGODUCK_REFERENCE_RESET_FRACTION must be within [0, 1]")
    return value


def _assist_fade_iters() -> int:
    """Iteration by which the assist fades to zero (4000 default)."""
    raw = _os.environ.get("XGODUCK_ASSIST_FADE")
    if raw in (None, ""):
        return 4000
    value = int(raw)
    if value <= 0:
        raise ValueError("XGODUCK_ASSIST_FADE must be positive")
    return value


def apply_soft_limit_override(entity_cfg):
    """Return ``entity_cfg`` with the XGODUCK_SOFT_LIMIT factor applied.

    A no-op when the env var is unset, so the default 0.9 behaviour is exactly
    preserved. The registered task swaps in its own robot entity after the
    factory runs, so `tasks/__init__.py` calls this again on that entity.
    """
    if _SOFT_LIMIT is None:
        return entity_cfg
    return _dc_replace(
        entity_cfg,
        articulation=_dc_replace(
            entity_cfg.articulation,
            soft_joint_pos_limit_factor=float(_SOFT_LIMIT),
        ),
    )

LIFT_SCALE_STAGES = (
    # Curriculum steps are env steps; 24 steps per iteration.
    # 2026-12-18 accelerated schedule (was 5000/12000 iterations): the 2k A/B
    # never left 0.33, and the head-propping failure only appears at full
    # lift, so both A/B arms now reach 1.0 by iteration 6000.
    {"step": 0, "scale": 0.33},
    {"step": 3000 * 24, "scale": 0.67},
    {"step": 6000 * 24, "scale": 1.0},
)

if _LIFT_FIXED:
    LIFT_SCALE_STAGES = ({"step": 0, "scale": float(_LIFT_FIXED)},)
    print(f"[curriculum] lift scale pinned at {float(_LIFT_FIXED):.2f} "
          f"(fine-tune; default curriculum starts at 0.33)")


def _overrides(raw: dict) -> dict:
    return {int(key): float(value) for key, value in raw.items()}


# 2026-12-22: the real servos lag 80-100 ms (measured, 4-5 frames at 50 Hz) against a
# pendulum time constant of ~115 ms; the zero-lag-trained policy oscillates and tips on
# hardware. Opt in at training time only, e.g. XGODUCK_ACTION_DELAY=4 uv run train ...
import os as _os

_FIXED_DELAY = _os.environ.get("XGODUCK_ACTION_DELAY")
_DELAY_RANGE_RAW = _os.environ.get("XGODUCK_ACTION_DELAY_RANGE")
_DELAY_RANGE_STAGES_RAW = _os.environ.get("XGODUCK_ACTION_DELAY_RANGE_STAGES")
_DELAY_RANGE = None
_DELAY_RANGE_STAGES = None
if _FIXED_DELAY is not None:
    from ..action_delay import install_action_delay
    install_action_delay(int(_FIXED_DELAY), fixed=True)   # evaluation / pinned
    if _DELAY_RANGE_RAW or _DELAY_RANGE_STAGES_RAW:
        print("[action_delay] ignoring XGODUCK_ACTION_DELAY_RANGE/_STAGES: fixed "
              f"XGODUCK_ACTION_DELAY={_FIXED_DELAY} wins")
elif _DELAY_RANGE_STAGES_RAW not in (None, ""):
    from ..action_delay import install_action_delay, parse_range_stages
    _DELAY_RANGE_STAGES = parse_range_stages(_DELAY_RANGE_STAGES_RAW)
    _DELAY_RANGE = (_DELAY_RANGE_STAGES[0][0], _DELAY_RANGE_STAGES[0][1])
    install_action_delay(lag_range=_DELAY_RANGE)
    print(f"[action_delay] range curriculum stages: {_DELAY_RANGE_STAGES_RAW}")
elif _DELAY_RANGE_RAW not in (None, ""):
    from ..action_delay import install_action_delay, parse_lag_range
    _DELAY_RANGE = parse_lag_range(_DELAY_RANGE_RAW)
    install_action_delay(lag_range=_DELAY_RANGE)
elif _os.environ.get("XGODUCK_ACTION_DELAY_RAMP"):
    from ..action_delay import install_action_delay
    install_action_delay(0.0, fixed=False)               # curriculum ramps it

# 0 frames -> 2 frames -> the measured 4 frames (80 ms) over 4000 iterations
DELAY_STAGES = (
    {"step": 0, "steps": 0},
    {"step": 1000 * 24, "steps": 2},
    {"step": 2000 * 24, "steps": 4},
)


def make_microduck_single_leg_env_cfg(
    play: bool = False,
    rough: bool = False,
    head_term: bool = False,
    single_leg_reference=None,
):
    cfg = make_microduck_sitstand_env_cfg(play=play, rough=rough)
    # Scope the soft-limit override to this task: `cfg.scene.entities["robot"]`
    # points at the shared MICRODUCK_STANDUP_ROBOT_CFG, so replace instead of
    # mutating it. With the env var unset nothing changes. NOTE: the registered
    # task wrapper swaps in another robot entity afterwards and applies the
    # same override there.
    cfg.scene.entities = {
        **cfg.scene.entities,
        "robot": apply_soft_limit_override(cfg.scene.entities["robot"]),
    }
    reference_path = str(single_leg_reference) if single_leg_reference else str(
        DEFAULT_KEYFRAMES_PATH)
    keyframes = load_keyframes(reference_path)
    left = _overrides(keyframes["left"]["joint_overrides"])
    right = _overrides(keyframes["right"]["joint_overrides"])
    stand_z = float(keyframes["stand_z"])
    left_z = float(keyframes["left"]["trunk_z"])
    right_z = float(keyframes["right"]["trunk_z"])
    lift_mm = float(keyframes["lift_mm"])

    # Drop the sit/stand-specific reward stack; keep the shared regularisers.
    for name in list(cfg.rewards):
        if (name.startswith("posture_")
                or name in {"rise_bootstrap", "descent_speed", "rise_speed",
                            "gentle_motion", "upright_linear",
                            "upright_while_tall", "head_pose_tracking"}):
            del cfg.rewards[name]

    # ── Command: [lift_flag, side, 0] ────────────────────────────────────────
    command = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.resampling_time_range = SINGLE_LEG_DWELL_S
    command.debug_vis = False
    base = {k: v for k, v in vars(command).items()
            if k not in ("sit_prob", "sit_z", "stand_z")}
    cfg.commands["twist"] = single_leg_mdp.SingleLegCommandCfg(
        **{
            **base,
            # `vars()` copied SitStandCommandCfg.class_type; keep metadata honest.
            "class_type": single_leg_mdp.SingleLegCommand,
            "lift_prob": 0.5,
            "side_prob": 0.5,
            "ramp_s": 2.0,
            # Key "left" = left support/right swing, so the LEFT swing knee is
            # the knee override in keyframe "right" and vice versa.
            "left_swing_knee": right.get(3, 0.0),
            "right_swing_knee": left.get(12, 0.0),
        }
    )

    # Freeze the external head command in HOME (v1).
    cfg.commands.pop("head_pose", None)
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 4},
        )

    # ── Rewards ──────────────────────────────────────────────────────────────
    pose = {
        "command_name": "twist",
        "left_overrides": left,
        "right_overrides": right,
        "joint_indices": single_leg_mdp._POSE_JOINTS,
    }
    height = {
        "command_name": "twist",
        "stand_z": stand_z,
        "left_z": left_z,
        "right_z": right_z,
    }
    cfg.rewards["single_leg_pose"] = RewardTermCfg(
        func=single_leg_mdp.single_leg_pose_match, weight=4.0,
        params={**pose, "std": 0.5},
    )
    cfg.rewards["single_leg_pose_l1"] = RewardTermCfg(
        func=single_leg_mdp.single_leg_pose_l1, weight=1.0, params=pose,
    )
    cfg.rewards["single_leg_head_pose"] = RewardTermCfg(
        func=single_leg_mdp.single_leg_head_pose, weight=2.0,
        params={"command_name": "twist", "left_overrides": left,
                "right_overrides": right, "std": 0.35},
    )
    cfg.rewards["single_leg_head_pose_l1"] = RewardTermCfg(
        func=single_leg_mdp.single_leg_head_pose_l1, weight=2.0,
        params={"command_name": "twist", "left_overrides": left,
                "right_overrides": right},
    )
    cfg.rewards["single_leg_height"] = RewardTermCfg(
        func=single_leg_mdp.single_leg_height_gaussian, weight=1.0,
        params={**height, "std": 0.02},
    )
    if _HEIGHT_DEFICIT_ENABLED:
        cfg.rewards["single_leg_height_deficit"] = RewardTermCfg(
            func=single_leg_mdp.single_leg_height_deficit, weight=-20.0,
            params={**height, "deadband_m": 0.005},
        )
    cfg.rewards["single_leg_composite"] = RewardTermCfg(
        func=single_leg_mdp.single_leg_composite, weight=1.0,
        params={**pose, **height, "height_std": 0.03, "pose_std": 0.4},
    )
    cfg.rewards["single_leg_stillness"] = RewardTermCfg(
        func=single_leg_mdp.single_leg_stillness, weight=1.0,
        params={**height, "lift_mm": lift_mm},
    )
    # The stance geometry (feet ~45 mm apart, CoM ~35 mm from the support
    # site) requires a 16-18 deg body lean to put the CoM over the support
    # foot. A 3/8 deg penalty capped the lean at ~10 deg and the policy
    # stalled (swing foot still loaded 2.3 N). 10/25 with weight -3 let the
    # policy lift already at iteration 500 (41 mm, 4.1 s clear) but settle at
    # a saturated 29 deg. Trying to fix that with 10/30 and weight -5
    # (2026-12-17 evening) suppressed the lift for ~8000 iterations and the
    # late policy propped its head/trunk to buy swing clearance. 2026-12-18
    # A/B goes back to 10/25/-3 and instead forbids head-ground contact
    # outright (see `head_term` below); keep the tilt term unchanged between
    # both arms.
    # 2026-12-21 block 5: the reward-term split on model_500 shows the ONE term that
    # pays more for grazing is `tilt` (+0.995 per step): a grazing stance leans less and
    # therefore dodges 80% of this penalty, which outweighs the clearance rewards it
    # loses (-0.56) and stillness (-0.35), net +0.14 in favour of touching. The correct
    # stance leans ~22 deg, so move the penalty onset above it (24 deg) and keep the
    # slope gentle (full scale 40). Weight unchanged: 2026-12-17 tried 10/30 at -5 and
    # changed the onset AND the weight at once, which confounded that result.
    # 2026-12-22 (B): the reward-term split showed the grazing stance gains +0.995/step
    # here, because the correct pose leans ~22 deg and paid ~80% of this penalty. Make
    # the working lean free (deadband 24) while keeping a hard wall past it (full 34),
    # so the clean stance is the reward optimum rather than a lucky trajectory point.
    cfg.rewards["tilt"] = RewardTermCfg(
        func=single_leg_mdp.tilt_penalty, weight=-3.0,
        params={"deadband_deg": 24.0, "full_scale_deg": 34.0},
    )
    cfg.rewards["return_upright"] = RewardTermCfg(
        func=single_leg_mdp.return_upright, weight=2.0,
        params={"command_name": "twist", "std_deg": 5.0},
    )
    # Contact-gated lift: the only trustworthy signal is per-foot contact.
    # 2026-12-21: site_lift_m is the SWING-MINUS-SUPPORT site height, and the term
    # pays 0.5 unconditionally plus 0.5*progress. At 0.02 m both the holding group
    # (75 mm) and the failing group (54 mm) were already saturated, so height carried
    # no gradient at all. 0.07 m is the measured holding height, so lifting further
    # now pays and lying down (swdz ~22 mm) pays nothing.
    cfg.rewards["swing_foot_clear"] = RewardTermCfg(
        func=single_leg_mdp.swing_foot_clear, weight=6.0,
        params={"command_name": "twist", "site_lift_m": 0.02},
    )
    # Continuous unloading: pays for reducing the swing-foot load before the
    # binary contact threshold is crossed.
    cfg.rewards["swing_force_relief"] = RewardTermCfg(
        func=single_leg_mdp.swing_force_relief, weight=2.0,
        params={"command_name": "twist", "max_force_n": 4.0},
    )
    cfg.rewards["support_foot_contact"] = RewardTermCfg(
        func=single_leg_mdp.support_foot_contact, weight=1.0,
        params={"command_name": "twist"},
    )
    # 2026-12-21: the group diagnostic on 2026-12-17_17-26-06/model_500 shows the
    # only variable that separates a holding env from a failing one is swing-foot
    # clearance: the unloaded group lifts 74.9 +- 8.0 mm, the loaded one only
    # 53.6 +- 2.6 mm with a 34 N peak force, i.e. it keeps grazing. Tilt and the
    # support foot's lateral offset do not separate the groups. Raise the price of
    # touching. NOTE: this lever alone was tried on 2026-12-21 (weight 4.0) and made
    # the policy lie down instead; block 4 leaves it at 2.0 and shapes the height
    # through swing_foot_clear's site_lift_m instead.
    # 2026-12-22 (change 3): nothing rewarded HOLDING the stance, so "lift, lean and
    # fall" scored like "lift and hold" and the delayed policies learned the former.
    # 2026-12-22: capture-point state as an observation (Zhou et al. 2608.00500).
    # Without it a policy can only RECOVER balance (hopping / re-planting) - never
    # prevent the loss - which is exactly what every policy here has done.
    if _CAPTURE_OBS_ENABLED:
        cfg.observations["actor"].terms["capture_point"] = ObservationTermCfg(
            func=single_leg_mdp.capture_point_obs,
            params={"command_name": "twist"},
        )
    cfg.rewards["capture_margin"] = RewardTermCfg(
        func=single_leg_mdp.capture_margin_penalty, weight=-2.0,
        params={"command_name": "twist", "deadband_m": 0.02},
    )
    cfg.rewards["capture_ttb"] = RewardTermCfg(
        func=single_leg_mdp.capture_ttb_penalty, weight=-2.0,
        params={"command_name": "twist", "reaction_s": 0.30},
    )
    cfg.rewards["stance_rate"] = RewardTermCfg(
        func=single_leg_mdp.stance_rate_penalty, weight=-0.5,
        params={"command_name": "twist"},
    )
    cfg.rewards["action_jerk"] = RewardTermCfg(
        func=single_leg_mdp.action_jerk_penalty, weight=-0.2,
    )
    cfg.rewards["single_leg_hold"] = RewardTermCfg(
        func=single_leg_mdp.single_leg_hold_bonus, weight=5.0,
        params={"command_name": "twist", "reference_path": reference_path},
    )
    cfg.rewards["swing_foot_contact"] = RewardTermCfg(
        func=single_leg_mdp.swing_foot_contact_penalty, weight=2.0,
        params={"command_name": "twist"},
    )
    cfg.rewards["support_foot_still"] = RewardTermCfg(
        func=single_leg_mdp.support_foot_still, weight=1.0,
        params={"command_name": "twist", "std_mps": 0.02},
    )
    # Explicit lateral weight transfer onto the support foot (the repo's
    # ball-kick lesson: without it the CoM stays centered and the robot tips
    # the moment the swing foot unloads).
    # std 20 mm (was 35): at 35 mm the Gaussian still paid 1.0, so the policy
    # had no gradient left to push the CoM onto the support foot and pressed
    # the swing leg down instead (500-1000 stall, 2.3 N swing load).
    cfg.rewards["com_over_support"] = RewardTermCfg(
        func=single_leg_mdp.com_over_support, weight=3.0,
        params={"command_name": "twist", "std_m": 0.020},
    )
    cfg.rewards["head_ground"] = RewardTermCfg(
        func=single_leg_mdp.head_ground_penalty, weight=2.0,
        params={"sensor_name": "head_ground_contact"},
    )
    # ── Head-ground contact sensor (full-collision model) ────────────────────
    # Head/neck/trunk contacts: a fall can prop on any of them, so monitor all
    # of the GETUP collision geoms, not just the jaw.
    head_sensor = ContactSensorCfg(
        name="head_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=(r"^(head_collision|head_pitch_collision|"
                     r"head_yaw_collision|neck_collision|trunk_collision)$"),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )
    cfg.scene.sensors = (*cfg.scene.sensors, head_sensor)

    # ── Fall terminations ────────────────────────────────────────────────────
    # 2026-12-21: 60 deg / 95 mm let a collapsed pose farm swing_foot_clear for the
    # ~1 s before it tripped the height gate, so raising the swing-contact penalty
    # (block 2, weight 4.0) produced a policy that lay down instead (play-mode
    # diagnostic: tilt 49.9 deg, trunk 83.6 mm, swing foot only 21.7 mm clear).
    # Tighten both gates so lying down is unprofitable; the working stance is 22 deg
    # and 137 mm, so it keeps margin against 35 deg / 115 mm.
    # The sit-stand factory drops `fell_over` so the duck may lie down; this
    # task requires staying up. Without a termination a fallen env spends the
    # full 600 steps collecting fall-reward, which is exactly what the
    # iteration-500 policy of the 2026-12-17 run learned (trunk z 0.071 m,
    # tilt 106 deg, head on the floor). Play mode keeps them off so the eval
    # observes a fall instead of respawning mid-measurement.
    if not play:
        cfg.terminations["fell_over"] = TerminationTermCfg(
            func=base_mdp.bad_orientation,
            params={
                "limit_angle": math.radians(60.0),
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            },
        )
        cfg.terminations["trunk_too_low"] = TerminationTermCfg(
            func=microduck_mdp.root_height_below,
            params={
                "min_height": _TRUNK_MIN,
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            },
        )
        # A/B arm: any head/neck/trunk contact with the floor ends the
        # episode. The soft `head_ground` reward (weight 2) was not enough to
        # stop the 2026-12-17 policy from leaning until the trunk propped on
        # the ground to buy `swing_foot_clear`. Kept off for the control arm;
        # `fell_over`/`trunk_too_low` remain identical in both arms.
        if head_term:
            cfg.terminations["head_ground"] = TerminationTermCfg(
                func=single_leg_mdp.head_ground_terminated,
                params={"sensor_name": "head_ground_contact"},
            )

    # ── Reset: standing only; the command teaches the lift and return ────────
    # `reset_root_state_uniform` ADDS pose_range to default_root_state, so z
    # must be an offset. An absolute stand height here spawned every episode
    # 13.8 cm above the floor (free fall before the policy acts).
    cfg.events.pop("set_ground_state", None)
    cfg.events["reset_base"].params["pose_range"]["z"] = (-0.005, 0.005)
    if _DELAY_RANGE is not None:
        from .. import action_delay as _action_delay
        cfg.events["reset_single_leg_action_delay"] = EventTermCfg(
            func=_action_delay.reset_env_lags,
            mode="reset",
            params={},
        )
    # 2026-12-22 (change 1): start 40% of episodes inside the one-leg keyframe stance.
    # Every episode used to start in the two-foot stand, so the policy had to discover
    # the shift, the lift and the balance at once - and it never found the narrow
    # stabilising tube under actuator lag.
    # 2026-12-22 (change 4): assistive force so the one-leg start survives long enough
    # for the hold reward to pay anything. Faded to zero by iteration 4000.
    if _ASSIST_ENABLED:
        cfg.events["single_leg_assist"] = EventTermCfg(
            func=single_leg_assist.apply_assist,
            mode="step",
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
    if _REFERENCE_RESET_ENABLED:
        cfg.events["reset_single_leg_stance"] = EventTermCfg(
            func=single_leg_mdp.reset_to_single_leg_stance,
            mode="reset",
            params={"fraction": _reference_reset_fraction(),
                "asset_cfg": SceneEntityCfg("robot"),
                "reference_path": reference_path},
        )
    if _COM_OFFSET_M > 0.0:
        print(f"[com_offset] reset+step hooks active, +-{_COM_OFFSET_M*1000:.1f} mm")
        cfg.events["reset_single_leg_com_offset"] = EventTermCfg(
            func=single_leg_mdp.sample_com_offset, mode="reset",
            params={"max_offset_m": _COM_OFFSET_M})
        cfg.events["single_leg_com_offset_torque"] = EventTermCfg(
            func=single_leg_mdp.apply_com_offset_torque, mode="step",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=["trunk_base"]),
                    "total_mass_kg": 0.8459})
    if _HEAD_SAG_RAD[0] > 0.0 or _HEAD_SAG_RAD[1] > 0.0:
        print(f"[head_sag] reset hook active, yaw 0..{math.degrees(_HEAD_SAG_RAD[0]):.0f} deg, "
              f"roll 0..{math.degrees(_HEAD_SAG_RAD[1]):.0f} deg")
        cfg.events["reset_single_leg_head_sag"] = EventTermCfg(
            func=single_leg_mdp.sample_head_sag, mode="reset",
            params={"max_yaw_rad": _HEAD_SAG_RAD[0], "max_roll_rad": _HEAD_SAG_RAD[1]})
    if _MOTOR_GAIN_DR and "randomize_motor_gains" not in cfg.events:
        print("[motor_gain_dr] randomize_motor_gains active, kp 0.85..1.15, kd 0.9..1.1")
        cfg.events["randomize_motor_gains"] = EventTermCfg(
            func=microduck_mdp.randomize_delayed_actuator_gains, mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "operation": "scale",
                    "kp_range": (0.85, 1.15), "kd_range": (0.9, 1.1)})

    # ── Curricula: keep DR/push, drop sit/stand-specific ones ────────────────
    for name in ("head_pose_range", "descent_speed_weight", "rise_speed_weight"):
        cfg.curriculum.pop(name, None)
    cfg.curriculum["single_leg_lift_scale"] = CurriculumTermCfg(
        func=single_leg_mdp.set_lift_scale,
        params={"stages": list(LIFT_SCALE_STAGES)},
    )
    if _ASSIST_ENABLED:
        cfg.curriculum["single_leg_assist"] = CurriculumTermCfg(
            func=single_leg_mdp.set_assist_scale,
            params={"stages": [{"step": 0, "scale": 1.0},
                               {"step": _assist_fade_iters() * 24, "scale": 0.0}]},
        )
    if _DELAY_RANGE_STAGES is not None:
        _delay_stages = [
            {"step": it * 24, "lo": lo, "hi": hi}
            for lo, hi, it in _DELAY_RANGE_STAGES
        ]
    else:
        _delay_stages = list(DELAY_STAGES)
    cfg.curriculum["single_leg_action_delay"] = CurriculumTermCfg(
        func=single_leg_mdp.set_action_delay,
        params={"stages": _delay_stages},
    )
    cfg.curriculum["single_leg_clear_target"] = CurriculumTermCfg(
        func=single_leg_mdp.set_clear_target,
        params={"stages": [
            {"step": 0, "scale": 0.2},
            {"step": 250 * 24, "scale": 0.5},
            {"step": 750 * 24, "scale": 1.0},
            {"step": 1500 * 24, "scale": 2.0},
        ]},
    )
    if _CLEAR_TARGET not in (None, ""):
        cfg.curriculum["single_leg_clear_target"].params["stages"] = [
            {"step": 0, "scale": float(_CLEAR_TARGET)}]
    if _PUSH_MAX not in (None, "") and "push_magnitude" in cfg.curriculum:
        push = float(_PUSH_MAX)
        cfg.curriculum["push_magnitude"].params["push_stages"] = [
            {"step": 0, "velocity_range": {"x": (-push, push),
                                           "y": (-push, push)}}]
    return cfg
