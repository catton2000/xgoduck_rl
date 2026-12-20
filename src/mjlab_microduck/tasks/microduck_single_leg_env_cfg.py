"""Microduck *single-leg* task: stand -> one-leg hold -> stand.

Reuses the SitStand factory's robot, sensors, observations, domain
randomisation and regularisers, then swaps the command, posture rewards and
reset state for the single-leg sequence. XgoDuck registration lives in
`tasks/__init__.py`.
"""

from copy import deepcopy
import math

from mjlab.envs import mdp as base_mdp
from mjlab.managers import (
    CurriculumTermCfg,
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
from mjlab_microduck.tasks.single_leg_helpers import load_keyframes

SINGLE_LEG_DWELL_S = (6.5, 9.5)
LIFT_SCALE_STAGES = (
    # Curriculum steps are env steps; 24 steps per iteration.
    # 2026-12-18 accelerated schedule (was 5000/12000 iterations): the 2k A/B
    # never left 0.33, and the head-propping failure only appears at full
    # lift, so both A/B arms now reach 1.0 by iteration 6000.
    {"step": 0, "scale": 0.33},
    {"step": 3000 * 24, "scale": 0.67},
    {"step": 6000 * 24, "scale": 1.0},
)


def _overrides(raw: dict) -> dict:
    return {int(key): float(value) for key, value in raw.items()}


def make_microduck_single_leg_env_cfg(
    play: bool = False,
    rough: bool = False,
    head_term: bool = False,
):
    cfg = make_microduck_sitstand_env_cfg(play=play, rough=rough)
    keyframes = load_keyframes()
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
        "joint_indices": single_leg_mdp._LEG_JOINTS,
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
    cfg.rewards["single_leg_height"] = RewardTermCfg(
        func=single_leg_mdp.single_leg_height_gaussian, weight=1.0,
        params={**height, "std": 0.02},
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
    cfg.rewards["tilt"] = RewardTermCfg(
        func=single_leg_mdp.tilt_penalty, weight=-3.0,
        params={"deadband_deg": 10.0, "full_scale_deg": 25.0},
    )
    cfg.rewards["return_upright"] = RewardTermCfg(
        func=single_leg_mdp.return_upright, weight=2.0,
        params={"command_name": "twist", "std_deg": 5.0},
    )
    # Contact-gated lift: the only trustworthy signal is per-foot contact.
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
                "min_height": 0.095,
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

    # ── Curricula: keep DR/push, drop sit/stand-specific ones ────────────────
    for name in ("head_pose_range", "descent_speed_weight", "rise_speed_weight"):
        cfg.curriculum.pop(name, None)
    cfg.curriculum["single_leg_lift_scale"] = CurriculumTermCfg(
        func=single_leg_mdp.set_lift_scale,
        params={"stages": list(LIFT_SCALE_STAGES)},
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
    return cfg
