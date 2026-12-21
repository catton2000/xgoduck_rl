"""Single-leg *balance* task: the swing leg is free, nothing tracks a pose.

Built from the keyframe single-leg task because robot, sensors, observations,
actions and domain randomisation are all shared. What changes is exactly the
part that blocked the old task: every pose-tracking reward is gone, so the
swing leg can act as the counterweight a one-leg stance needs.
"""

import math

from mjlab.managers import (
    CurriculumTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)

from .microduck_single_leg_env_cfg import make_microduck_single_leg_env_cfg
from .single_leg_balance_mdp import (
    BalanceCommand,
    BalanceCommandCfg,
    set_swing_relief_threshold,
    stand_height_anchor,
    stand_pose_anchor,
    swing_foot_clear_time,
    swing_stomp_penalty,
    swing_foot_grounded_terminated,
    set_swing_term_armed,
)

# 24 env steps per training iteration. The old schedule only reached full
# lift at iteration 6000 of 8000, so three quarters of the run trained a
# task nobody was measuring.
BALANCE_LIFT_STAGES = (
    {"step": 0, "scale": 0.3},
    {"step": 1500 * 24, "scale": 1.0},
)

# Swing-foot load ceiling, ramped down so unloading becomes the only way to
# keep scoring: 4 N is winnable while the foot still carries ~1 N.
BALANCE_RELIEF_STAGES = (
    {"step": 0, "value": 4.0},
    {"step": 500 * 24, "value": 2.5},
    {"step": 1000 * 24, "value": 1.2},
    {"step": 1500 * 24, "value": 0.5},
)

BALANCE_REWARDS = (
    "stand_height_anchor",
    "stand_pose_anchor",
    "swing_force_relief",
    "swing_stomp_penalty",
    "swing_foot_clear_time",
    "support_foot_contact",
    "com_over_support",
    "tilt",
)

DROPPED_REWARDS = (
    # The site-height version of clearance pays for leaning: once the support
    # foot tilts, the site height difference is body roll, not lift.
    "swing_foot_clear",
    "single_leg_pose",
    "single_leg_pose_l1",
    "single_leg_height",
    "single_leg_composite",
    "single_leg_stillness",
    "return_upright",
    "head_ground",
)


def make_microduck_single_leg_balance_env_cfg(play: bool = False,
                                              **_ignored):
    cfg = make_microduck_single_leg_env_cfg(play=play, head_term=True)

    for name in DROPPED_REWARDS:
        cfg.rewards.pop(name, None)

    # Same command layout as the runtime buffer; only the alpha seeding moves,
    # because there is no keyframe pose to seed from.
    fields = dict(vars(cfg.commands["twist"]))
    fields["class_type"] = BalanceCommand
    cfg.commands["twist"] = BalanceCommandCfg(**fields)

    # Stand attractor. Removing every posture term also removed the only
    # reward that kept the duck upright between lifts, and the 2000-iteration
    # smoke run learned to lie down instead (85% head-ground in eval). Both
    # anchors are gated by (1 - alpha), so the lift phase has no pose target.
    # EntityCfg.init_state.pos is a (0,0,0) placeholder here; the real stand
    # height lives in the robot constants. Reading the placeholder made the
    # whole anchor pay exactly zero for a 2000-iteration run.
    from ..robot.xgoduck_constants import XGODUCK_STAND_Z
    stand_z = float(XGODUCK_STAND_Z)
    # std 50 mm, not 20: with a narrow Gaussian a collapsed duck (trunk at
    # 0.08 m) collected exp(-8.7) ~= 0, so once the stomp penalty pushed it
    # down there was no gradient left to bring it back and it stayed down.
    cfg.rewards["stand_height_anchor"] = RewardTermCfg(
        func=stand_height_anchor, weight=2.0,
        params={"command_name": "twist", "stand_z": stand_z, "std_m": 0.05},
    )
    cfg.rewards["stand_pose_anchor"] = RewardTermCfg(
        func=stand_pose_anchor, weight=1.0,
        params={"command_name": "twist", "std": 0.5},
    )

    # Unloading the swing foot is the primary signal: continuous, so it has a
    # gradient everywhere the old binary contact gate had none.
    relief = cfg.rewards["swing_force_relief"]
    relief.weight = 8.0
    relief.params["max_force_n"] = BALANCE_RELIEF_STAGES[0]["value"]
    cfg.curriculum["swing_relief_force"] = CurriculumTermCfg(
        func=set_swing_relief_threshold,
        params={"stages": list(BALANCE_RELIEF_STAGES)},
    )
    # The relief term is clamped at zero, so it cannot tell a 2 N touch from
    # a 50 N stomp. The eval measures the peak, so the peak needs its own,
    # unbounded-in-the-negatives penalty.
    cfg.rewards["swing_stomp_penalty"] = RewardTermCfg(
        func=swing_stomp_penalty, weight=-2.0,
        params={"command_name": "twist", "free_force_n": 0.5,
                "full_force_n": 2.5},
    )
    cfg.rewards["swing_foot_clear_time"] = RewardTermCfg(
        func=swing_foot_clear_time, weight=6.0,
        params={"command_name": "twist", "target_s": 1.0},
    )
    # The CoM only has to be roughly over the support foot: the foot has no
    # roll DOF of its own, so demanding an exact CoM offset is unreachable.
    com = cfg.rewards["com_over_support"]
    com.weight = 3.0
    com.params["std_m"] = 0.030
    # Tilt penalty shape matters more than its weight here:
    #  - saturating at 25 deg (= the gate) let the policy park at 26.9 deg;
    #  - a 10 deg deadband taxed the *necessary* 16-18 deg lean, and the
    #    policy answered by keeping the swing foot down (1.63 N).
    # Free up to 16 deg, saturated at 22 deg: the correct lean costs nothing
    # and there is still 3 deg of gradient below the gate.
    cfg.rewards["tilt"].weight = -4.0
    cfg.rewards["tilt"].params["deadband_deg"] = 16.0
    cfg.rewards["tilt"].params["full_scale_deg"] = 22.0

    # Plan 1: hold the hard swing-foot constraint until 8000 iterations, so
    # the policy first learns the stance the 18K baseline learned, then loses
    # its permission to tap the foot down.
    cfg.curriculum["single_leg_swing_term"] = CurriculumTermCfg(
        func=set_swing_term_armed,
        params={"stages": [
            {"step": 0, "value": 0.0},
            {"step": 8000 * 24, "value": 1.0},
        ]},
    )
    cfg.curriculum.pop("single_leg_clear_target", None)
    cfg.curriculum["single_leg_lift_scale"].params["stages"] = list(
        BALANCE_LIFT_STAGES)

    # 2026-12-20 (B): swing-foot contact is now a hard constraint, not a
    # reward. Every clearance term above is tradeable, and the 18K policy
    # traded them all for a foot-tapping limit cycle (sim: 10-13 deg tilt,
    # swing load 1.10 N; hardware: 100 deg topple in 0.6 s). At full lift the
    # swing foot must stay off the ground or the episode ends.
    cfg.terminations["swing_foot_down"] = TerminationTermCfg(
        func=swing_foot_grounded_terminated,
        params={"command_name": "twist", "force_n": 0.8, "alpha_on": 0.99,
                "min_contact_s": 0.06},
    )

    if "fell_over" in cfg.terminations:
        cfg.terminations["fell_over"].params["limit_angle"] = math.radians(45.0)

    return cfg
