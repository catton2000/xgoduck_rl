"""Single-leg stand command and reward terms for the XgoDuck task.

Command layout matches the deployment buffer: [lift_flag, side, 0], where
side=0 means left-leg support and side=1 means right-leg support. The side is
held while lift=1 so a hold cannot swap support legs mid-air.
"""

import math
from dataclasses import dataclass as _dataclass

import torch

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)

from .mdp import (
    _sensor_any_contact,
    _servo_default_joint_pos,
    _servo_joint_pos,
)

_LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]


@_dataclass(kw_only=True)
class LowPassJointPositionActionCfg(JointPositionActionCfg):
    """Joint-position action with the runtime firmware's per-step EMA filter.

    The deployed runtime smooths every 50 Hz target with
    ``filt = la * filt + (1 - la) * action`` (leg alpha 0.35). Training without
    it taught a foot orientation the runtime plant cannot reproduce.
    """

    la: float = 0.35

    def build(self, env: ManagerBasedRlEnv) -> "LowPassJointPositionAction":
        return LowPassJointPositionAction(self, env)


class LowPassJointPositionAction(JointPositionAction):
    def __init__(self, cfg: LowPassJointPositionActionCfg,
                 env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        self._la = float(cfg.la)
        self._filtered = self._offset.clone()

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self._filtered.mul_(self._la).add_(self._processed_actions,
                                           alpha=1.0 - self._la)

    def apply_actions(self) -> None:
        encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
        target = self._filtered - encoder_bias
        self._entity.set_joint_position_target(target,
                                               joint_ids=self._target_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._filtered[:] = self._offset
        else:
            self._filtered[env_ids] = self._offset[env_ids]

# Foot-mesh front-bottom vertex in the ankle body frame (computed from the
# XgoDuck MJCF: `left_foot_collision` / `right_foot_collision`).
_SOLE_POINTS = {
    # Lowest vertices of each foot collision mesh, in the ankle body frame
    # (parsed from assets/left_ankle.stl / right_ankle.stl). The sole is a
    # small flat pad; a single corner point overstates clearance whenever the
    # foot rolls.
    "left": (
        (0.021721, -0.031000, -0.035287),
        (0.021721, 0.017000, -0.035287),
        (0.021726, 0.018013, -0.035110),
        (0.021731, -0.032396, -0.034941),
        (0.022579, -0.032372, -0.034822),
        (0.022580, -0.031000, -0.035175),
        (0.022580, 0.017000, -0.035175),
        (0.022580, 0.017998, -0.034994),
    ),
    "right": (
        (0.021721, -0.017000, -0.035287),
        (0.021721, 0.031000, -0.035287),
        (0.021726, -0.018013, -0.035110),
        (0.021731, 0.032396, -0.034941),
        (0.022579, 0.032372, -0.034822),
        (0.022580, -0.017998, -0.034994),
        (0.022580, -0.017000, -0.035175),
        (0.022580, 0.031000, -0.035175),
    ),
}


def _rotate_batch(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate (N, K, 3) vectors by (N, K, 4) wxyz quaternions."""
    w = quat[..., 0:1]
    v = quat[..., 1:4]
    t = 2.0 * torch.cross(v, vec, dim=-1)
    return vec + w * t + torch.cross(v, t, dim=-1)


def toe_z(env: ManagerBasedRlEnv, asset) -> torch.Tensor:
    """(N, 2) lowest sole-point heights above the terrain, [left, right].

    Uses the minimum over the foot-sole mesh points (not one fixed corner) so
    foot roll cannot fake clearance.
    """
    ids, _ = asset.find_bodies(["ankle_left", "ankle_right"])
    ids = list(ids)
    pos = asset.data.body_link_pos_w[:, ids, :]
    quat = asset.data.body_link_quat_w[:, ids, :]
    out = []
    for i, side in enumerate(("left", "right")):
        pts = torch.tensor(_SOLE_POINTS[side], device=pos.device,
                           dtype=pos.dtype).unsqueeze(0)
        pts = pts.expand(pos.shape[0], -1, -1)
        q = quat[:, i, :].unsqueeze(1).expand(-1, pts.shape[1], -1)
        world = _rotate_batch(q, pts) + pos[:, i, :].unsqueeze(1)
        out.append(world[..., 2].min(dim=1).values)
    z = torch.stack(out, dim=1)
    return z - env.scene.terrain.env_origins[:, None, 2]


class SingleLegCommand(UniformVelocityCommand):
    """Posture command: [lift_flag, side, 0] with a slewed target blend."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._lift_prob = float(getattr(cfg, "lift_prob", 0.5))
        self._side_prob = float(getattr(cfg, "side_prob", 0.5))
        self._ramp_s = float(getattr(cfg, "ramp_s", 2.0))
        self._left_swing_knee = float(getattr(cfg, "left_swing_knee", 0.0))
        self._right_swing_knee = float(getattr(cfg, "right_swing_knee", 0.0))
        self._env_ref = env
        self._alpha = torch.zeros(self.num_envs, device=self.device)
        self._lift_scale = torch.ones(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    @property
    def alpha(self) -> torch.Tensor:
        return self._alpha

    @property
    def lift_scale(self) -> torch.Tensor:
        return self._lift_scale

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        prev = self.vel_command_b[env_ids]
        lift = (torch.rand(n, device=self.device) < self._lift_prob).float()
        side = (torch.rand(n, device=self.device) < self._side_prob).float()
        # Keep the support side while a hold is in progress.
        hold = (prev[:, 0] >= 0.5) & (lift >= 0.5)
        side = torch.where(hold, prev[:, 1], side)
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_b[env_ids, 0] = lift
        self.vel_command_b[env_ids, 1] = side

    def _alpha_from_knee(self) -> torch.Tensor:
        asset = self._env_ref.scene["robot"]
        knees = _servo_joint_pos(self._env_ref, asset)
        stand = _servo_default_joint_pos(self._env_ref, asset)
        side = self.vel_command_b[:, 1] >= 0.5  # True = right support
        # Left support -> swing is the right knee (12); right support -> left (3).
        swing = torch.where(side, knees[:, 3], knees[:, 12])
        stand_swing = torch.where(side, stand[:, 3], stand[:, 12])
        target = torch.where(side, self._left_swing_knee, self._right_swing_knee)
        denom = (target - stand_swing).abs().clamp(min=1e-6)
        return ((swing - stand_swing) / (target - stand_swing)).clamp(0.0, 1.0)

    def compute(self, dt: float) -> None:
        super().compute(dt)
        fresh = self._env_ref.episode_length_buf <= 1
        if fresh.any():
            self._alpha = torch.where(fresh, self._alpha_from_knee(), self._alpha)
        step = dt / max(self._ramp_s, 1e-6)
        delta = self.vel_command_b[:, 0] - self._alpha
        self._alpha += torch.clamp(delta, -step, step)

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        pass


@_dataclass(kw_only=True)
class SingleLegCommandCfg(UniformVelocityCommandCfg):
    class_type: type = SingleLegCommand
    lift_prob: float = 0.5
    side_prob: float = 0.5
    ramp_s: float = 2.0
    left_swing_knee: float = 0.0
    right_swing_knee: float = 0.0

    def build(self, env: ManagerBasedRlEnv) -> SingleLegCommand:
        return SingleLegCommand(self, env)


def _targets(env, command_name, left_overrides, right_overrides):
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    alpha = alpha * getattr(term, "lift_scale", 1.0)
    asset = env.scene["robot"]
    stand = _servo_default_joint_pos(env, asset)
    left = stand.clone()
    right = stand.clone()
    for idx, value in left_overrides.items():
        left[:, int(idx)] = float(value)
    for idx, value in right_overrides.items():
        right[:, int(idx)] = float(value)
    side = cmd[:, 1] >= 0.5
    selected = torch.where(side.unsqueeze(-1), right, left)
    target = stand + alpha.unsqueeze(-1) * (selected - stand)
    return alpha, target, side, cmd


def _trunk_z(env, asset):
    return torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )


def single_leg_pose_match(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_overrides: dict,
    right_overrides: dict,
    joint_indices: list = _LEG_JOINTS,
    std: float = 0.5,
) -> torch.Tensor:
    asset = env.scene["robot"]
    _, target, _, _ = _targets(env, command_name, left_overrides, right_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


def single_leg_pose_l1(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_overrides: dict,
    right_overrides: dict,
    joint_indices: list = _LEG_JOINTS,
) -> torch.Tensor:
    asset = env.scene["robot"]
    _, target, _, _ = _targets(env, command_name, left_overrides, right_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return -torch.abs(joint_pos - target).mean(dim=-1)


def single_leg_height_gaussian(
    env: ManagerBasedRlEnv,
    command_name: str,
    stand_z: float,
    left_z: float,
    right_z: float,
    std: float = 0.02,
) -> torch.Tensor:
    alpha, _, side, _ = _targets(env, command_name, {}, {})
    single_z = torch.where(side, torch.full_like(alpha, right_z),
                           torch.full_like(alpha, left_z))
    target_z = stand_z + alpha * (single_z - stand_z)
    z = _trunk_z(env, env.scene["robot"])
    return torch.exp(-((z - target_z) / std) ** 2)


def single_leg_composite(
    env: ManagerBasedRlEnv,
    command_name: str,
    left_overrides: dict,
    right_overrides: dict,
    joint_indices: list,
    stand_z: float,
    left_z: float,
    right_z: float,
    height_std: float = 0.03,
    pose_std: float = 0.4,
) -> torch.Tensor:
    height = single_leg_height_gaussian(env, command_name, stand_z, left_z,
                                        right_z, std=height_std)
    pose = single_leg_pose_match(env, command_name, left_overrides,
                                 right_overrides, joint_indices, std=pose_std)
    quat = env.scene["robot"].data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    return height * pose * cos_tilt.clamp(min=0.0, max=1.0)


def single_leg_stillness(
    env: ManagerBasedRlEnv,
    command_name: str,
    stand_z: float,
    left_z: float,
    right_z: float,
    lift_mm: float = 0.0,
    band_full: float = 0.012,
    band_zero: float = 0.03,
    vel_std: float = 0.05,
    tilt_full_deg: float = 25.0,
    tilt_zero_deg: float = 60.0,
) -> torch.Tensor:
    alpha, _, side, cmd = _targets(env, command_name, {}, {})
    single_z = torch.where(side, torch.full_like(alpha, right_z),
                           torch.full_like(alpha, left_z))
    target_z = stand_z + alpha * (single_z - stand_z)
    asset = env.scene["robot"]
    z = _trunk_z(env, asset)
    v = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0).norm(dim=-1)
    flag = cmd[:, 0]
    ramp_done = ((flag - getattr(env.command_manager.get_term(command_name),
                                 "alpha", alpha)).abs() < 0.02).float()

    err = torch.abs(z - target_z)
    t = torch.clamp((band_zero - err) / max(band_zero - band_full, 1e-6),
                    0.0, 1.0)
    z_gate = t * t * (3.0 - 2.0 * t)

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    cos_full = math.cos(math.radians(tilt_full_deg))
    cos_zero = math.cos(math.radians(tilt_zero_deg))
    u = torch.clamp((cos_tilt - cos_zero) / max(cos_full - cos_zero, 1e-6),
                    0.0, 1.0)
    tilt_gate = u * u * (3.0 - 2.0 * u)

    feet = toe_z(env, asset)
    swing = torch.where(side, feet[:, 0], feet[:, 1])
    support = torch.where(side, feet[:, 1], feet[:, 0])
    target_lift = alpha * (lift_mm / 1000.0)
    lift_gate = torch.where(
        target_lift > 1e-4,
        (swing - support > 0.5 * target_lift).float(),
        torch.ones_like(target_lift),
    )

    return (torch.exp(-((v / vel_std) ** 2)) * z_gate * tilt_gate
            * ramp_done * lift_gate)


def tilt_penalty(
    env: ManagerBasedRlEnv,
    deadband_deg: float = 3.0,
    full_scale_deg: float = 8.0,
) -> torch.Tensor:
    """Upright penalty with a deadband, saturating at `full_scale_deg`.

    ``1 - cos(tilt)`` is only ~0.01 at 8 deg, so it never shaped the tail of
    the tilt distribution. Zero inside the deadband (CoM shift needs a few
    degrees) and linear to 1.0 at `full_scale_deg`.
    """
    quat = env.scene["robot"].data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
    span = max(full_scale_deg - deadband_deg, 1e-3)
    return ((tilt_deg - deadband_deg) / span).clamp(min=0.0, max=1.0)


def return_upright(
    env: ManagerBasedRlEnv,
    command_name: str,
    std_deg: float = 5.0,
) -> torch.Tensor:
    """Upright reward active only while the command is STAND (lift≈0)."""
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    stand_gate = (1.0 - alpha).clamp(0.0, 1.0)
    quat = env.scene["robot"].data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
    return torch.exp(-(tilt_deg / std_deg) ** 2) * stand_gate


def swing_foot_height(
    env: ManagerBasedRlEnv,
    command_name: str,
    lift_mm: float,
) -> torch.Tensor:
    """Linear lift progress, gated by the (slewed) lift command.

    0 while the sole is on the floor, 1 at ``lift_mm``. A Gaussian with a
    10-20 mm std still paid ~0.4-1.0 at h=0, so the policy collected the
    stand reward and never explored the lift.
    """
    asset = env.scene["robot"]
    z = toe_z(env, asset)
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    lift_scale = getattr(term, "lift_scale", 1.0)
    alpha = alpha * lift_scale
    side = cmd[:, 1] >= 0.5  # True = right support -> swing left (index 0)
    swing_idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                            torch.ones_like(side, dtype=torch.long))
    support_idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                              torch.zeros_like(side, dtype=torch.long))
    h = (z.gather(1, swing_idx.unsqueeze(1)).squeeze(1)
         - z.gather(1, support_idx.unsqueeze(1)).squeeze(1))
    # Height curriculum: the target ramps with the lift_scale stage.
    target = (lift_scale * (lift_mm / 1000.0)).clamp(min=1e-6)
    return alpha * (h / target).clamp(0.0, 1.0)


def _foot_force_norm(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
    """(N, 2) per-foot contact force magnitude, ordered [left, right]."""
    sensor = env.scene.sensors[sensor_name]
    force = sensor.data.force
    if force.dim() == 2:  # (N, feet * 3)
        force = force.view(force.shape[0], -1, 3)
    return force.norm(dim=-1)


def _foot_contact_magnitude(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    min_force_n: float = 0.5,
) -> torch.Tensor:
    """(N, 2) boolean foot-ground contact, ordered [left, right].

    `foot_contact_forces` flattens the per-foot 3-axis force into
    ``sign(f) * log1p(|f|)``, so gathering column 0/1 picked an x/y component,
    not a foot. Read the per-foot force vector and use its magnitude.
    """
    return _foot_force_norm(env, sensor_name) > min_force_n


def _stance_gate(
    env: ManagerBasedRlEnv,
    command_name: str,
    min_support_force_n: float = 0.5,
    full_support_force_n: float = 2.5,
    min_height_m: float = 0.095,
    full_height_m: float = 0.112,
    upright_deg: float = 20.0,
    fallen_deg: float = 50.0,
) -> torch.Tensor:
    """1.0 only while the robot is standing on a loaded support foot.

    A fallen robot has both feet in the air, so contact-gated rewards
    (`swing_foot_clear`, `swing_force_relief`) paid their maximum there: the
    iteration-500 policy of the 2026-12-17 run learned to lie on its back and
    collect them (trunk z 0.071 m, tilt 106 deg, head contact 63%). Clearance
    is only meaningful when the other foot actually carries the body, so gate
    every lift-related term on support load, trunk height and uprightness.
    """
    asset = env.scene["robot"]
    force = _foot_force_norm(env)
    cmd = env.command_manager.get_command(command_name)
    side = cmd[:, 1] >= 0.5  # True = right support (index 1)
    support_idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                              torch.zeros_like(side, dtype=torch.long))
    f_support = force.gather(1, support_idx.unsqueeze(1)).squeeze(1)
    load = ((f_support - min_support_force_n)
            / max(full_support_force_n - min_support_force_n, 1e-6)).clamp(0.0, 1.0)
    # Terrain-relative so the gate survives a terrain-origin z offset.
    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    height = ((z - min_height_m)
              / max(full_height_m - min_height_m, 1e-6)).clamp(0.0, 1.0)
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
    upright = ((fallen_deg - tilt_deg)
               / max(fallen_deg - upright_deg, 1e-6)).clamp(0.0, 1.0)
    return load * height * upright


def support_foot_contact(
    env: ManagerBasedRlEnv,
    command_name: str,
) -> torch.Tensor:
    contact = _foot_contact_magnitude(env)
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support (index 1)
    idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                      torch.zeros_like(side, dtype=torch.long))
    return contact.gather(1, idx.unsqueeze(1)).squeeze(1).float() * alpha


def swing_foot_contact_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
) -> torch.Tensor:
    contact = _foot_contact_magnitude(env)
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support -> swing left (index 0)
    idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                      torch.ones_like(side, dtype=torch.long))
    return -contact.gather(1, idx.unsqueeze(1)).squeeze(1).float() * alpha


def _swing_clear_time(env, contact, side):
    """Continuous seconds the swing foot has been off the ground.

    Step-guarded so multiple reward terms share one timer per control step.
    """
    key = "_single_leg_clear_time"
    step_key = "_single_leg_clear_step"
    if not hasattr(env, key):
        setattr(env, key, torch.zeros(env.num_envs, device=env.device))
        setattr(env, step_key, -1)
    if getattr(env, step_key) != int(env.common_step_counter):
        swing_idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                                torch.ones_like(side, dtype=torch.long))
        swing_contact = contact.gather(1, swing_idx.unsqueeze(1)).squeeze(1)
        prev = getattr(env, key)
        dt = float(env.step_dt)
        setattr(env, key, torch.where(swing_contact, torch.zeros_like(prev),
                                      prev + dt))
        setattr(env, step_key, int(env.common_step_counter))
    return getattr(env, key)


def swing_foot_clear(
    env: ManagerBasedRlEnv,
    command_name: str,
    site_lift_m: float = 0.02,
) -> torch.Tensor:
    """Sustained contact-free lift reward, with a duration curriculum.

    The old binary gate gave no gradient between a loaded sole and the 0.5 N
    threshold; now the reward grows with consecutive clear time toward the
    curriculum target (0.2 s -> ...), gated by the command.
    """
    asset = env.scene["robot"]
    contact = _foot_contact_magnitude(env)  # (N, 2) bool, [left, right]
    ids, _ = asset.find_sites(["left_foot", "right_foot"])
    site_z = asset.data.site_pos_w[:, list(ids), 2]
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support -> swing left (index 0)
    swing_idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                            torch.ones_like(side, dtype=torch.long))
    support_idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                              torch.zeros_like(side, dtype=torch.long))
    site_h = (site_z.gather(1, swing_idx.unsqueeze(1)).squeeze(1)
              - site_z.gather(1, support_idx.unsqueeze(1)).squeeze(1))
    progress = (site_h / max(site_lift_m, 1e-6)).clamp(0.0, 1.0)
    clear_time = _swing_clear_time(env, contact, side)
    target = float(getattr(env, "_single_leg_clear_target", 1.0))
    clear_frac = (clear_time / max(target, 1e-6)).clamp(0.0, 1.0)
    stance = _stance_gate(env, command_name)
    return alpha * stance * clear_frac * (0.5 + 0.5 * progress)


def com_over_support(
    env: ManagerBasedRlEnv,
    command_name: str,
    std_m: float = 0.035,
) -> torch.Tensor:
    """Reward the CoM projection over the support foot while lifting.

    The repo's ball-kick helper (`com_over_support_foot`) documents the exact
    failure we hit: a one-foot gesture from a two-foot stance keeps the CoM
    between the feet and tips as soon as the swing foot unloads. Select the
    support site per env from the command side.
    """
    asset = env.scene["robot"]
    ids, _ = asset.find_sites(["left_foot", "right_foot"])
    site_xy = asset.data.site_pos_w[:, list(ids), :2]
    com_xy = asset.data.root_com_pos_w[:, :2]
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support (site index 1)
    support_idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                              torch.zeros_like(side, dtype=torch.long))
    gather_idx = support_idx.view(-1, 1, 1).expand(-1, 1, 2)
    foot_xy = site_xy.gather(1, gather_idx).squeeze(1)
    dist2 = ((com_xy - foot_xy) ** 2).sum(dim=-1)
    stance = _stance_gate(env, command_name)
    return alpha * stance * torch.exp(-dist2 / (std_m ** 2))


def swing_force_relief(
    env: ManagerBasedRlEnv,
    command_name: str,
    max_force_n: float = 4.0,
) -> torch.Tensor:
    """Continuous unloading shaping: 0 at ``max_force_n``, 1 at zero load."""
    force = _foot_force_norm(env)
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support -> swing left (index 0)
    swing_idx = torch.where(side, torch.zeros_like(side, dtype=torch.long),
                            torch.ones_like(side, dtype=torch.long))
    f = force.gather(1, swing_idx.unsqueeze(1)).squeeze(1)
    stance = _stance_gate(env, command_name)
    return alpha * stance * (1.0 - f / max(max_force_n, 1e-6)).clamp(0.0, 1.0)


def support_foot_still(
    env: ManagerBasedRlEnv,
    command_name: str,
    std_mps: float = 0.02,
) -> torch.Tensor:
    """Reward a planted support foot (horizontal ankle-body speed near zero)."""
    asset = env.scene["robot"]
    ids, _ = asset.find_bodies(["ankle_left", "ankle_right"])
    ids = list(ids)
    vel = asset.data.body_link_lin_vel_w[:, ids, :2]
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    alpha = getattr(term, "alpha", cmd[:, 0]).clamp(0.0, 1.0)
    side = cmd[:, 1] >= 0.5  # True = right support (index 1)
    idx = torch.where(side, torch.ones_like(side, dtype=torch.long),
                      torch.zeros_like(side, dtype=torch.long))
    gather_idx = idx.view(-1, 1, 1).expand(-1, 1, 2)
    speed = vel.gather(1, gather_idx).squeeze(1).norm(dim=-1)
    stance = _stance_gate(env, command_name)
    return torch.exp(-(speed / std_mps) ** 2) * alpha * stance


def head_ground_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "head_ground_contact",
) -> torch.Tensor:
    found = _sensor_any_contact(env, sensor_name)
    if found is None:
        return torch.zeros(env.num_envs, device=env.device)
    return -found.float()


def head_ground_terminated(
    env: ManagerBasedRlEnv,
    sensor_name: str = "head_ground_contact",
) -> torch.Tensor:
    """End the episode on any head/neck/trunk contact with the terrain.

    Propping the upper body on the floor is how the 2026-12-17 policy bought
    extra swing clearance; a one-frame contact counts, so leaning until the
    trunk grazes the ground is no longer a viable strategy.
    """
    found = _sensor_any_contact(env, sensor_name)
    if found is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return found


def set_lift_scale(env: ManagerBasedRlEnv, env_ids, stages: list) -> dict:
    step = int(getattr(env, "common_step_counter", 0))
    scale = 1.0
    for stage in stages:
        if step >= int(stage["step"]):
            scale = float(stage["scale"])
    term = env.command_manager.get_term("twist")
    if hasattr(term, "_lift_scale"):
        term._lift_scale[:] = scale
    return {"lift_scale": scale}


def set_clear_target(env: ManagerBasedRlEnv, env_ids, stages: list) -> dict:
    """Ramp the required continuous clear time (seconds) with a local clock.

    Stages are env steps measured from this run's first call, so resuming a
    run restarts the curriculum instead of inheriting the global counter.
    """
    key = "_single_leg_clear_start"
    counter = int(getattr(env, "common_step_counter", 0))
    if not hasattr(env, key):
        if counter == 0:
            # Env construction computes curricula before the runner restores
            # the resumed step counter; don't anchor the clock at 0.
            setattr(env, "_single_leg_clear_target",
                    float(stages[0]["scale"]) if stages else 1.0)
            return {"clear_target_s": float(getattr(env, "_single_leg_clear_target"))}
        setattr(env, key, counter)
    elapsed = counter - getattr(env, key)
    target = float(stages[0]["scale"]) if stages else 1.0
    for stage in stages:
        if elapsed >= int(stage["step"]):
            target = float(stage["scale"])
    setattr(env, "_single_leg_clear_target", target)
    return {"clear_target_s": target}
