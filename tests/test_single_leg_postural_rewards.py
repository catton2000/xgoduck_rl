# -*- coding: utf-8 -*-
"""Audit tests for the capture-point postural reward terms, CPU-only.

Task 3 of docs/superpowers/plans/2026-12-23-capture-point-balance.md.

Checks the four terms appended to ``single_leg_mdp.py`` on 2026-12-22 against
the paper (Zhou et al., arXiv 2608.00500, Table 2 / Appendix C.1):

* ``capture_margin_penalty``: ``g_t * min([delta - m]_+, 0.04)`` with the margin
  in the WORLD/horizontal plane, delta 0.02 single / 0.03 double support;
* ``capture_ttb_penalty``: ``g_t * min([tau - m / max(w0*||xi_xy - s_xy||,
  0.01)]^2, 0.09)``, tau 0.30 s single / 0.20 s double;
* ``stance_rate_penalty``: ``ISS_t`` times the stance leg's knee/ankle action
  rates, ankle weighted heavier;
* ``action_jerk_penalty``: the summed squared second difference of the action,
  with the action history initialised to zero at every episode reset.

The task gate on top of the paper's ``g_t`` (plan Review Focus): the two margin
terms only fire while the lift command is active AND the support foot is loaded,
so they cannot penalise the two-foot stand. Contact is the per-foot 3D force
norm above the paper's 1 N threshold, from the same sensor the other lift terms
use.

mjlab is not installed on the workstation, so the module is loaded from its
file path with the few mjlab imports stubbed. The fake env exposes exactly the
attributes the reward terms read. On the training box the real mjlab modules
are used (the stubs are only installed when the import fails), and the real
``single_leg_capture`` is still loaded from source so both environments agree.

Run from the repo root:
    python -m unittest tests.test_single_leg_postural_rewards -v
"""

import importlib
import importlib.util
import math
import re
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "src" / "mjlab_microduck" / "tasks"
MDP_PATH = TASKS_DIR / "single_leg_mdp.py"
CAPTURE_PATH = TASKS_DIR / "single_leg_capture.py"

# Paper constants (Appendix C.1 / plan Global Constraints).
G = 9.81
HEIGHT_FLOOR = 0.25
OMEGA = math.sqrt(G / HEIGHT_FLOOR)      # 6.26418390534633
SOLE_HALF_X = 0.024
SOLE_HALF_Y = 0.018
DELTA_SINGLE = 0.02
DELTA_DOUBLE = 0.03
TAU_SINGLE = 0.30
TAU_DOUBLE = 0.20
CAP_MOS = 0.04
CAP_TTB = 0.09
FORCE_THRESHOLD = 1.0

_MODULES = None


def _import_available(name):
    try:
        importlib.import_module(name)
    except Exception:
        return False
    return True


def _stub(name, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _install_mjlab_stubs():
    for package in (
        "mjlab",
        "mjlab.envs",
        "mjlab.tasks",
        "mjlab.tasks.velocity",
        "mjlab.tasks.velocity.mdp",
    ):
        if not _import_available(package):
            _stub(package)

    class _JointPositionActionCfg:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _JointPositionAction:
        def __init__(self, cfg=None, env=None):
            del cfg, env

    class _UniformVelocityCommandCfg(_JointPositionActionCfg):
        pass

    _stub(
        "mjlab.envs.manager_based_rl_env",
        ManagerBasedRlEnv=object,
    )
    _stub(
        "mjlab.envs.mdp.actions",
        JointPositionAction=_JointPositionAction,
        JointPositionActionCfg=_JointPositionActionCfg,
    )
    _stub(
        "mjlab.tasks.velocity.mdp.velocity_command",
        UniformVelocityCommand=object,
        UniformVelocityCommandCfg=_UniformVelocityCommandCfg,
    )


def _load_modules():
    """(single_leg_mdp, single_leg_capture) loaded from source, no mjlab needed."""
    global _MODULES
    if _MODULES is not None:
        return _MODULES

    if not _import_available("mjlab.envs.manager_based_rl_env"):
        _install_mjlab_stubs()

    for package in ("mjlab_microduck", "mjlab_microduck.tasks"):
        if not _import_available(package):
            _stub(package)
    if not _import_available("mjlab_microduck.tasks.mdp"):
        _stub(
            "mjlab_microduck.tasks.mdp",
            _sensor_any_contact=None,
            # `_targets` (used by the height rewards) reads the servo joint
            # helpers; the fake env has no joints, so return zeros.
            _servo_default_joint_pos=(
                lambda env, asset: torch.zeros(env.num_envs, 14)),
            _servo_joint_pos=(
                lambda env, asset: torch.zeros(env.num_envs, 14)),
        )

    cap_name = "mjlab_microduck.tasks.single_leg_capture"
    cap_spec = importlib.util.spec_from_file_location(cap_name, CAPTURE_PATH)
    if cap_spec is None or cap_spec.loader is None:
        raise RuntimeError(f"cannot load {CAPTURE_PATH}")
    capture = importlib.util.module_from_spec(cap_spec)
    sys.modules[cap_name] = capture
    cap_spec.loader.exec_module(capture)

    mdp_name = "mjlab_microduck.tasks.single_leg_mdp"
    mdp_spec = importlib.util.spec_from_file_location(mdp_name, MDP_PATH)
    if mdp_spec is None or mdp_spec.loader is None:
        raise RuntimeError(f"cannot load {MDP_PATH}")
    mdp = importlib.util.module_from_spec(mdp_spec)
    sys.modules[mdp_name] = mdp
    mdp_spec.loader.exec_module(mdp)

    _MODULES = (mdp, capture)
    return _MODULES


# ---------------------------------------------------------------------------
# Fake env: exactly the fields the reward terms and capture_state read.
# ---------------------------------------------------------------------------
class FakeIndexing:
    def __init__(self, body_ids):
        self.body_ids = torch.tensor(body_ids, dtype=torch.long)


class FakeAsset:
    """find_sites() mirrors mjlab Entity ordering (model order by default)."""

    def __init__(self, data, site_names, body_ids):
        self.data = data
        self.indexing = FakeIndexing(body_ids)
        self._site_names = tuple(site_names)

    def find_sites(self, name_keys, site_subset=None, preserve_order=False):
        keys = [name_keys] if isinstance(name_keys, str) else list(name_keys)
        subset = tuple(site_subset) if site_subset is not None else self._site_names
        matches = []
        for target_index, name in enumerate(subset):
            for key_index, key in enumerate(keys):
                if re.fullmatch(key, name):
                    matches.append((target_index, key_index, name))
                    break
        if preserve_order:
            matches.sort(key=lambda m: (m[1], m[0]))
        return [m[0] for m in matches], [m[2] for m in matches]


class FakeCommandManager:
    def __init__(self, cmd, alpha=1.0, lift_scale=1.0):
        self._cmd = cmd
        n = cmd.shape[0] if hasattr(cmd, "shape") else 1
        self._term = SimpleNamespace(
            alpha=torch.full((n,), float(alpha)),
            lift_scale=torch.full((n,), float(lift_scale)),
        )

    def get_command(self, name):
        del name
        return self._cmd

    def get_term(self, name):
        del name
        return self._term


class FakeScene(dict):
    def __init__(self, robot, terrain, sensors):
        super().__init__(robot=robot)
        self.terrain = terrain
        self.sensors = sensors


def _per_env(value, n):
    """Accept a scalar or an n-list; return an n-list."""
    if isinstance(value, (int, float)):
        return [float(value)] * n
    value = list(value)
    if len(value) != n:
        raise ValueError(f"expected {n} values, got {len(value)}")
    return value


def make_env(
    *,
    link_pos=((0.0, 0.0, 0.11),),
    link_vel=None,
    quat=None,
    left_force=0.0,
    right_force=5.0,
    cmd=((1.0, 1.0, 0.0),),
    heights=None,
    action=None,
    episode_length_buf=None,
    step=0,
    step_dt=0.02,
    site_names=("imu", "left_foot", "right_foot"),
    sites=None,
    site_vel=None,
    masses=(1.0,),
    body_ids=(2,),
    prefix_masses=(0.0, 0.0),
    alpha=1.0,
    lift_scale=1.0,
):
    """Tiny env exposing the fields capture_state / the rewards read.

    ``link_pos`` is (N, L, 3); ``quat`` is (N, 4) wxyz (identity when omitted).
    ``sites`` is (N, 2, 3) = [left_foot, right_foot] world positions (world
    origin when omitted, so ``r_w == link_pos`` for the single-link model).
    Forces are per-foot 3D magnitudes on the x axis (they are only ever read
    through ``norm``).
    """
    link_pos = torch.tensor(link_pos, dtype=torch.float32)
    if link_pos.dim() == 2:  # (N, 3) -> one link per env
        link_pos = link_pos.unsqueeze(1)
    n = link_pos.shape[0]
    if link_vel is None:
        link_vel_t = torch.zeros_like(link_pos)
    else:
        link_vel_t = torch.tensor(link_vel, dtype=torch.float32)
        if link_vel_t.dim() == 2:
            link_vel_t = link_vel_t.unsqueeze(1)

    n_sites = len(site_names)
    site_pos = torch.zeros(n, n_sites, 3)
    site_pos[:, 0, :] = 9.0  # imu marker, never selected as a support
    if sites is not None:
        site_pos[:, 1:3, :] = torch.tensor(sites, dtype=torch.float32)
    site_vel_t = torch.zeros(n, n_sites, 3)
    if site_vel is not None:
        site_vel_t[:, 1:3, :] = torch.tensor(site_vel, dtype=torch.float32)

    if quat is None:
        quat = [[1.0, 0.0, 0.0, 0.0]] * n
    quat_t = torch.tensor(quat, dtype=torch.float32)

    if heights is None:
        heights = [0.11] * n
    root_pos = torch.tensor(
        [[0.0, 0.0, float(h)] for h in heights], dtype=torch.float32
    )

    left = _per_env(left_force, n)
    right = _per_env(right_force, n)
    force = torch.zeros(n, 2, 3)
    force[:, 0, 0] = torch.tensor(left, dtype=torch.float32)
    force[:, 1, 0] = torch.tensor(right, dtype=torch.float32)

    cmd_t = torch.tensor(cmd, dtype=torch.float32)
    if cmd_t.shape == (3,):
        cmd_t = cmd_t.repeat(n, 1)

    data = SimpleNamespace(
        body_link_pos_w=link_pos,
        body_link_lin_vel_w=link_vel_t,
        site_pos_w=site_pos,
        site_lin_vel_w=site_vel_t,
        root_link_quat_w=quat_t,
        root_link_pos_w=root_pos,
    )
    asset = FakeAsset(data, site_names, body_ids)
    mass_table = torch.tensor(
        list(prefix_masses) + list(masses), dtype=torch.float32
    )
    terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))
    sensors = {"feet_ground_contact": SimpleNamespace(data=SimpleNamespace(force=force))}
    if episode_length_buf is None:
        episode_length_buf = 2
    env = SimpleNamespace(
        sim=SimpleNamespace(mj_model=SimpleNamespace(body_mass=mass_table)),
        scene=FakeScene(asset, terrain, sensors),
        command_manager=FakeCommandManager(
            cmd_t, alpha=alpha, lift_scale=lift_scale),
        num_envs=n,
        device=torch.device("cpu"),
        step_dt=step_dt,
        common_step_counter=step,
        episode_length_buf=torch.full((n,), int(episode_length_buf)),
        action_manager=SimpleNamespace(action=action),
    )
    return env


def pitch_quat(deg):
    half = math.radians(deg) / 2.0
    return [math.cos(half), 0.0, math.sin(half), 0.0]


# ---------------------------------------------------------------------------
# Hand-computed paper quantities (independent of the code under test).
# ---------------------------------------------------------------------------
def sole_margin(x, y, half_x=SOLE_HALF_X, half_y=SOLE_HALF_Y):
    return min(half_x - abs(x), half_y - abs(y))


def mos_penalty(x, y, delta, **half):
    return min(max(delta - sole_margin(x, y, **half), 0.0), CAP_MOS)


def ttb_penalty(x, y, tau, omega=OMEGA, **half):
    margin = sole_margin(x, y, **half)
    distance = math.hypot(x, y)
    time_to_boundary = margin / max(omega * distance, 0.01)
    return min(max(tau - time_to_boundary, 0.0) ** 2, CAP_TTB)


class RewardTermTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mdp, cls.capture = _load_modules()


class CaptureMarginPenaltyTest(RewardTermTest):
    # ------------------------------------------------------------------
    # Step 1: the deadband formula, sign and cap (regression guards for the
    # already-correct form when the body is upright).
    # ------------------------------------------------------------------
    def test_inside_deadband_equals_delta_minus_margin(self):
        env = make_env(link_pos=[[0.010, 0.005, 0.11]])
        value = self.mdp.capture_margin_penalty(env)
        expected = DELTA_SINGLE - sole_margin(0.010, 0.005)  # 0.007
        self.assertAlmostEqual(float(value[0]), expected, places=6)

    def test_penalty_caps_at_four_centimetres(self):
        env = make_env(link_pos=[[0.050, 0.0, 0.11]])
        value = self.mdp.capture_margin_penalty(env)
        self.assertAlmostEqual(float(value[0]), CAP_MOS, places=6)

    def test_the_deadband_exceeds_the_sole_so_the_floor_is_two_millimetres(self):
        """A 20 mm deadband over an 18 mm half-sole: centre is never free.

        This is the paper's formula with the plan's fixed sole, not a defect,
        but it means ``[delta - m]_+`` is never zero in this task.
        """
        env = make_env(link_pos=[[0.0, 0.0, 0.11]])
        value = self.mdp.capture_margin_penalty(env)
        self.assertAlmostEqual(
            float(value[0]), DELTA_SINGLE - SOLE_HALF_Y, places=6
        )

    # ------------------------------------------------------------------
    # Q1: contact/lift gating. RED before the fix: the term ignored both.
    # ------------------------------------------------------------------
    def test_zero_when_the_lift_command_is_inactive(self):
        env = make_env(link_pos=[[0.0, 0.0, 0.11]], cmd=[[0.0, 1.0, 0.0]])
        value = self.mdp.capture_margin_penalty(env)
        self.assertEqual(float(value[0]), 0.0)

    def test_zero_when_the_support_foot_is_unloaded(self):
        env = make_env(
            link_pos=[[0.0, 0.0, 0.11]], left_force=5.0, right_force=0.5
        )
        value = self.mdp.capture_margin_penalty(env)
        self.assertEqual(float(value[0]), 0.0,
                         msg=f"swing foot loaded, support unloaded: {value.tolist()}")

    def test_contact_threshold_is_one_newton(self):
        loaded = make_env(right_force=1.01)
        unloaded = make_env(right_force=0.99)
        self.assertGreater(float(self.mdp.capture_margin_penalty(loaded)[0]), 0.0)
        self.assertEqual(float(self.mdp.capture_margin_penalty(unloaded)[0]), 0.0)

    def test_double_support_uses_the_three_centimetre_deadband(self):
        # Both feet loaded -> g_t still 1, but the paper's delta is 0.03 m.
        env = make_env(link_pos=[[0.010, 0.005, 0.11]], left_force=5.0)
        value = self.mdp.capture_margin_penalty(env)
        self.assertAlmostEqual(float(value[0]), DELTA_DOUBLE - sole_margin(0.010, 0.005),
                               places=6)

    def test_gate_is_per_env(self):
        env = make_env(
            link_pos=[[0.0, 0.0, 0.11]] * 3,
            cmd=[[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            right_force=[5.0, 5.0, 0.2],
        )
        value = self.mdp.capture_margin_penalty(env)
        self.assertAlmostEqual(float(value[0]), DELTA_SINGLE - SOLE_HALF_Y, places=6)
        self.assertEqual(float(value[1]), 0.0)  # lift inactive
        self.assertEqual(float(value[2]), 0.0)  # support unloaded

    # ------------------------------------------------------------------
    # Q2: frame. RED before the fix: the base-frame components leaked the
    # ~0.11 m CoM height into the x margin under a 22 deg stance lean.
    # ------------------------------------------------------------------
    def test_margin_is_measured_in_the_world_horizontal_plane(self):
        # Body pitched 22 deg. The CoM proxy sits 5 mm BEHIND the support foot
        # and 110 mm above it. In the world/horizontal plane that is 5 mm
        # inside the 24 mm half-sole, so m = 18 mm -> 2 mm penalty.
        # In the old base frame  R^T r = (-0.04584, 0, 0.10012), so
        # m = 24mm - 45.84mm = -21.84mm and the penalty saturates at 40 mm.
        env = make_env(link_pos=[[-0.005, 0.0, 0.11]], quat=[pitch_quat(22.0)])
        value = self.mdp.capture_margin_penalty(env)
        expected = DELTA_SINGLE - SOLE_HALF_Y  # 0.002
        self.assertAlmostEqual(float(value[0]), expected, places=5)
        self.assertNotAlmostEqual(float(value[0]), CAP_MOS, places=5,
                                  msg="base-frame margin leaked height into x")

    def test_leaned_forward_capture_point_keeps_its_real_margin(self):
        # 16.8 mm forward (the measured CoM offset), 110 mm up, 22 deg lean:
        # world xi_x = 16.8 mm -> m = 7.2 mm -> 12.8 mm penalty.
        # Base frame gave xi_x = -25.63 mm -> m = -1.63 mm -> 21.63 mm penalty.
        env = make_env(link_pos=[[0.0168, 0.0, 0.11]], quat=[pitch_quat(22.0)])
        value = self.mdp.capture_margin_penalty(env)
        expected = DELTA_SINGLE - sole_margin(0.0168, 0.0)  # 0.0128
        self.assertAlmostEqual(float(value[0]), expected, places=5)


class CaptureTtbPenaltyTest(RewardTermTest):
    # ------------------------------------------------------------------
    # Step 2: the projected time-to-boundary.
    # ------------------------------------------------------------------
    def test_ttb_matches_the_projected_time_to_boundary(self):
        env = make_env(link_pos=[[0.010, 0.005, 0.11]])
        value = self.mdp.capture_ttb_penalty(env)
        self.assertAlmostEqual(
            float(value[0]), ttb_penalty(0.010, 0.005, TAU_SINGLE), places=6
        )

    def test_ttb_includes_the_capture_point_rate(self):
        # rdot = w0 * 5 mm/s in y -> xi_y = 5 mm; same xi as the r case.
        vel = [[0.0, OMEGA * 0.005, 0.0]]
        env = make_env(link_pos=[[0.0, 0.0, 0.11]], link_vel=vel)
        value = self.mdp.capture_ttb_penalty(env)
        self.assertAlmostEqual(
            float(value[0]), ttb_penalty(0.0, 0.005, TAU_SINGLE), places=6
        )

    # ------------------------------------------------------------------
    # Q4: the distance is HORIZONTAL and the paper floors omega*||xi-s||.
    # RED before the fix: the code used the 3-D norm (including the 0.11 m
    # height) and floored the distance before multiplying by omega.
    # ------------------------------------------------------------------
    def test_ttb_uses_the_horizontal_distance_not_the_3d_norm(self):
        # 5 mm from the sole centre. The paper keeps tau - T <= 0 here
        # (T = 18mm / max(6.264*5mm, 10mm) = 0.575 s), so there is NO penalty.
        # The old 3-D norm made ||xi|| = 110 mm, T = 26 ms, penalty 0.075.
        env = make_env(link_pos=[[0.005, 0.0, 0.11]])
        value = self.mdp.capture_ttb_penalty(env)
        self.assertEqual(float(value[0]), 0.0)

    def test_ttb_floors_the_product_not_the_distance(self):
        # 1 mm from the centre: max(w0*0.001, 0.01) = 0.01 -> T = 1.8 s -> 0.
        # The old `omega * max(d, 0.01)` gave T = 0.287 s -> 1.56e-4 penalty.
        env = make_env(link_pos=[[0.001, 0.0, 0.11]])
        value = self.mdp.capture_ttb_penalty(env)
        self.assertAlmostEqual(float(value[0]), 0.0, places=6)

    def test_ttb_floor_position_matters_at_six_millimetres(self):
        # 6 mm lateral: m = 12 mm, d = 6 mm < 10 mm. The paper divides by
        # max(omega*0.006, 0.01) = 0.03759 -> T = 0.319 s > tau -> no penalty.
        # The old code divided by omega*0.01 = 0.06264 -> T = 0.1916 s ->
        # penalty 0.01176 (weighted -2: 0.0235 per step on a clean stance).
        env = make_env(link_pos=[[0.0, 0.006, 0.11]])
        value = self.mdp.capture_ttb_penalty(env)
        self.assertAlmostEqual(float(value[0]), 0.0, places=6)

    def test_ttb_uses_the_world_plane_under_the_stance_lean(self):
        # 22 deg lean, 16.8 mm forward, 110 mm up: the world/horizontal
        # distance is 16.8 mm -> penalty 0.053631. The old 3-D/base-frame
        # value had a negative margin and saturated at the 0.09 cap.
        env = make_env(link_pos=[[0.0168, 0.0, 0.11]], quat=[pitch_quat(22.0)])
        value = self.mdp.capture_ttb_penalty(env)
        self.assertAlmostEqual(
            float(value[0]), ttb_penalty(0.0168, 0.0, TAU_SINGLE), places=5
        )
        self.assertLess(float(value[0]), CAP_TTB)

    def test_ttb_double_support_uses_the_point_two_second_reaction(self):
        env = make_env(link_pos=[[0.010, 0.005, 0.11]], left_force=5.0)
        value = self.mdp.capture_ttb_penalty(env)
        self.assertAlmostEqual(
            float(value[0]), ttb_penalty(0.010, 0.005, TAU_DOUBLE), places=6
        )

    def test_ttb_zero_without_contact_or_command(self):
        env = make_env(
            link_pos=[[0.010, 0.005, 0.11], [0.010, 0.005, 0.11]],
            cmd=[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            right_force=[5.0, 0.2],
        )
        value = self.mdp.capture_ttb_penalty(env)
        self.assertGreater(float(value[0]), 0.0)
        self.assertEqual(float(value[1]), 0.0)
        off = make_env(cmd=[[0.0, 1.0, 0.0]])
        self.assertEqual(float(self.mdp.capture_ttb_penalty(off)[0]), 0.0)


class DoubleSupportGeometryTest(RewardTermTest):
    """The paper's s_t is the foot midpoint in double support, and m_t is to
    the support polygon, not to the commanded foot. RED before the fix: the
    double-support branches used the commanded foot's origin and the 24x18 mm
    single sole.
    """

    WIDE = [[0.0, -0.03, 0.0], [0.0, 0.03, 0.0]]   # [left, right] -> 60 mm stance
    ASYM = [[0.004, -0.03, 0.0], [-0.004, 0.03, 0.0]]
    # CoM 40 mm behind the foot midpoint (70 mm behind the right foot).
    DOUBLE_COM = [[0.0, -0.040, 0.11]]

    def test_double_support_margin_uses_the_midpoint_and_both_sole_footprint(self):
        # Midpoint frame: xi = (0, -40) mm, footprint 24 x (30+18) mm ->
        #   m = min(24, 8) = 8 mm -> delta 0.03 -> 0.022.
        # Commanded right foot (single-frame convention): xi_y = -70 mm ->
        #   m = min(24, 18-70) = -52 mm -> 0.040 (capped).
        # So the pre-fix value is the cap, not the paper's 0.022.
        env = make_env(
            link_pos=self.DOUBLE_COM, sites=self.WIDE, left_force=5.0,
        )
        value = self.mdp.capture_margin_penalty(env)
        expected = mos_penalty(0.0, -0.040, DELTA_DOUBLE, half_y=0.048)
        self.assertAlmostEqual(float(value[0]), expected, places=6)
        self.assertAlmostEqual(float(value[0]), 0.022, places=6)
        self.assertNotAlmostEqual(float(value[0]), CAP_MOS, places=6,
                                  msg="used the commanded single foot / single sole")

    def test_double_support_ttb_uses_the_midpoint_and_both_sole_footprint(self):
        # Midpoint: xi = (0, -40) mm, m = 8 mm -> T = 31.9 ms (tau 0.20)
        #   -> (0.16807)^2 = 0.028248. Pre-fix (right foot, narrow sole):
        #   m = -52 mm -> T = -118.6 ms -> (0.31859)^2 = 0.1015 -> 0.09 cap.
        env = make_env(
            link_pos=self.DOUBLE_COM, sites=self.WIDE, left_force=5.0,
        )
        value = self.mdp.capture_ttb_penalty(env)
        expected = ttb_penalty(0.0, -0.040, TAU_DOUBLE, half_y=0.048)
        self.assertAlmostEqual(float(value[0]), expected, places=6)
        self.assertAlmostEqual(float(value[0]), 0.028248, places=6)
        self.assertNotAlmostEqual(float(value[0]), 0.062586, places=5,
                                  msg="used the commanded single foot as s_t")
        self.assertNotAlmostEqual(float(value[0]), 0.082829, places=5,
                                  msg="used the single sole instead of both soles")
        self.assertNotAlmostEqual(float(value[0]), CAP_TTB, places=5)

    def test_double_support_state_is_independent_of_the_commanded_side(self):
        # Asymmetric feet, mean at the origin. Both command sides must give the
        # paper's c - mean state; a hardcoded (or swapped) support foot in the
        # centre correction lands elsewhere.
        com = [[0.010, 0.050, 0.11]]
        right = make_env(
            link_pos=com, sites=self.ASYM, left_force=5.0,
            cmd=[[1.0, 1.0, 0.0]],
        )
        left = make_env(
            link_pos=com, sites=self.ASYM, left_force=5.0,
            cmd=[[1.0, 0.0, 0.0]],
        )
        self.assertAlmostEqual(float(self.mdp.capture_margin_penalty(right)[0]),
                               float(self.mdp.capture_margin_penalty(left)[0]),
                               places=6)
        self.assertAlmostEqual(float(self.mdp.capture_ttb_penalty(right)[0]),
                               float(self.mdp.capture_ttb_penalty(left)[0]),
                               places=6)

    def test_single_support_keeps_the_single_foot_and_sole(self):
        # One loaded foot: capture_state's commanded-foot frame is the paper's
        # s_t, and the footprint stays 24 x 18 mm. If the double-support
        # midpoint/wide footprint were applied here, the margin would fall to
        # 0.006 and the TTB to 7.1e-5.
        env = make_env(
            link_pos=[[0.0, 0.020, 0.11]], sites=self.WIDE,
            left_force=0.0, right_force=5.0,   # exactly one contact
        )
        margin_value = self.mdp.capture_margin_penalty(env)
        ttb_value = self.mdp.capture_ttb_penalty(env)
        self.assertAlmostEqual(float(margin_value[0]), 0.012, places=6)
        self.assertNotAlmostEqual(float(margin_value[0]), 0.006, places=6,
                                  msg="double-support geometry leaked into single")
        self.assertAlmostEqual(float(ttb_value[0]), 0.029684, places=5)
        self.assertNotAlmostEqual(float(ttb_value[0]), 7.1e-5, places=5,
                                  msg="double-support geometry leaked into single")


class StanceRatePenaltyTest(RewardTermTest):
    N_ACTIONS = 14

    @staticmethod
    def actions(step0, step1):
        return (torch.tensor([step0], dtype=torch.float32),
                torch.tensor([step1], dtype=torch.float32))

    def run_rate(self, env, a0, a1, c0=0, c1=1):
        env.action_manager.action = a0
        env.common_step_counter = c0
        self.mdp.stance_rate_penalty(env)   # establishes the ring
        env.action_manager.action = a1
        env.common_step_counter = c1
        return self.mdp.stance_rate_penalty(env)

    # ------------------------------------------------------------------
    # Step 3: stance-leg columns (the correct mapping is a regression guard;
    # the ISS gate did not exist and is RED).
    # ------------------------------------------------------------------
    def test_stance_rate_uses_the_stance_leg_ankle_and_knee(self):
        a0 = torch.zeros(1, self.N_ACTIONS)
        a1 = torch.zeros(1, self.N_ACTIONS)
        # Distinguishable rates on every relevant column.
        for col, rate in ((3, 0.10), (4, 0.20), (12, 0.30), (13, 0.40)):
            a1[0, col] = rate
        env = make_env(action=a0)  # right support by default
        value = self.run_rate(env, a0, a1)

        ankle = 1.0 * (a1[0, 13] - a0[0, 13]) ** 2
        knee = 0.35 * (a1[0, 12] - a0[0, 12]) ** 2
        swing_ankle = 1.0 * (a1[0, 4] - a0[0, 4]) ** 2
        swing_knee = 0.35 * (a1[0, 3] - a0[0, 3]) ** 2
        self.assertAlmostEqual(float(value[0]), float(ankle + knee), places=6)
        self.assertNotAlmostEqual(
            float(value[0]), float(swing_ankle + swing_knee), places=6,
            msg="stance-rate used the swing leg's joints",
        )

    def test_left_support_selects_the_left_stance_leg(self):
        a0 = torch.zeros(1, self.N_ACTIONS)
        a1 = torch.zeros(1, self.N_ACTIONS)
        for col, rate in ((3, 0.10), (4, 0.20), (12, 0.30), (13, 0.40)):
            a1[0, col] = rate
        env = make_env(action=a0, cmd=[[1.0, 0.0, 0.0]])  # left support
        value = self.run_rate(env, a0, a1)
        expected = 1.0 * 0.20 ** 2 + 0.35 * 0.10 ** 2
        self.assertAlmostEqual(float(value[0]), expected, places=6)

    def test_rate_weights_ankle_above_knee(self):
        a0 = torch.zeros(1, self.N_ACTIONS)
        only_knee = torch.zeros(1, self.N_ACTIONS)
        only_knee[0, 12] = 0.2
        env = make_env(action=a0)
        knee_value = self.run_rate(env, a0, only_knee)
        self.assertAlmostEqual(float(knee_value[0]), 0.35 * 0.2 ** 2, places=6)

        only_ankle = torch.zeros(1, self.N_ACTIONS)
        only_ankle[0, 13] = 0.2
        env = make_env(action=a0)
        ankle_value = self.run_rate(env, a0, only_ankle)
        self.assertAlmostEqual(float(ankle_value[0]), 1.0 * 0.2 ** 2, places=6)

    def test_stance_rate_is_gated_by_iss_exactly_one_contact(self):
        # Two feet loaded -> the paper's ISS_t is false -> no stance-rate term.
        a0 = torch.zeros(1, self.N_ACTIONS)
        a1 = torch.zeros(1, self.N_ACTIONS)
        a1[0, 13] = 0.4
        double = make_env(action=a0, left_force=5.0)
        self.assertEqual(float(self.run_rate(double, a0, a1)[0]), 0.0)

        single = make_env(action=a0)  # default: swing foot unloaded
        self.assertAlmostEqual(
            float(self.run_rate(single, a0, a1)[0]), 1.0 * 0.4 ** 2, places=6
        )

    def test_policy_joint_columns_are_knee_then_ankle(self):
        names = self.mdp.POLICY_JOINT_NAMES
        self.assertEqual(
            (names[3], names[4], names[12], names[13]),
            ("left_knee", "left_ankle", "right_knee", "right_ankle"),
        )


class ActionJerkPenaltyTest(RewardTermTest):
    N_ACTIONS = 14

    def run_steps(self, env, actions, start=0):
        out = []
        for offset, action in enumerate(actions):
            env.action_manager.action = action
            env.common_step_counter = start + offset
            out.append(self.mdp.action_jerk_penalty(env))
        return out

    def test_jerk_equals_the_second_difference_squared_sum(self):
        a0 = torch.zeros(1, self.N_ACTIONS)
        a0[0, 4] = 0.1
        a0[0, 10] = -0.2
        a1 = torch.zeros(1, self.N_ACTIONS)
        a1[0, 4] = 0.3
        a1[0, 12] = 0.5
        a2 = torch.zeros(1, self.N_ACTIONS)
        a2[0, 4] = -0.1
        a2[0, 12] = 0.4
        env = make_env(episode_length_buf=2)
        _, _, jerk = self.run_steps(env, [a0, a1, a2], start=10)

        expected = ((a2 - 2.0 * a1 + a0) ** 2).sum()
        self.assertAlmostEqual(float(jerk[0]), float(expected), places=6)

    # ------------------------------------------------------------------
    # Q6: the paper initialises the action history to zero at resets.
    # RED before the fix: the ring seeded itself with the current action and
    # carried the previous episode's actions across a reset.
    # ------------------------------------------------------------------
    def test_first_action_is_measured_from_zero_history(self):
        a0 = torch.zeros(1, self.N_ACTIONS)
        a0[0, 13] = 0.2
        env = make_env(action=a0, episode_length_buf=1)
        jerk = self.mdp.action_jerk_penalty(env)
        self.assertAlmostEqual(float(jerk[0]), float((a0 ** 2).sum()), places=6)

        rate = self.mdp.stance_rate_penalty(env)
        self.assertAlmostEqual(float(rate[0]), 1.0 * 0.2 ** 2, places=6)

    def test_history_is_zeroed_on_episode_reset(self):
        a0 = torch.zeros(1, self.N_ACTIONS)
        a0[0, 13] = 0.1
        a1 = torch.zeros(1, self.N_ACTIONS)
        a1[0, 13] = 0.2
        a2 = torch.zeros(1, self.N_ACTIONS)
        a2[0, 13] = 0.3
        env = make_env(episode_length_buf=2)
        self.run_steps(env, [a0, a1], start=0)

        # Episode reset: the fresh step uses a zero history, so the rate and
        # jerk are measured against zero, not against the previous episode.
        env.episode_length_buf = torch.tensor([1])
        env.action_manager.action = a2
        env.common_step_counter = 2
        rate = self.mdp.stance_rate_penalty(env)
        jerk = self.mdp.action_jerk_penalty(env)
        self.assertAlmostEqual(float(rate[0]), 1.0 * 0.3 ** 2, places=6)
        self.assertAlmostEqual(float(jerk[0]), float((a2 ** 2).sum()), places=6)

    def test_action_histories_are_per_env(self):
        a0 = torch.zeros(1, self.N_ACTIONS)
        a0[0, 13] = 0.1
        a1 = torch.zeros(1, self.N_ACTIONS)
        a1[0, 13] = 0.2
        first = make_env(action=a0, episode_length_buf=2)
        self.run_steps(first, [a0, a1], start=0)

        fresh = make_env(action=a1, episode_length_buf=1)
        jerk = self.mdp.action_jerk_penalty(fresh)
        self.assertAlmostEqual(float(jerk[0]), float((a1 ** 2).sum()), places=6)


class HeightDeficitTest(RewardTermTest):
    """Linear height deficit below the commanded hold height.

    The Gaussian height reward (std 20 mm) and the stillness/hold gates are
    local; once the trunk sinks to 70-95 mm they give no gradient toward
    137 mm. This term is linear in the deficit, zero at/above target and
    saturating only at the target itself.
    """

    STAND = 0.139158
    LEFT = 0.1371
    RIGHT = 0.1200

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # `_targets` builds a joint target the deficit never reads. On the box
        # the real servo helpers need a full joint state the fake env lacks,
        # so stub them for this class only; the fake env has 14 joints.
        cls._saved_helpers = (
            cls.mdp._servo_default_joint_pos, cls.mdp._servo_joint_pos)
        cls.mdp._servo_default_joint_pos = (
            lambda env, asset: torch.zeros(env.num_envs, 14))
        cls.mdp._servo_joint_pos = (
            lambda env, asset: torch.zeros(env.num_envs, 14))

    @classmethod
    def tearDownClass(cls):
        (cls.mdp._servo_default_joint_pos,
         cls.mdp._servo_joint_pos) = cls._saved_helpers
        super().tearDownClass()

    def deficit(self, env, **kwargs):
        return self.mdp.single_leg_height_deficit(
            env, "twist", stand_z=self.STAND, left_z=self.LEFT,
            right_z=self.RIGHT, **kwargs)

    def test_zero_at_target_and_above(self):
        env = make_env(heights=[self.LEFT], cmd=[[1.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(self.deficit(env)[0]), 0.0, places=7)
        env = make_env(heights=[self.LEFT + 0.010], cmd=[[1.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(self.deficit(env)[0]), 0.0, places=7)

    def test_deficit_is_linear_minus_the_deadband(self):
        # 10 mm below target, 5 mm deadband -> 5 mm.
        env = make_env(heights=[self.LEFT - 0.010], cmd=[[1.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(self.deficit(env)[0]), 0.005, places=7)
        # 20 mm below -> 15 mm.
        env = make_env(heights=[self.LEFT - 0.020], cmd=[[1.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(self.deficit(env)[0]), 0.015, places=7)
        # 4 mm below is inside the 5 mm deadband -> 0.
        env = make_env(heights=[self.LEFT - 0.004], cmd=[[1.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(self.deficit(env)[0]), 0.0, places=7)

    def test_deadband_zero_gives_the_full_deficit(self):
        env = make_env(heights=[self.LEFT - 0.010], cmd=[[1.0, 0.0, 0.0]])
        value = self.deficit(env, deadband_m=0.0)
        self.assertAlmostEqual(float(value[0]), 0.010, places=7)

    def test_per_side_target_selection(self):
        # Left support (side 0) targets LEFT, right support (side 1) RIGHT.
        env = make_env(
            heights=[0.1100, 0.1100],
            cmd=[[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        )
        value = self.deficit(env)
        self.assertAlmostEqual(float(value[0]), self.LEFT - 0.1100 - 0.005,
                               places=7)
        self.assertAlmostEqual(float(value[1]), self.RIGHT - 0.1100 - 0.005,
                               places=7)

    def test_alpha_scales_the_target_between_stand_and_single(self):
        stand = 0.1400
        single = 0.1200
        # lift_scale 1.0 -> target IS the single-leg height: zero deficit.
        full = make_env(heights=[single], cmd=[[1.0, 0.0, 0.0]],
                        lift_scale=1.0)
        value_full = self.mdp.single_leg_height_deficit(
            full, "twist", stand_z=stand, left_z=single, right_z=single)
        self.assertAlmostEqual(float(value_full[0]), 0.0, places=7)
        # lift_scale 0.33 -> target 133.4 mm: 120 mm is 13.4 mm low -> 8.4 mm.
        partial = make_env(heights=[single], cmd=[[1.0, 0.0, 0.0]],
                           lift_scale=0.33)
        value_partial = self.mdp.single_leg_height_deficit(
            partial, "twist", stand_z=stand, left_z=single, right_z=single)
        self.assertAlmostEqual(float(value_partial[0]), 0.0084, places=6)

    def test_non_finite_height_does_not_give_a_free_zero(self):
        # _trunk_z maps NaN to 0, so the deficit is the full target minus the
        # deadband: a solver blow-up is penalised, not silently rewarded.
        env = make_env(heights=[float("nan")], cmd=[[1.0, 0.0, 0.0]])
        value = self.deficit(env)
        self.assertTrue(bool(torch.isfinite(value[0])))
        self.assertAlmostEqual(float(value[0]), self.LEFT - 0.005, places=6)
        self.assertGreater(float(value[0]), 0.0)


class OmegaFloorTest(RewardTermTest):
    """Q3: the 0.25 m floor makes the per-env vs batch-mean omega moot."""

    def test_omega_is_flat_at_and_below_the_height_floor(self):
        self.assertEqual(self.capture.omega0(0.10), self.capture.omega0(0.25))
        self.assertEqual(self.capture.omega0(0.20), self.capture.omega0(0.25))
        self.assertNotEqual(self.capture.omega0(0.26), self.capture.omega0(0.25))

    def test_two_heights_below_the_floor_give_the_same_penalty(self):
        r = [[0.010, 0.005, 0.11], [0.010, 0.005, 0.11]]
        low = make_env(link_pos=r, heights=[0.11, 0.11])
        high = make_env(link_pos=r, heights=[0.09, 0.14])
        self.assertTrue(torch.equal(
            self.mdp.capture_margin_penalty(low),
            self.mdp.capture_margin_penalty(high),
        ))


if __name__ == "__main__":
    unittest.main()
