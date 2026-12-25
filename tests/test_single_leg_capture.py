# -*- coding: utf-8 -*-
"""Audit tests for the support-relative capture point, runnable without MuJoCo.

The module under test is loaded from its file path so importing
``mjlab_microduck.tasks`` (whose ``__init__`` imports ``mjlab``) is bypassed,
the same pattern as ``tests/test_single_leg_analytic_ik.py``. The fake env
exposes exactly the attributes ``capture_state`` reads and no simulator.

Why the fake model looks the way it does (mjlab 1.3.0 source, downloaded from
PyPI for this audit):

* ``mjlab/scene/scene.py`` builds the terrain **before** the entities
  (``_add_terrain()`` then ``_add_entities()``).
* ``mjlab/terrains/terrain_entity.py::_import_ground_plane`` adds a body named
  ``terrain`` to the world body for the flat-plane task.
* ``mjlab/entity/entity.py::_compute_indexing`` maps entity-local body index
  ``i`` to the compiled model body id through ``indexing.body_ids``; every
  ``body_link_*`` accessor gathers with that tensor.

So the model body table is ``[world, terrain, *15 robot bodies]`` = 17 masses
while ``body_link_pos_w`` has 15 links: the robot masses are ``body_mass[2:17]``,
not ``body_mass[1:16]``.

* ``Entity.find_sites`` defaults to ``preserve_order=False`` and
  ``resolve_matching_names`` (``mjlab/utils/lab_api/string.py``) returns
  matches in **model** order, not the order of the requested keys. This robot's
  site order happens to be ``left_foot`` then ``right_foot``, but the module
  must not silently depend on it.

Run:
    python -m unittest tests.test_single_leg_capture -v
"""

import importlib.util
import math
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    REPO_ROOT / "src" / "mjlab_microduck" / "tasks" / "single_leg_capture.py"
)

# Real model shape: world (0), terrain (0), 15 robot links. The terrain body
# is first because the scene attaches terrain before entities.
WORLD_AND_TERRAIN_MASSES = (0.0, 0.0)


def load_module():
    """Load the module from its file, bypassing the mjlab-importing package."""
    name = "single_leg_capture_under_test"
    spec = importlib.util.spec_from_file_location(name, MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def quat_to_matrix(quat):
    """wxyz quaternion to (3, 3) body->world matrix, independent of the code."""
    w, x, y, z = (float(v) for v in quat)
    return torch.tensor(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=torch.float64,
    )


class FakeIndexing:
    def __init__(self, body_ids):
        self.body_ids = torch.tensor(body_ids, dtype=torch.long)


class FakeAsset:
    """Mimics mjlab Entity.find_sites ordering (model order by default)."""

    def __init__(self, data, site_names, body_ids):
        self.data = data
        self.indexing = FakeIndexing(body_ids)
        self._site_names = tuple(site_names)

    def find_sites(self, name_keys, site_subset=None, preserve_order=False):
        keys = [name_keys] if isinstance(name_keys, str) else list(name_keys)
        subset = tuple(site_subset) if site_subset is not None else self._site_names
        matches = []  # (target_index, key_index, name)
        for target_index, name in enumerate(subset):
            for key_index, key in enumerate(keys):
                if re.fullmatch(key, name):
                    matches.append((target_index, key_index, name))
                    break
        if preserve_order:
            matches.sort(key=lambda m: (m[1], m[0]))
        return [m[0] for m in matches], [m[2] for m in matches]


class FakeCommandManager:
    def __init__(self, cmd):
        self._cmd = torch.tensor(cmd, dtype=torch.float32)

    def get_command(self, name):
        return self._cmd


def make_env(
    link_pos,
    link_vel,
    site_pos,
    site_vel,
    quat,
    *,
    link_masses,
    body_ids,
    cmd=None,
    site_names=("imu", "left_foot", "right_foot"),
    prefix_masses=WORLD_AND_TERRAIN_MASSES,
):
    """Tiny env exposing exactly the fields capture_state reads.

    ``link_pos``/``link_vel`` are (N, L, 3); ``site_pos``/``site_vel`` are
    (N, S, 3); ``quat`` is (N, 4) wxyz. The model mass table is
    ``[*prefix_masses, *link_masses]`` (default: world and terrain, both 0 kg).
    """
    data = SimpleNamespace(
        body_link_pos_w=torch.tensor(link_pos, dtype=torch.float32),
        body_link_lin_vel_w=torch.tensor(link_vel, dtype=torch.float32),
        site_pos_w=torch.tensor(site_pos, dtype=torch.float32),
        site_lin_vel_w=torch.tensor(site_vel, dtype=torch.float32),
        root_link_quat_w=torch.tensor(quat, dtype=torch.float32),
    )
    asset = FakeAsset(data, site_names, body_ids)
    mass_table = torch.tensor(
        list(prefix_masses) + list(link_masses), dtype=torch.float32
    )
    return SimpleNamespace(
        sim=SimpleNamespace(mj_model=SimpleNamespace(body_mass=mass_table)),
        scene={"robot": asset},
        command_manager=FakeCommandManager(
            cmd if cmd is not None else [[0.0, 0.0, 0.0]]
        ),
    )


def mass_weighted_mean(values, masses):
    values = torch.as_tensor(values, dtype=torch.float64)
    masses = torch.as_tensor(masses, dtype=torch.float64)
    return (values * masses[:, None]).sum(0) / masses.sum()


class CaptureStateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()

    # ------------------------------------------------------------------
    # Step 1-2 / Step 5: mass weighting and body_mass alignment.
    # ------------------------------------------------------------------
    def test_mass_weighted_mean_three_links(self):
        """CoM proxy is sum(m_i p_i)/sum(m_i) over the 15 entity links."""
        masses = [0.5, 0.3, 0.2]
        link_pos = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]]
        link_vel = [[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.2, 0.0]]]
        site_pos = [[[9.0, 9.0, 9.0], [0.1, 0.2, 0.3], [5.0, 5.0, 5.0]]]
        site_vel = [[[9.0, 9.0, 9.0], [0.01, 0.02, 0.03], [5.0, 5.0, 5.0]]]
        env = make_env(
            link_pos, link_vel, site_pos, site_vel, [[1.0, 0.0, 0.0, 0.0]],
            link_masses=masses, body_ids=[2, 3, 4],
        )

        r, rd = self.module.capture_state(env, support_side="left")

        expected_c = mass_weighted_mean(link_pos[0], masses)
        expected_v = mass_weighted_mean(link_vel[0], masses)
        expected_r = expected_c - torch.tensor(site_pos[0][1], dtype=torch.float64)
        expected_rd = expected_v - torch.tensor(site_vel[0][1], dtype=torch.float64)
        self.assertTrue(torch.allclose(r[0].double(), expected_r, atol=1e-6),
                        msg=f"r={r[0].tolist()} expected={expected_r.tolist()}")
        self.assertTrue(torch.allclose(rd[0].double(), expected_rd, atol=1e-6),
                        msg=f"rd={rd[0].tolist()} expected={expected_rd.tolist()}")

        # The known-broken contiguous slice must NOT reproduce that mean.
        wrong_c = mass_weighted_mean(link_pos[0], [0.0, 0.5, 0.3])
        self.assertFalse(torch.allclose(expected_c, wrong_c, atol=1e-6))

    def test_body_mass_alignment_fifteen_links_seventeen_masses(self):
        """Real model: 17 masses = world + terrain + 15 links; robot is 2:17."""
        n = 15
        masses = [0.01 * (i + 1) for i in range(n)]
        link_pos = [[[0.01 * i, 0.02 * (i % 3), 0.1 + 0.001 * i] for i in range(n)]]
        link_vel = [[[0.0, 0.0, 0.0] for _ in range(n)]]
        site_pos = [[[9.0, 9.0, 9.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]]
        site_vel = [[[9.0, 9.0, 9.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]]
        env = make_env(
            link_pos, link_vel, site_pos, site_vel, [[1.0, 0.0, 0.0, 0.0]],
            link_masses=masses, body_ids=list(range(2, 2 + n)),
        )
        self.assertEqual(env.sim.mj_model.body_mass.numel(), 17)

        r, _ = self.module.capture_state(env, support_side="left")

        correct_c = mass_weighted_mean(link_pos[0], masses)
        # body_mass[1:16] weights terrain (0 kg) + links 0..13 and drops
        # ankle_right; links are shifted by one.
        wrong_c = mass_weighted_mean(link_pos[0][1:], masses[:14])
        self.assertTrue(torch.allclose(r[0].double(), correct_c, atol=1e-6),
                        msg=f"r={r[0].tolist()} correct_c={correct_c.tolist()}")
        self.assertFalse(torch.allclose(r[0].double(), wrong_c, atol=1e-4),
                         msg=f"r={r[0].tolist()} still equals body_mass[1:1+n]")

    # ------------------------------------------------------------------
    # Step 1: support-leg selection against the command convention.
    # ------------------------------------------------------------------
    def test_command_side_selects_the_support_foot(self):
        """cmd[:,1] >= 0.5 means RIGHT support (left leg swings)."""
        # left_foot is site index 1, right_foot index 2; imu is 0.
        link_pos = [[[0.0, 0.0, 0.0]]] * 3
        link_vel = [[[0.0, 0.0, 0.0]]] * 3
        site_pos = [
            [[9.0, 9.0, 9.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
            for _ in range(3)
        ]
        site_vel = [[[0.0, 0.0, 0.0]] * 3 for _ in range(3)]
        env = make_env(
            link_pos, link_vel, site_pos, site_vel, [[1.0, 0.0, 0.0, 0.0]] * 3,
            link_masses=[1.0], body_ids=[2],
            # Equalize the two candidate alignments so this test isolates the
            # side mapping rather than the (separately tested) mass slice.
            prefix_masses=(0.0, 1.0),
            cmd=[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        )

        r, _ = self.module.capture_state(env, command_name="twist")

        expected_y = torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32)
        self.assertTrue(torch.allclose(r[:, 1], expected_y, atol=1e-6),
                        msg=f"r_y={r[:, 1].tolist()} expected {expected_y.tolist()}")

    def test_explicit_support_side_matches_command_convention(self):
        link_pos = [[[0.0, 0.0, 0.0]]]
        link_vel = [[[0.0, 0.0, 0.0]]]
        site_pos = [[[9.0, 9.0, 9.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]]
        site_vel = [[[0.0, 0.0, 0.0]] * 3]
        env = make_env(
            link_pos, link_vel, site_pos, site_vel, [[1.0, 0.0, 0.0, 0.0]],
            link_masses=[1.0], body_ids=[2],
            prefix_masses=(0.0, 1.0),
        )
        r_left, _ = self.module.capture_state(env, support_side="left")
        r_right, _ = self.module.capture_state(env, support_side="right")
        self.assertAlmostEqual(float(r_left[0, 1]), -1.0, places=6)
        self.assertAlmostEqual(float(r_right[0, 1]), 1.0, places=6)

    def test_support_site_ids_are_left_then_right(self):
        """find_sites() is model-ordered by default; the module must pin order."""
        data = SimpleNamespace(
            body_link_pos_w=torch.zeros(1, 1, 3),
            body_link_lin_vel_w=torch.zeros(1, 1, 3),
            site_pos_w=torch.zeros(1, 3, 3),
            site_lin_vel_w=torch.zeros(1, 3, 3),
            root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        )
        asset = FakeAsset(
            data, site_names=("imu", "right_foot", "left_foot"), body_ids=[2]
        )
        site_ids = self.module._support_sites(asset)
        self.assertEqual(site_ids, [2, 1],
                         msg="expected [left_foot, right_foot] local ids")

    # ------------------------------------------------------------------
    # Step 3: r and rdot are both in the base frame.
    # ------------------------------------------------------------------
    def test_rdot_matches_finite_difference_in_base_frame(self):
        """Advance the links by eps*vel; d(r_b)/dt must equal rd_b."""
        masses = [0.5, 0.3, 0.2]
        # All links share one pose/velocity so the CoM is weight-independent:
        # this test is about the FRAME, not the mass alignment (tested above).
        p0 = torch.tensor(
            [[0.10, 0.02, 0.05]] * 3, dtype=torch.float64
        )
        v0 = torch.tensor(
            [[0.02, -0.01, 0.01]] * 3, dtype=torch.float64
        )
        s0 = torch.tensor([0.11, 0.005, 0.0], dtype=torch.float64)
        sv = torch.tensor([0.01, -0.005, 0.0], dtype=torch.float64)
        # 90 deg about z: world and base axes differ, so a frame mix-up shows.
        quat = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
        eps = 1e-3

        def state(step):
            link_pos = [(p0 + step * v0).tolist()]
            link_vel = [v0.tolist()]
            site_pos = [[[9.0, 9.0, 9.0], (s0 + step * sv).tolist(),
                         [5.0, 5.0, 5.0]]]
            site_vel = [[[0.0, 0.0, 0.0], sv.tolist(), [0.0, 0.0, 0.0]]]
            env = make_env(
                link_pos, link_vel, site_pos, site_vel, [quat],
                link_masses=masses, body_ids=[2, 3, 4],
            )
            return self.module.capture_state(env, support_side="left")

        r0, rd0 = state(0.0)
        r1, _ = state(eps)
        fd = (r1.double() - r0.double()) / eps
        self.assertTrue(torch.allclose(fd[0], rd0[0].double(), atol=1e-4),
                        msg=f"finite diff={fd[0].tolist()} rd={rd0[0].tolist()}")

        R = quat_to_matrix(quat)
        c = mass_weighted_mean(p0, masses)
        v = mass_weighted_mean(v0, masses)
        expected_r = R.T @ (c - s0)
        expected_rd = R.T @ (v - sv)
        self.assertTrue(torch.allclose(r0[0].double(), expected_r, atol=1e-6),
                        msg=f"r={r0[0].tolist()} expected={expected_r.tolist()}")
        self.assertTrue(torch.allclose(rd0[0].double(), expected_rd, atol=1e-6),
                        msg=f"rd={rd0[0].tolist()} expected={expected_rd.tolist()}")

    # ------------------------------------------------------------------
    # Step 4: margin sign and the pendulum rate.
    # ------------------------------------------------------------------
    def test_omega0_uses_the_quarter_metre_floor(self):
        self.assertAlmostEqual(self.module.omega0(0.25), math.sqrt(9.81 / 0.25))
        self.assertAlmostEqual(self.module.omega0(0.10), math.sqrt(9.81 / 0.25))
        self.assertAlmostEqual(self.module.omega0(0.50), math.sqrt(9.81 / 0.50))

    def test_margin_sign(self):
        w0 = self.module.omega0(0.25)
        zero = torch.zeros(1, 3)

        centre = self.module.margin(zero, zero, w0)
        self.assertAlmostEqual(float(centre[0]), 0.018, places=6)

        outside_y = torch.tensor([[0.0, 0.023, 0.0]])
        self.assertAlmostEqual(float(self.module.margin(outside_y, zero, w0)[0]),
                               -0.005, places=6)

        outside_x = torch.tensor([[0.029, 0.0, 0.0]])
        self.assertAlmostEqual(float(self.module.margin(outside_x, zero, w0)[0]),
                               -0.005, places=6)

        # The rate term moves the capture point: rd/w0 pushes xi out of the sole.
        rd = torch.tensor([[w0 * 0.029, 0.0, 0.0]])
        self.assertAlmostEqual(float(self.module.margin(zero, rd, w0)[0]),
                               -0.005, places=5)

    def test_capture_point_contributes_rdot_over_omega0(self):
        w0 = self.module.omega0(0.25)
        r = torch.tensor([[0.0, 0.010, 0.0]])
        rd = torch.tensor([[0.0, w0 * 0.010, 0.0]])
        # xi_y = 0.010 + w0*0.010/w0 = 0.020 -> margin 0.018 - 0.020.
        expected = 0.018 - 0.020
        self.assertAlmostEqual(float(self.module.margin(r, rd, w0)[0]),
                               expected, places=6)

    # ------------------------------------------------------------------
    # Step 4: observation shape/pair the caller concatenates.
    # ------------------------------------------------------------------
    def test_capture_state_returns_two_three_vectors_with_z_kept(self):
        link_pos = [[[0.0, 0.0, 0.1], [0.0, 0.0, 0.2], [0.0, 0.0, 0.3]]]
        link_vel = [[[0.0, 0.0, 0.01], [0.0, 0.0, 0.02], [0.0, 0.0, 0.03]]]
        site_pos = [[[9.0, 9.0, 9.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]]
        site_vel = [[[0.0, 0.0, 0.0]] * 3]
        env = make_env(
            link_pos, link_vel, site_pos, site_vel, [[1.0, 0.0, 0.0, 0.0]],
            link_masses=[0.5, 0.3, 0.2], body_ids=[2, 3, 4],
        )
        r, rd = self.module.capture_state(env, support_side="left")
        self.assertEqual(tuple(r.shape), (1, 3))
        self.assertEqual(tuple(rd.shape), (1, 3))
        self.assertGreater(abs(float(r[0, 2])), 0.1)  # z is not dropped
        pair = torch.cat([r, rd], dim=-1)
        self.assertEqual(tuple(pair.shape), (1, 6))
        self.assertTrue(torch.equal(pair[:, :3], r))
        self.assertTrue(torch.equal(pair[:, 3:], rd))


if __name__ == "__main__":
    unittest.main()
