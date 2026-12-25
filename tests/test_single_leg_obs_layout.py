# -*- coding: utf-8 -*-
"""End-to-end wiring audit for the single-leg capture-point observation.

Task 2 of docs/superpowers/plans/2026-12-23-capture-point-balance.md.

Builds the real ``Mjlab-SingleLeg-Flat-XgoDuck`` environment on CPU and checks:

* the actor group is 67 wide: the old 61 plus the new six;
* ``capture_point`` is the LAST actor observation term, so the six new numbers
  occupy the tail of the actor vector;
* after ``reset()`` the last six actor entries equal
  ``single_leg_mdp.capture_point_obs(env)`` exactly (bitwise, not merely
  finite) and in ``[r(3), rdot(3)]`` order - the reversed order is rejected;
* the term has no history, delay, noise, clip or scale, and after one control
  step its tail still equals a fresh evaluation, i.e. it runs every step;
* ``play=True`` and ``play=False`` agree on the 67 dim and on the term position.

mjlab only exists on the training box, so the suite is skipped where it is not
importable. On the box run (from the repo root):

    timeout 300 .venv/bin/python -m unittest tests.test_single_leg_obs_layout -v
"""

from __future__ import annotations

import unittest

import torch

TASK_ID = "Mjlab-SingleLeg-Flat-XgoDuck"
NUM_ENVS = 2
OLD_ACTOR_DIM = 61
NEW_ACTOR_DIM = 67
CAPTURE_TERM = "capture_point"
CAPTURE_DIM = 6

try:  # mjlab lives only on the training box; importing it registers the tasks.
    import mjlab  # noqa: F401
except ImportError:  # pragma: no cover - workstation path
    _HAS_MJLAB = False
else:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.tasks import single_leg_mdp
    from mjlab_microduck.tasks.single_leg_capture import capture_state

    _HAS_MJLAB = True


def _build(play):
    """Load the task cfg and build its env small enough for a CPU audit."""
    cfg = load_env_cfg(TASK_ID, play=play)
    cfg.scene.num_envs = NUM_ENVS
    return cfg, ManagerBasedRlEnv(cfg=cfg, device="cpu")


def _expected_tail(env):
    """[r(3), rdot(3)] straight from the MDP helpers, as a fresh evaluation."""
    r, rdot = capture_state(env, command_name="twist")
    return r, rdot, torch.cat([r, rdot], dim=-1)


def _ndim(dims):
    out = 1
    for d in dims:
        out *= int(d)
    return out


@unittest.skipUnless(_HAS_MJLAB, "mjlab is not installed (run on the training box)")
class SingleLegObsLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.env = _build(play=False)
        cls.play_cfg, cls.play_env = _build(play=True)

    def setUp(self):
        # Each test starts from a deterministic post-reset state.
        self.obs, _ = self.env.reset()

    # ------------------------------------------------------------------
    # Step 1: 67 dims, capture term last, 61 + 6 offsets.
    # ------------------------------------------------------------------
    def test_actor_observation_dim_is_67_with_capture_last(self):
        mgr = self.env.observation_manager
        self.assertEqual(tuple(mgr.group_obs_dim["actor"]), (NEW_ACTOR_DIM,),
                         msg=f"group_obs_dim={mgr.group_obs_dim}")

        names = list(mgr.active_terms["actor"])
        self.assertEqual(names[-1], CAPTURE_TERM,
                         msg=f"actor term order is {names}")
        self.assertEqual(list(self.cfg.observations["actor"].terms)[-1],
                         CAPTURE_TERM,
                         msg="cfg term order must match the manager's")

        term_dims = mgr.group_obs_term_dim["actor"]
        self.assertEqual(_ndim(term_dims[names.index(CAPTURE_TERM)]),
                         CAPTURE_DIM)
        old_dim = sum(_ndim(d) for d in term_dims[:names.index(CAPTURE_TERM)])
        self.assertEqual(old_dim, OLD_ACTOR_DIM,
                         msg="capture_point must add exactly six numbers to 61")
        self.assertEqual(old_dim + CAPTURE_DIM, NEW_ACTOR_DIM)

        actor = self.obs["actor"]
        self.assertEqual(tuple(actor.shape), (NUM_ENVS, NEW_ACTOR_DIM))

    # ------------------------------------------------------------------
    # Step 1 (behavioural): the tail IS the helper's [r, rdot].
    # ------------------------------------------------------------------
    def test_last_six_actor_entries_are_capture_point_r_then_rdot(self):
        actor = self.obs["actor"]
        r, rdot, expected = _expected_tail(self.env)
        self.assertEqual(tuple(expected.shape), (NUM_ENVS, CAPTURE_DIM))

        # Bitwise equality, not an approximate/plausibility check: the manager
        # calls the same function on the same state that this call reads.
        torch.testing.assert_close(
            actor[:, -6:], expected, rtol=0.0, atol=0.0,
            msg=lambda m: f"actor tail != [r, rdot]: {m}",
        )
        # And it must be the same call the manager makes.
        torch.testing.assert_close(
            actor[:, -6:], single_leg_mdp.capture_point_obs(self.env),
            rtol=0.0, atol=0.0,
            msg=lambda m: f"actor tail != capture_point_obs(env): {m}",
        )

        # Layout inside the tail: r first, rdot second.
        torch.testing.assert_close(actor[:, -6:-3], r, rtol=0.0, atol=0.0)
        torch.testing.assert_close(actor[:, -3:], rdot, rtol=0.0, atol=0.0)

        # The order assertion is meaningful: after reset rdot is zero while r
        # is not, so [rdot, r] would be observably different.
        self.assertFalse(torch.allclose(r, rdot),
                         msg="r and rdot coincide - order check is vacuous")
        self.assertFalse(
            torch.allclose(actor[:, -6:], torch.cat([rdot, r], dim=-1)),
            msg="actor tail matches [rdot, r]; the order is wrong",
        )

    # ------------------------------------------------------------------
    # Step 2: runs every step; no history / delay / noise / clip / scale.
    # ------------------------------------------------------------------
    def test_capture_point_term_is_per_step_and_uncorrupted(self):
        mgr = self.env.observation_manager
        term = mgr.get_term_cfg("actor", CAPTURE_TERM)
        self.assertEqual(term.history_length, 0)
        self.assertIsNone(term.noise)
        self.assertEqual(term.delay_min_lag, 0)
        self.assertEqual(term.delay_max_lag, 0)
        self.assertIsNone(term.clip)
        self.assertIsNone(term.scale)
        # No group-level history override either.
        self.assertIsNone(mgr.cfg["actor"].history_length)

        # Finite at reset (the whole actor vector, not just the tail).
        self.assertTrue(torch.isfinite(self.obs["actor"]).all(),
                        msg="actor observation is not finite at reset")
        self.assertTrue(torch.isfinite(self.obs["actor"][:, -6:]).all())

        # One control step: the term is recomputed and still matches a fresh
        # evaluation, so it is not a stale cached value.
        action = torch.zeros(
            (self.env.num_envs, self.env.action_manager.total_action_dim),
            device=self.env.device,
        )
        obs, _reward, _terminated, _timeout, _extras = self.env.step(action)
        self.assertEqual(tuple(obs["actor"].shape), (NUM_ENVS, NEW_ACTOR_DIM))
        torch.testing.assert_close(
            obs["actor"][:, -6:], _expected_tail(self.env)[2],
            rtol=0.0, atol=0.0,
            msg=lambda m: f"post-step actor tail != capture_point: {m}",
        )

    # ------------------------------------------------------------------
    # play=True vs play=False.
    # ------------------------------------------------------------------
    def test_play_and_train_layouts_agree(self):
        for label, cfg, env in (
            ("train", self.cfg, self.env),
            ("play", self.play_cfg, self.play_env),
        ):
            mgr = env.observation_manager
            self.assertEqual(list(mgr.active_terms["actor"])[-1],
                             CAPTURE_TERM, msg=label)
            self.assertEqual(tuple(mgr.group_obs_dim["actor"]),
                             (NEW_ACTOR_DIM,), msg=label)
            self.assertEqual(list(cfg.observations["actor"].terms)[-1],
                             CAPTURE_TERM, msg=label)

        self.assertEqual(list(self.cfg.observations["actor"].terms),
                         list(self.play_cfg.observations["actor"].terms))
        play_obs, _ = self.play_env.reset()
        self.assertEqual(tuple(play_obs["actor"].shape),
                         (NUM_ENVS, NEW_ACTOR_DIM))
        torch.testing.assert_close(
            play_obs["actor"][:, -6:], _expected_tail(self.play_env)[2],
            rtol=0.0, atol=0.0,
        )


if __name__ == "__main__":
    unittest.main()
