"""Analytic leg inverse kinematics for the XgoDuck.

Portable, ``mj_forward``-free port of ``duck_sim/duck_sim/ik.py:LegIK``. The
four actuated leg joints (hip_roll, hip_pitch, knee, ankle) are solved so the
foot collision geom frame (which carries a baked mesh offset/orientation
inside the ankle body) reaches a world target while the sole-pitch indicator
stays at its stand value, exactly like the reference solver: damped least
squares on a numerical 4x4 Jacobian, step clamp 0.15 rad, convergence 2e-4 m,
best solution kept across rounds.

The MJCF is read once with MuJoCo for geometry only (body offsets, joint axes,
anchors, ranges and the foot geom's local frame); forward kinematics and the
Jacobian are evaluated in plain NumPy. Nothing here calls ``mj_forward`` or
needs an ``MjData``, so the module also runs where no simulator instance
exists.

Interface
---------
``solve_leg(leg, root_xyz, target_xyz, q14, pitch_ref, chain=None) -> (q14, residual_m)``
    ``leg`` is ``"L"`` or ``"R"``; ``root_xyz``/``target_xyz`` are the
    ``trunk_base`` position and the foot target in the same world frame and in
    metres, matching ``LegIK``; ``q14`` is the 14-actuator vector in runtime
    (``LegIK``) order. Pass ``chain=`` (built with
    :func:`leg_chain_from_data`) to solve with no MuJoCo/MJCF access at all;
    the default path reads the MJCF once and caches the chain.

``LegChain.to_data()`` / ``leg_chain_from_data(data)``
    Plain-JSON round-trip of the geometry constants (body offsets, joint axes,
    anchors, limits, foot geom frame). Serialize once on a workstation and ship
    the dict to a machine without MuJoCo (e.g. the Arduino UNO Q runtime).

Portability: this module's import-time dependencies are only the standard
library and NumPy. ``mujoco`` is imported lazily inside :func:`_read_model`
and is never touched by the ``chain=`` / serialized-data path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

STAND_KEYFRAME = "STAND"
LEG_SIDES = {"L": "left", "R": "right"}
SOLVED_JOINTS = ("hip_roll", "hip_pitch", "knee", "ankle")
TRUNK_BODY = "trunk_base"

# Solver settings copied verbatim from duck_sim/duck_sim/ik.py:LegIK.solve.
STEP_CLAMP = 0.15
CONVERGED = 2e-4
DAMPING = 4e-5
PITCH_WEIGHT = 0.10
FD_STEP = 1e-4
ROUNDS = 3
ITERS = 40

DEFAULT_XML_PATH = (
    Path(__file__).resolve().parents[1] / "robot" / "xgoduck" / "scene_walk.xml"
)


def _quat_to_mat(quat) -> np.ndarray:
    """MuJoCo quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    w, x, y, z = (float(v) for v in quat)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def _axis_angle(axis, angle: float) -> np.ndarray:
    """Rodrigues rotation about a (possibly unnormalised) axis."""
    axis = np.asarray(axis, dtype=float).reshape(3)
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("joint axis is zero")
    x, y, z = axis / norm
    c, s = np.cos(angle), np.sin(angle)
    k = 1.0 - c
    return np.array([
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
        [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
        [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
    ])


@dataclass(frozen=True)
class _Link:
    """One hinge body of the leg chain, from the trunk down to the ankle."""

    name: str
    pos: np.ndarray        # body offset in the parent body frame
    quat_mat: np.ndarray   # body orientation relative to the parent body
    axis: np.ndarray       # hinge axis in the body frame
    anchor: np.ndarray     # hinge anchor in the body frame
    q14_index: int         # slot of this joint in the 14-actuator vector
    lo: float              # joint limit low (rad), as LegIK clamps to
    hi: float              # joint limit high (rad)


class LegChain:
    """Forward kinematics for one leg plus the same solver as ``LegIK``."""

    def __init__(self, leg: str, links: list[_Link],
                 foot_pos, foot_quat_mat):
        if leg not in LEG_SIDES:
            raise ValueError(f"leg must be one of {sorted(LEG_SIDES)}, got {leg!r}")
        self.leg = leg
        self.links = tuple(links)
        # Foot collision geom frame inside the ankle body. The STL meshes carry
        # a baked offset/orientation, so ``geom_xpos``/``geom_xmat`` -- which
        # LegIK reads -- are not simply the ankle body frame.
        self.foot_pos = np.asarray(foot_pos, dtype=float).reshape(3)
        self.foot_quat_mat = np.asarray(foot_quat_mat, dtype=float).reshape(3, 3)
        if len(self.links) < len(SOLVED_JOINTS):
            raise ValueError(f"leg chain for {leg} has only {len(self.links)} joints")
        self.solved_links = self.links[-len(SOLVED_JOINTS):]
        expected = [f"{LEG_SIDES[leg]}_{name}" for name in SOLVED_JOINTS]
        found = [link.name for link in self.solved_links]
        if found != expected:
            raise ValueError(f"unexpected solved chain for {leg}: {found} != {expected}")
        self.solved_q14 = tuple(link.q14_index for link in self.solved_links)
        if any(b != a + 1 for a, b in zip(self.solved_q14, self.solved_q14[1:])):
            raise ValueError(f"solved joints for {leg} are not contiguous: {self.solved_q14}")
        self.yaw_q14 = self.links[0].q14_index

    # -- serialization ------------------------------------------------------

    def to_data(self) -> dict:
        """Return the geometry as a plain-JSON dict for :func:`leg_chain_from_data`."""
        return {
            "leg": self.leg,
            "links": [
                {
                    "name": link.name,
                    "pos": [float(v) for v in link.pos],
                    "quat_mat": [[float(v) for v in row] for row in link.quat_mat],
                    "axis": [float(v) for v in link.axis],
                    "anchor": [float(v) for v in link.anchor],
                    "q14_index": int(link.q14_index),
                    "lo": float(link.lo),
                    "hi": float(link.hi),
                }
                for link in self.links
            ],
            "foot_pos": [float(v) for v in self.foot_pos],
            "foot_quat_mat": [[float(v) for v in row] for row in self.foot_quat_mat],
        }

    # -- kinematics ---------------------------------------------------------

    def forward(self, root_xyz, q14):
        """Return ``(foot_pos, foot_rot)`` for the trunk position and q14."""
        p = np.array(root_xyz, dtype=float).reshape(3)
        rot = np.eye(3)
        for link in self.links:
            p = p + rot @ link.pos
            rot = rot @ link.quat_mat
            hinge = _axis_angle(link.axis, float(q14[link.q14_index]))
            p = p + rot @ (link.anchor - hinge @ link.anchor)
            rot = rot @ hinge
        return p + rot @ self.foot_pos, rot @ self.foot_quat_mat

    def foot_position(self, root_xyz, q14) -> np.ndarray:
        return self.forward(root_xyz, q14)[0]

    def foot_pitch(self, root_xyz, q14) -> float:
        """Sole-pitch indicator ``geom_xmat[2, 0]``, as in ``LegIK.foot_pitch``."""
        return float(self.forward(root_xyz, q14)[1][2, 0])

    # -- solver -------------------------------------------------------------

    def solve(self, root_xyz, target_xyz, q14, pitch_ref, seed=None,
              rounds: int = ROUNDS, iters: int = ITERS):
        """Return ``(q14, residual_m)``; only this leg's four joints change."""
        q = np.array(q14 if seed is None else seed, dtype=float)
        idx = list(self.solved_q14)
        lo = np.array([link.lo for link in self.solved_links], dtype=float)
        hi = np.array([link.hi for link in self.solved_links], dtype=float)
        # Clamp the seed before it contributes to the first residual: an
        # out-of-limit seed must not bias the best-solution bookkeeping.
        q[idx] = np.clip(q[idx], lo, hi)
        tgt = np.asarray(target_xyz, dtype=float).reshape(3)
        pref = float(pitch_ref)

        def resid(qq):
            foot, rot = self.forward(root_xyz, qq)
            return np.array([foot[0] - tgt[0], foot[1] - tgt[1], foot[2] - tgt[2],
                             (rot[2, 0] - pref) * PITCH_WEIGHT])

        best_q, best_err = q.copy(), float(np.linalg.norm(resid(q)))
        for _ in range(rounds):
            for _ in range(iters):
                r = resid(q)
                err = float(np.linalg.norm(r))
                if err < best_err:
                    best_q, best_err = q.copy(), err
                if err < CONVERGED:
                    break
                jac = np.zeros((4, 4))
                for j, k in enumerate(idx):
                    dq = q.copy()
                    dq[k] += FD_STEP
                    jac[:, j] = (resid(dq) - r) / FD_STEP
                step = -jac.T @ np.linalg.solve(jac @ jac.T + DAMPING * np.eye(4), r)
                step = np.clip(step, -STEP_CLAMP, STEP_CLAMP)
                for j, k in enumerate(idx):
                    q[k] = float(np.clip(q[k] + step[j], lo[j], hi[j]))
            if best_err < 5e-4:
                break
        return best_q, best_err


def _read_model(xml_path):
    """Load the compiled model for geometry; imported lazily to stay optional."""
    import mujoco

    return mujoco.MjModel.from_xml_path(str(xml_path))


def _actuator_joint_slots(model) -> dict[str, int]:
    """Map joint name -> slot in the 14-actuator (runtime/LegIK) vector."""
    import mujoco

    slots: dict[str, int] = {}
    for i in range(model.nu):
        jid = int(model.actuator_trnid[i][0])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if name is None:
            raise ValueError(f"actuator {i} drives an unnamed joint")
        slots[name] = i
    return slots


def _build_chains(model) -> dict[str, LegChain]:
    import mujoco

    trunk = int(model.body(TRUNK_BODY).id)
    slots = _actuator_joint_slots(model)
    chains = {}
    for leg, side in LEG_SIDES.items():
        body = int(model.body(f"ankle_{side}").id)
        links: list[_Link] = []
        while body != trunk:
            parent = int(model.body_parentid[body])
            if parent == body:
                raise ValueError(f"body {body} is not attached to {TRUNK_BODY}")
            if int(model.body_jntnum[body]) != 1:
                raise ValueError(f"body {body} must carry exactly one hinge joint")
            jid = int(model.body_jntadr[body])
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if name not in slots:
                raise ValueError(f"joint {name!r} is not actuated")
            if not model.jnt_limited[jid]:
                raise ValueError(f"joint {name!r} has no limits; LegIK clamps to them")
            lo, hi = (float(v) for v in model.jnt_range[jid])
            links.append(_Link(
                name=name,
                pos=np.array(model.body_pos[body], dtype=float),
                quat_mat=_quat_to_mat(model.body_quat[body]),
                axis=np.array(model.jnt_axis[jid], dtype=float),
                anchor=np.array(model.jnt_pos[jid], dtype=float),
                q14_index=slots[name],
                lo=lo,
                hi=hi,
            ))
            body = parent
        links.reverse()
        ankle = int(model.body(f"ankle_{side}").id)
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                f"{side}_foot_collision")
        if gid < 0:
            raise ValueError(f"model has no {side}_foot_collision geom")
        if int(model.geom_bodyid[gid]) != ankle:
            raise ValueError(f"{side}_foot_collision is not on the ankle body")
        chains[leg] = LegChain(
            leg, links,
            foot_pos=np.array(model.geom_pos[gid], dtype=float),
            foot_quat_mat=_quat_to_mat(model.geom_quat[gid]),
        )
    return chains


def _read_stand(model):
    import mujoco

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, STAND_KEYFRAME)
    if key_id < 0:
        raise ValueError(f"model has no {STAND_KEYFRAME!r} keyframe")
    key_qpos = np.array(model.key_qpos[key_id], dtype=float)
    q14 = [float(key_qpos[int(model.jnt_qposadr[int(model.actuator_trnid[i][0])])])
           for i in range(model.nu)]
    root = [float(v) for v in key_qpos[0:3]]
    return root, q14


_CACHE: dict[str, tuple[list[float], list[float], dict[str, LegChain]]] = {}


def _entries(xml_path=DEFAULT_XML_PATH):
    """Return cached ``(stand_root, stand_q14, chains)`` for the given MJCF."""
    key = str(Path(xml_path).resolve())
    cached = _CACHE.get(key)
    if cached is None:
        model = _read_model(key)
        root, q14 = _read_stand(model)
        cached = (root, q14, _build_chains(model))
        _CACHE[key] = cached
    return cached


def leg_chain(leg: str, xml_path=DEFAULT_XML_PATH) -> LegChain:
    """Return the cached :class:`LegChain` for ``"L"`` or ``"R"``.

    This path compiles the MJCF with MuJoCo. Use :func:`leg_chain_from_data`
    with a dict produced by :meth:`LegChain.to_data` where MuJoCo is absent.
    """
    return _entries(xml_path)[2][leg]


def leg_chain_from_data(data: dict) -> LegChain:
    """Rebuild a :class:`LegChain` from :meth:`LegChain.to_data` output.

    The dict is plain JSON (no NumPy arrays, no MuJoCo), so it can be stored
    next to the runtime and loaded on a board with neither library installed.
    """
    links = [
        _Link(
            name=str(entry["name"]),
            pos=np.asarray(entry["pos"], dtype=float).reshape(3),
            quat_mat=np.asarray(entry["quat_mat"], dtype=float).reshape(3, 3),
            axis=np.asarray(entry["axis"], dtype=float).reshape(3),
            anchor=np.asarray(entry["anchor"], dtype=float).reshape(3),
            q14_index=int(entry["q14_index"]),
            lo=float(entry["lo"]),
            hi=float(entry["hi"]),
        )
        for entry in data["links"]
    ]
    return LegChain(
        str(data["leg"]),
        links,
        foot_pos=data["foot_pos"],
        foot_quat_mat=data["foot_quat_mat"],
    )


def stand_root(xml_path=DEFAULT_XML_PATH) -> list[float]:
    """``trunk_base`` position of the MJCF STAND keyframe (metres)."""
    return list(_entries(xml_path)[0])


def stand_q14(xml_path=DEFAULT_XML_PATH) -> list[float]:
    """STAND keyframe as a 14-actuator vector in runtime (``LegIK``) order."""
    return list(_entries(xml_path)[1])


def foot_pitch_reference(leg: str, q14=None, root_xyz=None,
                         xml_path=DEFAULT_XML_PATH) -> float:
    """Sole-pitch indicator at stand, the anchor used by :func:`solve_leg`."""
    chain = leg_chain(leg, xml_path)
    if q14 is None:
        q14 = stand_q14(xml_path)
    if root_xyz is None:
        root_xyz = stand_root(xml_path)
    return chain.foot_pitch(root_xyz, q14)


def solve_leg(leg: str, root_xyz, target_xyz, q14, pitch_ref,
              seed=None, rounds: int = ROUNDS, iters: int = ITERS,
              chain: LegChain | None = None):
    """Solve one leg's four joints; mirrors ``LegIK.solve``.

    Returns ``(q14, residual_m)`` where ``q14`` is a list of 14 floats with
    only this leg's joints changed and ``residual_m`` is the norm of the
    position residual plus the weighted sole-pitch term, in metres.

    ``chain`` may be a chain built with :func:`leg_chain_from_data`; passing it
    avoids any MuJoCo/MJCF access. Without it the default MJCF chain is used.
    """
    if chain is None:
        chain = leg_chain(leg)
    elif chain.leg != leg:
        raise ValueError(
            f"chain is for leg {chain.leg!r}, but leg={leg!r} was requested")
    solved, residual = chain.solve(root_xyz, target_xyz, q14, pitch_ref,
                                   seed=seed, rounds=rounds, iters=iters)
    return [float(v) for v in solved], residual
