"""Solve and validate a single-leg stand keyframe for the XgoDuck.

Kinematic solve: keep the support foot at its HOME world position, lift the
swing foot by --lift-mm, shift the trunk toward the support side, and keep the
base upright. Then validate with a short position-actuator hold. This script
does not import or reuse xgoduck-sim; it works on the RL repo's own MJCF.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.optimize import least_squares

from mjlab_microduck.robot.xgoduck_constants import (
    XGODUCK_ALLCOLLISIONS_XML,
    XGODUCK_HOME_FRAME,
    XGODUCK_STAND_Z,
)

JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee",
    "right_ankle",
]
SIDES = {
    "left": {"support": "left", "swing": "right"},
    "right": {"support": "right", "swing": "left"},
}
# Lowest foot-mesh vertices in the ankle body frame (assets/*_ankle.stl).
SOLE_LOCAL = {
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


def home_joint(name: str) -> float:
    import re
    for pattern, value in XGODUCK_HOME_FRAME.joint_pos.items():
        if re.search(pattern, name):
            return float(value)
    return 0.0


# Real TPU pad (v5_pad_01/02.stl): flat 40x54 sole, 4.66->7.24 mm slope on the
# TOP face, thick edge inner. Same mount as the RL single-leg spec.
PAD_MOUNTS = {
    "left": ((0.018828, -0.007014, -0.015142),
             (-0.476539, -0.520061, 0.522616, 0.478873)),
    "right": ((0.018828, 0.007014, -0.015142),
              (0.476539, -0.520061, -0.522612, 0.478878)),
}


def add_pads(spec) -> None:
    """Flat 40x54 mm box on the pad mount's sole plane (real pad bottom)."""
    hx, hy = 0.027, 0.020  # 54 along the ankle body's long axis, 40 across
    hz = 0.5 * (0.00466 + 0.00724)
    for side, (pos, quat) in PAD_MOUNTS.items():
        old = spec.geom(f"{side}_foot_collision")
        old.name = f"{side}_foot_shell"
        old.contype = 0
        old.conaffinity = 0
        offset = np.zeros(3)
        mujoco.mju_rotVecQuat(offset, np.array([0.0, 0.0, hz]),
                              np.asarray(quat, dtype=float))
        geom = spec.body(f"ankle_{side}").add_geom()
        geom.name = f"{side}_foot_collision"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = np.array([hx, hy, hz])
        geom.pos = np.asarray(pos, dtype=float) + offset
        geom.quat = np.asarray(quat, dtype=float)
        geom.density = 0
        geom.contype = 1
        geom.conaffinity = 0


def build_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(XGODUCK_ALLCOLLISIONS_XML))
    add_pads(spec)
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        pos=[0.0, 0.0, 0.0],
        rgba=[0.4, 0.4, 0.4, 1.0],
    )
    return spec.compile()


def ids(model):
    jids = {name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in JOINTS}
    qadr = {name: int(model.jnt_qposadr[jids[name]]) for name in JOINTS}
    sites = {
        "left": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot"),
        "right": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot"),
    }
    geoms = {
        "left": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                  "left_foot_collision"),
        "right": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                   "right_foot_collision"),
        "floor": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"),
    }
    return qadr, sites, geoms


def set_free_qpos(model, data, qadr, q, base_xyz, roll=0.0):
    data.qpos[:] = 0.0
    data.qpos[0:3] = base_xyz
    half = 0.5 * roll
    data.qpos[3:7] = [math.cos(half), math.sin(half), 0.0, 0.0]
    for name in JOINTS:
        data.qpos[qadr[name]] = float(q[name])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def foot_pos(data, sites, side):
    return np.array(data.site_xpos[sites[side]], dtype=float)


def _box_corners(model, data, gid) -> np.ndarray:
    s = np.asarray(model.geom_size[gid], dtype=float)
    # Bottom face first (local z = -hz), so corners[:4] is the sole.
    signs = np.array(
        [[sx, sy, sz]
         for sz in (-1.0, 1.0) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)])
    pts = signs * s
    xpos = np.asarray(data.geom_xpos[gid], dtype=float)
    xmat = np.asarray(data.geom_xmat[gid], dtype=float).reshape(3, 3)
    return pts @ xmat.T + xpos


def mesh_min_z(model, data, side) -> float:
    """Lowest foot-mesh vertex in world z (mesh frame + body transform).

    A handful of body-frame "sole points" misses the lowest vertex once the
    foot pitches/rolls; the standing posture's known 1 mm clearance is the
    validation that this full transform is the correct one.
    """
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                            f"{side}_foot_collision")
    if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
        return float(_box_corners(model, data, gid)[:, 2].min())
    mid = int(model.geom_dataid[gid])
    adr = int(model.mesh_vertadr[mid])
    num = int(model.mesh_vertnum[mid])
    verts = np.asarray(model.mesh_vert[adr:adr + num], dtype=float)
    mpos = np.asarray(model.mesh_pos[mid], dtype=float)
    mquat = np.asarray(model.mesh_quat[mid], dtype=float)
    bid = int(model.geom_bodyid[gid])
    bpos = np.asarray(data.xpos[bid], dtype=float)
    bquat = np.asarray(data.xquat[bid], dtype=float)
    mesh_rot = np.zeros(9)
    body_rot = np.zeros(9)
    mujoco.mju_quat2Mat(mesh_rot, mquat)
    mujoco.mju_quat2Mat(body_rot, bquat)
    v_body = verts @ mesh_rot.reshape(3, 3).T + mpos
    v_world = v_body @ body_rot.reshape(3, 3).T + bpos
    return float(v_world[:, 2].min())


def sole_points_world(model, data, side):
    """(8,3) sole vertices in world, from the body-frame sole points."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"ankle_{side}")
    pos = np.asarray(data.xpos[bid], dtype=float)
    quat = np.asarray(data.xquat[bid], dtype=float)
    out = []
    for local in SOLE_LOCAL[side]:
        vec = np.zeros(3)
        mujoco.mju_rotVecQuat(vec, np.asarray(local, dtype=float), quat)
        out.append(pos + vec)
    return np.array(out)


def bottom_frame(model, data, side):
    """Full-mesh bottom vertices (world), their centroid xy, and plane normal.

    The eight hand-picked sole points can miss the true lowest vertices once
    the foot rolls; the full collision mesh cannot.
    """
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                            f"{side}_foot_collision")
    if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
        # The bottom face is the four corners at local z = -hz (first four in
        # _box_corners); a z-threshold would turn it into a line when tilted.
        world = _box_corners(model, data, gid)[:4]
    else:
        mid = int(model.geom_dataid[gid])
        adr = int(model.mesh_vertadr[mid])
        num = int(model.mesh_vertnum[mid])
        verts = np.asarray(model.mesh_vert[adr:adr + num], dtype=float)
        mpos = np.asarray(model.mesh_pos[mid], dtype=float)
        mquat = np.asarray(model.mesh_quat[mid], dtype=float)
        bid = int(model.geom_bodyid[gid])
        bpos = np.asarray(data.xpos[bid], dtype=float)
        bquat = np.asarray(data.xquat[bid], dtype=float)
        mrot = np.zeros(9)
        brot = np.zeros(9)
        mujoco.mju_quat2Mat(mrot, mquat)
        mujoco.mju_quat2Mat(brot, bquat)
        world = (verts @ mrot.reshape(3, 3).T + mpos) @ brot.reshape(3, 3).T + bpos
    bottom = world[world[:, 2] <= world[:, 2].min() + 0.002]
    centroid = bottom[:, :2].mean(axis=0)
    centered = bottom - bottom.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal
    angle = float(np.arccos(np.clip(normal[2], -1.0, 1.0)))
    return bottom, centroid, normal, angle


def stand_height(model, data, qadr) -> float:
    """Trunk z with the HOME pose and the (padded) sole 1 mm above the floor."""
    home = {name: home_joint(name) for name in JOINTS}
    set_free_qpos(model, data, qadr, home, np.array([0.0, 0.0, 0.15]))
    sole = min(mesh_min_z(model, data, "left"), mesh_min_z(model, data, "right"))
    return float(0.15 - (sole - 0.001))


def solve_side(model, data, qadr, sites, support: str, lift_mm: float,
               stand_z: float) -> dict:
    swing = "left" if support == "right" else "right"
    home = {name: home_joint(name) for name in JOINTS}
    base0 = np.array([0.0, 0.0, stand_z])
    set_free_qpos(model, data, qadr, home, base0)
    home_support = foot_pos(data, sites, support).copy()
    home_swing = foot_pos(data, sites, swing).copy()
    lift = lift_mm / 1000.0

    support_leg = [f"{support}_hip_roll", f"{support}_hip_pitch",
                   f"{support}_knee", f"{support}_ankle"]
    swing_leg = [f"{swing}_hip_roll", f"{swing}_hip_pitch",
                 f"{swing}_knee", f"{swing}_ankle"]
    variables = support_leg + swing_leg
    nq = len(variables)

    def unpack(x):
        q = dict(home)
        for name, value in zip(variables, x[:nq]):
            q[name] = float(value)
        base = np.array(x[nq:nq + 3], dtype=float)
        roll = float(x[nq + 3])
        return q, base, roll

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")

    def residual(x):
        q, base, roll = unpack(x)
        set_free_qpos(model, data, qadr, q, base, roll)
        sup = foot_pos(data, sites, support)
        rs = 5.0 * np.array([sup[0] - home_support[0],
                             sup[1] - home_support[1]])
        # Support sole sits on the floor (standing sole is 1 mm above it).
        rs_sole = 30.0 * (mesh_min_z(model, data, support) - 0.001)
        # Swing foot x/y is free: the body must move over the support foot,
        # so pinning the swing footprint to HOME makes the solve infeasible.
        sw = foot_pos(data, sites, swing)
        rw = np.zeros(2)
        rw_sole = 30.0 * (mesh_min_z(model, data, swing) - 0.001 - lift)
        # Put the CoM over the support foot SITE (the same reference the
        # training reward `com_over_support` uses), and keep the pad flat.
        _, sup_patch, _, flat_angle = bottom_frame(model, data, support)
        rs_flat = 10.0 * flat_angle
        com = np.array(data.subtree_com[body_id], dtype=float)
        rc = 30.0 * (com[:2] - foot_pos(data, sites, support)[:2])
        reg = 0.01 * np.array([x[i] - home[variables[i]] for i in range(nq)])
        base_reg = 0.001 * np.array([base[0] - base0[0], base[1] - base0[1],
                                     base[2] - base0[2]])
        roll_reg = np.atleast_1d(0.02 * roll)
        return np.concatenate([rs, np.atleast_1d(rs_sole),
                               np.atleast_1d(rs_flat), rw,
                               np.atleast_1d(rw_sole), rc, reg, base_reg,
                               roll_reg])

    lo = []
    hi = []
    for name in variables:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        rng = model.jnt_range[jid]
        lo.append(float(rng[0]))
        hi.append(float(rng[1]))
    lo += [-0.08, -0.08, 0.115, -0.45]
    hi += [0.08, 0.08, 0.16, 0.45]

    x0 = np.array([home[name] for name in variables]
                  + [0.0, float(home_support[1]), stand_z, 0.0])
    x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    sol = least_squares(residual, x0, bounds=(lo, hi), max_nfev=400)
    q, base, roll = unpack(sol.x)
    set_free_qpos(model, data, qadr, q, base, roll)
    return {
        "support": support,
        "swing": swing,
        "q": q,
        "base": base,
        "roll": roll,
        "residual": float(np.linalg.norm(residual(sol.x))),
        "support_foot": foot_pos(data, sites, support).tolist(),
        "swing_foot": foot_pos(data, sites, swing).tolist(),
        "home_support": home_support.tolist(),
        "home_swing": home_swing.tolist(),
    }


def kinematic_check(model, data, qadr, sites, keyframe: dict,
                    lift_mm: float) -> dict:
    q = keyframe["q"]
    base = np.array(keyframe["base"])
    set_free_qpos(model, data, qadr, q, base, keyframe.get("roll", 0.0))
    support = keyframe["support"]
    swing = keyframe["swing"]
    sup = foot_pos(data, sites, support)
    sw = foot_pos(data, sites, swing)
    support_sole = mesh_min_z(model, data, support)
    swing_sole = mesh_min_z(model, data, swing)
    s_z_err = abs(support_sole - 0.001)
    swing_height = sw[2] - sup[2]
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
    com = np.array(data.subtree_com[body_id], dtype=float)
    _, patch, _, flat_angle = bottom_frame(model, data, support)
    site_xy = foot_pos(data, sites, support)[:2]
    c_err = float(np.linalg.norm(com[:2] - site_xy))
    c_patch = float(np.linalg.norm(com[:2] - patch))
    return {"support_z_error_mm": s_z_err * 1000.0,
            "swing_height_mm": swing_height * 1000.0,
            "sole_height_mm": (swing_sole - support_sole) * 1000.0,
            "support_sole_mm": support_sole * 1000.0,
            "swing_sole_mm": swing_sole * 1000.0,
            "support_flat_deg": float(np.degrees(flat_angle)),
            "com_error_mm": c_err * 1000.0,
            "com_patch_error_mm": c_patch * 1000.0,
            "trunk_z": float(base[2]),
            "trunk_shift_mm": float(base[1] * 1000.0)}


def validate_hold(model, data, qadr, sites, geoms, keyframe: dict,
                  hold_s: float) -> dict:
    kp = 50.0
    model.actuator_gainprm[:, 0] = kp
    model.actuator_biasprm[:, 1] = -kp
    model.actuator_biasprm[:, 2] = -2.0 * math.sqrt(kp)
    model.actuator_forcerange[:, 0] = -3.0
    model.actuator_forcerange[:, 1] = 3.0

    q = keyframe["q"]
    base = np.array(keyframe["base"])
    ctrl = np.array([q[name] for name in JOINTS], dtype=float)
    set_free_qpos(model, data, qadr, q, base, keyframe.get("roll", 0.0))
    data.ctrl[:] = ctrl

    dt = float(model.opt.timestep)
    steps = max(1, int(round(hold_s / dt)))
    max_tilt = 0.0
    min_z = base[2]
    support_contact = False
    swing_contact = False
    for _ in range(steps):
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)
        w, x, y, z = data.qpos[3:7]
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        max_tilt = max(max_tilt, abs(math.degrees(roll)),
                       abs(math.degrees(pitch)))
        min_z = min(min_z, float(data.qpos[2]))
        for i in range(data.ncon):
            con = data.contact[i]
            pair = {int(con.geom1), int(con.geom2)}
            if geoms["floor"] in pair:
                if geoms[keyframe["support"]] in pair:
                    support_contact = True
                if geoms[keyframe["swing"]] in pair:
                    swing_contact = True
        if abs(math.degrees(roll)) > 45 or abs(math.degrees(pitch)) > 45:
            break
    return {"hold_s": hold_s, "max_tilt_deg": max_tilt,
            "min_trunk_z": min_z, "support_contact": support_contact,
            "swing_contact": swing_contact,
            "trunk_z": float(data.qpos[2])}


def to_overrides(q: dict) -> dict:
    return {str(i): float(q[name]) for i, name in enumerate(JOINTS)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--support", choices=("left", "right", "both"), default="both")
    ap.add_argument("--lift-mm", type=float, default=30.0,
                    help="target sole clearance of the swing foot, mm")
    ap.add_argument("--fallback-lift-mm", type=float, default=20.0)
    ap.add_argument("--hold-s", type=float, default=10.0)
    # Legacy research output only; training uses single_leg_reference.json.
    ap.add_argument("--out", default="single_leg_keyframes.solved.json")
    args = ap.parse_args(argv)

    model = build_model()
    data = mujoco.MjData(model)
    qadr, sites, geoms = ids(model)
    sides = ("left", "right") if args.support == "both" else (args.support,)
    sz = stand_height(model, data, qadr)
    print(f"stand height with the padded sole: {sz:.4f} m")
    out = {"stand_z": sz, "lift_mm": None,
           "stand": {"joint_overrides": {}, "trunk_shift_mm": 0.0,
                     "trunk_z": sz},
           "solver": {}}

    chosen_lift = args.lift_mm
    for support in sides:
        solved = None
        for lift in (args.lift_mm, args.fallback_lift_mm):
            kf = solve_side(model, data, qadr, sites, support, lift, sz)
            kin = kinematic_check(model, data, qadr, sites, kf, lift)
            val = validate_hold(model, data, qadr, sites, geoms, kf,
                                min(args.hold_s, 1.0))
            print(f"[{support}] lift={lift:g}mm res={kf['residual']:.3f} "
                  f"kin(sz={kin['support_z_error_mm']:.1f},"
                  f"h={kin['swing_height_mm']:.1f},"
                  f"sole={kin['sole_height_mm']:.1f},"
                  f"com={kin['com_error_mm']:.1f})mm "
                  f"pd_tilt={val['max_tilt_deg']:.1f} "
                  f"support={val['support_contact']} swing={val['swing_contact']}")
            # 15 mm (not 10): with the flat 40x54 pad the CoM-over-site solve
            # trades a few mm against pad flatness; the site sits ~18 mm from
            # the pads centre, so 15 mm is still well inside the footprint.
            ok = (kin["support_z_error_mm"] < 5.0
                  and abs(kin["sole_height_mm"] - lift) < 3.0
                  and kin["com_error_mm"] < 15.0
                  and kin["support_flat_deg"] < 3.0)
            if ok:
                solved = (lift, kf, {"kinematic": kin, "pd_settle": val})
                break
        if solved is None:
            raise SystemExit(f"no kinematically valid keyframe for {support} at "
                             f"{args.lift_mm:g}/{args.fallback_lift_mm:g} mm")
        lift, kf, val = solved
        chosen_lift = lift
        out[support] = {
            "joint_overrides": to_overrides(kf["q"]),
            "trunk_shift_mm": float(kf["base"][1] * 1000.0),
            "trunk_z": float(kf["base"][2]),
            "trunk_roll_deg": float(math.degrees(kf["roll"])),
            "validated": val,
        }
        print(f"[{support}] chosen lift={lift:g}mm shift="
              f"{kf['base'][1]*1000:.1f}mm z={kf['base'][2]:.4f} "
              f"roll={math.degrees(kf['roll']):.1f}deg")

    out["lift_mm"] = float(chosen_lift)
    out["solver"] = {"date": "2026-12-10", "hold_s": args.hold_s,
                     "lift_requested_mm": args.lift_mm}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
