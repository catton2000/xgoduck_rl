"""Support-relative capture point for single-leg balance.

From Zhou et al., *Proprioceptive Capture Points for Humanoid Single-Leg Balance*
(arXiv 2608.00500). The quantity that decides whether a single-leg stance can be
held is the capture point xi = c + c_dot / w0, not the CoM position; but c_dot
contains the base linear velocity, which no on-board sensor measures. Taken
RELATIVE TO THE SUPPORT FOOT the base velocity cancels:

    r     = c - s
    r_dot = c_dot - s_dot            (base velocity is common, so it cancels)

and the actor observes the pair expressed in the base frame. Everything comes from
forward kinematics over q, q_dot and the mass table, plus the gyro.

The paper reports that adding this state lifts the clean-stance rate by ~41 points
and that without it policies only *recover* balance (hopping / re-planting) instead
of preventing the loss - which is exactly what this duck's policies do.
"""
from __future__ import annotations

import math

import torch

GRAVITY = 9.81
# support sole half-extents (m): measured from the foot meshes at stand
SOLE_HALF_X = 0.024
SOLE_HALF_Y = 0.018


def _support_sites(asset):
    # find_sites() is model-ordered by default (mjlab Entity.find_sites ->
    # resolve_matching_names(preserve_order=False)); pin the query order so
    # index 0 is always left_foot and 1 is right_foot.
    ids, _ = asset.find_sites(["left_foot", "right_foot"], preserve_order=True)
    return list(ids)


def rotation_matrix(quat):
    """(N, 3, 3) body-to-world matrices from wxyz quaternions.

    Public so the reward path can rotate the base-frame pair back to the world
    frame before the horizontal projection (the paper's margin is defined in
    the world/horizontal plane, not the base frame).
    """
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return torch.stack([
        torch.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)], -1),
        torch.stack([2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)], -1),
        torch.stack([2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)], -1),
    ], dim=1)


def _mass_weights(env, asset, n_links, device=None):
    m = env.sim.mj_model
    masses = m.body_mass
    # body_link_* are indexed by the entity's own body order. The model body
    # table also contains the terrain body (added before the robot) and the
    # world body, so body_mass[1:1+n] is NOT the robot: map explicitly through
    # the same body_ids tensor that indexes body_link_pos_w.
    body_ids = getattr(getattr(asset, "indexing", None), "body_ids", None)
    if body_ids is None:
        raise ValueError("asset.indexing.body_ids is required to align body masses")
    ids = torch.as_tensor(body_ids, dtype=torch.long, device=device)
    all_masses = torch.as_tensor(masses, device=device, dtype=torch.float32)
    w = all_masses[ids]
    if w.numel() != n_links:
        raise ValueError(
            f"body mass table maps {w.numel()} bodies but the link list has "
            f"{n_links}"
        )
    return w / w.sum()


def capture_state(env, asset_cfg=None, support_side=None, command_name="twist"):
    """(r_B, rdot_B): CoM minus support foot, and its base-frame rate. Each (N, 3)."""
    name = getattr(asset_cfg, "name", "robot") if asset_cfg is not None else "robot"
    asset = env.scene[name]
    d = asset.data
    pos, vel = d.body_link_pos_w, d.body_link_lin_vel_w
    w = _mass_weights(env, asset, pos.shape[1], device=pos.device)
    c = (pos * w[None, :, None]).sum(dim=1)
    v = (vel * w[None, :, None]).sum(dim=1)

    sites = _support_sites(asset)
    if support_side is None:
        cmd = env.command_manager.get_command(command_name)
        right = cmd[:, 1] >= 0.5                 # 1 = right support (left leg swings)
        # sites are [left_foot, right_foot]: 0 = left support, 1 = right support.
        idx = torch.where(right, torch.ones_like(cmd[:, 1], dtype=torch.long),
                          torch.zeros_like(cmd[:, 1], dtype=torch.long))
    else:
        idx = torch.full((pos.shape[0],), 0 if support_side == "left" else 1,
                         dtype=torch.long, device=pos.device)
    s = d.site_pos_w[:, sites, :].gather(
        1, idx.view(-1, 1, 1).expand(-1, 1, 3))[:, 0, :]
    sv = d.site_lin_vel_w[:, sites, :].gather(
        1, idx.view(-1, 1, 1).expand(-1, 1, 3))[:, 0, :]

    r_w = c - s
    rd_w = v - sv

    R = rotation_matrix(d.root_link_quat_w)       # (N, 3, 3) body -> world
    r_b = torch.einsum('nji,nj->ni', R, r_w)      # R^T r
    rd_b = torch.einsum('nji,nj->ni', R, rd_w)
    return r_b, rd_b


def omega0(height):
    """Pendulum rate, with the paper's 0.25 m floor on the height."""
    return math.sqrt(GRAVITY / max(float(height), 0.25))


def support_margin(r, rd, w0, half_x=SOLE_HALF_X, half_y=SOLE_HALF_Y):
    """Signed margin to an axis-aligned support rectangle (positive inside).

    `half_x`/`half_y` may be floats or per-env tensors. The single-leg task
    uses the 24x18 mm sole in single support and the bounding rectangle of
    both soles in double support (the paper's support polygon there).
    """
    xi = r + rd / w0                              # support-relative capture point
    mx = half_x - xi[:, 0].abs()
    my = half_y - xi[:, 1].abs()
    return torch.minimum(mx, my)


def margin(r_b, rd_b, w0):
    """Signed margin of the capture point to the support sole (positive inside)."""
    return support_margin(r_b, rd_b, w0)
