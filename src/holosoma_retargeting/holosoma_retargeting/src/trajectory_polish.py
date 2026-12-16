"""Whole-clip polish of a retargeted robot motion: acceleration and jerk costs with the clip's contacts held.

The per-frame solve is greedy, so its root and joints chatter from frame to frame; a plain low-pass then sinks the
hands into the box and the links into each other. This pass solves every frame at once (a sparse QP, re-linearized a
few times) for the motion closest to the solve's output whose root, centre of mass and joints accelerate and jerk
least, while stance feet stay planted, held palms stay put on the box, and links, floor and box keep apart.

    python -m holosoma_retargeting.src.trajectory_polish clip_original.npz out.npz --xml t2_31dof.xml \
        --box-size 0.335 0.338 0.360 --scale 0.86
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import clarabel
import mujoco
import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class PolishCfg:
    """Scales (one standard deviation each) of the polish costs, in SI units; a cost is (value / scale)^2 per frame."""

    track_pos: float = 0.03
    """Root position change from the input (m)."""
    track_rot: float = 0.08
    """Root orientation change (rad)."""
    track_joint: float = 0.15
    """Joint change (rad)."""
    acc_pos: float = 1.5
    """Root linear acceleration (m/s^2)."""
    acc_rot: float = 8.0
    """Root angular acceleration (rad/s^2)."""
    acc_joint: float = 25.0
    """Joint acceleration (rad/s^2)."""
    acc_com: float = 1.0
    """Centre-of-mass acceleration (m/s^2)."""
    jerk_pos: float = 40.0
    """Root linear jerk (m/s^3)."""
    jerk_joint: float = 800.0
    """Joint jerk (rad/s^3)."""
    stance_pos: float = 0.003
    """A stance foot's drift from its planted pose (m)."""
    stance_rot: float = 0.02
    """A stance foot's turn from its planted attitude (rad)."""
    palm_box: float = 0.004
    """A held palm's drift on the box from its spot (m)."""
    contact_gap: float = 0.012
    """A foot within this height of the floor is planted, a palm within this distance of the box holds it (m)."""
    min_window: int = 4
    """Shortest stance or hold (frames) given a fixed spot; shorter ones are passing touches."""
    self_tol: float = 0.004
    """Clearance kept between the robot's own links (m)."""
    box_pen: float = 0.006
    """Depth a robot shape may sink into the box (m): the soft pads of a squeezing palm."""
    margin: float = 0.03
    """Distance within which a pair of shapes is kept apart in each re-linearization (m)."""
    slack_weight: float = 1e5
    """Price per metre of a clearance the QP cannot keep."""
    iters: int = 6
    """Re-linearizations."""
    step_pos: float = 0.03
    """Largest change of a root coordinate in one re-linearization (m)."""
    step_ang: float = 0.15
    """Largest change of a root rotation or joint coordinate in one re-linearization (rad)."""


class _Scene:
    """The robot MJCF with the floor, a free box, and contacts between robot links (two joints apart or more), the
    robot and the floor, and the robot and the box."""

    def __init__(self, xml: Path, box_half: np.ndarray | None, margin: float):
        spec = mujoco.MjSpec.from_file(str(xml))
        model = spec.compile()
        weld = model.body_weldid
        for b in {int(w) for w in weld[1:]}:
            parent = weld[model.body_parentid[b]]
            grand = weld[model.body_parentid[parent]]
            if parent and grand:
                for one in np.flatnonzero(weld == b):
                    for two in np.flatnonzero(weld == grand):
                        spec.add_exclude(bodyname1=model.body(one).name, bodyname2=model.body(two).name)
        if box_half is not None:
            body = spec.worldbody.add_body(name="polish_box", mocap=True)
            body.add_geom(name="polish_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=box_half, contype=1, conaffinity=1)
        m = spec.compile()
        self.ground = m.geom("ground").id
        self.box_geom = m.geom("polish_box").id if box_half is not None else -1
        self.box_mocap = int(m.body_mocapid[m.body("polish_box").id]) if box_half is not None else -1
        on = (m.geom_contype > 0) & ((m.geom_bodyid > 0) | (np.arange(m.ngeom) == self.ground))
        if box_half is not None:
            on[self.box_geom] = True
        m.geom_contype[:] = on
        m.geom_conaffinity[:] = on
        m.geom_margin[:] = np.where(on, margin, 0.0)
        m.geom_gap[:] = 0.0
        m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.model, self.data = m, mujoco.MjData(m)
        self.nq, self.nv = m.nq, m.nv
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        assert free == [0], "the robot's floating base must be the model's first joint"
        self.lower = m.jnt_range[1:, 0].copy()
        self.upper = m.jnt_range[1:, 1].copy()
        self.limited = m.jnt_limited[1:].astype(bool)
        feet = [b for b in ("left_ankle_roll_link", "right_ankle_roll_link") if mujoco.mj_name2id(m, 1, b) >= 0]
        self.feet = [m.body(b).id for b in feet]
        self.palms = [m.body(f"{s}_palm_link").id for s in ("left", "right")]
        self.palm_family = [{p, int(m.body_parentid[p])} for p in self.palms]
        self.root_body = 1

    def forward(self, q: np.ndarray, box: np.ndarray | None) -> None:
        d = self.data
        d.qpos[:] = q
        if box is not None and self.box_mocap >= 0:
            d.mocap_pos[self.box_mocap] = box[:3]
            d.mocap_quat[self.box_mocap] = box[3:7]
        mujoco.mj_forward(self.model, d)

    def jac(self, body: int, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        jp, jr = np.zeros((3, self.nv)), np.zeros((3, self.nv))
        mujoco.mj_jac(self.model, self.data, jp, jr, point, body)
        return jp, jr


def _diff(n: int, order: int) -> sp.csr_matrix:
    """Finite-difference operator ((n - order) x n) of the given order, unscaled."""
    coef = {1: [-1, 1], 2: [1, -2, 1], 3: [-1, 3, -3, 1]}[order]
    rows = n - order
    return sp.diags([float(v) for v in coef], list(range(order + 1)), shape=(rows, n), format="csr")


def _windows(flag: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Runs [start, end) of True at least ``min_len`` long."""
    out, start = [], None
    for t, f in enumerate(np.r_[flag, False]):
        if f and start is None:
            start = t
        elif not f and start is not None:
            if t - start >= min_len:
                out.append((start, t))
            start = None
    return out


def _velocities(scene: _Scene, q: np.ndarray, fps: float) -> np.ndarray:
    """Per-step tangent differences (T-1, nv) scaled to velocities."""
    v = np.zeros((len(q) - 1, scene.nv))
    for t in range(len(q) - 1):
        mujoco.mj_differentiatePos(scene.model, v[t], 1.0 / fps, q[t], q[t + 1])
    return v


def _solve(p: sp.csc_matrix, c: np.ndarray, a: sp.csr_matrix, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, str]:
    """Minimizer of 0.5 x'Px + c'x subject to lo <= Ax <= hi (infinite bounds dropped), and the solver status."""
    up, dn = np.isfinite(hi), np.isfinite(lo)
    a_cone = sp.vstack([a[up], -a[dn]], format="csc")
    b = np.r_[hi[up], -lo[dn]]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solver = clarabel.DefaultSolver(
        sp.triu(p, format="csc"), c, a_cone, b, [clarabel.NonnegativeConeT(len(b))], settings
    )
    sol = solver.solve()
    return np.asarray(sol.x), str(sol.status)


def polish(
    qpos: np.ndarray, fps: float, xml: Path, box: np.ndarray | None, box_half: np.ndarray | None, cfg: PolishCfg
) -> tuple[np.ndarray, dict]:
    """The polished robot motion.

    Args:
        qpos: (T, 7 + joints) robot motion, base quaternion wxyz.
        fps: frame rate.
        xml: The robot's MJCF (collision shapes are the geoms with a nonzero contype, the floor geom ``ground``).
        box: (T, 7) box pose (position, wxyz) or None; held palms keep their spots in its frame.
        box_half: Box half extents (m), with ``box``.
        cfg: Cost scales.

    Returns:
        The motion (same shape) and a summary of what the pass held and changed.
    """
    scene = _Scene(xml, box_half if box is not None else None, cfg.margin)
    m, d = scene.model, scene.data
    n, nv, nj = len(qpos), scene.nv, scene.nv - 6
    q0 = np.asarray(qpos, float).copy()
    bx = np.zeros((n, 7)) if box is None else np.asarray(box, float)

    # contact windows from the input: planted feet and holding palms
    foot_low = np.zeros((n, len(scene.feet)), bool)
    palm_on = np.zeros((n, 2), bool)
    for t in range(n):
        scene.forward(q0[t], None if box is None else box[t])
        for c in d.contact[: d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if c.dist > cfg.contact_gap:
                continue
            if scene.ground in (c.geom1, c.geom2):
                other = b2 if c.geom1 == scene.ground else b1
                for k, f in enumerate(scene.feet):
                    if other == f:
                        foot_low[t, k] = True
            if scene.box_geom >= 0 and scene.box_geom in (c.geom1, c.geom2):
                other = b2 if c.geom1 == scene.box_geom else b1
                for s in range(2):
                    if other in scene.palm_family[s]:
                        palm_on[t, s] = True
    stance = [_windows(foot_low[:, k], cfg.min_window) for k in range(len(scene.feet))]
    holds = [_windows(palm_on[:, s], cfg.min_window) for s in range(2)] if box is not None else [[], []]

    # fixed targets: each stance foot's mean planted pose, each held palm's mean spot in the box frame
    foot_tgt = []
    for k, f in enumerate(scene.feet):
        for a, b in stance[k]:
            pos, rots = [], []
            for t in range(a, b):
                scene.forward(q0[t], None)
                pos.append(d.xpos[f].copy())
                rots.append(d.xquat[f][[1, 2, 3, 0]].copy())
            foot_tgt.append((f, a, b, np.mean(pos, 0), Rotation.from_quat(rots).mean()))
    palm_tgt = []
    for s in range(2):
        for a, b in holds[s]:
            spots = []
            for t in range(a, b):
                scene.forward(q0[t], bx[t])
                rot = Rotation.from_quat(bx[t, [4, 5, 6, 3]])
                spots.append(rot.inv().apply(d.xpos[scene.palms[s]] - bx[t, :3]))
            palm_tgt.append((scene.palms[s], a, b, np.mean(spots, 0)))

    # constant quadratic: tracking, accelerations and jerks of the tangent offsets x (T x nv) about the input
    s_track = np.r_[np.full(3, cfg.track_pos), np.full(3, cfg.track_rot), np.full(nj, cfg.track_joint)]
    s_acc = np.r_[np.full(3, cfg.acc_pos), np.full(3, cfg.acc_rot), np.full(nj, cfg.acc_joint)]
    s_jerk = np.r_[np.full(3, cfg.jerk_pos), np.full(3, np.inf), np.full(nj, cfg.jerk_joint)]
    eye = sp.identity(nv, format="csr")
    d2 = sp.kron(_diff(n, 2), eye, format="csr") * fps**2
    d3 = sp.kron(_diff(n, 3), eye, format="csr") * fps**3
    w_acc = sp.diags(np.tile(1.0 / s_acc**2, n - 2))
    w_jerk = sp.diags(np.tile(1.0 / s_jerk**2, n - 3))

    q = q0.copy()
    report: dict[str, object] = {
        "stance_windows": sum(len(s) for s in stance),
        "hold_windows": sum(len(h) for h in holds),
    }
    for it in range(cfg.iters):
        # offsets from the input so far, and the current accelerations/jerks
        off = np.zeros((n, nv))
        for t in range(n):
            mujoco.mj_differentiatePos(m, off[t], 1.0, q0[t], q[t])
        v = _velocities(scene, q, fps)
        acc = np.diff(v, axis=0) * fps
        jerk = np.diff(acc, axis=0) * fps
        # P x + q^T x over the step dx (T*nv): tracking (off + dx), acc (acc + D2 dx), jerk (jerk + D3 dx)
        w_tr = np.tile(1.0 / s_track**2, n)
        p_mat = sp.diags(w_tr) + d2.T @ w_acc @ d2 + d3.T @ w_jerk @ d3
        lin = w_tr * off.ravel() + d2.T @ (w_acc @ acc.ravel()) + d3.T @ (w_jerk @ jerk.ravel())

        # centre of mass acceleration: com_t + Jcom_t dx_t
        com = np.zeros((n, 3))
        jcom = []
        for t in range(n):
            scene.forward(q[t], None if box is None else box[t])
            com[t] = d.subtree_com[scene.root_body]
            j = np.zeros((3, nv))
            mujoco.mj_jacSubtreeCom(m, d, j, scene.root_body)
            jcom.append(sp.csr_matrix(j))
        jc = sp.block_diag(jcom, format="csr")
        dd = sp.kron(_diff(n, 2), sp.identity(3), format="csr") * fps**2
        a_com = dd @ com.ravel()
        a_op = dd @ jc
        w_com = 1.0 / cfg.acc_com**2
        p_mat = p_mat + w_com * (a_op.T @ a_op)
        lin = lin + w_com * (a_op.T @ a_com)

        # soft pose terms: stance feet and held palms, residual r + J dx
        rows_j, rows_r, rows_w = [], [], []
        for f, a, b, pos, rot in foot_tgt:
            for t in range(a, b):
                scene.forward(q[t], None)
                jp, jr = scene.jac(f, d.xpos[f])
                err_r = (Rotation.from_quat(d.xquat[f][[1, 2, 3, 0]]) * rot.inv()).as_rotvec()
                rows_j += [(t, jp), (t, jr)]
                rows_r += [d.xpos[f] - pos, err_r]
                rows_w += [np.full(3, 1 / cfg.stance_pos**2), np.full(3, 1 / cfg.stance_rot**2)]
        for p, a, b, spot in palm_tgt:
            for t in range(a, b):
                scene.forward(q[t], bx[t])
                rot = Rotation.from_quat(bx[t, [4, 5, 6, 3]])
                jp, _ = scene.jac(p, d.xpos[p])
                rows_j.append((t, rot.inv().as_matrix() @ jp))
                rows_r.append(rot.inv().apply(d.xpos[p] - bx[t, :3]) - spot)
                rows_w.append(np.full(3, 1 / cfg.palm_box**2))
        if rows_j:
            blocks = [
                sp.csr_matrix((j, (np.repeat(np.arange(3), nv), np.tile(t * nv + np.arange(nv), 3))), shape=(3, n * nv))
                for t, j in ((t, jj.ravel()) for t, jj in rows_j)
            ]
            jm = sp.vstack(blocks, format="csr")
            r = np.concatenate(rows_r)
            w = sp.diags(np.concatenate(rows_w))
            p_mat = p_mat + jm.T @ w @ jm
            lin = lin + jm.T @ (w @ r)

        # clearances: dist + n^T (J2 - J1) dx >= floor - slack, per pair within the margin
        a_rows, lo_c = [], []
        n_self = n_floor = n_box = 0
        for t in range(n):
            scene.forward(q[t], None if box is None else box[t])
            for c in d.contact[: d.ncon]:
                g1, g2 = int(c.geom1), int(c.geom2)
                b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                normal = c.frame[:3]
                if scene.box_geom in (g1, g2):
                    if scene.ground in (g1, g2):
                        continue
                    need = -cfg.box_pen
                    n_box += 1
                elif scene.ground in (g1, g2):
                    need = 0.0
                    n_floor += 1
                else:
                    need = cfg.self_tol
                    n_self += 1
                jrow = np.zeros(nv)
                if b2 > 0 and g2 != scene.box_geom:
                    jrow += normal @ scene.jac(b2, c.pos)[0]
                if b1 > 0 and g1 != scene.box_geom:
                    jrow -= normal @ scene.jac(b1, c.pos)[0]
                if not jrow.any():
                    continue
                a_rows.append((t, jrow))
                lo_c.append(min(need - c.dist, 0.02))
        nc = len(a_rows)
        nx = n * nv
        # variables: dx (nx), slacks (nc)
        p_full = sp.block_diag([p_mat, sp.csr_matrix((nc, nc))], format="csc")
        q_full = np.r_[lin, np.full(nc, cfg.slack_weight)]
        cons, lo, hi = [], [], []
        if nc:
            data = np.concatenate([r for _, r in a_rows])
            ri = np.repeat(np.arange(nc), nv)
            ci = np.concatenate([t * nv + np.arange(nv) for t, _ in a_rows])
            a_c = sp.csr_matrix((data, (ri, ci)), shape=(nc, nx))
            cons.append(sp.hstack([a_c, sp.identity(nc)], format="csr"))
            lo.append(np.asarray(lo_c))
            hi.append(np.full(nc, np.inf))
            cons.append(sp.hstack([sp.csr_matrix((nc, nx)), sp.identity(nc)], format="csr"))
            lo.append(np.zeros(nc))
            hi.append(np.full(nc, np.inf))
        # joint limits on q + dx, and a trust region on dx
        lim = np.flatnonzero(scene.limited)
        sel_rows = [t * nv + 6 + j for t in range(n) for j in lim]
        sel = sp.csr_matrix((np.ones(len(sel_rows)), (np.arange(len(sel_rows)), sel_rows)), shape=(len(sel_rows), nx))
        cons.append(sp.hstack([sel, sp.csr_matrix((len(sel_rows), nc))], format="csr"))
        qj = q[:, 7:][:, lim]
        lo.append(np.minimum(scene.lower[lim] - qj, 0.0).ravel())
        hi.append((np.maximum(scene.upper[lim] - qj, 0.0)).ravel())
        step = np.tile(np.r_[np.full(3, cfg.step_pos), np.full(nv - 3, cfg.step_ang)], n)
        cons.append(sp.hstack([sp.identity(nx), sp.csr_matrix((nx, nc))], format="csr"))
        lo.append(-step)
        hi.append(step)
        x, status = _solve(p_full, q_full, sp.vstack(cons, format="csr"), np.concatenate(lo), np.concatenate(hi))
        dx = x[:nx].reshape(n, nv)
        slack = x[nx:] if nc else np.zeros(0)
        for t in range(n):
            qt = q[t].copy()
            mujoco.mj_integratePos(m, qt, dx[t], 1.0)
            q[t] = qt
        report[f"iter{it}"] = {
            "status": status,
            "step_max": float(np.abs(dx).max()),
            "self": n_self,
            "floor": n_floor,
            "box": n_box,
            "slack_max_mm": float(1e3 * slack.max(initial=0.0)),
        }
    v0, v1 = _velocities(scene, q0, fps), _velocities(scene, q, fps)
    a0, a1 = np.diff(v0, axis=0) * fps, np.diff(v1, axis=0) * fps
    report["root_acc_p95"] = [float(np.percentile(np.linalg.norm(a[:, :3], axis=1), 95)) for a in (a0, a1)]
    off = np.zeros((n, nv))
    for t in range(n):
        mujoco.mj_differentiatePos(m, off[t], 1.0, q0[t], q[t])
    report["root_shift_max_m"] = float(np.linalg.norm(off[:, :3], axis=1).max())
    report["joint_shift_max_rad"] = float(np.abs(off[:, 6:]).max())
    return q, report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("clip", type=Path, help="holosoma npz: qpos (T, 7 + joints [+ 7 box]), fps")
    p.add_argument("out", type=Path)
    p.add_argument("--xml", type=Path, required=True, help="robot MJCF without the box")
    p.add_argument("--box-size", nargs=3, type=float, default=None, help="unscaled full box size (m); none: no box")
    p.add_argument("--scale", type=float, default=1.0, help="the clip's box scale")
    p.add_argument("--cfg", type=str, default="{}", help="json overrides of PolishCfg")
    a = p.parse_args()
    cfg = PolishCfg(**json.loads(a.cfg))
    data = dict(np.load(a.clip, allow_pickle=False))
    qpos = np.asarray(data["qpos"], float)
    model = mujoco.MjModel.from_xml_path(str(a.xml))
    nr = model.nq
    box = qpos[:, nr : nr + 7] if a.box_size is not None and qpos.shape[1] >= nr + 7 else None
    half = 0.5 * np.asarray(a.box_size) * a.scale if box is not None else None
    robot, report = polish(qpos[:, :nr], float(data["fps"]), a.xml, box, half, cfg)
    data["qpos"] = np.concatenate([robot, qpos[:, nr:]], axis=1)
    data["polish"] = json.dumps({"cfg": asdict(cfg), "report": report})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **data)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
