"""6-DOF DH kinematics, damped least-squares IK, minimum-jerk trajectories and torque telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.81


@dataclass(frozen=True)
class ArmModel:
    """Standard Denavit-Hartenberg parameters of a serial 6R arm (metres, radians)."""

    name: str
    a: tuple[float, ...]
    alpha: tuple[float, ...]
    d: tuple[float, ...]
    limits: tuple[tuple[float, float], ...]
    link_mass: tuple[float, ...]
    base_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_yaw: float = 0.0

    @property
    def dof(self) -> int:
        return len(self.a)

    @property
    def reach(self) -> float:
        return float(sum(abs(x) for x in self.a) + abs(self.d[3]) + abs(self.d[5]))

    def with_base(self, offset: tuple[float, float, float], yaw: float, name: str | None = None) -> ArmModel:
        return ArmModel(
            name or self.name, self.a, self.alpha, self.d, self.limits, self.link_mass, offset, yaw
        )


_LIM = (
    (-np.pi, np.pi),
    (-2.1, 2.1),
    (-2.6, 2.6),
    (-np.pi, np.pi),
    (-2.2, 2.2),
    (-2 * np.pi, 2 * np.pi),
)

INDUSTRIAL = ArmModel(
    name="industrial-6R",
    a=(0.0, 0.43, 0.39, 0.0, 0.0, 0.0),
    alpha=(np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0),
    d=(0.36, 0.0, 0.0, 0.07, 0.0, 0.11),
    limits=_LIM,
    link_mass=(14.0, 12.0, 6.0, 3.5, 3.0, 1.2),
)

HUMANOID = ArmModel(
    name="humanoid-arm",
    a=(0.0, 0.30, 0.27, 0.0, 0.0, 0.0),
    alpha=(np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0),
    d=(0.42, 0.0, 0.0, 0.05, 0.0, 0.10),
    limits=_LIM,
    link_mass=(4.0, 3.2, 2.0, 1.2, 1.0, 0.5),
)


def dh_transform(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _base_transform(model: ArmModel) -> np.ndarray:
    c, s = np.cos(model.base_yaw), np.sin(model.base_yaw)
    t = np.eye(4)
    t[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    t[:3, 3] = model.base_offset
    return t


def fk_frames(model: ArmModel, q: np.ndarray) -> list[np.ndarray]:
    """Return world transforms of the base and every joint frame (len = dof + 1)."""
    frames = [_base_transform(model)]
    t = frames[0]
    for i in range(model.dof):
        t = t @ dh_transform(float(q[i]), model.d[i], model.a[i], model.alpha[i])
        frames.append(t)
    return frames


def fk(model: ArmModel, q: np.ndarray) -> np.ndarray:
    return fk_frames(model, q)[-1]


def link_points(model: ArmModel, q: np.ndarray) -> np.ndarray:
    """Polyline vertices of the physical arm (shoulder column, upper arm, forearm, wrist, tool)."""
    f = fk_frames(model, q)
    p = [fr[:3, 3] for fr in f]
    base = p[0]
    shoulder = base + f[0][:3, 2] * model.d[0]
    return np.array([base, shoulder, p[2], p[3], p[5], p[6]])


def jacobian(model: ArmModel, q: np.ndarray) -> np.ndarray:
    """Geometric 6x6 Jacobian [linear; angular] expressed in world coordinates."""
    f = fk_frames(model, q)
    pe = f[-1][:3, 3]
    j = np.zeros((6, model.dof))
    for i in range(model.dof):
        z = f[i][:3, 2]
        o = f[i][:3, 3]
        j[:3, i] = np.cross(z, pe - o)
        j[3:, i] = z
    return j


def numerical_jacobian(model: ArmModel, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Finite-difference position Jacobian (3x6) for cross-checking the analytic one."""
    j = np.zeros((3, model.dof))
    for i in range(model.dof):
        dq = np.zeros(model.dof)
        dq[i] = eps
        j[:, i] = (fk(model, q + dq)[:3, 3] - fk(model, q - dq)[:3, 3]) / (2 * eps)
    return j


def manipulability(model: ArmModel, q: np.ndarray) -> float:
    jv = jacobian(model, q)[:3]
    return float(np.sqrt(max(np.linalg.det(jv @ jv.T), 0.0)))


def clamp_joints(model: ArmModel, q: np.ndarray) -> np.ndarray:
    lo = np.array([lim[0] for lim in model.limits])
    hi = np.array([lim[1] for lim in model.limits])
    return np.clip(q, lo, hi)


def rotation_error(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
    """World-frame rotation vector with magnitude in [0, pi] radians."""
    delta = r_des @ r_cur.T
    skew = 0.5 * np.array([delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0],
                           delta[1, 0] - delta[0, 1]])
    sine = np.linalg.norm(skew)
    cosine = np.clip((np.trace(delta) - 1.0) / 2, -1.0, 1.0)
    angle = np.arctan2(sine, cosine)
    if sine > 1e-7:
        return skew * (angle / sine)
    if cosine > 0:
        return skew
    # Near pi the skew part vanishes. The symmetric part retains the axis
    # as the eigenvector of eigenvalue one. Pick a repeatable sign at pi.
    axis = np.linalg.eigh(delta + delta.T)[1][:, -1]
    direction = np.dot(axis, skew) if sine > 1e-12 else axis[np.argmax(np.abs(axis))]
    return axis * (angle if direction >= 0 else -angle)


@dataclass
class IKResult:
    q: np.ndarray
    error: float
    iterations: int
    converged: bool
    rotation_error_rad: float | None = None


def ik_dls(
    model: ArmModel,
    target: np.ndarray,
    q0: np.ndarray,
    target_rot: np.ndarray | None = None,
    damping: float = 0.05,
    tol: float = 2e-5,
    max_iter: int = 120,
    rot_weight: float = 0.25,
) -> IKResult:
    """Damped least-squares (Levenberg-Marquardt) IK with joint-limit clamping."""
    q = np.asarray(q0, dtype=float)
    target = np.asarray(target, dtype=float)
    if q.shape != (model.dof,) or target.shape != (3,) or not np.isfinite(q).all() or not np.isfinite(target).all():
        raise ValueError("Expected finite joint angles and an xyz target")
    if not 0 < tol < np.inf or not 0 < damping < np.inf or max_iter < 0:
        raise ValueError("Use positive tolerance and damping and a nonnegative iteration limit")
    if target_rot is not None:
        target_rot = np.asarray(target_rot, dtype=float)
        if (target_rot.shape != (3, 3) or not np.isfinite(target_rot).all()
                or not np.allclose(target_rot.T @ target_rot, np.eye(3), atol=1e-7, rtol=0)
                or np.linalg.det(target_rot) < 0 or not 0 < rot_weight < np.inf):
            raise ValueError("Expected a proper rotation matrix and positive rotational weight")
    q = clamp_joints(model, q)
    err = np.inf
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007
        t = fk(model, q)
        ep = target - t[:3, 3]
        err = float(np.linalg.norm(ep))
        if target_rot is None:
            e = ep
            j = jacobian(model, q)[:3]
        else:
            eo = rotation_error(t[:3, :3], target_rot)
            e = np.concatenate([ep, rot_weight * eo])
            j = jacobian(model, q).copy()
            j[3:] *= rot_weight
            if err < tol and np.linalg.norm(eo) < 1e-3:
                break
        if target_rot is None and err < tol:
            break
        # Adaptive damping grows near singularities (small manipulability).
        w = manipulability(model, q)
        lam = damping * (1.0 + max(0.0, 0.02 - w) / 0.02)
        a = j @ j.T + (lam**2) * np.eye(j.shape[0])
        dq = j.T @ np.linalg.solve(a, e)
        step = np.linalg.norm(dq)
        if step > 0.25:
            dq *= 0.25 / step
        q = clamp_joints(model, q + dq)
    t = fk(model, q)
    err = float(np.linalg.norm(target - t[:3, 3]))
    angular = None if target_rot is None else float(np.linalg.norm(rotation_error(t[:3, :3], target_rot)))
    converged = err < tol and (angular is None or angular < 1e-3)
    return IKResult(q=q, error=err, iterations=it, converged=converged, rotation_error_rad=angular)


def min_jerk(s: np.ndarray | float) -> np.ndarray | float:
    """5th-order minimum-jerk time scaling on normalised time s in [0, 1]."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def min_jerk_segment(p0: np.ndarray, p1: np.ndarray, n: int) -> np.ndarray:
    s = min_jerk(np.linspace(0.0, 1.0, n))
    return np.asarray(p0)[None, :] + s[:, None] * (np.asarray(p1) - np.asarray(p0))[None, :]


def min_jerk_through(waypoints: list[np.ndarray], samples_per_segment: int = 20) -> np.ndarray:
    pts = []
    for k in range(len(waypoints) - 1):
        seg = min_jerk_segment(waypoints[k], waypoints[k + 1], samples_per_segment + 1)
        pts.append(seg if k == 0 else seg[1:])
    return np.vstack(pts)


@dataclass
class ArmTrace:
    model: ArmModel
    q: np.ndarray  # (N, 6)
    target: np.ndarray  # (N, 3)
    ee: np.ndarray  # (N, 3)
    error_mm: np.ndarray
    manip: np.ndarray
    torque: np.ndarray  # (N, 6)
    power: np.ndarray  # (N,)
    payload: np.ndarray  # (N,)
    points: list[np.ndarray] = field(default_factory=list)
    rotation_error_rad: np.ndarray | None = None
    converged: np.ndarray | None = None


def joint_torques(
    model: ArmModel, q: np.ndarray, qdd: np.ndarray, payload: float, payload_accel: np.ndarray | None = None
) -> np.ndarray:
    """Approximate actuator effort for distal point masses in SI units."""
    frames = fk_frames(model, q)
    coms = np.array([t[:3, 3] for t in frames[1:]])
    tau = np.empty(model.dof)
    for i in range(model.dof):
        z, origin = frames[i][:3, 2], frames[i][:3, 3]
        # Each velocity Jacobian column has magnitude equal to perpendicular
        # distance from the axis. Axial offsets contribute no reflected inertia.
        columns = np.cross(z, coms[i:] - origin)
        masses = np.asarray(model.link_mass[i:])
        effort = G * float(masses @ columns[:, 2])
        inertia = 0.05 + float(masses @ np.sum(columns**2, axis=1))
        tool = columns[-1]
        effort += payload * G * tool[2]
        if payload_accel is None:
            inertia += payload * float(tool @ tool)
        else:
            # The supplied acceleration already includes joint accelerations.
            # Add J^T m a once, with the actuator (support) sign.
            effort += payload * float(tool @ payload_accel)
        tau[i] = effort + inertia * qdd[i]
    return tau


def simulate_arm(
    model: ArmModel,
    targets: np.ndarray,
    dt: float,
    payload: np.ndarray | float = 0.0,
    damping: float = 0.05,
    q_seed: np.ndarray | None = None,
    tool_down: bool = True,
) -> ArmTrace:
    """Track a Cartesian target path with warm-started DLS IK and compute telemetry."""
    targets = np.asarray(targets, dtype=float)
    if not 0 < dt < np.inf or targets.ndim != 2 or targets.shape[1] != 3 or not len(targets):
        raise ValueError("Use a positive finite time interval and at least one xyz target")
    n = len(targets)
    pay = np.full(n, float(payload)) if np.isscalar(payload) else np.asarray(payload, dtype=float)
    if pay.shape != (n,) or not np.isfinite(pay).all() or np.any(pay < 0):
        raise ValueError("Payload must be a nonnegative finite mass for each frame")
    if q_seed is None:
        q_seed = np.array([0.0, -0.6, 1.2, 0.0, 0.9, 0.0])
    rot = None
    if tool_down:
        # Tool z-axis pointing down: rotate base frame by pi about x.
        rot = np.diag([1.0, -1.0, -1.0])
        c, s = np.cos(model.base_yaw), np.sin(model.base_yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ rot
    qs = np.zeros((n, model.dof))
    ee = np.zeros((n, 3))
    err = np.zeros(n)
    man = np.zeros(n)
    q = np.asarray(q_seed, dtype=float)
    pts = []
    angular = np.empty(n) if rot is not None else None
    converged = np.zeros(n, dtype=bool)
    for k in range(n):
        res = ik_dls(model, targets[k], q, target_rot=rot, damping=damping)
        if res.error > 1e-3 and rot is not None:
            alt = ik_dls(model, targets[k], q, target_rot=None, damping=damping)
            if alt.error < res.error:
                res = alt
        q = res.q
        qs[k] = q
        pose = fk(model, q)
        ee[k] = pose[:3, 3]
        converged[k] = res.converged
        if angular is not None:
            angular[k] = np.linalg.norm(rotation_error(pose[:3, :3], rot))
            converged[k] &= angular[k] < 1e-3
        err[k] = res.error * 1000.0
        man[k] = manipulability(model, q)
        pts.append(link_points(model, q))
    qd = np.gradient(qs, dt, axis=0) if n > 1 else np.zeros_like(qs)
    qdd = np.gradient(qd, dt, axis=0) if n > 2 else np.zeros_like(qs)
    acc = np.gradient(np.gradient(ee, dt, axis=0), dt, axis=0) if n > 2 else np.zeros_like(ee)
    torque = np.zeros((n, model.dof))
    for k in range(n):
        torque[k] = joint_torques(model, qs[k], qdd[k], float(pay[k]), acc[k])
    power = np.sum(np.abs(torque * qd), axis=1)
    return ArmTrace(model, qs, targets, ee, err, man, torque, power, pay, pts, angular, converged)
