"""Torsion-angle molecular dynamics (TAD), batched in PyTorch.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. This is the
docking-refinement integrator (AI-POLICY.md): the agent's reconstruction of
CNS ``dynamics torsion`` from the CNS binary's behaviour (call traces and
probes, see gpu_agent/runs/flexref/eval/TAD_NOTES.md). A human must review
the mechanics and the reconstruction.

Model: rigid groups linked by revolute joints in one or more trees
(tad_topology.Tree); each tree's base group has 6 free degrees of freedom.
Generalized velocity u = (per base: omega, v_o; per joint: theta_dot), where
(omega, v_o) is the base's spatial velocity in world-frame Plucker
coordinates (v_o = velocity of the body point at the world origin).

Equations of motion (exact rigid-multibody dynamics, composite-rigid-body
mass matrix):
    M(q) u_dot = Q(q) - C(q, u) - gamma (1 - T0/T) M u
    Q_k = S_k . sum_{g in subtree(k)} (sum_i x_i x F_i, sum_i F_i)
    T   = 2 KE / (ndof k_B)          ("temperature coupling", CNS TCOUpling)
with gamma = fbeta (ps^-1). Integrator: classical 4th-order Runge-Kutta-
Nystrom on (positions, velocities), positions of the base as unit quaternion
+ centre of mass. CNS's trace shows the same stage pattern (4 acceleration
evaluations, the 2nd and 3rd at the same positions, 3 energy calls per step).

Units: A, ps, amu, kcal/mol; accelerations F/m * 418.4.
"""
import math
from operator import index

import numpy as np
import torch

KCAL = 418.4                 # amu A^2 ps^-2 per kcal/mol
KBOLTZ = 1.987191e-3         # kcal/mol/K (CNS)


def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1),
                        torch.stack([v[..., 2], z, -v[..., 0]], -1),
                        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def rodrigues(u, th):
    """Rotation matrices for unit axes u (..., 3) and angles th (...):
    R = I + sin K + (1 - cos) K^2 with K = [u]x, using K^2 = u u^T - I for
    a unit u (elementwise, no batched 3x3 matmul)."""
    K = skew(u)
    s, c = torch.sin(th)[..., None, None], torch.cos(th)[..., None, None]
    eye = torch.eye(3, dtype=u.dtype, device=u.device)
    return eye + s * K + (1 - c) * (u[..., :, None] * u[..., None, :] - eye)


def mv(A, x):
    """Batched small matrix-vector product A (..., m, n) x (..., n), elementwise
    (batched bmm of 3x3/6x6 matrices is slow on GPUs)."""
    return (A * x[..., None, :]).sum(-1)


def mm(A, B):
    """Batched small matrix product A (..., m, k) B (..., k, n), elementwise."""
    return (A[..., :, :, None] * B[..., None, :, :]).sum(-2)


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_conj(q):
    # no host->device tensor creation (CUDA-graph capturable)
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def quat_rot(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def vq(v):
    """Pure quaternion (0, v)."""
    return torch.cat([torch.zeros_like(v[..., :1]), v], -1)


class TADSystem:
    """Static tree data for B models sharing one torsion topology."""

    def __init__(self, tree, masses, device="cpu", dtype=torch.float64):
        self.dev, self.dt = torch.device(device), dtype
        f = dict(device=self.dev, dtype=dtype)
        self.tree = tree
        G = tree.ngroups
        self.G = G
        self.group = torch.as_tensor(tree.group, device=self.dev)
        self.m = torch.as_tensor(np.asarray(masses, float), **f)
        par = tree.parent
        bases = list(tree.bases)
        self.bases = bases
        self.nb = len(bases)
        # dof layout: 6 per base (in base order), then one per joint group
        joints = [g for g in tree.order if par[g] >= 0]
        indices = dict(device=self.dev, dtype=torch.long)  # also for a forest with no joints
        self.jg = torch.as_tensor(joints, **indices)
        self.jpar = torch.as_tensor([par[g] for g in joints], **indices)
        self.jin = torch.as_tensor([tree.j_in[g] for g in joints], **indices)
        self.jout = torch.as_tensor([tree.j_out[g] for g in joints], **indices)
        self.nj = len(joints)
        self.ndof = 6 * self.nb + self.nj
        # tree membership: root base of every group, ancestors
        root = np.zeros(G, int)
        for g in tree.order:
            root[g] = g if par[g] < 0 else root[par[g]]
        self.root = torch.as_tensor(root, device=self.dev)
        base_idx = {b: i for i, b in enumerate(bases)}
        D = self.ndof
        anc = np.zeros((G, D))           # dof k moves group g
        dof_group = np.zeros(D, int)
        jidx = {g: 6 * self.nb + k for k, g in enumerate(joints)}
        for g in range(G):
            b = base_idx[root[g]]
            anc[g, 6 * b:6 * b + 6] = 1
            h = g
            while par[h] >= 0:
                anc[g, jidx[h]] = 1
                h = par[h]
        for b, bg in enumerate(bases):
            dof_group[6 * b:6 * b + 6] = bg
        for g, k in jidx.items():
            dof_group[k] = g
        self.anc = torch.as_tensor(anc, **f)                 # (G, D)
        self.sub = self.anc.T.contiguous()                   # (D, G)
        # desc[j, k]: group of dof k lies in the subtree of dof j
        desc = anc[dof_group].T                              # desc[j,k] = anc[group(k), j]
        same = (dof_group[:, None] == dof_group[None, :]).astype(float)
        self.descs = torch.as_tensor(desc * (1 - same), **f)
        self.same = torch.as_tensor(same, **f)
        # levels for forward kinematics
        depth = tree.depth()
        self.levels = []
        for L in range(1, depth.max() + 1 if G else 1):
            ks = [k for k, g in enumerate(joints) if depth[g] == L]
            self.levels.append(torch.as_tensor(ks, device=self.dev))
        # per-group atom lists are implicit through self.group
        gm = torch.zeros(G, **f).index_add_(0, self.group, self.m)
        self.gmass = gm

    # ------------------------------------------------------------- geometry
    def setup(self, x0):
        """Reference coordinates x0 (B, N, 3); returns initial generalized
        positions (quat (B,nb,4), com (B,nb,3), theta (B,nj))."""
        self.x0 = x0
        B = x0.shape[0]
        bg = torch.as_tensor(self.bases, device=self.dev)
        com = torch.zeros(B, self.G, 3, device=self.dev, dtype=self.dt)
        com.index_add_(1, self.group, x0 * self.m[None, :, None])
        com = com / self.gmass[None, :, None]
        self.c0 = com[:, bg]                                  # (B, nb, 3)
        quat = torch.zeros(B, self.nb, 4, device=self.dev, dtype=self.dt)
        quat[..., 0] = 1.0
        theta = torch.zeros(B, self.nj, device=self.dev, dtype=self.dt)
        return quat, self.c0.clone(), theta

    def frames(self, quat, com, theta):
        """Per-group rotation R (B,G,3,3), translation t (B,G,3) mapping
        reference to current coordinates, and joint axes (point a, unit u)."""
        B = quat.shape[0]
        R = torch.zeros(B, self.G, 3, 3, device=self.dev, dtype=self.dt)
        t = torch.zeros(B, self.G, 3, device=self.dev, dtype=self.dt)
        bg = torch.as_tensor(self.bases, device=self.dev)
        Rb = quat_rot(quat)
        R[:, bg] = Rb
        t[:, bg] = com - (Rb @ self.c0[..., None])[..., 0]
        a = torch.zeros(B, self.nj, 3, device=self.dev, dtype=self.dt)
        u = torch.zeros_like(a)
        for ks in self.levels:
            g, p = self.jg[ks], self.jpar[ks]
            Rp, tp = R[:, p], t[:, p]
            xa = (Rp @ self.x0[:, self.jin[ks], :, None])[..., 0] + tp
            xb = (Rp @ self.x0[:, self.jout[ks], :, None])[..., 0] + tp
            ax = xb - xa
            ax = ax / ax.norm(dim=-1, keepdim=True)
            Q = rodrigues(ax, theta[:, ks])
            R[:, g] = Q @ Rp
            t[:, g] = (Q @ (tp - xa)[..., None])[..., 0] + xa
            a[:, ks], u[:, ks] = xa, ax
        return R, t, a, u

    def coords(self, R, t):
        Rg, tg = R[:, self.group], t[:, self.group]
        return (Rg @ self.x0[..., None])[..., 0] + tg

    # ------------------------------------------------------------ velocities
    def motion_subspace(self, a, u):
        """S (B, D, 6): base dofs identity, joints [u; a x u]."""
        B = a.shape[0]
        S = torch.zeros(B, self.ndof, 6, device=self.dev, dtype=self.dt)
        eye = torch.eye(6, device=self.dev, dtype=self.dt)
        for b in range(self.nb):
            S[:, 6 * b:6 * b + 6] = eye
        S[:, 6 * self.nb:, :3] = u
        S[:, 6 * self.nb:, 3:] = torch.cross(a, u, dim=-1)
        return S

    def body_velocities(self, S, qd):
        """V (B, G, 6) = sum over moving dofs S_k qd_k."""
        return torch.einsum("gd,bdk->bgk", self.anc, S * qd[..., None])

    def atom_velocities(self, V, x):
        Vi = V[:, self.group]
        return Vi[..., 3:] + torch.cross(Vi[..., :3], x, dim=-1)

    def kinetic(self, v):
        return 0.5 * (self.m[None, :, None] * v * v).sum((1, 2)) / KCAL

    # --------------------------------------------------------------- dynamics
    def inertias(self, x):
        """Spatial inertia of each group about the world origin (B, G, 6, 6)."""
        B = x.shape[0]
        m = self.m[None, :, None, None]
        X = skew(x)
        I = torch.zeros(B, x.shape[1], 6, 6, device=self.dev, dtype=self.dt)
        I[..., :3, :3] = -(X @ X) * m
        I[..., :3, 3:] = X * m
        I[..., 3:, :3] = -X * m
        I[..., 3:, 3:] = torch.eye(3, device=self.dev, dtype=self.dt) * m
        Ig = torch.zeros(B, self.G, 36, device=self.dev, dtype=self.dt)
        Ig.index_add_(1, self.group, I.reshape(B, -1, 36))
        return Ig.reshape(B, self.G, 6, 6)

    @staticmethod
    def crm(V, s):
        """Spatial motion cross product V x_m s."""
        w, v = V[..., :3], V[..., 3:]
        sw, sv = s[..., :3], s[..., 3:]
        return torch.cat([torch.cross(w, sw, dim=-1),
                          torch.cross(v, sw, dim=-1) + torch.cross(w, sv, dim=-1)], -1)

    @staticmethod
    def crf(V, h):
        """Spatial force cross product V x_f h."""
        w, v = V[..., :3], V[..., 3:]
        hn, hf = h[..., :3], h[..., 3:]
        return torch.cat([torch.cross(w, hn, dim=-1) + torch.cross(v, hf, dim=-1),
                          torch.cross(w, hf, dim=-1)], -1)

    def mass_matrix(self, Ig, S):
        Ic = torch.einsum("dg,bgij->bdij", self.sub, Ig)
        F = (Ic @ S[..., None])[..., 0]                       # (B, D, 6)
        P = S @ F.transpose(1, 2)                             # P[j,k] = S_j . Ic_k S_k
        Ms = P * self.descs
        return Ms + Ms.transpose(1, 2) + P * self.same

    def accelerations(self, x, S, qd, Ig, F_atoms, gamma=0.0, T0=None):
        """Generalized accelerations (B, D) for atom forces F_atoms (B,N,3)
        (kcal/mol/A), positions x, motion subspace S, velocities qd."""
        B = x.shape[0]
        V = self.body_velocities(S, qd)
        # bias: velocity-product accelerations of every body
        nb6 = 6 * self.nb
        Vp = V[:, self.jpar]                                  # parent body of each joint
        c = torch.zeros(B, self.ndof, 6, device=self.dev, dtype=self.dt)
        c[:, nb6:] = self.crm(Vp, S[:, nb6:]) * qd[:, nb6:, None]
        abias = torch.einsum("gd,bdk->bgk", self.anc, c)
        IV = (Ig @ V[..., None])[..., 0]
        fb = (Ig @ abias[..., None])[..., 0] + self.crf(V, IV)
        # external wrenches about the origin
        wr = torch.cat([torch.cross(x, F_atoms, dim=-1), F_atoms], -1)
        fe = torch.zeros(B, self.G, 6, device=self.dev, dtype=self.dt).index_add_(1, self.group, wr)
        tau = (S * torch.einsum("dg,bgk->bdk", self.sub, fe * KCAL - fb)).sum(-1)
        M = self.mass_matrix(Ig, S)
        L = torch.linalg.cholesky(M)
        acc = torch.cholesky_solve(tau[..., None], L)[..., 0]
        KE = 0.5 * (qd[:, None, :] @ M @ qd[..., None])[:, 0, 0] / KCAL
        if gamma and T0 is not None:
            T = 2.0 * KE / (self.ndof * KBOLTZ)
            acc = acc - gamma * (1.0 - T0 / T)[:, None] * qd
        bad = ~torch.isfinite(acc).all(1) | ~torch.isfinite(KE)
        if bad.any():
            raise FloatingPointError(f"TAD mass matrix solve failed in models {bad.nonzero().flatten().tolist()}")
        return acc, KE

    # -------------------------------------------- RKN state <-> velocities
    def u_from_ydot(self, quat, com, qdot_q, comdot, thetadot):
        """Generalized velocity (B, D) from position-derivatives."""
        B = quat.shape[0]
        w = 2.0 * quat_mul(qdot_q, quat_conj(quat))[..., 1:] / (quat * quat).sum(-1, keepdim=True)
        vo = comdot - torch.cross(w, com, dim=-1)
        base = torch.cat([w, vo], -1).reshape(B, 6 * self.nb)
        return torch.cat([base, thetadot], -1)

    def ydot_from_u(self, quat, com, u):
        B = quat.shape[0]
        b = u[:, :6 * self.nb].reshape(B, self.nb, 6)
        w, vo = b[..., :3], b[..., 3:]
        qd = 0.5 * quat_mul(vq(w), quat)
        cd = vo + torch.cross(w, com, dim=-1)
        return qd, cd, u[:, 6 * self.nb:]

    def yddot_from_udot(self, quat, com, qdot_q, comdot, u, ud):
        B = quat.shape[0]
        b = u[:, :6 * self.nb].reshape(B, self.nb, 6)
        bd = ud[:, :6 * self.nb].reshape(B, self.nb, 6)
        w, wd, vod = b[..., :3], bd[..., :3], bd[..., 3:]
        qdd = 0.5 * quat_mul(vq(wd), quat) + 0.5 * quat_mul(vq(w), qdot_q)
        cdd = vod + torch.cross(wd, com, dim=-1) + torch.cross(w, comdot, dim=-1)
        return qdd, cdd, ud[:, 6 * self.nb:]


def maxwell_u(sysm, Ig, S, T, generator=None):
    """Maxwell-Boltzmann generalized velocities u (B, D) at temperature T for
    the current configuration (mass matrix M(q) from Ig, S).

    Historical diagnostic for equipartition. Flexref stage entry uses
    Cartesian draws and ``cns_reassign`` instead.

    Sampling: M = L L^T; w ~ N(0, k_B T KCAL); u = L^-T w, so u^T M u = w^T w
    and the instantaneous T = 2 KE/(ndof k_B) has mean T.
    """
    M = sysm.mass_matrix(Ig, S)
    L = torch.linalg.cholesky(M)
    B, D = M.shape[0], M.shape[1]
    sigma = (KBOLTZ * T * KCAL) ** 0.5
    w = sigma * torch.randn(B, D, 1, device=sysm.dev, dtype=sysm.dt,
                            generator=generator)
    u = torch.linalg.solve_triangular(L.transpose(-1, -2), w, upper=True)[..., 0]
    return u


class TADState:
    """Positions y = (quat, com, theta) and their time derivatives."""

    def __init__(self, quat, com, theta, dquat, dcom, dtheta):
        self.y = [quat, com, theta]
        self.yd = [dquat, dcom, dtheta]


def rkn4_step(sysm, st, h, force_fn, gamma=0.0, T0=None):
    """One classical RKN4 step. force_fn(x) -> (forces (B,N,3), energy (B,)).

    k1 = f(y, y'), k2 = f(y + h/2 y' + h^2/8 k1, y' + h/2 k1),
    k3 = f(y + h/2 y' + h^2/8 k1, y' + h/2 k2), k4 = f(y + h y' + h^2/2 k3, y' + h k3),
    y+ = y + h y' + h^2/6 (k1 + k2 + k3),  y'+ = y' + h/6 (k1 + 2 k2 + 2 k3 + k4)."""
    y, yd = st.y, st.yd

    def evaluate(yy, yyd, cache=None):
        # cache: everything that depends on the positions only (k3 is
        # evaluated at the same positions as k2): coordinates, forces,
        # motion subspace, inertias (and, in TADBatch, the mass matrix and its
        # Cholesky factor, memoised on the Ig object)
        quat, com, theta = yy
        if cache is None:
            R, t, a, u = sysm.frames(quat, com, theta)
            x = sysm.coords(R, t)
            F, E = force_fn(x)
            S = sysm.motion_subspace(a, u)
            Ig = sysm.inertias(x)
            cache = (F, E, x, S, Ig)
        F, E, x, S, Ig = cache
        uu = sysm.u_from_ydot(quat, com, *yyd)
        ud, KE = sysm.accelerations(x, S, uu, Ig, F, gamma, T0)
        k = sysm.yddot_from_udot(quat, com, yyd[0], yyd[1], uu, ud)
        return list(k), cache, (x, E, KE)

    def add(a, b, s):
        return [ai + s * bi for ai, bi in zip(a, b)]

    k1, _, info0 = evaluate(y, yd)
    yh = add(add(y, yd, h / 2), k1, h * h / 8)
    k2, c2, _ = evaluate(yh, add(yd, k1, h / 2))
    k3, _, _ = evaluate(yh, add(yd, k2, h / 2), cache=c2)
    yf = add(add(y, yd, h), k3, h * h / 2)
    k4, _, _ = evaluate(yf, add(yd, k3, h))
    ynew = add(add(y, yd, h), [a + b + c for a, b, c in zip(k1, k2, k3)], h * h / 6)
    ydnew = add(yd, [a + 2 * b + 2 * c + d for a, b, c, d in zip(k1, k2, k3, k4)], h / 6)
    st.y, st.yd = ynew, ydnew
    return info0


# --------------------------------------------------------------------------
# CNS "reassign": Cartesian velocities -> torsion-space velocities
# --------------------------------------------------------------------------
def reassign_plan(tree, bonds):
    """Return zero-based point indices and fit weights for each rigid group.

    Supply bonds in original MTF record order. Each singleton borrows the
    joint endpoint of its last singleton child, or its last child if none
    is a singleton. The shared atom has half weight in both fits. See
    gpu_agent/runs/flexref/eval/VELOCITY_REFERENCE.md for the CPU evidence.
    """
    group = np.asarray(tree.group)
    parent, j_in, j_out = map(np.asarray, (tree.parent, tree.j_in, tree.j_out))
    if (any(v.ndim != 1 or v.dtype.kind not in "iu" for v in (group, parent, j_in, j_out))
            or not parent.size or j_in.shape != parent.shape or j_out.shape != parent.shape):
        raise ValueError("invalid torsion tree arrays")
    members = [[] for _ in parent]
    for atom, g in enumerate(group):
        if not 0 <= g < len(parent):
            raise ValueError("invalid rigid group index")
        members[g].append(atom)
    if not all(members):
        raise ValueError("empty rigid group")

    # The tree supplies the direction. The ordered records supply priority.
    joints = {}
    for child, p in enumerate(parent):
        if p == -1:
            if len(members[child]) == 1:
                raise ValueError("singleton base")
            continue
        a, b = j_in[child], j_out[child]
        key = min(a, b), max(a, b)
        if (not 0 <= p < len(parent) or p == child or key in joints
                or not 0 <= a < len(group) or not 0 <= b < len(group)
                or group[a] != p or group[b] != child):
            raise ValueError("inconsistent joint endpoints")
        joints[key] = child

    last, last_singleton = {}, {}
    seen = set()
    for a, b in bonds:
        a, b = index(a), index(b)
        if not (0 <= a < len(group) and 0 <= b < len(group)) or a == b:
            raise ValueError("invalid bond endpoints")
        child = joints.get((min(a, b), max(a, b)))
        if child is None:  # internal bonds and cut edges
            continue
        if child in seen:
            raise ValueError("duplicate joint record")
        seen.add(child)
        p = parent[child]
        if len(members[p]) == 1:
            last[p] = j_out[child]
            if len(members[child]) == 1:
                last_singleton[p] = j_out[child]
    if len(seen) != len(joints):
        raise ValueError("missing joint record")

    # A singleton may lend its own atom and also borrow another one.
    # Assign weights per atom before gathering either group's point list.
    weight = np.ones(len(group))
    for g, atoms in enumerate(members):
        if len(atoms) == 1:
            if g not in last:
                raise ValueError("singleton without a child")
            ref = last_singleton.get(g, last[g])
            atoms.append(ref)
            weight[ref] = 0.5
    points = [np.asarray(atoms, dtype=int) for atoms in members]
    return points, [weight[ids] for ids in points]


def _omega_fit(x, v, w):
    """Weighted rigid fit angular velocity (min-norm), numpy, one group."""
    c = (w[:, None] * x).sum(0) / w.sum()
    r = x - c
    I = (w[:, None, None] * ((r * r).sum(1)[:, None, None] * np.eye(3)
                             - r[:, :, None] * r[:, None, :])).sum(0)
    L = (w[:, None] * np.cross(r, v)).sum(0)
    return np.linalg.pinv(I) @ L


def cns_reassign(sysm, plan, x, v, a, u, *, model=None):
    """Generalized velocities (D,) for ONE model: x, v (N,3) numpy at the
    current coordinates, a, u (nj,3) joint axis points / unit vectors.

    For a TADBatch row, retain the system's padded base and joint slots.
    Only the real groups participate in the fit, in TAD setup order.
    """
    tree = sysm.tree if model is None else sysm.trees[model]
    pts, wts = plan
    qd = np.zeros(6 * sysm.nb + sysm.nj)
    if not (np.isfinite(x).all() and np.isfinite(v).all()
            and np.isfinite(u[:tree.njoints]).all()):
        raise FloatingPointError("non-finite CNS reassignment input or joint axis")
    om = np.zeros((tree.ngroups, 3))
    for bi, b in enumerate(tree.bases):
        idx = pts[b]
        A = np.zeros((3 * len(idx), 6))
        for r, i in enumerate(idx):
            xi = x[i]
            A[3 * r:3 * r + 3, :3] = np.array([[0, xi[2], -xi[1]], [-xi[2], 0, xi[0]],
                                               [xi[1], -xi[0], 0]])
            A[3 * r:3 * r + 3, 3:] = np.eye(3)
        sol = np.linalg.lstsq(A, v[idx].reshape(-1), rcond=None)[0]
        qd[6 * bi:6 * bi + 6] = sol
        om[b] = sol[:3]
    joints = (g for g in tree.order if tree.parent[g] >= 0)
    for k, g in enumerate(joints):
        p = tree.parent[g]
        idx = pts[g]
        th = 0.0
        if len(idx) > 1:
            th = float(np.dot(_omega_fit(x[idx], v[idx], wts[g]) - om[p], u[k]))
        qd[6 * sysm.nb + k] = th
        om[g] = om[p] + u[k] * th
    if not np.isfinite(qd).all():
        raise FloatingPointError("non-finite CNS reassigned rates")
    return qd
