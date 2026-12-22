"""Torsion-angle dynamics for a BATCH of models with DIFFERENT torsion trees.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Docking-refinement
integrator (AI-POLICY.md). This is ``tad.TADSystem`` (one tree shared by all
models) generalised to one tree per model, so that the 400 flexref
trajectories of a pair -- whose flexible segments, hence trees, depend on each
model's own interface -- advance together on one GPU. The equations of motion,
the RKN4 integrator (``tad.rkn4_step``) and the temperature coupling are
unchanged; only the bookkeeping is batched. Checked against TADSystem model by
model (scripts/cnstad/t_batch_tad.py): accelerations and trajectories agree to
round-off.

Padding scheme (per model b, maxima over the batch):
* groups 0..Gmax-1, plus one DUMMY group slot Gmax (no atoms, identity frame);
* bases 0..nbmax-1; a padded base points at the dummy group;
* joint slots 0..njmax (one more than the largest tree, so every model has at
  least one padded slot); a padded joint links dummy -> dummy about atoms 0->1;
* dof layout 6*nbmax + (njmax+1); padded dofs have S = 0, mass-matrix
  diagonal 1, zero force and zero velocity, so they never move anything and
  never enter the kinetic energy; T uses each model's true ndof.
"""
import numpy as np
import torch

from .tad import KBOLTZ, KCAL, mm, mv, quat_mul, quat_conj, quat_rot, rodrigues, skew, vq
from .tad import TADSystem


class TADBatch:
    def __init__(self, trees, masses, device="cpu", dtype=torch.float64):
        self.dev, self.dt = torch.device(device), dtype
        f = dict(device=self.dev, dtype=dtype)
        self.trees = trees
        B = len(trees)
        self.B = B
        N = len(trees[0].group)
        self.N = N
        Gm = max(t.ngroups for t in trees)
        self.Gm = Gm
        self.G = G = Gm + 1                       # + dummy slot
        nbm = max(len(t.bases) for t in trees)
        njm = max(t.njoints for t in trees) + 1   # >= 1 padded slot per model
        self.nb, self.nj = nbm, njm
        D = 6 * nbm + njm
        self.ndof_total = D
        # This storage must survive every graph replay. An intermediate
        # failure cannot be cleared by a later successful factorization.
        self.solve_failed = torch.zeros(B, dtype=torch.bool, device=self.dev)
        self._identity = torch.eye(D, device=self.dev, dtype=dtype)
        m = np.asarray(masses, float)
        self.m = torch.as_tensor(m, **f)

        group = np.zeros((B, N), np.int64)
        base_g = np.full((B, nbm), Gm, np.int64)
        jg = np.full((B, njm), Gm, np.int64)
        jpar = np.full((B, njm), Gm, np.int64)
        jin = np.zeros((B, njm), np.int64)
        jout = np.ones((B, njm), np.int64)
        valid = np.zeros((B, D), bool)
        anc = np.zeros((B, G, D))
        dof_group = np.full((B, D), Gm, np.int64)
        ndof = np.zeros(B)
        depth_lists = []
        for b, tr in enumerate(trees):
            par = tr.parent
            group[b] = tr.group
            bases = list(tr.bases)
            base_g[b, :len(bases)] = bases
            joints = [g for g in tr.order if par[g] >= 0]
            nj = len(joints)
            jg[b, :nj] = joints
            jpar[b, :nj] = [par[g] for g in joints]
            jin[b, :nj] = [tr.j_in[g] for g in joints]
            jout[b, :nj] = [tr.j_out[g] for g in joints]
            for k in range(len(bases)):
                valid[b, 6 * k:6 * k + 6] = True
                dof_group[b, 6 * k:6 * k + 6] = bases[k]
            jidx = {g: 6 * nbm + k for k, g in enumerate(joints)}
            for g, k in jidx.items():
                valid[b, k] = True
                dof_group[b, k] = g
            root = np.zeros(tr.ngroups, int)
            for g in tr.order:
                root[g] = g if par[g] < 0 else root[par[g]]
            bidx = {bg: i for i, bg in enumerate(bases)}
            for g in range(tr.ngroups):
                k0 = 6 * bidx[root[g]]
                anc[b, g, k0:k0 + 6] = 1
                h = g
                while par[h] >= 0:
                    anc[b, g, jidx[h]] = 1
                    h = par[h]
            ndof[b] = 6 * len(bases) + nj
            dep = tr.depth()
            depth_lists.append([dep[g] for g in joints])
        # desc[j,k] = anc[group(k), j]; same[j,k] = same group
        bi = np.arange(B)[:, None]
        desc = np.transpose(anc[bi, dof_group], (0, 2, 1))     # (B, D, D)
        same = (dof_group[:, :, None] == dof_group[:, None, :]).astype(float)
        same *= (valid[:, :, None] & valid[:, None, :])
        desc = desc * (1 - (dof_group[:, :, None] == dof_group[:, None, :]))
        desc *= (valid[:, :, None] & valid[:, None, :])

        T = lambda a, dt=None: torch.as_tensor(a, device=self.dev, dtype=dt)  # noqa: E731
        self.group = T(group)
        self.gflat = (self.group + G * T(np.arange(B))[:, None]).reshape(-1)
        self.base_g = T(base_g)
        self.jg, self.jpar, self.jin, self.jout = T(jg), T(jpar), T(jin), T(jout)
        self.valid = T(valid)
        self.vmask = self.valid.to(dtype)
        self.anc = T(anc, dtype)                                  # (B, G, D)
        self.sub = self.anc.transpose(1, 2).contiguous()          # (B, D, G)
        self.descs = T(desc, dtype)
        self.same = T(same, dtype)
        self.pad_eye = torch.diag_embed((~self.valid).to(dtype))  # (B, D, D)
        self.ndof = T(ndof, dtype)                                # (B,) true
        self.jvalid = self.valid[:, 6 * nbm:]
        # forward-kinematics levels: (B, kL) joint-slot indices per depth
        maxd = max((max(dl) if dl else 0) for dl in depth_lists)
        self.levels = []
        for L in range(1, maxd + 1):
            per = [[k for k, dd in enumerate(dl) if dd == L] for dl in depth_lists]
            kL = max(len(p) for p in per)
            ks = np.zeros((B, kL), np.int64)
            for b, p in enumerate(per):
                pad = len(depth_lists[b])           # first padded slot
                ks[b, :] = pad
                ks[b, :len(p)] = p
            self.levels.append(T(ks))
        self.bi = T(np.arange(B))[:, None]
        gm = torch.zeros(B * G, **f).index_add_(0, self.gflat, self.m.repeat(B))
        self.gmass = gm.reshape(B, G)

    # ------------------------------------------------------------- geometry
    def setup(self, x0):
        """x0 (B, N, 3) reference coordinates -> (quat, com, theta)."""
        B, G = self.B, self.G
        self.x0 = x0
        com = torch.zeros(B * G, 3, device=self.dev, dtype=self.dt)
        com.index_add_(0, self.gflat, (x0 * self.m[None, :, None]).reshape(-1, 3))
        com = com.reshape(B, G, 3) / self.gmass.clamp(min=1e-30)[..., None]
        self.c0 = com[self.bi, self.base_g]                     # (B, nb, 3)
        quat = torch.zeros(B, self.nb, 4, device=self.dev, dtype=self.dt)
        quat[..., 0] = 1.0
        theta = torch.zeros(B, self.nj, device=self.dev, dtype=self.dt)
        # second-moment bookkeeping for inertias(): per-atom m x x^T is
        # recomputed from current coordinates each call (atoms move rigidly
        # with their group, but the origin-referred moments change)
        return quat, self.c0.clone(), theta

    def frames(self, quat, com, theta):
        B, G = self.B, self.G
        eye = torch.eye(3, device=self.dev, dtype=self.dt)
        R = eye.expand(B, G, 3, 3).clone()
        t = torch.zeros(B, G, 3, device=self.dev, dtype=self.dt)
        Rb = quat_rot(quat)
        R[self.bi, self.base_g] = Rb
        t[self.bi, self.base_g] = com - (Rb @ self.c0[..., None])[..., 0]
        a = torch.zeros(B, self.nj, 3, device=self.dev, dtype=self.dt)
        u = torch.zeros_like(a)
        x0 = self.x0
        for ks in self.levels:
            g = self.jg.gather(1, ks)
            p = self.jpar.gather(1, ks)
            ai = self.jin.gather(1, ks)
            ao = self.jout.gather(1, ks)
            Rp, tp = R[self.bi, p], t[self.bi, p]
            xa = (Rp @ x0[self.bi, ai][..., None])[..., 0] + tp
            xb = (Rp @ x0[self.bi, ao][..., None])[..., 0] + tp
            ax = xb - xa
            ax = ax / ax.norm(dim=-1, keepdim=True)
            Q = rodrigues(ax, theta.gather(1, ks))
            R[self.bi, g] = Q @ Rp
            t[self.bi, g] = (Q @ (tp - xa)[..., None])[..., 0] + xa
            a[self.bi, ks], u[self.bi, ks] = xa, ax
        return R, t, a, u

    def coords(self, R, t):
        Rg = R[self.bi, self.group]
        tg = t[self.bi, self.group]
        # elementwise 3x3 mat-vec (a batched bmm of 3x3s is slow on GPU)
        return (Rg * self.x0[..., None, :]).sum(-1) + tg

    # ------------------------------------------------------------ velocities
    def motion_subspace(self, a, u):
        B, nb6 = self.B, 6 * self.nb
        S = torch.zeros(B, self.ndof_total, 6, device=self.dev, dtype=self.dt)
        eye = torch.eye(6, device=self.dev, dtype=self.dt)
        for b in range(self.nb):
            S[:, 6 * b:6 * b + 6] = eye
        S[:, nb6:, :3] = u
        S[:, nb6:, 3:] = torch.cross(a, u, dim=-1)
        return S * self.vmask[..., None]

    def body_velocities(self, S, qd):
        return self._anc_sum(S * qd[..., None])

    # sums over the tree (dense 0/1 ancestor matrix; TADBatchTree overrides)
    def _anc_sum(self, x):
        """(B, D, k) per-dof values -> (B, G, k): for every group, the sum over
        the dofs of the groups on its root path (itself included)."""
        return torch.einsum("bgd,bdk->bgk", self.anc, x)

    def _sub_sum(self, w):
        """(B, G, k) per-group values -> (B, D, k): for every dof, the sum over
        the groups of the subtree of the dof's group (itself included)."""
        return torch.einsum("bdg,bgk->bdk", self.sub, w)

    # --------------------------------------------------------------- dynamics
    def inertias(self, x):
        """Spatial inertia of each group about the world origin (B, G, 6, 6),
        from per-group mass, first moment h = sum m x and second moment
        S2 = sum m x x^T (same result as TADSystem.inertias)."""
        B, G = self.B, self.G
        m = self.m[None, :, None]
        mx = (m * x)
        mxx = (mx[..., :, None] * x[..., None, :]).reshape(B, -1, 9)
        acc = torch.zeros(B * G, 12, device=self.dev, dtype=self.dt)
        acc.index_add_(0, self.gflat, torch.cat([mx, mxx], -1).reshape(-1, 12))
        acc = acc.reshape(B, G, 12)
        h = acc[..., :3]
        S2 = acc[..., 3:].reshape(B, G, 3, 3)
        eye = torch.eye(3, device=self.dev, dtype=self.dt)
        tr = S2.diagonal(dim1=-2, dim2=-1).sum(-1)
        I = torch.zeros(B, G, 6, 6, device=self.dev, dtype=self.dt)
        I[..., :3, :3] = tr[..., None, None] * eye - S2         # -sum m X X
        H = skew(h)
        I[..., :3, 3:] = H
        I[..., 3:, :3] = -H
        I[..., 3:, 3:] = self.gmass[..., None, None] * eye
        return I

    crm = staticmethod(TADSystem.crm)
    crf = staticmethod(TADSystem.crf)

    def mass_matrix(self, Ig, S):
        B, G, D = self.B, self.G, self.ndof_total
        Ic = self._sub_sum(Ig.reshape(B, G, 36)).reshape(B, D, 6, 6)
        F = mv(Ic, S)
        P = S @ F.transpose(1, 2)
        Ms = P * self.descs
        return Ms + Ms.transpose(1, 2) + P * self.same + self.pad_eye

    def check_solves(self):
        """Check outside capture, including immediately after each replay."""
        if self.solve_failed.any():
            rows = self.solve_failed.nonzero().flatten().tolist()
            raise FloatingPointError(f"TAD mass matrix solve failed in models {rows}")

    def accelerations(self, x, S, qd, Ig, F_atoms, gamma=0.0, T0=None):
        B, G = self.B, self.G
        qd = qd * self.vmask
        V = self.body_velocities(S, qd)
        nb6 = 6 * self.nb
        Vp = V[self.bi, self.jpar]
        c = torch.zeros(B, self.ndof_total, 6, device=self.dev, dtype=self.dt)
        c[:, nb6:] = self.crm(Vp, S[:, nb6:]) * qd[:, nb6:, None]
        abias = self._anc_sum(c)
        IV = mv(Ig, V)
        fb = mv(Ig, abias) + self.crf(V, IV)
        wr = torch.cat([torch.cross(x, F_atoms, dim=-1), F_atoms], -1)
        fe = torch.zeros(B * G, 6, device=self.dev, dtype=self.dt)
        fe.index_add_(0, self.gflat, wr.reshape(-1, 6))
        fe = fe.reshape(B, G, 6)
        tau = (S * self._sub_sum(fe * KCAL - fb)).sum(-1)
        if getattr(self, "_mkey", None) is Ig:
            M, L = self._mval              # same positions as the previous call
        else:
            M = self.mass_matrix(Ig, S)
            L, info = torch.linalg.cholesky_ex(M)
            self.solve_failed.logical_or_((info != 0) | ~torch.isfinite(L).all((1, 2)))
            # A graph must finish before the host can read the error.
            # Never feed a failed factor to the solver. Failed rows get
            # a dummy solve and the whole step is rejected on replay.
            L = torch.where(self.solve_failed[:, None, None], self._identity, L)
            self._mkey, self._mval = Ig, (M, L)
        tau = tau.masked_fill(self.solve_failed[:, None], 0.)
        acc = torch.cholesky_solve(tau[..., None], L)[..., 0] * self.vmask
        KE = 0.5 * (qd[:, None, :] @ M @ qd[..., None])[:, 0, 0] / KCAL
        if gamma and T0 is not None:
            T = 2.0 * KE / (self.ndof * KBOLTZ)
            acc = acc - gamma * (1.0 - T0 / T)[:, None] * qd
        self.solve_failed.logical_or_(~torch.isfinite(acc).all(1) | ~torch.isfinite(KE))
        if self.dev.type != "cuda" or not torch.cuda.is_current_stream_capturing():
            self.check_solves()
        return acc, KE

    def temperature(self, KE):
        return 2.0 * KE / (self.ndof * KBOLTZ)

    # -------------------------------------------- RKN state <-> velocities
    u_from_ydot = TADSystem.u_from_ydot
    ydot_from_u = TADSystem.ydot_from_u
    yddot_from_udot = TADSystem.yddot_from_udot


def maxwell_u_batch(sysb, Ig, S, T, generator=None):
    """u ~ N(0, k_B T M^-1) per model (tad.maxwell_u), padded dofs zero."""
    M = sysb.mass_matrix(Ig, S)
    L = torch.linalg.cholesky(M)
    B, D = M.shape[0], M.shape[1]
    sigma = (KBOLTZ * T * KCAL) ** 0.5
    w = sigma * torch.randn(B, D, 1, device=sysb.dev, dtype=sysb.dt, generator=generator)
    u = torch.linalg.solve_triangular(L.transpose(-1, -2), w, upper=True)[..., 0]
    return u * sysb.vmask


# ---------------------------------------------------------------------------
# Fast path (same mechanics, fewer kernels): forward kinematics by pointer
# jumping and group inertias from cached body-frame moments.
#
# FK identity used: TADSystem.frames sets T_g = Rot(world axis through
# T_p(x0[j_in]), direction R_p e, theta) o T_p, and conjugation gives
# Rot(T_p axis, theta) o T_p = T_p o Rot(reference axis, theta) =: T_p o L_g.
# Hence T_g = T_base o L_k1 o ... o L_g (root to g), where every L only needs
# the REFERENCE coordinates -- all joints in parallel -- and the product along
# each root path is a prefix product over the tree: ceil(log2(depth+1))
# pointer-jumping rounds instead of one round per depth level.
#
# Spatial inertia about the origin of a rigid group from its mass m, current
# COM c = R c_ref + t and rotational inertia about the COM I_c = R I_ref R^T:
#   [[I_c + m(|c|^2 1 - c c^T), m [c]x], [-m [c]x, m 1]]
# (identical to summing the per-atom inertias; checked in t_batch_tad.py).
# ---------------------------------------------------------------------------
class TADBatchFast(TADBatch):
    def __init__(self, trees, masses, device="cpu", dtype=torch.float64):
        super().__init__(trees, masses, device, dtype)
        B, G = self.B, self.G
        gpar = np.tile(np.arange(G), (B, 1))
        gslot = np.full((B, G), -1, np.int64)
        root_slot = np.zeros((B, G), np.int64)
        maxd = 0
        for b, tr in enumerate(trees):
            par = tr.parent
            for g in range(tr.ngroups):
                if par[g] >= 0:
                    gpar[b, g] = par[g]
            joints = [g for g in tr.order if par[g] >= 0]
            for k, g in enumerate(joints):
                gslot[b, g] = k
            bidx = {bg: i for i, bg in enumerate(tr.bases)}
            root = np.zeros(tr.ngroups, int)
            for g in tr.order:
                root[g] = g if par[g] < 0 else root[par[g]]
            root_slot[b, :tr.ngroups] = [bidx[r] for r in root]
            root_slot[b, tr.ngroups:] = 0
            maxd = max(maxd, int(tr.depth().max()) if tr.ngroups else 0)
        self.n_jump = int(np.ceil(np.log2(maxd + 1))) if maxd > 0 else 0
        T = lambda a: torch.as_tensor(a, device=self.dev)  # noqa: E731
        self.gpar = T(gpar)
        self.gslot = T(gslot)
        self.gis_joint = self.gslot >= 0
        self.gslot_c = self.gslot.clamp(min=0)
        self.root_slot = T(root_slot)
        self.g_jin = self.jin.gather(1, self.gslot_c)
        self.g_jout = self.jout.gather(1, self.gslot_c)
        self.bG = torch.arange(B, device=self.dev)[:, None]

    def setup(self, x0):
        out = super().setup(x0)
        B, G = self.B, self.G
        # reference joint axes per group (identity rotation for non-joints)
        p = x0[self.bG, self.g_jin]
        e = x0[self.bG, self.g_jout] - p
        self.ref_p = p
        self.ref_e = e / e.norm(dim=-1, keepdim=True)
        # body-frame (reference) moments per group
        m = self.m[None, :, None]
        com = torch.zeros(B * G, 3, device=self.dev, dtype=self.dt)
        com.index_add_(0, self.gflat, (x0 * m).reshape(-1, 3))
        com = com.reshape(B, G, 3) / self.gmass.clamp(min=1e-30)[..., None]
        r = x0 - com[self.bi, self.group]
        rr = (m * r)[..., :, None] * r[..., None, :]
        S2 = torch.zeros(B * G, 9, device=self.dev, dtype=self.dt)
        S2.index_add_(0, self.gflat, rr.reshape(-1, 9))
        S2 = S2.reshape(B, G, 3, 3)
        eye = torch.eye(3, device=self.dev, dtype=self.dt)
        self.ref_com = com
        self.ref_Ic = S2.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * eye - S2
        return out

    def frames(self, quat, com, theta):
        B, G = self.B, self.G
        eye = torch.eye(3, device=self.dev, dtype=self.dt)
        th = theta.gather(1, self.gslot_c) * self.gis_joint
        Q = rodrigues(self.ref_e, th)                                # (B,G,3,3)
        Q = torch.where(self.gis_joint[..., None, None], Q, eye)
        tq = self.ref_p - mv(Q, self.ref_p)
        tq = tq * self.gis_joint[..., None]
        PR, Pt, par = Q, tq, self.gpar
        for _ in range(self.n_jump):
            Rp, tp = PR[self.bG, par], Pt[self.bG, par]
            Pt = mv(Rp, Pt) + tp
            PR = mm(Rp, PR)
            par = par.gather(1, par)
        Rb = quat_rot(quat)                                          # (B,nb,3,3)
        tb = com - mv(Rb, self.c0)
        Rr = Rb[self.bG, self.root_slot]
        tr = tb[self.bG, self.root_slot]
        R = mm(Rr, PR)
        t = mv(Rr, Pt) + tr
        # dummy group: identity
        R[:, -1] = eye
        t[:, -1] = 0.0
        self._last = (R, t)
        # joint axes in the world frame from the PARENT transform
        p = self.jpar
        Rp, tp = R[self.bi, p], t[self.bi, p]
        xa = mv(Rp, self.x0[self.bi, self.jin]) + tp
        xb = mv(Rp, self.x0[self.bi, self.jout]) + tp
        ax = xb - xa
        ax = ax / ax.norm(dim=-1, keepdim=True)
        return R, t, xa, ax

    def inertias(self, x=None, R=None, t=None):
        if R is None:
            R, t = self._last
        c = mv(R, self.ref_com) + t
        Ic = mm(mm(R, self.ref_Ic), R.transpose(-1, -2))
        m = self.gmass[..., None, None]
        eye = torch.eye(3, device=self.dev, dtype=self.dt)
        cc = c[..., :, None] * c[..., None, :]
        I = torch.zeros(self.B, self.G, 6, 6, device=self.dev, dtype=self.dt)
        I[..., :3, :3] = Ic + m * ((c * c).sum(-1)[..., None, None] * eye - cc)
        H = skew(c) * m
        I[..., :3, 3:] = H
        I[..., 3:, :3] = -H
        I[..., 3:, 3:] = m * eye
        return I


# ---------------------------------------------------------------------------
# Tree sums by prefix sums (same mechanics as TADBatchFast; AI-written, not yet
# reviewed by a human). In a POSTORDER layout of each model's groups (children
# before their parent, every tree contiguous) the subtree of group g is the
# contiguous range [pos(g) - size(g) + 1, pos(g)], so
#   subtree sums  _sub_sum: difference of two entries of a prefix sum over the
#                 groups in postorder (O(G) per model instead of O(D G));
#   path sums     _anc_sum: "range add, point query": every dof d adds its
#                 value over the range of its group's subtree (+x at the range
#                 start, -x one past its end), and the prefix sum at pos(g)
#                 collects exactly the dofs whose subtree contains g, i.e. the
#                 dofs of g's root path.
# Identical sums to the dense 0/1 products up to the order of the additions
# (round-off). Trees are laid out smallest total mass first, so a prefix never
# carries the large inertia of a receptor core into a small subtree's
# difference. Checked against TADBatchFast in scripts/cnstad/t_tad_tree.py.
# ---------------------------------------------------------------------------
class TADBatchTree(TADBatchFast):
    def __init__(self, trees, masses, device="cpu", dtype=torch.float64):
        super().__init__(trees, masses, device, dtype)
        B, G, D, Gm = self.B, self.G, self.ndof_total, self.Gm
        m = np.asarray(masses, float)
        perm = np.zeros((B, G), np.int64)          # postorder position -> group
        lo = np.zeros((B, G), np.int64)            # subtree range [lo, hi) per group
        hi = np.zeros((B, G), np.int64)
        pos = np.zeros((B, G), np.int64)
        dg = np.full((B, D), Gm, np.int64)
        for b, tr in enumerate(trees):
            ng, par = tr.ngroups, tr.parent
            children = [[] for _ in range(ng)]
            for g in tr.order:                     # tr.order: parents first
                if par[g] >= 0:
                    children[par[g]].append(g)
            gm = np.bincount(tr.group, weights=m, minlength=ng)
            roots = [g for g in tr.order if par[g] < 0]
            tot = {}
            for r in roots:                        # total mass of each tree
                st, s_ = [r], 0.0
                while st:
                    h = st.pop()
                    s_ += gm[h]
                    st.extend(children[h])
                tot[r] = s_
            out = []
            size = np.ones(ng, np.int64)
            for r in sorted(roots, key=lambda r: tot[r]):
                st = [(r, False)]                  # iterative postorder
                while st:
                    h, done = st.pop()
                    if done:
                        out.append(h)
                        size[h] = 1 + sum(size[c] for c in children[h])
                        continue
                    st.append((h, True))
                    for c in reversed(children[h]):
                        st.append((c, False))
            assert len(out) == ng
            rest = [g for g in range(G) if g >= ng]    # unused slots + dummy (last)
            order = out + rest
            perm[b] = order
            p_of = np.empty(G, np.int64)
            p_of[order] = np.arange(G)
            pos[b] = p_of
            sz = np.ones(G, np.int64)
            sz[:ng] = size
            hi[b] = p_of + 1
            lo[b] = p_of + 1 - sz
            joints = [g for g in tr.order if par[g] >= 0]
            for k, bg in enumerate(tr.bases):
                dg[b, 6 * k:6 * k + 6] = bg
            for k, g in enumerate(joints):
                dg[b, 6 * self.nb + k] = g
        T = lambda a: torch.as_tensor(a, device=self.dev)  # noqa: E731
        self.t_perm = T(perm)
        self.t_pos = T(pos)
        bi = np.arange(B)[:, None]
        # per dof: its group's subtree range (padded dofs -> the dummy's own
        # one-slot range; their values are masked to zero anyway)
        self.d_lo = T(lo[bi, dg])
        self.d_hi = T(hi[bi, dg])
        G1 = G + 1
        off = T(np.arange(B))[:, None] * G1
        self.d_lo_flat = (self.d_lo + off).reshape(-1)
        self.d_hi_flat = (self.d_hi + off).reshape(-1)

    def _sub_sum(self, w):
        B, G = self.B, self.G
        k = w.shape[-1]
        wp = w.gather(1, self.t_perm[..., None].expand(B, G, k))
        P = torch.cat([torch.zeros(B, 1, k, device=w.device, dtype=w.dtype),
                       torch.cumsum(wp, dim=1)], 1)                     # (B, G+1, k)
        out = (P.gather(1, self.d_hi[..., None].expand(-1, -1, k))
               - P.gather(1, self.d_lo[..., None].expand(-1, -1, k)))
        return out * self.vmask[..., None]

    def _anc_sum(self, x):
        B, G, D = self.B, self.G, self.ndof_total
        k = x.shape[-1]
        x = x * self.vmask[..., None]
        diff = torch.zeros(B * (G + 1), k, device=x.device, dtype=x.dtype)
        xf = x.reshape(B * D, k)
        diff.index_add_(0, self.d_lo_flat, xf)
        diff.index_add_(0, self.d_hi_flat, -xf)
        C = torch.cumsum(diff.reshape(B, G + 1, k), dim=1)
        return C.gather(1, self.t_pos[..., None].expand(B, G, k))
