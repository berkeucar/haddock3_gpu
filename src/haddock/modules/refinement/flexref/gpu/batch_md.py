"""The flexref protocol for a BATCH of models on one GPU: md.run_protocol with
batch_tad.TADBatch (one torsion tree per model), batch_pot.BatchPotential
(GPU pair lists, analytic nonbonded forces) and BatchZXCGR for the two EMs.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Docking-refinement
protocol (AI-POLICY.md). Same order of operations, scales and velocity
handling as md.run_protocol (see its docstring and TAD_NOTES); every model
keeps its own seed (AIR partition, ssdihed set from its own start, own
flexible segments/trees, own Maxwell draws from a per-run generator). The
single-model driver stays the readable reference; t_batch_md.py compares the
two.
"""
import time

import numpy as np
import torch

from haddock.modules.sampling.rigidbody.gpu.zxcgr_batch import BatchZXCGR

from . import batch_pot as BP
from . import batch_tad as BT
from . import em as EM
from . import md as MD
from . import schedule as SCH
from . import ssdihed as SSD
from . import tad_topology as TT
from .tad import TADState, rkn4_step


def initial_em_scales(params):
    """Initial EM (flexref.cns stage 0): read_data.cns soft-square defaults,
    class scale ambig_hot, kinter 1, CDIH scale 200 (see md.run_protocol)."""
    return EM.EMScales(kinter=1.0, air_scale=float(params["ambig_hot"]), air_rsw=1.0,
                       air_asym=2.0, air_mrsw=1.0, air_masym=-0.1, air_ceiling=1000.0,
                       cdih_scale=SSD.SS_SCALE)


def final_em_scales(sched):
    last = sched[-1].cycles[-1]
    return EM.EMScales(kinter=1.0, air_scale=last.ambig, air_rsw=last.rsw, air_asym=last.asy,
                       air_mrsw=last.mrsw, air_masym=last.masy, air_ceiling=1000.0,
                       cdih_scale=last.dihedral)


class BatchFlexref:
    def __init__(self, ff, gt, params, X0, seeds, fle, segids=("A", "B"), device="cuda",
                 dtype=torch.float64, pair_dtype=None, seed_rng=0, log=print,
                 list_cut=10.5, check_every=4, fast=True):
        """X0 (B, N, 3) numpy start coordinates (the seletop models), seeds (B,)
        the models' CNS seeds (AIR partition), gt a parity.GPUTerms."""
        self.ff, self.gt, self.p = ff, gt, params
        self.dev, self.dt = torch.device(device), dtype
        self.fle, self.segids = list(fle), list(segids)
        self.nfle = len(fle)
        self.log = log
        X0 = np.asarray(X0, float)
        self.B, self.N = X0.shape[0], X0.shape[1]
        self.sel = TT.Sel(ff.top)
        self.masses = np.full(self.N, MD.SAPROTOCOL_MASS)
        if str(params.get("ssdihed", "none")) == "alphabeta":
            cd = [SSD.build(ff.top.atoms, X0[b], self.segids,
                            float(params.get("error_dih", 10.0))) for b in range(self.B)]
        else:
            cd = [([], [], [], [])] * self.B
        act = np.stack([gt.active(int(s)) for s in seeds])
        # TAD pair lists: cutoff list_cut, checked every `check_every` steps;
        # rebuilt when some atom moved > (list_cut - ctofnb)/4 since the build
        # (half the CNS-style validity radius (list_cut - ctofnb)/2, leaving
        # the other half for the motion between checks); a check that finds
        # a displacement beyond the validity radius is counted as a violation
        self.pot = BP.BatchPotential(gt.fft, gt.air, cd, act, device=device, dtype=dtype,
                                     pair_dtype=pair_dtype, cutnb=list_cut)
        self.valid_tol = (list_cut - gt.fft.nb.roff) / 2.0
        self.check_every = int(check_every)
        self.fast = fast
        self.timing = {}
        self.X = torch.as_tensor(X0, device=self.dev, dtype=dtype)
        self.gen = torch.Generator(device=self.dev).manual_seed(int(seed_rng))
        self.sched = SCH.build_schedule(params, nfle=self.nfle)
        self.records = {}
        self.stats = {"pair_builds": 0, "force_evals": 0, "list_violations": 0,
                      "max_disp_at_check": 0.0}

    # ------------------------------------------------------------------ EM
    def _store5(self, X, mode):
        Xn = X.detach().cpu().numpy()
        return [TT.store5(self.sel, Xn[b], self.segids, self.fle, mode) for b in range(self.B)]

    def em(self, sc, nstep, drop=10.0):
        """Batched CNS `minimize powell` (ZXCGR) over each model's free atoms
        (flex_segment_back fix selection at the current coordinates)."""
        s5 = self._store5(self.X, "back")
        free = np.stack([EM.free_atom_mask(self.ff.top.atoms, s) for s in s5])
        nfree = free.sum(1)
        n = 3 * int(nfree.max())
        fidx = np.zeros((self.B, int(nfree.max())), np.int64)
        fm = np.zeros((self.B, int(nfree.max())), bool)
        for b in range(self.B):
            ii = np.nonzero(free[b])[0]
            fidx[b, :len(ii)] = ii
            fm[b, :len(ii)] = True
        fidx_t = torch.as_tensor(fidx, device=self.dev)
        fm_t = torch.as_tensor(fm, device=self.dev)
        mask3 = np.repeat(fm, 3, axis=1).astype(float)
        X0 = self.X.clone()
        free_t = torch.as_tensor(free, device=self.dev)
        bi = torch.arange(self.B, device=self.dev)[:, None]
        zx = BatchZXCGR(self.B, n)
        for b in range(self.B):
            zx.start([b], 0.0, int(nstep), float(drop), int(3 * nfree[b]))
        pairs = None
        E0 = None
        while True:
            idx = zx.waiting()
            if not idx.size:
                break
            # all problems advance in lock step (same maxfn, never converge
            # early with acc=0): evaluate the whole batch, hand out idx rows
            V = torch.as_tensor(zx.x * mask3, device=self.dev, dtype=self.dt)
            Xc = X0.clone()
            disp = V.reshape(self.B, -1, 3)
            Xc[bi, fidx_t] = X0[bi, fidx_t] + disp * fm_t[..., None]
            if pairs is None or self.pot.needs_rebuild(Xc, pairs, self.valid_tol):
                pairs = self.pot.build_pairs(Xc, "em", free=free_t)
                self.stats["pair_builds"] += 1
            E, F = self.pot.energy_forces(Xc, pairs, sc)
            self.stats["force_evals"] += 1
            if E0 is None:
                E0 = E.detach().cpu().numpy()
            G = -(F[bi, fidx_t] * fm_t[..., None]).reshape(self.B, -1)
            Gn = G.cpu().numpy()
            En = E.cpu().numpy()
            zx.put(idx, En[idx], Gn[idx])
            zx.advance()
        V = torch.as_tensor(zx.x * mask3, device=self.dev, dtype=self.dt)
        Xc = X0.clone()
        Xc[bi, fidx_t] = X0[bi, fidx_t] + V.reshape(self.B, -1, 3) * fm_t[..., None]
        self.X = Xc
        return dict(E0=E0, Efinal=zx.f.copy(), ncalls=zx.ncalls.copy(), ier=zx.ier.copy(),
                    nfree=nfree)

    # ----------------------------------------------------------------- TAD
    def stage(self, st, nstep_override=None):
        _sync(self.dev)
        t_setup = time.time()
        Xn = self.X.detach().cpu().numpy()
        trees = []
        for b in range(self.B):
            s5 = TT.store5(self.sel, Xn[b], self.segids, self.fle, st.tree)
            lab = TT.torsiontop_groups(self.ff.top, s5, self.segids)
            trees.append(TT.build_tree(self.ff, lab))
        cls = BT.TADBatchFast if self.fast else BT.TADBatch
        sysb = cls(trees, self.masses, device=self.dev, dtype=self.dt)
        group = sysb.group
        quat, com, theta = sysb.setup(self.X)
        R, t, a, u = sysb.frames(quat, com, theta)
        S = sysb.motion_subspace(a, u)
        Ig = sysb.inertias(sysb.coords(R, t))
        uu = BT.maxwell_u_batch(sysb, Ig, S, st.t_init, generator=self.gen)
        dq, dc, dth = sysb.ydot_from_u(quat, com, uu)
        state = TADState(quat.clone(), com.clone(), theta.clone(), dq, dc, dth)
        cache = {"pairs": None, "sc": None, "check": False}
        pot = self

        def force_fn(x):
            if cache["pairs"] is not None and cache["check"]:
                cache["check"] = False
                md = float((x.detach() - cache["pairs"]["X0"]).square().sum(-1).max().sqrt())
                pot.stats["max_disp_at_check"] = max(pot.stats["max_disp_at_check"], md)
                if md > pot.valid_tol:
                    pot.stats["list_violations"] += 1
                if md > pot.valid_tol / 2.0:
                    cache["pairs"] = None
            if cache["pairs"] is None:
                cache["pairs"] = pot.pot.build_pairs(x, "tad", group=group)
                pot.stats["pair_builds"] += 1
            pot.stats["force_evals"] += 1
            E, F = pot.pot.energy_forces(x, cache["pairs"], cache["sc"],
                                         bonded_terms=("dihe", "impr"))
            return F, E

        rec = []
        _sync(self.dev)
        t_steps = time.time()
        nsteps = 0
        for cyc in st.cycles:
            cache["sc"] = MD._scales(cyc)
            nst = cyc.nstep if nstep_override is None else min(cyc.nstep, nstep_override)
            for _ in range(nst):
                if nsteps % self.check_every == 0:
                    cache["check"] = True
                info = rkn4_step(sysb, state, cyc.timestep, force_fn, gamma=MD.SAPROTOCOL_FBETA,
                                 T0=cyc.bath)
                nsteps += 1
            _, E, KE = info
            T = sysb.temperature(KE)
            rec.append((cyc.bath, float(T.mean()), float(T.min()), float(T.max())))
        R, t, _, _ = sysb.frames(*state.y)
        self.X = sysb.coords(R, t)
        _sync(self.dev)
        self.timing[st.name] = dict(setup_s=t_steps - t_setup, steps=nsteps,
                                    steps_s=time.time() - t_steps)
        self.records[st.name] = rec
        bad = ~torch.isfinite(self.X).all(-1).all(-1)
        if bad.any():
            raise FloatingPointError(f"non-finite coordinates after {st.name} in models "
                                     f"{torch.nonzero(bad).ravel().tolist()[:10]}")
        return rec

    # ------------------------------------------------------------- protocol
    def run(self, nstep_override=None, nem=None):
        p = self.p
        nemsteps = int(p.get("nemsteps", 200)) if nem is None else nem
        out = {}
        if nemsteps > 0:
            t0 = time.time()
            out["em_initial"] = self.em(initial_em_scales(p), nemsteps)
            _sync(self.dev)
            self.timing["em_initial"] = dict(s=time.time() - t0, calls=nemsteps)
            self.log(f"initial EM done: mean E {np.mean(out['em_initial']['E0']):.1f} -> "
                     f"{np.mean(out['em_initial']['Efinal']):.1f}")
        for st in self.sched:
            rec = self.stage(st, nstep_override)
            self.log(f"{st.name}: last cycle bath {rec[-1][0]:.0f} K, T mean "
                     f"{rec[-1][1]:.0f} [{rec[-1][2]:.0f}, {rec[-1][3]:.0f}]")
        if nemsteps > 0:
            t0 = time.time()
            out["em_final"] = self.em(final_em_scales(self.sched), nemsteps)
            _sync(self.dev)
            self.timing["em_final"] = dict(s=time.time() - t0, calls=nemsteps)
            self.log(f"final EM done: mean E {np.mean(out['em_final']['E0']):.1f} -> "
                     f"{np.mean(out['em_final']['Efinal']):.1f}")
        out["records"] = self.records
        out["stats"] = self.stats
        out["timing"] = self.timing
        return self.X, out


def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()
