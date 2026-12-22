"""The emref protocol for a BATCH of models on one GPU: the three Powell
energy minimisations of ``emref.cns`` with CNS positional harmonic restraints.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Docking-refinement
protocol, energy terms, restraint logic and CNS parameter handling
(AI-POLICY.md): every formula below is the agent's reading of ``emref.cns`` +
``flex_segment_back.cns`` as configured for the campaign and MUST be checked by
a scientist. See runs/emref/eval/REPORT.md ("For human review") for what was
compared with CNS and how.

What ``emref.cns`` does (energy-minimisation section, lines 254-318):

* No dynamics: emref is three ``minimize powell nstep=$nemsteps drop=10``
  calls, no velocities, no temperature (grep-confirmed). The GPU therefore
  reuses the CNS-faithful ZXCGR conjugate-gradient minimiser
  (rigidbody.gpu.zxcgr_batch.BatchZXCGR; flexref.gpu.em.zxcgr_minimize).
* The energy = the FULL force field: bond + angle + dihe + impr + vdw + elec +
  noe(AIR), electrostatics in CONSTANT dielectric with the CNS shifted-
  potential truncation (``dielec = cdie``, energy.NBSettings elec_mode
  "cdie_shift"; emref differs from flexref here). igroup weights are all 1
  during EM (``interaction (not ...)(not ...) weight * 1``), i.e. kinter = 1.
  ssdihed = none and dihedrals_on = false in the campaign, so there is no CDIH
  term.
* AIR: the main ``noe`` block of emref.cns -- scale = ambig_scale (50),
  soft-square sqexponent 2 / soexponent 1, rswitch 0.5, asymptote 0.1,
  msoexponent 1, mrswitch 0.5, masymptote -0.1. Both modules use
  the shared CNS working set (gt.active(seed)), including redraws when
  a partition is empty. The campaign uses npart=2.
* Fixed atoms: ``fix (not all)`` then ``fix (resn SHA)``; a molecule with no
  flexible segments (nseg = 0) also has its heavy atoms fixed. In the campaign
  there are no SHA/shape beads and both molecules use automatic semi-flexible
  segments (nseg = -1), so EVERY atom is free; the harmonic restraints shape
  the motion. check_supported refuses anything else.
* Harmonic positional restraints (``restraints harmonic exponent=2``), toward
  the INPUT coordinates (``do (refx=x) (all)`` once, before EM1; EM2 does NOT
  reset the reference). Energy per restrained atom = k (|r - r0|)^2 (CNS full
  force constant, not k/2 -- flagged for human review). Schedule:
    EM1: k = 5 on heavy, non-water, non-(ANI/DAN/XAN) atoms NOT in a
         flexible segment (store5); 0 on H, water, and flexible segments.
    EM2: k = 1 on backbone atoms (CNS ``name CA or BB or BB# or C or N or P or
         C# or C##``; for all-atom proteins = {N, CA, C}) NOT in a flexible
         segment.
    EM3: ``flag excl harm`` -- no restraint.

The single-model readable reference for the energy/minimiser is
flexref.gpu.em; this module batches it (one ZXCGR state per model, one pair
list build per batch step) with batch_pot.BatchPotential (which handles the
cdie_shift electrostatics on its PyTorch path -- the Triton kernel is
rdie-only and is left untouched).
"""
import re
import time

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import batch_pot as BP
from haddock.modules.refinement.flexref.gpu import em as EM
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
from haddock.modules.refinement.emref.gpu.zxcgr_torch import TorchBatchZXCGR
from haddock.modules.sampling.rigidbody.gpu.zxcgr_batch import BatchZXCGR


WATER_RESN = ("WAT", "HOH", "TIP", "TIP3", "TIP4", "TIP5")
ION_RESN = ("ANI", "DAN", "XAN")
# EM2 backbone names, with CNS "#" = one-or-more digits (NOT fnmatch "*").
_BB_EXACT = {"CA", "C", "N", "P", "BB"}
_BB_RE = re.compile(r"(BB\d+|C\d+|C\d\d)$")


def _heavy(names):
    return np.array([not str(n).strip().upper().startswith("H") for n in names])


def _is_water(resn):
    r = np.array([s.strip().upper() for s in resn])
    return np.isin(r, [w.upper() for w in WATER_RESN]) | np.array(
        [s.startswith("TIP") for s in r])


def backbone_mask(names):
    """CNS ``name CA or BB or BB# or C or N or P or C# or C##``."""
    out = np.zeros(len(names), bool)
    for k, n in enumerate(names):
        u = str(n).strip().upper()
        out[k] = u in _BB_EXACT or bool(_BB_RE.match(u))
    return out


class BatchEmref:
    """emref.cns energy minimisation for a batch of models sharing a topology.

    gt: flexref.gpu.parity.GPUTerms built with dielec=cdie (elec_mode
    "cdie_shift"). X0 (B, N, 3) input coordinates (original flexref models).
    seeds (B,): each model's CNS seed (AIR partition). fle: fully-flexible
    segments [(start, end, segid)] (empty in the campaign)."""

    def __init__(self, gt, params, X0, seeds, fle, segids=("A", "B"),
                 device="cuda", dtype=torch.float64, pair_dtype=None, log=print,
                 list_cut=10.5):
        self.gt = gt
        self.p = params
        self.ff = gt.ff
        self.dev = torch.device(device)
        self.dt = dtype
        self.segids = list(segids)
        self.log = log
        X0 = np.asarray(X0, float)
        self.B, self.N = X0.shape[0], X0.shape[1]
        atoms = self.ff.top.atoms
        names = np.array([str(n).strip().upper() for n in atoms.name])
        resn = np.array([str(r).strip().upper() for r in atoms.resname])
        seg = np.array(atoms.segid)
        self.sel = TT.Sel(self.ff.top)

        # --- only the campaign configuration is supported ---------------
        if not set(seg) <= set(self.segids):
            raise NotImplementedError(f"emref gpu: segments {sorted(set(seg))} != A/B")
        if (resn == "SHA").any():
            raise NotImplementedError("emref gpu: shape (SHA) beads not supported")
        if _is_water(resn).any():
            raise NotImplementedError("emref gpu: explicit water not supported")
        for n, sg in ((1, self.segids[0]), (2, self.segids[1])):
            if int(params.get(f"nseg{n}", -1)) == 0:
                raise NotImplementedError(
                    f"emref gpu: molecule {n} is rigid (nseg{n}=0); only automatic "
                    "semi-flexible segments (nseg=-1) are implemented")

        # --- per-model flexible segments (flex_segment_back.cns, store5) -
        self.s5 = [TT.store5(self.sel, X0[b], self.segids, list(fle), "back")
                   for b in range(self.B)]

        # --- free atoms: everything (no SHA, no rigid molecule) ----------
        self.free = np.ones((self.B, self.N), bool)

        # --- harmonic force-constant maps per stage (B, N) ---------------
        heavy = _heavy(names)
        water = _is_water(resn)
        ion = np.isin(resn, ION_RESN)
        bb = backbone_mask(names)
        harm_eligible1 = heavy & ~water & ~ion           # EM1 base selection
        harm_eligible2 = bb                               # EM2 base selection
        k1 = np.zeros((self.B, self.N))
        k2 = np.zeros((self.B, self.N))
        for b in range(self.B):
            flex = self.s5[b] != 0
            k1[b] = 5.0 * (harm_eligible1 & ~flex)
            k2[b] = 1.0 * (harm_eligible2 & ~flex)
        self.k1 = torch.as_tensor(k1, device=self.dev, dtype=self.dt)
        self.k2 = torch.as_tensor(k2, device=self.dev, dtype=self.dt)

        # --- potential (cdie via gt.fft) and AIR working set -------------
        act = np.stack([gt.active(int(s)) for s in seeds])
        self.pot = BP.BatchPotential(gt.fft, gt.air, [([], [], [], [])] * self.B, act,
                                     device=device, dtype=dtype, pair_dtype=pair_dtype,
                                     cutnb=list_cut)
        # compact (int32, chunk-filtered) pair lists: emref frees every atom,
        # so its lists are ~10x flexref's (validation 1/3: OOM at 6.4k atoms)
        self.pot.compact_pairs = True
        self.valid_tol = (list_cut - gt.fft.nb.roff) / 2.0
        # minimiser: device-resident ZXCGR (zxcgr_torch; same arithmetic as
        # the host BatchZXCGR) unless H3GPU_HOST_ZXCGR=1
        import os
        self.host_zxcgr = os.environ.get("H3GPU_HOST_ZXCGR") == "1"
        self.prof = os.environ.get("H3GPU_PROFILE") == "1"
        self.stats = []
        # emref main-noe soft-square parameters + ambig_scale
        self.sc = EM.EMScales(kinter=1.0, air_scale=float(params["ambig_scale"]),
                              air_rsw=0.5, air_asym=0.1, air_mrsw=0.5, air_masym=-0.1,
                              air_ceiling=1000.0, cdih_scale=0.0)
        self.X0ref = torch.as_tensor(X0, device=self.dev, dtype=dtype)  # harmonic ref
        self.X = self.X0ref.clone()
        self.nemsteps = int(params.get("nemsteps", 200))

    # ------------------------------------------------------------------ EM
    def em_stage(self, harm_k, nstep, drop=10.0, sc=None):
        """One CNS ``minimize powell`` over the free atoms, batched with ZXCGR.

        harm_k: (B, N) harmonic force constants toward self.X0ref, or None.
        sc: EMScales override (defaults to the emref main-noe scales); used
        with kinter=0 for the cosmetic calc_free-ene internal energy.
        Mirrors flexref.gpu.batch_md.BatchFlexref.em; the only additions are
        the harmonic energy/force and the emref free mask / EMScales."""
        if nstep <= 0:
            return
        if self.host_zxcgr:
            return self._em_stage_host(harm_k, nstep, drop, sc)
        sc = self.sc if sc is None else sc
        dev = self.dev
        free = self.free
        nfree = free.sum(1)
        S = int(nfree.max())
        allfree = bool(free.all())
        fidx = np.zeros((self.B, S), np.int64)
        fm = np.zeros((self.B, S), bool)
        for b in range(self.B):
            ii = np.nonzero(free[b])[0]
            fidx[b, :len(ii)] = ii
            fm[b, :len(ii)] = True
        fidx_t = torch.as_tensor(fidx, device=dev)
        fm_t = torch.as_tensor(fm, device=dev)
        mask3 = fm_t.repeat_interleave(3, dim=1).to(self.dt)
        X0 = self.X.clone()
        free_t = torch.as_tensor(free, device=dev)
        bi = torch.arange(self.B, device=dev)[:, None]
        zx = TorchBatchZXCGR(self.B, 3 * S, device=dev, dtype=self.dt)
        zx.start_all(0.0, int(nstep), float(drop), 3 * nfree)
        pairs = None
        nev = nbuild = 0
        t_build = t_eval = t_zx = 0.0
        sync = torch.cuda.synchronize if (self.prof and dev.type == "cuda") else (lambda: None)
        t_start = time.time()
        while True:
            t0 = time.time()
            idx = zx.waiting()
            if not idx.size:
                break
            V = zx.x * mask3
            if allfree:
                Xc = X0 + V.reshape(self.B, -1, 3)
            else:
                Xc = X0.clone()
                Xc[bi, fidx_t] = X0[bi, fidx_t] + V.reshape(self.B, -1, 3) * fm_t[..., None]
            if pairs is None or self.pot.needs_rebuild(Xc, pairs, self.valid_tol):
                sync()
                tb = time.time()
                pairs = None
                pairs = self.pot.build_pairs(Xc, "em", free=free_t)
                sync()
                t_build += time.time() - tb
                nbuild += 1
            te = time.time()
            E, F = self.pot.energy_forces(Xc, pairs, sc)
            if harm_k is not None:
                d = Xc - self.X0ref
                E = E + (harm_k[..., None] * d * d).sum(dim=(1, 2))
                F = F - 2.0 * harm_k[..., None] * d
            if allfree:
                G = -F.reshape(self.B, -1)
            else:
                G = -(F[bi, fidx_t] * fm_t[..., None]).reshape(self.B, -1)
            En = E.detach().cpu().numpy()
            t_eval += time.time() - te
            tz = time.time()
            zx.put(idx, En[idx], G)
            zx.advance()
            t_zx += time.time() - tz
            nev += 1
        V = zx.x * mask3
        if allfree:
            Xc = X0 + V.reshape(self.B, -1, 3)
        else:
            Xc = X0.clone()
            Xc[bi, fidx_t] = X0[bi, fidx_t] + V.reshape(self.B, -1, 3) * fm_t[..., None]
        self.X = Xc
        npairs = int(pairs["n"]) if pairs is not None else 0
        self.stats.append(dict(nev=nev, nbuild=nbuild, t=time.time() - t_start,
                               t_build=t_build, t_eval=t_eval, t_zx=t_zx, npairs=npairs,
                               ncalls_max=int(zx.ncalls.max()), syncs=zx.n_sync))
        del pairs

    def _em_stage_host(self, harm_k, nstep, drop=10.0, sc=None):
        """The original host-numpy BatchZXCGR driver (H3GPU_HOST_ZXCGR=1),
        kept as the reference for the device-resident one."""
        sc = self.sc if sc is None else sc
        dev = self.dev
        free = self.free
        nfree = free.sum(1)
        S = int(nfree.max())
        fidx = np.zeros((self.B, S), np.int64)
        fm = np.zeros((self.B, S), bool)
        for b in range(self.B):
            ii = np.nonzero(free[b])[0]
            fidx[b, :len(ii)] = ii
            fm[b, :len(ii)] = True
        fidx_t = torch.as_tensor(fidx, device=dev)
        fm_t = torch.as_tensor(fm, device=dev)
        mask3 = np.repeat(fm, 3, axis=1).astype(float)
        X0 = self.X.clone()
        free_t = torch.as_tensor(free, device=dev)
        bi = torch.arange(self.B, device=dev)[:, None]
        n = 3 * S
        zx = BatchZXCGR(self.B, n)
        for b in range(self.B):
            zx.start([b], 0.0, int(nstep), float(drop), int(3 * nfree[b]))
        pairs = None
        while True:
            idx = zx.waiting()
            if not idx.size:
                break
            V = torch.as_tensor(zx.x * mask3, device=dev, dtype=self.dt)
            Xc = X0.clone()
            disp = V.reshape(self.B, -1, 3)
            Xc[bi, fidx_t] = X0[bi, fidx_t] + disp * fm_t[..., None]
            if pairs is None or self.pot.needs_rebuild(Xc, pairs, self.valid_tol):
                pairs = self.pot.build_pairs(Xc, "em", free=free_t)
            E, F = self.pot.energy_forces(Xc, pairs, sc)
            if harm_k is not None:
                d = Xc - self.X0ref
                E = E + (harm_k[..., None] * d * d).sum(dim=(1, 2))
                F = F - 2.0 * harm_k[..., None] * d
            G = -(F[bi, fidx_t] * fm_t[..., None]).reshape(self.B, -1)
            zx.put(idx, E.detach().cpu().numpy()[idx], G.detach().cpu().numpy()[idx])
            zx.advance()
        V = torch.as_tensor(zx.x * mask3, device=dev, dtype=self.dt)
        Xc = X0.clone()
        Xc[bi, fidx_t] = X0[bi, fidx_t] + V.reshape(self.B, -1, 3) * fm_t[..., None]
        self.X = Xc

    def run(self):
        t0 = time.time()
        self.em_stage(self.k1, self.nemsteps)      # EM1: harm = 5 (heavy, non-flex)
        self.em_stage(self.k2, self.nemsteps)      # EM2: harm = 1 (backbone, non-flex)
        self.em_stage(None, self.nemsteps)         # EM3: no harmonic restraint
        self.log(f"[gpu] emref EM (3 stages x {self.nemsteps}) {time.time() - t0:.0f}s")
        for k, st in enumerate(self.stats[-3:], 1):
            self.log(f"[gpu]   EM{k}: {st['nev']} evals (max ncalls {st['ncalls_max']}), "
                     f"{st['nbuild']} list builds, {st['npairs'] / 1e6:.0f}M pairs; "
                     f"{st['t']:.1f}s = build {st['t_build']:.1f} + eval {st['t_eval']:.1f} "
                     f"+ zxcgr {st['t_zx']:.1f} (+rest); {st['syncs']} zx syncs")
        return self.X
