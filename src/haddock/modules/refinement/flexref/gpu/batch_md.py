"""The flexref protocol for a BATCH of models on one GPU: md.run_protocol with
batch_tad.TADBatch (one torsion tree per model), batch_pot.BatchPotential
(GPU pair lists, analytic nonbonded forces) and BatchZXCGR for the two EMs.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Docking-refinement
protocol (AI-POLICY.md). Same order of operations, scales and velocity
handling as md.run_protocol (see its docstring and TAD_NOTES); every model
keeps its own seed (AIR partition, ssdihed set from its own start, own
flexible segments/trees, own CNS Cartesian velocity stream). The
single-model driver stays the readable reference; t_batch_md.py compares the
two.
"""
import os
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


TAD_DEFAULT = "tree"


def initial_em_scales(params):
    """Initial EM (flexref.cns stage 0): read_data.cns soft-square defaults,
    class scale ambig_hot, kinter 1, CDIH scale 200 (see md.run_protocol)."""
    return EM.EMScales(kinter=1.0, air_scale=float(params["ambig_hot"]), air_rsw=1.0,
                       air_asym=2.0, air_mrsw=1.0, air_masym=-0.1, air_ceiling=1000.0,
                       cdih_scale=SSD.SS_SCALE)


def final_em_scales(sched, params):
    return MD.final_em_scales(sched, initial_em_scales(params))


class BatchFlexref:
    def __init__(self, ff, gt, params, X0, seeds, fle, segids=("A", "B"), device="cuda",
                 dtype=torch.float64, pair_dtype=None, log=print,
                 list_cut=10.5, check_every=4, fast=True, graphs=None):
        """X0 (B, N, 3) numpy start coordinates (the seletop models), seeds (B,)
        the models' CNS seeds (AIR partition and velocities), gt a parity.GPUTerms."""
        self.ff, self.gt, self.p = ff, gt, params
        self.dev, self.dt = torch.device(device), dtype
        self.fle, self.segids = list(fle), list(segids)
        self.nfle = len(fle)
        self.log = log
        X0 = np.asarray(X0, float)
        self.B, self.N = X0.shape[0], X0.shape[1]
        if len(seeds) != self.B:
            raise ValueError("expected one CNS seed per flexref model")
        self.sel = TT.Sel(ff.top)
        self.masses = np.full(self.N, MD.SAPROTOCOL_MASS)
        if str(params.get("ssdihed", "none")) == "alphabeta":
            cd = [SSD.build(ff.top.atoms, X0[b], self.segids,
                            float(params.get("error_dih", 10.0))) for b in range(self.B)]
        else:
            cd = [([], [], [], [])] * self.B
        masks, self.streams = zip(*(gt.partition.draw(s) for s in seeds))
        act = np.stack(masks)
        self._hot_trees = None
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
        # CUDA graphs: one captured RKN4 step per cycle (scales are constants
        # of the graph); default on for CUDA, falls back to eager on failure
        self.graphs = (self.dev.type == "cuda") if graphs is None else bool(graphs)
        self.timing = {}
        self.X = torch.as_tensor(X0, device=self.dev, dtype=dtype)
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
        # Only physical atoms have destinations. Even a zero displacement
        # through a padded index can overwrite a real update to atom zero.
        rows, atoms = np.nonzero(free)
        slots = np.arange(len(rows)) - (np.cumsum(nfree) - nfree)[rows]
        row, atom, slot = (torch.as_tensor(a, device=self.dev) for a in (rows, atoms, slots))
        X0 = self.X.clone()
        free_t = torch.as_tensor(free, device=self.dev)
        zx = BatchZXCGR(self.B, n)

        def coordinates():
            disp = torch.as_tensor(zx.x, device=self.dev, dtype=self.dt).view(self.B, -1, 3)
            trial = X0.clone()
            trial[row, atom] = X0[row, atom] + disp[row, slot]
            return trial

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
            Xc = coordinates()
            if pairs is None or self.pot.needs_rebuild(Xc, pairs, self.valid_tol):
                pairs = self.pot.build_pairs(Xc, "em", free=free_t)
                self.stats["pair_builds"] += 1
            E, F = self.pot.energy_forces(Xc, pairs, sc)
            self.stats["force_evals"] += 1
            if E0 is None:
                E0 = E.detach().cpu().numpy()
            G = F.new_zeros((self.B, n // 3, 3))
            G[row, slot] = -F[row, atom]
            Gn = G.view(self.B, n).cpu().numpy()
            En = E.cpu().numpy()
            zx.put(idx, En[idx], Gn[idx])
            zx.advance()
        self.X = coordinates()
        return dict(E0=E0, Efinal=zx.f.copy(), ncalls=zx.ncalls.copy(), ier=zx.ier.copy(),
                    nfree=nfree)

    # ----------------------------------------------------------------- TAD
    def stage(self, st, nstep_override=None):
        _sync(self.dev)
        t_setup = time.time()
        # Only cool1 immediately following hightemp retains its topology.
        # Always rebuild frames at the actual coordinates of this stage.
        trees = self._hot_trees if st.name == "cool1" else None
        self._hot_trees = None
        new_topology = trees is None
        if new_topology:
            trees = [MD.build_tree(self.ff, self.sel, x, self.segids, self.fle, st.tree)[0]
                     for x in self.X.detach().cpu().numpy()]
        # TAD bookkeeping: "tree" (prefix-sum tree sums, TADBatchTree),
        # "fast" (dense 0/1 ancestor products, TADBatchFast) or the plain
        # TADBatch; H3GPU_TAD overrides the default
        kind = os.environ.get("H3GPU_TAD", TAD_DEFAULT) if self.fast else "dense"
        cls = {"tree": BT.TADBatchTree, "fast": BT.TADBatchFast, "dense": BT.TADBatch}[kind]
        self.tad_kind = kind
        sysb = cls(trees, self.masses, device=self.dev, dtype=self.dt)
        group = sysb.group
        self.pot.set_tad_subset(group)
        state = MD.stage_state(sysb, self.X, self.ff.top.bonds, self.streams,
                               st.t_init, st.cycles, new_topology=new_topology)
        pot = self
        hold = {"static": None, "sc": None}
        # Optional development observer. Its device copies replay inside
        # the graph. Compare only after a real step, never during warm-up.
        factory = getattr(type(self), "neighbor_probe", None)
        probe = factory(self, st.name, group) if factory else None

        def current_x():
            R_, t_, _, _ = sysb.frames(*state.y)
            return sysb.coords(R_, t_)

        def rebuild(x):
            """New pair list copied into the fixed-capacity buffers; True if
            the buffers had to grow (a captured graph is then stale)."""
            tr = time.time()
            pr = pot.pot.build_pairs(x, "tad", group=group)
            pot.stats["pair_builds"] += 1
            hold["static"], realloc = pot.pot.to_static(pr, hold["static"])
            _sync(pot.dev)
            pot.stats["rebuild_s"] = pot.stats.get("rebuild_s", 0.0) + time.time() - tr
            pot.stats["npairs_max"] = max(pot.stats.get("npairs_max", 0), int(pr["n"]))
            return realloc

        def force_fn(x):
            if probe:
                probe.position(x)
            pot.stats["force_evals"] += 1
            # TAD needs forces only; bonded terms restricted to those not
            # internal to a rigid group in some model (set_tad_subset)
            E, F = pot.pot.energy_forces(x, hold["static"], hold["sc"],
                                         bonded_terms=("bond", "angle", "dihe", "impr"),
                                         energy=False, bonded_subset=True)
            return F, E

        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.dev)
        st0 = {k: self.stats.get(k, 0) for k in ("pair_builds", "graph_captures", "rebuild_s")}
        rebuild(current_x())
        cap0 = self.stats.get("graph_capture_s", 0.0)
        rec = []
        _sync(self.dev)
        t_steps = time.time()
        nsteps = 0
        for cyc in st.cycles:
            hold["sc"] = MD._scales(cyc)
            pot.pot.nb_prm(hold["sc"].kinter)        # outside any graph capture
            nst = cyc.nstep if nstep_override is None else min(cyc.nstep, nstep_override)
            stepper = None
            for _ in range(nst):
                if nsteps and nsteps % self.check_every == 0:
                    x = current_x()
                    md = float((x - hold["static"]["X0"]).square().sum(-1).max().sqrt())
                    self.stats["max_disp_at_check"] = max(self.stats["max_disp_at_check"], md)
                    if md > self.valid_tol:
                        self.stats["list_violations"] += 1
                    if md > self.valid_tol / 2.0 and rebuild(x):
                        stepper = None
                if self.graphs:
                    if stepper is None:
                        try:
                            tc = time.time()
                            stepper = GraphStepper(sysb, state, cyc.timestep, force_fn,
                                                   MD.SAPROTOCOL_FBETA, cyc.bath)
                            _sync(self.dev)
                            self.stats["graph_captures"] = self.stats.get("graph_captures", 0) + 1
                            self.stats["graph_capture_s"] = (self.stats.get("graph_capture_s", 0.0)
                                                             + time.time() - tc)
                        except FloatingPointError:
                            raise
                        except Exception as exc:          # pragma: no cover (GPU only)
                            sysb.check_solves()
                            self.graphs = False
                            if probe:
                                probe.slot = 0
                            self.log(f"CUDA graph capture failed ({type(exc).__name__}: "
                                     f"{exc}); continuing eagerly")
                    if stepper is not None:
                        info = stepper.step()
                        sysb.check_solves()
                        if probe:
                            probe.inspect(hold["static"], hold["sc"].kinter)
                        nsteps += 1
                        continue
                info = rkn4_step(sysb, state, cyc.timestep, force_fn, gamma=MD.SAPROTOCOL_FBETA,
                                 T0=cyc.bath)
                if probe:
                    probe.inspect(hold["static"], hold["sc"].kinter)
                nsteps += 1
            if cyc.cooling:
                # CNS energy end uses all interactions at the new positions.
                # The TAD pair list omits intra-group pairs and the RKN
                # return value describes the beginning of the last step.
                MD.check_cooling_energy(self.pot.cooling_energy(current_x(), hold["sc"]))
            if nst <= 0:
                continue
            _, E, KE = info
            T = sysb.temperature(KE)
            rec.append((cyc.bath, float(T.mean()), float(T.min()), float(T.max())))
            del stepper
        if probe:
            probe.finish(nsteps)
        R, t, _, _ = sysb.frames(*state.y)
        self.X = sysb.coords(R, t)
        _sync(self.dev)
        self.timing[st.name] = dict(setup_s=t_steps - t_setup, steps=nsteps,
                                    steps_s=time.time() - t_steps,
                                    capture_s=self.stats.get("graph_capture_s", 0.0) - cap0)
        for k, v in st0.items():
            self.timing[st.name][k] = self.stats.get(k, 0) - v
        if self.dev.type == "cuda":
            self.timing[st.name]["peak_alloc_gib"] = torch.cuda.max_memory_allocated(self.dev) / 2 ** 30
            self.timing[st.name]["peak_resv_gib"] = torch.cuda.max_memory_reserved(self.dev) / 2 ** 30
        self.records[st.name] = rec
        bad = ~torch.isfinite(self.X).all(-1).all(-1)
        if bad.any():
            raise FloatingPointError(f"non-finite coordinates after {st.name} in models "
                                     f"{torch.nonzero(bad).ravel().tolist()[:10]}")
        if st.name == "hightemp":
            self._hot_trees = trees
        return rec

    # ------------------------------------------------------------- protocol
    def run(self, nstep_override=None, nem=None):
        self._hot_trees = None
        p = self.p
        nemsteps = int(p.get("nemsteps", 200)) if nem is None else nem
        out = {}
        if nemsteps > 0:
            t0 = time.time()
            if self.dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.dev)
            out["em_initial"] = self.em(initial_em_scales(p), nemsteps)
            _sync(self.dev)
            self.timing["em_initial"] = dict(s=time.time() - t0, calls=nemsteps)
            if self.dev.type == "cuda":
                self.timing["em_initial"]["peak_resv_gib"] = torch.cuda.max_memory_reserved(self.dev) / 2 ** 30
            self.log(f"initial EM done: mean E {np.mean(out['em_initial']['E0']):.1f} -> "
                     f"{np.mean(out['em_initial']['Efinal']):.1f}")
        for st in self.sched:
            rec = self.stage(st, nstep_override)
            if not rec:
                self.log(f"{st.name}: zero integration steps per cycle")
                continue
            self.log(f"{st.name}: last cycle bath {rec[-1][0]:.0f} K, T mean "
                     f"{rec[-1][1]:.0f} [{rec[-1][2]:.0f}, {rec[-1][3]:.0f}]; "
                     + timing_summary({st.name: self.timing[st.name]}))
        if nemsteps > 0:
            t0 = time.time()
            if self.dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.dev)
            out["em_final"] = self.em(final_em_scales(self.sched, p), nemsteps)
            _sync(self.dev)
            self.timing["em_final"] = dict(s=time.time() - t0, calls=nemsteps)
            if self.dev.type == "cuda":
                self.timing["em_final"]["peak_resv_gib"] = torch.cuda.max_memory_reserved(self.dev) / 2 ** 30
            self.log(f"final EM done: mean E {np.mean(out['em_final']['E0']):.1f} -> "
                     f"{np.mean(out['em_final']['Efinal']):.1f}")
        out["records"] = self.records
        out["stats"] = self.stats
        out["timing"] = self.timing
        return self.X, out


def timing_summary(timing):
    """One line per stage: ms/step (excluding graph capture), setup, capture,
    pair rebuilds and their time, peak memory (allocated/reserved GiB)."""
    out = []
    for k, t in timing.items():
        if "steps" not in t:
            out.append(f"{k} {t.get('s', 0):.0f}s (mem {t.get('peak_resv_gib', 0):.1f} GiB)")
            continue
        ms = (t["steps_s"] - t.get("capture_s", 0.0)) / max(1, t["steps"]) * 1e3
        out.append(f"{k} {t['steps']} steps {ms:.0f} ms/step (setup {t['setup_s']:.0f}s, "
                   f"captures {t.get('graph_captures', 0)}/{t.get('capture_s', 0):.0f}s, "
                   f"rebuilds {t.get('pair_builds', 0)}/{t.get('rebuild_s', 0):.0f}s, "
                   f"mem {t.get('peak_alloc_gib', 0):.1f}/{t.get('peak_resv_gib', 0):.1f} GiB)")
    return "; ".join(out)


def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


class GraphStepper:
    """One RKN4 step of a TADBatch captured as a CUDA graph.

    The live TADState tensors are the graph's static inputs: the captured step
    computes the new positions/velocities and copies them back into those same
    tensors, so after every replay ``state`` is current. The pair list lives in
    fixed-capacity buffers (BatchPotential.to_static) that are refilled in
    place on a rebuild; scales/bath/timestep are constants of the capture (one
    capture per cycle). Arithmetic is exactly rkn4_step's."""

    def __init__(self, sysb, state, h, force_fn, gamma, T0, warmup=2):
        # warm-up on a side stream with copies (lazy cuBLAS/cusolver init,
        # autograd), not touching the live state
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                tmp = TADState(*[t.clone() for t in state.y], *[t.clone() for t in state.yd])
                rkn4_step(sysb, tmp, h, force_fn, gamma=gamma, T0=T0)
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            tmp = TADState(*state.y, *state.yd)
            self.info = rkn4_step(sysb, tmp, h, force_fn, gamma=gamma, T0=T0)
            for dst, src in zip(state.y, tmp.y):
                dst.copy_(src)
            for dst, src in zip(state.yd, tmp.yd):
                dst.copy_(src)

    def step(self):
        self.g.replay()
        return self.info
