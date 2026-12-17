"""Pair-kernel variants on real TAD pair lists (dev pair, B models), written by
an AI agent; diagnostic. For each tree (fle / side / back) builds the static
pair buffers exactly as batch_md.stage does, then times
kernels_triton.pair_nonbonded (forces only, as in TAD) for launch shapes,
atomic memory semantics and the segmented-scan i-side reduction, plus the
PyTorch path and an energy-only launch (no atomics). Every variant's forces
are compared with the default variant's. Writes the fastest variant whose
forces agree to <out>/kernel_choice.json.

  t_kernel_bench.py --pair P --work W --out DIR [--B 400] [--reps 5]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import try_dev as TD  # noqa: E402

from haddock.modules.refinement.flexref.gpu import batch_md as BM  # noqa: E402
from haddock.modules.refinement.flexref.gpu import batch_tad as BT  # noqa: E402
from haddock.modules.refinement.flexref.gpu import kernels_triton as KT  # noqa: E402
from haddock.modules.refinement.flexref.gpu import md as MD  # noqa: E402
from haddock.modules.refinement.flexref.gpu import tad_topology as TT  # noqa: E402

VARIANTS = [
    dict(block=512, num_warps=4, sem="acq_rel", scan=True),     # default so far
    dict(block=512, num_warps=4, sem="relaxed", scan=True),
    dict(block=512, num_warps=4, sem="relaxed", scan=False),
    dict(block=512, num_warps=4, sem="acq_rel", scan=False),
    dict(block=256, num_warps=4, sem="relaxed", scan=True),
    dict(block=128, num_warps=4, sem="relaxed", scan=True),
    dict(block=1024, num_warps=8, sem="relaxed", scan=True),
    dict(block=256, num_warps=2, sem="relaxed", scan=False),
]


def timeit(fn, reps):
    fn()
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=400)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    TD.refuse_validation(a.pair)
    torch.set_num_threads(8)
    a.models = 0
    PAR, rbp, work, params, names, seeds, run = TD.setup(a)
    gt, models, X0, fle, st = TD.load(a, PAR, work, params, names)
    B = min(a.B, len(models))
    bf = BM.BatchFlexref(gt.ff, gt, params, X0[:B], [seeds[k] for k in models[:B]], fle,
                         device="cuda", pair_dtype=torch.float32, seed_rng=7, log=print)
    pot = bf.pot
    X = bf.X
    Xn = X.detach().cpu().numpy()
    res = {}
    for st0 in bf.sched[1:]:                  # cool1 (fle), cool2 (side), cool3 (back)
        trees = []
        for b in range(B):
            s5 = TT.store5(bf.sel, Xn[b], bf.segids, bf.fle, st0.tree)
            trees.append(TT.build_tree(bf.ff, TT.torsiontop_groups(bf.ff.top, s5, bf.segids)))
        sysb = BT.TADBatchFast(trees, bf.masses, device="cuda", dtype=torch.float64)
        pr = pot.build_pairs(X, "tad", group=sysb.group)
        static, _ = pot.to_static(pr)
        sc = MD._scales(st0.cycles[-1])
        prm = pot.nb_prm(sc.kinter)
        args = (X, static["b"], static["i"], static["j"], static["is14"], static["intra"],
                static["valid"], pot.ti32, pot.qc, pot.tab6, pot.T, prm, B, pot.N, pot.pdt)
        P = int(static["b"].shape[0])
        print(f"== {st0.name} ({st0.tree}): {static['n']} pairs ({P} with padding), "
              f"{static['n'] / B:.0f} per model", flush=True)
        _, Fref = KT.pair_nonbonded(*args, energy=False, forces=True, **VARIANTS[0])
        rows = []
        for v in VARIANTS:
            ms = timeit(lambda: KT.pair_nonbonded(*args, energy=False, forces=True, **v), a.reps)
            _, F = KT.pair_nonbonded(*args, energy=False, forces=True, **v)
            d = float((F - Fref).abs().max() / Fref.abs().max())
            rows.append(dict(v, ms=ms, ns_per_pair=ms * 1e6 / max(1, static["n"]), rel_dF=d))
            print(f"  {v}: {ms:8.2f} ms  ({ms * 1e6 / static['n']:.2f} ns/pair)  rel dF {d:.1e}",
                  flush=True)
        # symmetric list (both orders, sorted by model then i): no j-side atomics
        n = static["n"]
        key = torch.cat([static["b"][:n] * pot.N + static["i"][:n],
                         static["b"][:n] * pot.N + static["j"][:n]])
        order = torch.argsort(key, stable=True)
        sym = {k: torch.cat([static[k][:n], static[k][:n]])[order]
               for k in ("b", "is14", "intra", "valid")}
        sym["i"] = torch.cat([static["i"][:n], static["j"][:n]])[order]
        sym["j"] = torch.cat([static["j"][:n], static["i"][:n]])[order]
        sargs = (X, sym["b"], sym["i"], sym["j"], sym["is14"], sym["intra"], sym["valid"],
                 pot.ti32, pot.qc, pot.tab6, pot.T, prm, B, pot.N, pot.pdt)
        for v in (dict(block=512, num_warps=4, sem="relaxed", scan=True, jside=False),
                  dict(block=1024, num_warps=8, sem="relaxed", scan=True, jside=False),
                  dict(block=512, num_warps=4, sem="acq_rel", scan=True, jside=False)):
            ms = timeit(lambda: KT.pair_nonbonded(*sargs, energy=False, forces=True, **v), a.reps)
            _, F = KT.pair_nonbonded(*sargs, energy=False, forces=True, **v)
            d = float((F - Fref).abs().max() / Fref.abs().max())
            print(f"  SYMMETRIC {v}: {ms:8.2f} ms  rel dF {d:.1e}", flush=True)
            rows.append(dict(v, ms=ms, ns_per_pair=ms * 1e6 / max(1, n), rel_dF=d, sym=True))
        del sym, sargs, order, key
        ms = timeit(lambda: KT.pair_nonbonded(*args, energy=True, forces=False,
                                              **VARIANTS[1]), a.reps)
        print(f"  energy only (no atomics): {ms:8.2f} ms", flush=True)
        pot.use_triton = False
        ms_t = timeit(lambda: pot.nonbonded(X, static, sc.kinter, energy=False), a.reps)
        pot.use_triton = True
        print(f"  PyTorch path: {ms_t:8.2f} ms", flush=True)
        ms_air = timeit(lambda: pot.bair.energy_forces(X, sc), a.reps)
        print(f"  AIR (Triton) energy+forces: {ms_air:8.2f} ms", flush=True)
        res[st0.name] = dict(n=static["n"], rows=rows, energy_only_ms=ms, torch_ms=ms_t,
                             air_ms=ms_air)
        del sysb, pr, static
    # fastest variant over the three trees (sum of times) with forces agreeing
    tot = {}
    for name, r in res.items():
        for row in r["rows"]:
            # symmetric-list variants need symmetric pair lists, which the
            # production build_pairs does not make: reported, never chosen
            if row["rel_dF"] < 1e-5 and not row.get("sym"):
                k = json.dumps({kk: row.get(kk, True) for kk in
                                ("block", "num_warps", "sem", "scan", "jside")})
                tot[k] = tot.get(k, 0.0) + row["ms"]
    best = min(tot, key=tot.get)
    dflt = json.dumps(dict(VARIANTS[0], jside=True))
    print("fastest (sum over trees):", best, f"{tot[best]:.1f} ms vs default "
          f"{tot.get(dflt, float('nan')):.1f} ms", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "kernel_choice.json").write_text(json.dumps(dict(best=json.loads(best),
                                                                    results=res), indent=1))


if __name__ == "__main__":
    main()
