"""flexref GPU micro-benchmark on a DEV pair (written by an AI agent; diagnostic).

For a batch of B seletop starts: one cycle of a given stage (fle / side / back
tree), N TAD steps, under configurations (Triton pair kernel on/off, CUDA
graphs on/off); ms per step excluding stage setup and graph capture. Then a
torch.profiler table (eager, Triton on) of a few steps per tree, and EM call
timing. Refuses validation pairs (via try_dev.refuse_validation).

  t_bench.py --pair P --work W [--B 400] [--nstep 60] [--profile-steps 6]
"""
import argparse
import copy
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import try_dev as TD  # noqa: E402

from haddock.modules.refinement.flexref.gpu import batch_md as BM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--B", type=int, default=400)
    ap.add_argument("--nstep", type=int, default=60)
    ap.add_argument("--profile-steps", type=int, default=6)
    ap.add_argument("--stages", default="cool1,cool3")
    ap.add_argument("--configs", default="00,10,11", help="triton+graphs flags per config")
    ap.add_argument("--profile-stages", default="cool1,cool3")
    a = ap.parse_args()
    TD.refuse_validation(a.pair)
    torch.set_num_threads(8)
    a.models = 0
    PAR, rbp, work, params, names, seeds, run = TD.setup(a)
    gt, models, X0, fle, st = TD.load(a, PAR, work, params, names)
    B = min(a.B, len(models))
    sd = [seeds[k] for k in models[:B]]
    print(f"{a.pair}: B={B} on {torch.cuda.get_device_name(0)}", flush=True)
    t0 = time.time()
    bf = BM.BatchFlexref(gt.ff, gt, params, X0[:B], sd, fle, device="cuda",
                         pair_dtype=torch.float32, seed_rng=7, log=print)
    torch.cuda.synchronize()
    print(f"init {time.time() - t0:.1f} s", flush=True)
    Xs = bf.X.clone()
    # EM calls (initial-EM scales), Triton on / off
    for tri in (True, False):
        bf.pot.use_triton = tri
        bf.X = Xs.clone()
        bf.em(BM.initial_em_scales(params), 2)          # warm-up (Triton JIT)
        torch.cuda.synchronize()
        bf.X = Xs.clone()
        t0 = time.time()
        bf.em(BM.initial_em_scales(params), 10)
        torch.cuda.synchronize()
        print(f"EM triton={int(tri)}: {(time.time() - t0) / 10 * 1e3:.0f} ms/call "
              f"(incl. free-mask setup)", flush=True)
    sched = {s.name: s for s in bf.sched}
    for name in a.stages.split(","):
        st0 = sched[name]
        one = copy.copy(st0)
        one.cycles = [copy.copy(st0.cycles[-1])]
        one.cycles[0].nstep = a.nstep
        for tri, gr in [(c[0] == "1", c[1] == "1") for c in a.configs.split(",")]:
            bf.pot.use_triton = tri
            bf.graphs = gr
            bf.X = Xs.clone()
            bf.stats = {k: 0 for k in bf.stats}
            bf.stats["max_disp_at_check"] = 0.0
            bf.stage(one)
            tm = bf.timing[one.name]
            cap = bf.stats.get("graph_capture_s", 0.0)
            ms = (tm["steps_s"] - cap) / tm["steps"] * 1e3
            print(f"{name} ({one.tree}) triton={int(tri)} graphs={int(gr)}: {ms:.1f} ms/step "
                  f"(setup {tm['setup_s']:.1f} s, capture {cap:.1f} s, pair builds "
                  f"{bf.stats['pair_builds']}, graphs on after: {int(bf.graphs)})", flush=True)
        if a.profile_steps and name in a.profile_stages.split(","):
            from torch.profiler import ProfilerActivity, profile
            bf.pot.use_triton, bf.graphs = True, False
            bf.X = Xs.clone()
            one.cycles[0].nstep = 2
            bf.stage(one)
            one.cycles[0].nstep = a.profile_steps
            bf.X = Xs.clone()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                bf.stage(one)
            print(f"PROFILE {name} ({one.tree}) B={B}, {a.profile_steps} steps, eager, Triton:")
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30), flush=True)
    print("bench done", flush=True)


if __name__ == "__main__":
    main()
