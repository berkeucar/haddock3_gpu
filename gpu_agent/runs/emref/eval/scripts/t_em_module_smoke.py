"""CPU smoke test of emref run_emref_gpu (batching + finishing pool).
Written by an AI agent; not yet reviewed by a human.

Runs the real engine entry point on K models of a finished dev run (try 5,
PeNi4 dev pair) on the CPU with short EMs, once with the spawn worker pool and
once in-process, and checks that both write byte-identical PDB files.
usage: t_em_module_smoke.py [K] [nemsteps] [device]
"""
import filecmp
import os
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, "/projects/btl_scratch/bucar/haddock3_gpu/src")


def main():
    from haddock.gear.config import load as load_cfg
    from haddock.libs.libontology import ModuleIO
    from haddock.modules.refinement.emref.gpu.engine import run_emref_gpu

    K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    nem = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    devn = sys.argv[3] if len(sys.argv) > 3 else "cpu"
    GA = Path("/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent")
    R = sorted(GA.glob("runs/emref/try_005_*/PeNi4_vs_ompC_ATCC_25922"))[0]
    io = ModuleIO()
    io.load(R / "run" / "2_seletop" / "io.json")
    models = io.output[:K]
    cfg = load_cfg(R / "run" / "3_emref" / "params.cfg")["final_cfg"]
    params = dict(cfg[[k for k in cfg if k.startswith("emref")][0]])
    params.update(gpu_device=devn, nemsteps=nem, ncores=3)
    tbl = Path(params["ambig_fname"])
    if not tbl.is_absolute():
        tbl = R / tbl.name
    out = {}
    for nw in ("2", "0"):
        os.environ["H3GPU_EM_WORKERS"] = nw
        if devn == "cpu":
            os.environ["H3GPU_EM_PAIR_BUDGET"] = "3e6"    # force >1 batch
        wd = R / "run" / f"9_smoke_{devn}_w{nw}"   # rel_paths are ../0_topoaa etc.
        wd.mkdir(parents=True, exist_ok=True)
        cwd = os.getcwd()
        os.chdir(wd)
        try:
            mod = types.SimpleNamespace(params=params, log=print, name="emref",
                                        toppar_path=None)
            t0 = time.time()
            res = run_emref_gpu(mod, models, [tbl])
            print(f"workers={nw}: {len(res)} models in {time.time() - t0:.1f}s")
        finally:
            os.chdir(cwd)
        out[nw] = wd
    names = [f"emref_{i}.pdb" for i in range(1, K + 1)]
    same = all(filecmp.cmp(out["2"] / n, out["0"] / n, shallow=False) for n in names)
    print("pool vs in-process PDB files identical:", same)
    print(open(out["2"] / names[0]).read().split("ATOM")[0][:1500])


if __name__ == "__main__":
    main()
