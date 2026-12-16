"""Static check that one captured RKN4 step (batch_md.GraphStepper's body) is
CUDA-graph safe, run on CPU: under a TorchFunctionMode, flag every call that
would copy host<->device or sync during capture (tensor factories without a
device, torch.tensor/as_tensor/from_numpy, .item/.cpu/.numpy/.tolist, bool/
float/int of a tensor, list/ndarray indices). Written by an AI agent;
diagnostic only.  t_graph_safe.py WORK
"""
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from haddock.modules.refinement.flexref.gpu import batch_md as BM
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu.tad import rkn4_step
from haddock.modules.sampling.rigidbody.gpu import cnsio

FACT = {torch.zeros, torch.ones, torch.empty, torch.full, torch.arange, torch.eye,
        torch.linspace, torch.randn, torch.rand}
SRC = {torch.tensor, torch.as_tensor, torch.from_numpy}
BAD_M = {"item", "cpu", "numpy", "tolist", "__bool__", "__float__", "__int__", "__index__"}
hits = Counter()


def where():
    for fr in reversed(traceback.extract_stack()[:-3]):
        if "/flexref/gpu/" in fr.filename or "/rigidbody/gpu/" in fr.filename:
            return f"{Path(fr.filename).name}:{fr.lineno} {fr.line}"
    return "?"


class Mode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", str(func))
        if func in SRC:
            hits[f"{name}: {where()}"] += 1
        elif func in FACT and "device" not in kwargs:
            hits[f"{name} (no device): {where()}"] += 1
        elif name in ("nonzero", "masked_select", "unique", "argwhere", "nonzero_static") or (
                name == "where" and len(args) == 1) or (
                name == "repeat_interleave" and "output_size" not in kwargs):
            hits[f"{name} (data-dependent shape, syncs): {where()}"] += 1
        elif name in BAD_M:
            hits[f".{name}: {where()}"] += 1
        elif name in ("__getitem__", "__setitem__", "index_select") and len(args) > 1:
            idx = args[1] if isinstance(args[1], tuple) else (args[1],)
            if any(isinstance(i, (list, np.ndarray)) for i in idx):
                hits[f"{name} list/ndarray index: {where()}"] += 1
            if any(isinstance(i, torch.Tensor) and i.dtype == torch.bool for i in idx):
                hits[f"{name} bool-mask index (syncs): {where()}"] += 1
        return func(*args, **kwargs)


class FakeStepper:
    def __init__(self, sysb, state, h, force_fn, gamma, T0, warmup=2):
        self.a = (sysb, state, h, force_fn, gamma, T0)

    def step(self):
        sysb, state, h, force_fn, gamma, T0 = self.a
        with Mode():
            return rkn4_step(sysb, state, h, force_fn, gamma=gamma, T0=T0)


work = Path(sys.argv[1])
torch.set_num_threads(4)
pair = "PeNi4_vs_ompC_ATCC_25922"
params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params, device="cpu", fp64=True)
nfle = int(params.get("nfle", 0))
fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
       for k in range(1, nfle + 1)]
X0 = np.stack([cnsio.read_pdb_coords(d / f"start_{m}.pdb", gt.ff.top.atoms) for m in (1, 2)])
BM.GraphStepper = FakeStepper
bf = BM.BatchFlexref(gt.ff, gt, params, X0, [seeds[1], seeds[2]], fle, device="cpu",
                     pair_dtype=torch.float32, graphs=True)
bf.run(nstep_override=2, nem=2)
for k, v in sorted(hits.items(), key=lambda kv: -kv[1]):
    print(f"{v:6d}  {k}")
print("GRAPH-SAFE" if not hits else f"{len(hits)} UNSAFE SITES")
