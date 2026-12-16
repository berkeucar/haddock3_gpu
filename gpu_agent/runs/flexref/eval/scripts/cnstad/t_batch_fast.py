"""TADBatchFast (pointer-jumping FK, frame-based inertias) vs TADBatch.
Written by an AI agent; diagnostic. Same 4-tree batch as t_batch_tad.py,
random joint angles and base rotations: coordinates, joint axes, inertias and
accelerations must agree to round-off.

  t_batch_fast.py WORK [device]
"""
import sys
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import batch_tad as BT
from haddock.modules.refinement.flexref.gpu import md as MD
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
from haddock.modules.sampling.rigidbody.gpu import cnsio

torch.set_num_threads(4)
work = Path(sys.argv[1])
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
params, names, seeds = PAR.setup("PeNi4_vs_ompC_ATCC_25922", work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                  device="cpu", fp64=True)
ff = gt.ff
fle = [(1, 15, "B")]
sel = TT.Sel(ff.top)
xs = {m: cnsio.read_pdb_coords(d / f"start_{m}.pdb", ff.top.atoms) for m in (1, 2)}
spec = [(1, "fle"), (2, "fle"), (1, "back"), (2, "side")]
trees = [MD.build_tree(ff, sel, xs[m], ["A", "B"], fle, mode)[0] for m, mode in spec]
masses = np.full(len(xs[1]), 100.0)
X0 = torch.tensor(np.stack([xs[m] for m, _ in spec]), device=dev)
a = BT.TADBatch(trees, masses, device=dev)
f = BT.TADBatchFast(trees, masses, device=dev)
print("depth jumps", f.n_jump)
qa, ca, tha = a.setup(X0)
qf, cf, thf = f.setup(X0)
g = torch.Generator().manual_seed(3)
th = (0.5 * torch.randn(tha.shape, generator=g, dtype=torch.float64)).to(dev) * a.jvalid
q = torch.randn(qa.shape, generator=g, dtype=torch.float64).to(dev)
q = q / q.norm(dim=-1, keepdim=True)
c = ca + torch.randn(ca.shape, generator=g, dtype=torch.float64).to(dev)
Ra, ta, aa, ua = a.frames(q, c, th)
Rf, tf, af, uf = f.frames(q, c, th)
xa, xf = a.coords(Ra, ta), f.coords(Rf, tf)
Ia, If = a.inertias(xa), f.inertias(xf)
jv = a.jvalid[..., None]
S_a, S_f = a.motion_subspace(aa, ua), f.motion_subspace(af, uf)
qd = torch.randn(a.B, a.ndof_total, generator=g, dtype=torch.float64).to(dev)
F = torch.randn(xa.shape, generator=g, dtype=torch.float64).to(dev)
acc_a, KE_a = a.accelerations(xa, S_a, qd, Ia, F, 100.0, 1000.0)
acc_f, KE_f = f.accelerations(xf, S_f, qd, If, F, 100.0, 1000.0)
res = dict(
    coords=float((xa - xf).abs().max()),
    axis_pt=float(((aa - af) * jv).abs().max()),
    axis_dir=float(((ua - uf) * jv).abs().max()),
    inertia=float((Ia[:, :-1] - If[:, :-1]).abs().max() / Ia.abs().max()),
    acc=float((acc_a - acc_f).abs().max() / acc_a.abs().max()),
    KE=float((KE_a - KE_f).abs().max() / KE_a.abs().max()))
for k, v in res.items():
    print(f"  {k:9s} {v:.2e}")
ok = res["coords"] < 1e-9 and res["axis_pt"] < 1e-9 and res["axis_dir"] < 1e-12 \
    and res["inertia"] < 1e-12 and res["acc"] < 1e-8 and res["KE"] < 1e-10
print("FAST TAD " + ("PASS" if ok else "** FAIL **"))
sys.exit(0 if ok else 1)
