# AI-written diagnostic: per-model, per-minimisation ZXCGR outcome (ier, ncalls)
# of the GPU protocol run on CPU in float64, vs the CNS binary's verbose trace
# (dev/cnstrace/cns_PeNi4.txt, PeNi4 models 5001-5040, same seeds).
import sys; sys.argv = ["x", "PeNi4_vs_ompC_ATCC_25922"]
src = open("t_cpu.py").read().split("t0 = time.time()\nS = pg.DockSystem")[0]
exec(src)
import collections, os, re
os.environ["H3GPU_NO_TRITON"] = "1"
torch.set_num_threads(2)
code = {'gradient converged': 0, 'Line search terminated': 129, 'NSTEP limit reached': 131}
cns = {}
for line in open("../cnstrace/cns_PeNi4.txt"):
    m = int(line.split()[0])
    cns[m] = [(code[a], int(n)) for a, n in re.findall(r"\('ZXCGR: ([^']+)', (\d+)\)", line)]
models = sorted(cns)[: int(os.environ.get("NMOD", "40"))]
seeds = [917 + m for m in models]
S = pg.DockSystem(xin, ia, ib, ti, q, A, B, rest, rad, asp, params, device="cpu", dtype=torch.float64)
D = pg.Docker(S, nslots=len(models))
t0 = time.time()
ours = {}
for r in D.run(models, seeds):
    ours[r["model"]] = [(i, n) for ph, i, n in r["trace"]]
print(f"{len(models)} models in {time.time() - t0:.0f}s")
SL = slice(int(os.environ.get("S0", "10")), int(os.environ.get("S1", "15")))
same_prefix = []
for m in models:
    a, b = ours[m], cns[m]
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    same_prefix.append(k)
    print(m, "identical minimisations:", k, "| ours", a[SL], "| cns", b[SL])
for slot in (10, 13, 14):
    for name, D_ in (("cns", cns), ("ours", ours)):
        v = [D_[m][slot] for m in models if len(D_[m]) > slot]
        c = collections.Counter(i for i, _ in v)
        print(f"slot {slot} {name:4s} ier {dict(sorted(c.items()))}  ncalls median {np.median([n for _, n in v])}")
print("identical-prefix length distribution:", collections.Counter(same_prefix))
