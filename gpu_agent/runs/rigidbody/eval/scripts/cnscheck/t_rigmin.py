# AI-written diagnostic: from CNS's own initial pose (init_<m>.pdb), run the ten
# AIR-only rigmin minimisations of protocol_ref with the ZXCGR convergence
# threshold acc scaled by F, and count how many models reproduce CNS's
# (ier, ncalls) sequence for slots 0-9 exactly (CNS verbose trace).
import sys, re, math
fac = [float(eval(v, {"pi": math.pi})) for v in sys.argv[1].split(",")]
sys.argv = ["x", "PeNi4_vs_ompC_ATCC_25922"]
src = open("t_cpu.py").read().split("t0 = time.time()\nS = pg.DockSystem")[0]
exec(src)
code = {'gradient converged': 0, 'Line search terminated': 129, 'NSTEP limit reached': 131}
cns = {}
for line in open("../cnstrace/cns_PeNi4.txt"):
    m = int(line.split()[0])
    cns[m] = [(code[a], int(n)) for a, n in re.findall(r"\('ZXCGR: ([^']+)', (\d+)\)", line)]
_z = pr.zxcgr
F = [1.0]
def zx(funct, x, acc, maxfn, dfpred, trace=None):
    return _z(funct, x, acc * F[0], maxfn, dfpred)
pr.zxcgr = zx
Sy = pr.System(xin, ia, ib, ti, q, A, B, rest, npart=int(params.get("npart", 2)))
for f in fac:
    F[0] = f
    nmatch = 0; first_bad = []
    for m in sorted(cns):
        _, active = Sy.initial(917 + m)
        x = cnsio.read_pdb_coords(Path(f"../cnstrace/PeNi4np1/inputs/init_{m}.pdb"), top)
        scale = 1.0; seq = []
        for _ in range(5):
            for k in (0, 1):
                x, ier, nc = Sy.minimize(x, [k], False, ("noe",), scale, active, 500, drop=10.0, tole=0.1)
                seq.append((ier, nc))
            scale = min(scale * 2, 50.0)
        ok = seq == cns[m][:10]
        nmatch += ok
        if not ok:
            j = next(i for i in range(10) if seq[i] != cns[m][i])
            first_bad.append((m, j, seq[j], cns[m][j]))
    print(f"F={f:.4f}: {nmatch}/{len(cns)} models identical in slots 0-9; first mismatches: {first_bad[:8]}")
