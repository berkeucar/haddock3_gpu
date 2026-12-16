# AI-written diagnostic: CNS continued each full-energy minimisation (slots
# 10-14) from coordinates it had just written and read back (3 decimals,
# cnstrace/dump_phases_rb.py), so protocol_ref started from the same file has
# bit-identical start coordinates. Compare per slot the CNS energy trace
# (nprint 1) and ZXCGR outcome with ours under convergence rules:
#   cur : acc = 3 * ngroups * tole^2     A : 6 * ngroups * tole^2
#   B   : 2 * nvar * tole^2              (nvar = free variables)
import sys, re
MODELS_ARG = sys.argv[1] if len(sys.argv) > 1 else ""
sys.argv = ["x", "PeNi4_vs_ompC_ATCC_25922"]
src = open("t_cpu.py").read().split("t0 = time.time()\nS = pg.DockSystem")[0]
exec(src)
P = Path("../cnstrace/PeNi4rb/inputs/rb")
code = {'gradient converged': 0, 'Line search terminated': 129, 'NSTEP limit reached': 131}
_z = pr.zxcgr
RULE = ["cur"]; TOLE = 0.01; ELOG = []
def zx(funct, x, acc, maxfn, dfpred, trace=None):
    ngroups = round(acc / (3 * TOLE ** 2))
    a = {"cur": acc, "A": 6 * ngroups * TOLE ** 2, "B": 2 * len(x) * TOLE ** 2}[RULE[0]]
    def f2(X):
        e, g = funct(X); ELOG.append(e); return e, g
    return _z(f2, x, a, maxfn, dfpred)
pr.zxcgr = zx
Sy = pr.System(xin, ia, ib, ti, q, A, B, rest, npart=int(params.get("npart", 2)))
full = ("vdw", "elec", "noe")
slots = {10: (False, 1000), 11: (True, 500), 12: (True, 500), 13: (True, 250), 14: (True, 250)}


def cns_blocks(text):
    """per minimisation: (ier, ncalls, [Etotal per call]); a minimisation's
    calls are the cycles since the last 'cycle= 1' before its ZXCGR message."""
    out = []; cyc = 0; et = []; pending_e = False
    for line in text.splitlines():
        mc = re.search(r"cycle=\s*(\d+)", line)
        if mc:
            c = int(mc.group(1))
            if c == 1:
                et = []
            cyc = c; pending_e = True
            continue
        me = re.search(r"Etotal =\s*([-0-9.E+]+)", line)
        if me and pending_e:
            if len(et) < cyc:
                et.append(float(me.group(1)))
            pending_e = False
            continue
        mz = re.search(r"ZXCGR: ([A-Za-z ]+?)\s*$", line)
        if mz:
            out.append((code[mz.group(1).strip()], cyc, list(et)))
    return out


models = [int(v) for v in MODELS_ARG.split(",")] if MODELS_ARG else \
    sorted(int(f.stem.split("_")[1]) for f in P.glob("ph_*.out"))
score = {r: [0, 0] for r in ("cur", "A", "B")}
for m in models:
    cb = cns_blocks((P / f"ph_{m}.out").read_text())
    _, active = Sy.initial(917 + m)
    for s, (trans, nstep) in slots.items():
        x = cnsio.read_pdb_coords(P / f"ph{s}_{m}.pdb", top)
        ier_c, n_c, et_c = cb[s]
        out = {}
        for r in ("cur", "A", "B"):
            RULE[0] = r; ELOG.clear()
            _, ier, nc = Sy.minimize(x, [0, 1], trans, full, 32.0, active, nstep)
            out[r] = (ier, nc)
            score[r][0] += (ier, nc) == (ier_c, n_c); score[r][1] += 1
            if r == "cur":
                k = 0
                while k < min(len(ELOG), len(et_c)) and abs(ELOG[k] - et_c[k]) <= 1.5e-3 * max(1, abs(et_c[k])) * (1 if abs(et_c[k]) < 1e5 else 100):
                    k += 1
                agree = k
        print(m, s, "CNS", (ier_c, n_c), out, f"E-trace agrees for first {agree} calls (E0 cns {et_c[0] if et_c else None} ours {ELOG[0] if ELOG else None})", flush=True)
for r, (a, n) in score.items():
    print(f"rule {r}: {a}/{n} minimisations with CNS's exact (ier, ncalls)")
