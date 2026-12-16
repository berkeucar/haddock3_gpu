# Compare Triton kernels (interpreter, CPU) with the torch path, fp32. AI-written test.
import os; os.environ["TRITON_INTERPRET"] = "1"
import sys; sys.argv = ["x", "PeNi4_vs_ompC_ATCC_25922"]
src = open("t_cpu.py").read().split("t0 = time.time()\nS = pg.DockSystem")[0]
exec(src)
St = pg.DockSystem(xin, ia, ib, ti, q, A, B, rest, rad, asp, params, device="cpu", dtype=torch.float32)
os.environ["H3GPU_NO_TRITON"] = "1"
Sp = pg.DockSystem(xin, ia, ib, ti, q, A, B, rest, rad, asp, params, device="cpu", dtype=torch.float32)
print("triton flags", St.triton, Sp.triton)
Ms, ts, acts = [], [], []
for k in range(6):
    act, RA, pA, RB, pB = St.initial(5918 + k)
    pB = pA + (pB - pA) / np.linalg.norm(pB - pA) * (12.0 + 3 * k)
    Ms.append(RA.T @ RB); ts.append(RA.T @ (pB - pA)); acts.append(act)
T = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32)
one = np.ones(6)
args = (torch.as_tensor(np.array(Ms)), torch.as_tensor(np.array(ts)), T(one), T(one), T(32 * one), torch.as_tensor(np.array(acts)))
t0 = time.time(); a = St.evaluate(*args).numpy(); t1 = time.time(); b = Sp.evaluate(*args).numpy()
print(f"triton-interp {t1-t0:.1f}s")
for j, n in enumerate(["vdw", "elec", "air", "Hx", "Hy", "Hz", "Tx", "Ty", "Tz"]):
    print(n, np.abs(a[:, j] - b[:, j]).max() / max(1, np.abs(b[:, j]).max()))
