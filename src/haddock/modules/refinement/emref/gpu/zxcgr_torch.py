"""Device-resident batched ZXCGR conjugate-gradient minimiser.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Minimiser used for
the emref energy minimisations (AI-POLICY.md: docking-refinement algorithm).

This is ``rigidbody.gpu.zxcgr_batch.BatchZXCGR`` (Powell's restart conjugate
gradient as driven by CNS ``minimize powell``, itself checked call for call
against the scalar reference ``zxcgr_ref.zxcgr``) with ONE change: the
per-problem VECTORS (x, w, rsdx, rsdg, ginit_v, xopt, gopt, g; each
(nprob, n) float64) live on the device as torch tensors, so the energy /
gradient never leave the GPU. The per-problem SCALARS, labels and counters stay
on the host in numpy, and every branch is taken from them exactly as in
BatchZXCGR, statement by statement (the label functions below are a line-by-
line transcription). Dot products and the max-norm of label 90 are reduced on
the device and copied back (a few small host<->device transfers per
evaluation instead of 2 x nprob x n doubles).

The only numerical difference from BatchZXCGR is the summation order inside
the dot products (torch reduction vs numpy einsum), i.e. round-off at the
1e-16 relative level; ``selftest()`` compares the two on the BatchZXCGR test
problems (x agreement and identical ier / ncalls).
"""
import numpy as np
import torch

MAXLIN = 5
MXFCON = 2

WAIT, DONE = -1, -2       # labels: waiting for an evaluation / finished

_VEC = ("x", "w", "rsdx", "rsdg", "ginit_v", "xopt", "gopt", "g")


class TorchBatchZXCGR:
    def __init__(self, nprob, n, device="cuda", dtype=torch.float64):
        self.P, self.n = nprob, n
        self.dev = torch.device(device)
        self.dtype = dtype
        for k in _VEC:
            setattr(self, k, torch.zeros(nprob, n, device=self.dev, dtype=dtype))
        s = lambda: np.zeros(nprob)               # noqa: E731
        i = lambda: np.zeros(nprob, dtype=np.int64)  # noqa: E731
        for k in ("f fmin gsqrd gmin ginit finit dfpr stmin stepch step sbound gnew fch "
                  "gamden ddspln acc dfpred").split():
            setattr(self, k, s())
        for k in "ier iterc ncalls iterfm iterrs nfopt nfbeg iretry maxfn nvar".split():
            setattr(self, k, i())
        self.lab = np.full(nprob, DONE, dtype=np.int64)
        self.n_sync = 0

    # ---------------------------------------------------------- helpers
    def _it(self, i):
        """Row selector for index array i: None (= all rows, no copy) or a
        device index tensor."""
        if len(i) == self.P and (self.P == 0 or (i[0] == 0 and i[-1] == self.P - 1)):
            return None
        return torch.as_tensor(i, device=self.dev)

    @staticmethod
    def _r(a, it):
        return a if it is None else a[it]

    def _set(self, name, it, val):
        a = getattr(self, name)
        if it is None:
            a.copy_(val)
        else:
            a[it] = val

    def _col(self, v):
        """host (m,) float64 -> device (m, 1)"""
        return torch.as_tensor(v, device=self.dev, dtype=self.dtype)[:, None]

    def _dots(self, it, *pairs):
        """Row-wise dot products for each (a, b) name pair, one transfer."""
        out = torch.stack([(self._r(getattr(self, a), it) * self._r(getattr(self, b), it)).sum(1)
                           for a, b in pairs]).cpu().numpy()
        self.n_sync += 1
        return out

    # ------------------------------------------------------------ setup
    def start(self, idx, acc, maxfn, dfpred, nvar):
        """(Re)initialise problems idx at x = 0; they then wait for f(0), g(0)."""
        idx = np.asarray(idx)
        it = torch.as_tensor(idx, device=self.dev)
        for k in _VEC:
            getattr(self, k)[it] = 0.0
        for k in ("f fmin gsqrd gmin ginit finit dfpr stmin stepch step sbound gnew fch "
                  "gamden ddspln").split():
            getattr(self, k)[idx] = 0.0
        for k in "ier iterc ncalls iterfm iterrs nfopt nfbeg iretry".split():
            getattr(self, k)[idx] = 0
        self.acc[idx] = acc
        self.maxfn[idx] = maxfn
        self.dfpred[idx] = dfpred
        self.nvar[idx] = nvar
        self.lab[idx] = WAIT

    def start_all(self, acc, maxfn, dfpred, nvar):
        """start() for every problem at once; nvar may be an array (P,)."""
        for k in _VEC:
            getattr(self, k).zero_()
        for k in ("f fmin gsqrd gmin ginit finit dfpr stmin stepch step sbound gnew fch "
                  "gamden ddspln").split():
            getattr(self, k)[:] = 0.0
        for k in "ier iterc ncalls iterfm iterrs nfopt nfbeg iretry".split():
            getattr(self, k)[:] = 0
        self.acc[:] = acc
        self.maxfn[:] = maxfn
        self.dfpred[:] = dfpred
        self.nvar[:] = nvar
        self.lab[:] = WAIT

    def waiting(self):
        return np.nonzero(self.lab == WAIT)[0]

    # --------------------------------------------------------- stepping
    def put(self, idx, f, g):
        """Results of the evaluation requested by problems idx. f: host (m,);
        g: device (m, n) or (P, n) (then rows idx are taken)."""
        idx = np.asarray(idx)
        it = self._it(idx)
        if g.shape[0] != len(idx):
            g = self._r(g, it)
        self.ncalls[idx] += 1
        self.f[idx] = f
        self._set("g", it, g)
        self.lab[idx] = np.where(self.ncalls[idx] >= 2, 20, 10)

    def advance(self):
        """Run every problem forward until it waits for an evaluation or ends.
        Returns the indices of problems that ended in this call."""
        ended = []
        while True:
            busy = (self.lab != WAIT) & (self.lab != DONE)
            if not busy.any():
                break
            for L, fn in ((10, self._l10), (20, self._l20), (80, self._l80),
                          (90, self._l90), (100, self._l100), (110, self._l110),
                          (120, self._l120), (170, self._l170), (125, self._l125)):
                idx = np.nonzero(self.lab == L)[0]
                if idx.size:
                    out = fn(idx)
                    if out is not None and len(out):
                        ended.append(out)
        return np.concatenate(ended) if ended else np.zeros(0, dtype=np.int64)

    def _end(self, idx, ier=None):
        if ier is not None:
            self.ier[idx] = ier
        self.lab[idx] = DONE
        return idx

    def _l10(self, i):
        it = self._it(i)
        self._set("w", it, -self._r(self.g, it))
        self.iterrs[i] = 0
        self.lab[i] = np.where(self.iterc[i] > 0, 80, 20)

    def _l20(self, i):
        it = self._it(i)
        gnew, ssum = self._dots(it, ("w", "g"), ("g", "g"))
        self.gnew[i] = gnew
        first = self.ncalls[i] == 1
        fch = self.f[i] - self.fmin[i]
        self.fch[i] = np.where(first, self.fch[i], fch)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = self.gnew[i] / self.gmin[i]
        to35 = first | (~first & (fch < 0)) | (~first & (fch == 0) & ~(ratio < -1.0))
        to45 = to35 | (~first & (fch == 0) & (ratio < -1.0))
        j = i[to35]
        if j.size:
            self.fmin[j] = self.f[j]
            self.gsqrd[j] = ssum[to35]
            self.nfopt[j] = self.ncalls[j]
            jt = self._it(j)
            self._set("xopt", jt, self._r(self.x, jt))
            self._set("gopt", jt, self._r(self.g, jt))
        conv = to45 & (ssum <= self.acc[i])
        ended = self._end(i[conv], 0) if conv.any() else None
        rest = ~conv
        j = i[rest]
        # label 50
        lim = self.ncalls[j] == self.maxfn[j]
        ended2 = self._end(j[lim], 131) if lim.any() else None
        j = j[~lim]
        later = self.ncalls[j] > 1
        self.lab[j[later]] = 100
        k = j[~later]
        if k.size:
            self.dfpr[k] = self.dfpred[k]
            self.stmin[k] = self.dfpred[k] / self.gsqrd[k]
            self.lab[k] = 80
        e = [a for a in (ended, ended2) if a is not None and len(a)]
        return np.concatenate(e) if e else None

    def _l80(self, i):
        it = self._it(i)
        self.iterc[i] += 1
        self.finit[i] = self.f[i]
        self._set("ginit_v", it, self._r(self.g, it))
        (ginit,) = self._dots(it, ("w", "g"))
        self.ginit[i] = ginit
        up = self.ginit[i] >= 0.0
        j = i[up]
        if j.size:
            self.ier[j] = 130
            self.lab[j] = 170
        k = i[~up]
        if k.size:
            self.gmin[k] = self.ginit[k]
            self.sbound[k] = -1.0
            self.nfbeg[k] = self.ncalls[k]
            self.iretry[k] = -1
            self.stepch[k] = np.minimum(self.stmin[k], np.abs(self.dfpr[k] / self.ginit[k]))
            self.stmin[k] = 0.0
            self.lab[k] = 90

    def _l90(self, i):
        it = self._it(i)
        self.step[i] = self.stmin[i] + self.stepch[i]
        xo = self._r(self.xopt, it)
        xn = xo + self._col(self.stepch[i]) * self._r(self.w, it)
        self._set("x", it, xn)
        work = (xn - xo).abs().max(1).values.cpu().numpy()
        self.n_sync += 1
        moved = work > 0.0
        self.lab[i[moved]] = WAIT
        j = i[~moved]
        if j.size:
            a = self.ncalls[j] > self.nfbeg[j] + 1
            b = ~a & (np.abs(self.gmin[j] / self.ginit[j]) - 0.2 > 0)
            self.ier[j[a | b]] = 129
            self.lab[j] = 170

    def _l100(self, i):
        stepch = self.stepch[i]
        work = (self.fch[i] + self.fch[i]) / stepch - self.gnew[i] - self.gmin[i]
        self.ddspln[i] = (self.gnew[i] - self.gmin[i]) / stepch
        newer = self.ncalls[i] > self.nfopt[i]
        j = i[newer]
        self.sbound[j] = self.step[j]
        k = i[~newer]
        if k.size:
            flip = self.gmin[k] * self.gnew[k] <= 0.0
            self.sbound[k[flip]] = self.stmin[k[flip]]
            self.stmin[k] = self.step[k]
            self.gmin[k] = self.gnew[k]
            self.stepch[k] = -self.stepch[k]
        nz = self.fch[i] != 0.0
        self.ddspln[i] = np.where(nz, self.ddspln[i] + (work + work) / self.stepch[i],
                                  self.ddspln[i])
        g0 = self.gmin[i] == 0.0
        early = ~g0 & (self.ncalls[i] <= self.nfbeg[i] + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            small = ~g0 & ~early & (np.abs(self.gmin[i] / self.ginit[i]) <= 0.2)
        other = ~g0 & ~early & ~small
        self.lab[i[g0 | small]] = 170
        self.lab[i[early]] = 120
        self.lab[i[other]] = 110

    def _l110(self, i):
        ok = self.ncalls[i] < self.nfopt[i] + MAXLIN
        self.lab[i[ok]] = 120
        j = i[~ok]
        self.ier[j] = 129
        self.lab[j] = 170

    def _l120(self, i):
        st = 0.5 * (self.sbound[i] - self.stmin[i])
        st = np.where(self.sbound[i] < -0.5, 9.0 * self.stmin[i], st)
        gspln = self.gmin[i] + st * self.ddspln[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            st = np.where(self.gmin[i] * gspln < 0.0, st * self.gmin[i] / (self.gmin[i] - gspln), st)
        self.stepch[i] = st
        self.lab[i] = 90

    def _l170(self, i):
        rest = self.ncalls[i] != self.nfopt[i]
        j = i[rest]
        if j.size:
            self.f[j] = self.fmin[j]
            jt = self._it(j)
            self._set("x", jt, self._r(self.xopt, jt))
            self._set("g", jt, self._r(self.gopt, jt))
        bad = self.ier[i] != 0
        ended = self._end(i[bad]) if bad.any() else None
        self.lab[i[~bad]] = 125
        return ended

    def _l125(self, i):
        it = self._it(i)
        # every dot product label 125 may need, in one transfer: g, rsdg and
        # rsdx are not modified before they are used below
        ssum_all, grsdg_all, grsdx_all = self._dots(it, ("g", "ginit_v"), ("g", "rsdg"),
                                                    ("g", "rsdx"))
        ssum = ssum_all
        beta = (self.gsqrd[i] - ssum) / (self.gmin[i] - self.ginit[i])
        big = np.abs(beta * self.gmin[i]) > 0.2 * self.gsqrd[i]
        self.iretry[i] = np.where(big, self.iretry[i] + 1, self.iretry[i])
        retry = big & (self.iretry[i] <= 0)
        self.lab[i[retry]] = 110
        m = ~retry
        i, ssum, beta = i[m], ssum[m], beta[m]
        grsdg, grsdx = grsdg_all[m], grsdx_all[m]
        if not i.size:
            return None
        # label 135
        dec = self.f[i] < self.finit[i]
        self.iterfm[i] = np.where(dec, self.iterc[i], self.iterfm[i])
        stuck = self.iterc[i] >= self.iterfm[i] + MXFCON
        ended = self._end(i[stuck], 132) if stuck.any() else None
        m = ~stuck
        i, ssum, beta, grsdg, grsdx = i[m], ssum[m], beta[m], grsdg[m], grsdx[m]
        if not i.size:
            return ended
        self.dfpr[i] = self.stmin[i] * self.ginit[i]
        rr = self.iretry[i] > 0
        self.lab[i[rr]] = 10
        m = ~rr
        i, ssum, beta, grsdg, grsdx = i[m], ssum[m], beta[m], grsdg[m], grsdx[m]
        if not i.size:
            return ended
        restart = ((self.iterrs[i] == 0) | (self.iterc[i] - self.iterrs[i] >= self.nvar[i])
                   | (np.abs(ssum) >= 0.2 * self.gsqrd[i]))
        nr = ~restart
        if nr.any():
            j = i[nr]
            with np.errstate(divide="ignore", invalid="ignore"):
                gama = grsdg[nr] / self.gamden[j]
            ssum2 = grsdx[nr]
            again = np.abs(beta[nr] * self.gmin[j] + gama * ssum2) >= 0.2 * self.gsqrd[j]
            keep = ~again
            jk = j[keep]
            if jk.size:
                kt = self._it(jk)
                wn = ((-self._r(self.g, kt) + self._col(beta[nr][keep]) * self._r(self.w, kt))
                      + self._col(gama[keep]) * self._r(self.rsdx, kt))
                self._set("w", kt, wn)
                self.lab[jk] = 80
            restart[np.nonzero(nr)[0][again]] = True
        j = i[restart]
        if j.size:
            b = beta[restart]
            jt = self._it(j)
            self.gamden[j] = self.gmin[j] - self.ginit[j]
            self._set("rsdx", jt, self._r(self.w, jt))
            self._set("rsdg", jt, self._r(self.g, jt) - self._r(self.ginit_v, jt))
            self._set("w", jt, -self._r(self.g, jt) + self._col(b) * self._r(self.w, jt))
            self.iterrs[j] = self.iterc[j]
            self.lab[j] = 80
        return ended


def selftest(nprob=64, seed=0, device="cpu"):
    """TorchBatchZXCGR vs BatchZXCGR on the zxcgr_batch_selftest problems.
    Returns (max |x difference|, all ier/ncalls identical)."""
    from haddock.modules.sampling.rigidbody.gpu.zxcgr_batch import BatchZXCGR

    rng = np.random.default_rng(seed)
    n = 6
    probs = []
    for _ in range(nprob):
        M = rng.normal(size=(n, n))
        Q = M @ M.T + 0.1 * np.eye(n)
        b = rng.normal(size=n)
        c4 = rng.uniform(0, 0.5)
        nv = int(rng.integers(2, n + 1))
        mask = np.zeros(n)
        mask[:nv] = 1.0
        probs.append((Q, b, c4, mask, nv, float(rng.uniform(0.1, 10)),
                      float(10 ** rng.uniform(-6, -1)), int(rng.integers(5, 80))))

    def fg(p, x):
        Q, b, c4, mask, *_ = p
        x = x * mask
        f = 0.5 * x @ Q @ x - b @ x + c4 * (x ** 4).sum()
        g = (Q @ x - b + 4 * c4 * x ** 3) * mask
        return f, g

    def drive(z, to_np, to_g):
        for k, p in enumerate(probs):
            z.start([k], p[6], p[7], p[5], p[4])
        while True:
            idx = z.waiting()
            if not idx.size:
                break
            F = np.zeros(len(idx))
            G = np.zeros((len(idx), n))
            for a, k in enumerate(idx):
                F[a], G[a] = fg(probs[k], to_np(z.x[k]))
            z.put(idx, F, to_g(G))
            z.advance()

    ref = BatchZXCGR(nprob, n)
    drive(ref, lambda v: v, lambda G: G)
    tz = TorchBatchZXCGR(nprob, n, device=device)
    drive(tz, lambda v: v.cpu().numpy(),
          lambda G: torch.as_tensor(G, device=tz.dev, dtype=tz.dtype))
    err = float(np.abs(tz.x.cpu().numpy() - ref.x).max())
    same = bool((tz.ier == ref.ier).all() and (tz.ncalls == ref.ncalls).all())
    return err, same
