"""Batched (vectorised over independent problems) ZXCGR conjugate-gradient minimiser.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN.

This is ``zxcgr_ref.zxcgr`` (Powell's restart conjugate gradient as driven by
CNS ``minimize rigid``) rewritten as a state machine so that many independent
minimisations advance together, one function evaluation per problem per round.
Every problem keeps its own label, counters and vectors; the arithmetic per
problem is exactly that of the scalar reference, statement by statement, in
float64 on the host. ``tests``: ``zxcgr_batch_selftest()`` checks that a batch
of problems reproduces the scalar reference call for call.

Problems have a common vector length ``n``; a problem with fewer free variables
passes a 0/1 ``mask`` and returns gradients that are zero outside it, which
leaves those components of x untouched (all dot products and the max-norm are
unchanged). ``nvar`` (the true number of variables) is used where the scalar
routine uses ``n`` (the restart test).
"""
import numpy as np

MAXLIN = 5
MXFCON = 2

WAIT, DONE = -1, -2       # labels: waiting for an evaluation / finished


class BatchZXCGR:
    def __init__(self, nprob, n):
        self.P, self.n = nprob, n
        z = lambda: np.zeros((nprob, n))          # noqa: E731
        s = lambda: np.zeros(nprob)               # noqa: E731
        i = lambda: np.zeros(nprob, dtype=np.int64)  # noqa: E731
        self.x, self.w, self.rsdx, self.rsdg = z(), z(), z(), z()
        self.ginit_v, self.xopt, self.gopt, self.g = z(), z(), z(), z()
        for k in ("f fmin gsqrd gmin ginit finit dfpr stmin stepch step sbound gnew fch "
                  "gamden ddspln acc dfpred").split():
            setattr(self, k, s())
        for k in "ier iterc ncalls iterfm iterrs nfopt nfbeg iretry maxfn nvar".split():
            setattr(self, k, i())
        self.lab = np.full(nprob, DONE, dtype=np.int64)

    # ------------------------------------------------------------------ setup
    def start(self, idx, acc, maxfn, dfpred, nvar):
        """(Re)initialise problems idx at x = 0; they then wait for f(0), g(0)."""
        idx = np.asarray(idx)
        for k in ("x", "w", "rsdx", "rsdg", "ginit_v", "xopt", "gopt", "g"):
            getattr(self, k)[idx] = 0.0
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

    def waiting(self):
        return np.nonzero(self.lab == WAIT)[0]

    # --------------------------------------------------------------- stepping
    def put(self, idx, f, g):
        """Results of the evaluation requested by problems idx (label 5)."""
        self.ncalls[idx] += 1
        self.f[idx] = f
        self.g[idx] = g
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
        self.w[i] = -self.g[i]
        self.iterrs[i] = 0
        self.lab[i] = np.where(self.iterc[i] > 0, 80, 20)

    def _l20(self, i):
        self.gnew[i] = np.einsum("ij,ij->i", self.w[i], self.g[i])
        ssum = np.einsum("ij,ij->i", self.g[i], self.g[i])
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
            self.xopt[j] = self.x[j]
            self.gopt[j] = self.g[j]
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
        self.iterc[i] += 1
        self.finit[i] = self.f[i]
        self.ginit_v[i] = self.g[i]
        self.ginit[i] = np.einsum("ij,ij->i", self.w[i], self.g[i])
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
        self.step[i] = self.stmin[i] + self.stepch[i]
        self.x[i] = self.xopt[i] + self.stepch[i][:, None] * self.w[i]
        work = np.abs(self.x[i] - self.xopt[i]).max(1)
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
            self.x[j] = self.xopt[j]
            self.g[j] = self.gopt[j]
        bad = self.ier[i] != 0
        ended = self._end(i[bad]) if bad.any() else None
        self.lab[i[~bad]] = 125
        return ended

    def _l125(self, i):
        ssum = np.einsum("ij,ij->i", self.g[i], self.ginit_v[i])
        beta = (self.gsqrd[i] - ssum) / (self.gmin[i] - self.ginit[i])
        big = np.abs(beta * self.gmin[i]) > 0.2 * self.gsqrd[i]
        self.iretry[i] = np.where(big, self.iretry[i] + 1, self.iretry[i])
        retry = big & (self.iretry[i] <= 0)
        self.lab[i[retry]] = 110
        m = ~retry
        i, ssum, beta = i[m], ssum[m], beta[m]
        if not i.size:
            return None
        # label 135
        dec = self.f[i] < self.finit[i]
        self.iterfm[i] = np.where(dec, self.iterc[i], self.iterfm[i])
        stuck = self.iterc[i] >= self.iterfm[i] + MXFCON
        ended = self._end(i[stuck], 132) if stuck.any() else None
        m = ~stuck
        i, ssum, beta = i[m], ssum[m], beta[m]
        if not i.size:
            return ended
        self.dfpr[i] = self.stmin[i] * self.ginit[i]
        rr = self.iretry[i] > 0
        self.lab[i[rr]] = 10
        m = ~rr
        i, ssum, beta = i[m], ssum[m], beta[m]
        if not i.size:
            return ended
        restart = ((self.iterrs[i] == 0) | (self.iterc[i] - self.iterrs[i] >= self.nvar[i])
                   | (np.abs(ssum) >= 0.2 * self.gsqrd[i]))
        nr = ~restart
        if nr.any():
            j = i[nr]
            with np.errstate(divide="ignore", invalid="ignore"):
                gama = np.einsum("ij,ij->i", self.g[j], self.rsdg[j]) / self.gamden[j]
            ssum2 = np.einsum("ij,ij->i", self.g[j], self.rsdx[j])
            again = np.abs(beta[nr] * self.gmin[j] + gama * ssum2) >= 0.2 * self.gsqrd[j]
            keep = ~again
            jk = j[keep]
            if jk.size:
                self.w[jk] = (-self.g[jk] + beta[nr][keep][:, None] * self.w[jk]
                              + gama[keep][:, None] * self.rsdx[jk])
                self.lab[jk] = 80
            restart[np.nonzero(nr)[0][again]] = True
        j = i[restart]
        if j.size:
            b = beta[restart]
            self.gamden[j] = self.gmin[j] - self.ginit[j]
            self.rsdx[j] = self.w[j]
            self.rsdg[j] = self.g[j] - self.ginit_v[j]
            self.w[j] = -self.g[j] + b[:, None] * self.w[j]
            self.iterrs[j] = self.iterc[j]
            self.lab[j] = 80
        return ended


def zxcgr_batch_selftest(nprob=64, seed=0):
    """Compare against zxcgr_ref on random quadratics + Rosenbrock-like
    functions; returns the max |x difference| (should be 0.0)."""
    from .zxcgr_ref import zxcgr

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

    ref = []
    for p in probs:
        X, f, g, ier, nc = zxcgr(lambda x: fg(p, x), np.zeros(n), p[6], p[7], p[5])
        ref.append((X, ier, nc))
    bz = BatchZXCGR(nprob, n)
    for k, p in enumerate(probs):
        bz.start([k], p[6], p[7], p[5], p[4])
    while True:
        idx = bz.waiting()
        if not idx.size:
            break
        F = np.zeros(len(idx))
        G = np.zeros((len(idx), n))
        for a, k in enumerate(idx):
            F[a], G[a] = fg(probs[k], bz.x[k])
        bz.put(idx, F, G)
        bz.advance()
    err = max(float(np.abs(bz.x[k] - ref[k][0]).max()) for k in range(nprob))
    ier_ok = all(bz.ier[k] == ref[k][1] and bz.ncalls[k] == ref[k][2] for k in range(nprob))
    return err, ier_ok
