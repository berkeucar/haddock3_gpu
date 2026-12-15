"""Reference (scalar, float64) conjugate-gradient minimiser used by CNS.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN.

CNS ``minimize rigid`` drives Powell's restart conjugate-gradient routine
ZXCGR (IMSL; Powell 1977, Math. Programming 12:241). The CNS source is not
in this repository, so this is a re-implementation of the published algorithm
written from memory and then checked against the CNS binary's energy-per-cycle
output on probe minimisations (see the parity harness). The control flow
follows the Fortran labels of the original so that the two can be compared
line by line.

Arguments (as in ZXCGR): funct(x) -> (f, g); acc: stop when sum(g^2) <= acc;
maxfn: maximum number of calls of funct (CNS NSTEP); dfpred: expected
reduction of f in the first iteration (CNS DROP).
Returns (x, f, g, ier, ncalls) with ier 0 (converged), 129 (line search
terminated), 130 (uphill direction), 131 (maxfn reached), 132 (no decrease
in MXFCON iterations).
"""
import numpy as np

MAXLIN = 5
MXFCON = 2


def zxcgr(funct, x, acc, maxfn, dfpred, trace=None):
    x = np.array(x, dtype=float)
    n = len(x)
    w = np.zeros(n)          # search direction
    rsdx = np.zeros(n)       # restart direction
    rsdg = np.zeros(n)       # restart gradient difference
    ginit_v = np.zeros(n)    # gradient at start of iteration
    xopt = np.zeros(n)
    gopt = np.zeros(n)
    ier = 0
    iterc = 0
    ncalls = 0
    iterfm = 0
    iterrs = 0
    fmin = gsqrd = gmin = ginit = finit = 0.0
    dfpr = stmin = stepch = step = sbound = gnew = fch = 0.0
    nfopt = nfbeg = 0
    iretry = 0
    gamden = 0.0
    ddspln = 0.0
    f = 0.0
    g = np.zeros(n)

    def call():
        nonlocal ncalls, f, g
        ncalls += 1
        f, g = funct(x)
        g = np.asarray(g, dtype=float)
        if trace is not None:
            trace.append(f)

    label = 5
    while True:
        if label == 5:
            call()
            if ncalls >= 2:
                label = 20
                continue
            label = 10
        if label == 10:
            w = -g.copy()
            iterrs = 0
            if iterc > 0:
                label = 80
                continue
            label = 20
        if label == 20:
            gnew = float(w @ g)
            ssum = float(g @ g)
            if ncalls == 1:
                label = 35
            else:
                fch = f - fmin
                if fch < 0:
                    label = 35
                elif fch == 0:
                    label = 45 if gnew / gmin < -1.0 else 35
                else:
                    label = 50
            if label == 35:
                fmin = f
                gsqrd = ssum
                nfopt = ncalls
                xopt = x.copy()
                gopt = g.copy()
                label = 45
            if label == 45:
                if ssum <= acc:
                    return x, f, g, 0, ncalls
                label = 50
            # label 50
            if ncalls == maxfn:
                ier = 131
                return x, f, g, ier, ncalls
            if ncalls > 1:
                label = 100
                continue
            dfpr = dfpred
            stmin = dfpred / gsqrd
            label = 80
        if label == 80:
            iterc += 1
            finit = f
            ginit_v = g.copy()
            ginit = float(w @ g)
            if ginit >= 0.0:
                ier = 130
                label = 170
                continue
            gmin = ginit
            sbound = -1.0
            nfbeg = ncalls
            iretry = -1
            stepch = min(stmin, abs(dfpr / ginit))
            stmin = 0.0
            label = 90
        if label == 90:
            step = stmin + stepch
            x = xopt + stepch * w
            work = float(np.max(np.abs(x - xopt))) if n else 0.0
            if work > 0.0:
                label = 5
                continue
            if ncalls > nfbeg + 1:
                ier = 129
                label = 170
                continue
            if abs(gmin / ginit) - 0.2 <= 0:
                label = 170
            else:
                ier = 129
                label = 170
            continue
        if label == 100:
            work = (fch + fch) / stepch - gnew - gmin
            ddspln = (gnew - gmin) / stepch
            if ncalls > nfopt:
                sbound = step
            else:
                if gmin * gnew <= 0.0:
                    sbound = stmin
                stmin = step
                gmin = gnew
                stepch = -stepch
            if fch != 0.0:
                ddspln = ddspln + (work + work) / stepch
            if gmin == 0.0:
                label = 170
                continue
            if ncalls <= nfbeg + 1:
                label = 120
            elif abs(gmin / ginit) <= 0.2:
                label = 170
                continue
            else:
                label = 110
        if label == 110:
            if ncalls < nfopt + MAXLIN:
                label = 120
            else:
                ier = 129
                label = 170
                continue
        if label == 120:
            stepch = 0.5 * (sbound - stmin)
            if sbound < -0.5:
                stepch = 9.0 * stmin
            gspln = gmin + stepch * ddspln
            if gmin * gspln < 0.0:
                stepch = stepch * gmin / (gmin - gspln)
            label = 90
            continue
        if label == 170:
            if ncalls != nfopt:
                f = fmin
                x = xopt.copy()
                g = gopt.copy()
            if ier != 0:
                return x, f, g, ier, ncalls
            label = 125
        if label == 125:
            ssum = float(g @ ginit_v)
            beta = (gsqrd - ssum) / (gmin - ginit)
            if abs(beta * gmin) > 0.2 * gsqrd:
                iretry += 1
                if iretry <= 0:
                    label = 110
                    continue
            # label 135
            if f < finit:
                iterfm = iterc
            if iterc >= iterfm + MXFCON:
                ier = 132
                return x, f, g, ier, ncalls
            dfpr = stmin * ginit
            if iretry > 0:
                label = 10
                continue
            restart = (iterrs == 0 or iterc - iterrs >= n or abs(ssum) >= 0.2 * gsqrd)
            if not restart:
                gama = float(g @ rsdg) / gamden
                ssum2 = float(g @ rsdx)
                if abs(beta * gmin + gama * ssum2) >= 0.2 * gsqrd:
                    restart = True
                else:
                    w = -g + beta * w + gama * rsdx
                    label = 80
                    continue
            # label 155: restart procedure
            gamden = gmin - ginit
            rsdx = w.copy()
            rsdg = g - ginit_v
            w = -g + beta * w
            iterrs = iterc
            label = 80
            continue
