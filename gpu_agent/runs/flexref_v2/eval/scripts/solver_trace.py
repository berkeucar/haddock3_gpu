"""Read-only RKN solver diagnostics for development. AI-written, pending review.

This opt-in observer lives outside src. It never replaces a calculation,
clears a solver flag or decides whether a proposal should be accepted.
Use one observer per system, one context per eager step or graph capture.
Only read the result after that step (or a replay), outside capture.
"""
from contextlib import contextmanager
import inspect
import math
import sys

import torch


def _bad(tensor):
    return ~torch.isfinite(tensor.detach()).flatten(1).all(1)


def spectrum(matrix, valid):
    """Offline FP64 diagnostic on one unpadded CPU row. Never used in a solve."""
    if matrix.device.type != "cpu" or matrix.ndim != 2 or valid.dtype != torch.bool:
        raise ValueError("expected one CPU mass matrix and a Boolean mask")
    active = matrix.detach()[valid][:, valid].double()
    if not active.numel() or not torch.isfinite(active).all():
        raise ValueError("empty or nonfinite active matrix")
    sv = torch.linalg.svdvals(active)
    cutoff = len(sv) * torch.finfo(sv.dtype).eps * sv[0]
    return dict(dof=len(sv), rank=int((sv > cutoff).sum()),
                condition=float(sv[0] / sv[-1]) if sv[-1] else math.inf)


class SolverTrace:
    # Take snapshots BEFORE failed rows are masked and before the thermostat
    # changes the acceleration. Locate each site uniquely, never guess offsets.
    _sites = {
        "factor": "self.solve_failed.logical_or_((info",
        "rhs": "tau = tau.masked_fill(",
        "solution": "KE = 0.5 *",
        "final": "if self.dev.type !=",
    }
    _fields = ("kinematics", "force", "inertia", "matrix", "info", "factor",
               "rhs", "solution", "kinetic", "temperature", "coupled", "acceleration",
               "min_diagonal", "max_diagonal", "reused", "flagged")

    def __init__(self, system):
        self.system = system
        self.code = system.accelerations.__func__.__code__
        lines, start = inspect.getsourcelines(self.code)
        self.sites = {}
        for label, pattern in self._sites.items():
            line, = [start + k for k, s in enumerate(lines) if s.strip().startswith(pattern)]
            self.sites[line] = label
        self.records = torch.empty(4, system.B, len(self._fields),
                                   device=system.dev, dtype=torch.float64)
        self.location = None
        self.slot = 0

    def begin(self, stage, cycle, step, phase):
        """Reset only the observer. Call on the execution stream before each replay."""
        if phase not in ("warmup", "capture", "proposal", "checked", "eager"):
            raise ValueError("unknown step context")
        self.location = dict(stage=stage, cycle=cycle, step=step, phase=phase)
        self.records.fill_(float("nan"))
        self.slot = 0

    def _store(self, **values):
        for key, value in values.items():
            self.records[self.slot, :, self._fields.index(key)].copy_(value.detach())

    def _observe(self, site, vals):
        if self.slot >= 4:
            raise RuntimeError("more than one RKN4 step in trace")
        if site == "factor":
            L = vals["L"]
            diagonal = L.diagonal(dim1=1, dim2=2).abs()
            self._store(info=vals["info"], factor=_bad(L), reused=torch.zeros_like(vals["info"]),
                        min_diagonal=diagonal.masked_fill(~self.system.valid, float("inf")).amin(1),
                        max_diagonal=diagonal.masked_fill(~self.system.valid, 0.).amax(1))
        elif site == "rhs":
            if "info" not in vals:
                if self.slot != 2:
                    raise RuntimeError("unexpected mass matrix reuse")
                # k3 reuses k2's factor, not its RHS or solution.
                for name in ("info", "factor", "min_diagonal", "max_diagonal"):
                    col = self._fields.index(name)
                    self.records[2, :, col].copy_(self.records[1, :, col])
                self._store(reused=torch.ones_like(self.system.solve_failed))
            self._store(kinematics=_bad(vals["x"]) | _bad(vals["S"]) | _bad(vals["qd"]),
                        force=_bad(vals["F_atoms"]), inertia=_bad(vals["Ig"]),
                        matrix=_bad(vals["M"]), rhs=_bad(vals["tau"]))
        elif site == "solution":
            self._store(solution=_bad(vals["acc"]))
        else:
            ke = vals["KE"]
            temp = vals.get("T")
            self._store(kinetic=ke, coupled=torch.full_like(ke, int(temp is not None)),
                        temperature=temp if temp is not None else self.system.temperature(ke),
                        acceleration=_bad(vals["acc"]), flagged=self.system.solve_failed)
            self.slot += 1

    def _frame(self, frame, event, arg):
        if event == "line" and frame.f_lineno in self.sites:
            self._observe(self.sites[frame.f_lineno], frame.f_locals)
        return self._frame

    def _select(self, frame, event, arg):
        if (event == "call" and frame.f_code is self.code
                and frame.f_locals["self"] is self.system):
            return self._frame
        return None

    @contextmanager
    def observe(self):
        """Only the calling thread's selected solver is traced."""
        if self.location is None or sys.gettrace() is not None:
            raise RuntimeError("expected begin() and an untraced thread")
        sys.settrace(self._select)
        try:
            yield
        finally:
            sys.settrace(None)

    def report(self, *, accepted):
        """First observed anomaly per row. A partial observation is never clean."""
        if self.location is None:
            raise RuntimeError("call begin() first")
        first = {}
        count = 0
        for site, rows in enumerate(self.records.cpu().tolist(), 1):
            if all(math.isnan(r[-1]) for r in rows):
                break
            count += 1
            for row, values in enumerate(rows):
                rec = dict(zip(self._fields, values))
                flags = ("kinematics", "force", "inertia", "matrix", "factor", "rhs",
                         "solution", "coupled", "acceleration", "reused", "flagged")
                if any(rec[k] not in (0., 1.) for k in flags) or not math.isfinite(rec["info"]):
                    raise RuntimeError("incomplete trace row")
                if row in first:
                    continue
                issues = [k for k in flags[:4] if rec[k]]
                if rec["info"]:
                    issues.append("factorization")
                issues.extend(k for k in ("factor", "rhs", "solution") if rec[k])
                if not math.isfinite(rec["kinetic"]):
                    issues.append("kinetic")
                if rec["coupled"] and (not math.isfinite(rec["temperature"])
                                        or rec["temperature"] <= 0):
                    issues.append("temperature")
                if rec["acceleration"]:
                    issues.append("acceleration")
                if rec["flagged"]:
                    issues.append("solver flag")
                if issues:
                    first[row] = dict(row=row, substep=f"k{site}", issues=issues,
                                      info=int(rec["info"]), reused=bool(rec["reused"]),
                                      **{k: rec[k] if math.isfinite(rec[k]) else None
                                         for k in ("kinetic", "temperature",
                                                   "min_diagonal", "max_diagonal")})
        complete = count == 4
        if accepted and not complete:
            raise RuntimeError("incomplete accepted-step trace")
        return dict(**self.location, accepted=accepted, complete=complete,
                    calls=count, first=list(first.values()))
