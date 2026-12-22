"""AI-written development diagnostics, pending human review.

Observe all three distinct RKN4 force positions without feeding the
diagnostic forces back into the trajectory. k3 shares k2's coordinates.
"""
from copy import copy
import json
from pathlib import Path
import torch


def active_keys(x, pairs, cutoff2, dtype):
    """Compare directed entries for symmetric lists, unordered otherwise."""
    i, j = pairs["i"], pairs["j"]
    inside = (x[0, i] - x[0, j]).to(dtype).square().sum(-1) < cutoff2
    if not pairs["sym"]:
        i, j = torch.minimum(i, j), torch.maximum(i, j)
    key = (i * x.shape[1] + j) * 4 + pairs["is14"].long() * 2 + pairs["intra"].long()
    return key[inside].sort().values


def missing(reference, seen):
    if not len(seen):
        return len(reference)
    idx = torch.searchsorted(seen, reference).clamp_max(len(seen) - 1)
    return int((reference != seen[idx]).sum())


def compare(pot, static, group, row, x, kinter):
    # Take only real entries for this model. Preserve direction, topology
    # flags and ordering, but renumber its batch index to zero.
    start, end = static["bounds"][row:row+2].tolist()
    if not 0 <= start <= end <= static["n"] or not static["valid"][start:end].all():
        raise ValueError("invalid static pair range")
    old = {k: static[k][start:end] for k in ("i", "j", "is14", "intra")}
    old.update(b=torch.zeros_like(old["i"]), sym=static["sym"])
    # Rebuild in float64, then evaluate using the original force kernel
    # and precision. Compare membership separately from reduction noise.
    builder = copy(pot)
    builder.pdt = torch.float64
    fresh = builder.build_pairs(x, "tad", group=group[row:row+1])
    if fresh["sym"] != old["sym"]:
        raise ValueError("incompatible pair layouts")
    a = active_keys(x, old, pot.roff2, pot.pdt)
    b = active_keys(x, fresh, pot.roff2, pot.pdt)
    f0 = pot.nonbonded(x, old, kinter, energy=False)[1]
    f1 = pot.nonbonded(x, fresh, kinter, energy=False)[1]
    delta = float((f0 - f1).abs().max())
    if not torch.isfinite(f0).all() or not torch.isfinite(f1).all():
        raise FloatingPointError("nonfinite diagnostic force")
    return missing(b, a), missing(a, b), delta


class ForceProbe:
    def __init__(self, batch, name, group):
        self.batch, self.name, self.group = batch, name, group
        self.slots = batch.X.new_full((3, *batch.X.shape), float("nan"))
        self.slot = self.steps = 0
        self.maxima = self.slots.new_zeros(3)
        self.events = []

    def position(self, x):
        # Warm-up, capture and eager stepping each issue three copies.
        # A replay executes the copies without advancing Python counters.
        self.slots[self.slot].copy_(x)
        self.slot = (self.slot + 1) % 3

    def inspect(self, pairs, kinter):
        self.steps += 1
        # Fetch the current build coordinates outside capture. The original
        # driver replaces X0 even when reusing the same static pair storage.
        d2 = (self.slots - pairs["X0"]).square().sum(-1).amax(-1)
        if not torch.isfinite(d2).all():
            raise FloatingPointError("missing or nonfinite force coordinates")
        self.maxima = torch.maximum(self.maxima, d2.amax(1))
        rows = d2 > self.batch.valid_tol ** 2
        if self.steps == 1:
            rows[:, 0] = True  # three positive controls per stage
        for site, row in rows.nonzero().tolist():
            x = self.slots[site, row:row+1]
            lost, extra, delta = compare(self.batch.pot, pairs, self.group, row, x, kinter)
            self.events.append(dict(step=self.steps, site=(1, 2, 4)[site], row=row,
                                    displacement=float(d2[site, row].sqrt()),
                                    missing=lost, extra=extra, force_delta=delta))
        self.slots.fill_(float("nan"))
        self.slot = 0

    def finish(self, nsteps):
        if self.steps != nsteps:
            raise RuntimeError("incomplete neighbor probe")
        payload = dict(stage=self.name, steps=nsteps, limit=self.batch.valid_tol,
                       max_displacement=self.maxima.sqrt().tolist(), events=self.events)
        with (self.directory / f"neighbors_{self.name}.json").open("x") as stream:
            json.dump(payload, stream, indent=1, allow_nan=False)
        self.batch.log(f"[neighbor probe] {self.name} steps={nsteps} "
                       f"row comparisons={len(self.events)} "
                       f"missing={sum(e['missing'] for e in self.events)}")


def install():
    from haddock.modules.refinement.flexref.gpu import batch_md
    ForceProbe.directory = Path.cwd()
    batch_md.BatchFlexref.neighbor_probe = ForceProbe
