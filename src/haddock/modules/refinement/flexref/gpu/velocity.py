"""CPU/CNS Cartesian velocity draws for the opt-in flexref drivers.

AI-written, pending human scientific review. See VELOCITY_REFERENCE.md.
One stream per model, advanced in CNS command order, outside graph capture.
"""
from functools import lru_cache
from operator import index

import numpy as np


_MODULUS = 2147483647
_MULTIPLIER = 16807
# ggubfs uses this rounded coefficient, not 1 / _MODULUS.
_UNIFORM_SCALE = 4.656612736467923e-10


@lru_cache(maxsize=1)
def _multipliers():
    """Consecutive powers for a block of draws. Products fit in signed int64."""
    powers = np.empty(12 * 2048, dtype=np.int64)
    state = 1
    for i in range(len(powers)):
        state = state * _MULTIPLIER % _MODULUS
        powers[i] = state
    powers.flags.writeable = False
    return powers


class VelocityStream:
    """Follow the model seed from read_data.cns through consecutive MD stages."""

    def __init__(self, seed):
        self.state = index(seed)
        if self.state > _MODULUS:
            raise ValueError("expected a CNS model seed in signed 32-bit range")

    def _uniforms(self, count):
        values = np.empty(count)
        i = 0
        if count and self.state == _MODULUS:
            self.state = 0
            values[0] = 0.
            i += 1
        if i < count and self.state < 1:
            self.state = 991909854
            values[i] = 0.4618940059564438
            i += 1
        powers = _multipliers()
        while i < count:
            states = (powers[:count - i] * self.state) % _MODULUS
            self.state = int(states[-1])
            values[i:i + len(states)] = states * _UNIFORM_SCALE
            i += len(states)
        return values

    @classmethod
    def for_model(cls, seed, params, nrestraints):
        """Account for NOE partition draws without changing the working set.

        Only the ambiguous class is supported. CNS retries empty partitions
        up to ten times, except for one restraint per partition. When there
        are too few restraints, flexref.cns then requests one partition.
        """
        stream = cls(seed)
        if params.get("randremoval", True) and nrestraints:
            npart = int(params.get("npart", 2))
            if npart < 1:
                raise ValueError("expected a positive partition count")
            for _ in range(11):
                u = stream._uniforms(nrestraints)
                if nrestraints == npart or len(set((npart * u).astype(int))) == npart:
                    break
            if nrestraints < npart:
                stream._uniforms(nrestraints)
        return stream

    def cartesian(self, tree, masses, temperature, *, new_topology):
        """Return (N, 3) Å/ps in atom order, at the pre-decrement bath.

        CNS initializes each singleton with three random numbers on topology
        creation and again at reassign=true. No such draws on carried cycles.
        """
        n = len(tree.group)
        mass = np.asarray(masses, dtype=float)
        if (mass.shape != (n,) or not np.isfinite(mass).all() or np.any(mass <= 0)
                or not np.isfinite(temperature) or temperature < 0):
            raise ValueError("invalid Maxwell masses or bath temperature")
        skips = 3 * int(np.count_nonzero(np.bincount(tree.group) == 1))
        if new_topology:
            self._uniforms(skips)
        # gauss sums twelve uniforms sequentially. xrmaxw converts to Å/ps.
        # Each component is a separate pass over the entire atom selection.
        draws = self._uniforms(36 * n).reshape(3, n, 12)
        total = np.zeros((3, n))
        for j in range(12):
            total += draws[:, :, j]
        v = (total.T - 6.) * np.sqrt(0.001987191 * temperature / mass[:, None])
        self._uniforms(skips)
        return v * 20.45482949774598
