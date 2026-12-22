"""CPU/CNS restraint partitions for flexref and emref, then flexref velocities.

AI-written, pending human scientific review. See PARTITION_REFERENCE.md
and VELOCITY_REFERENCE.md.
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


class RestraintPartition:
    """Single ambiguous class from read_data.cns, in input record order.

    Reuse the configuration across models. Each draw returns the working
    mask and its own continuation of the same CNS stream. No stream state
    is shared with other models or later calls for scoring.
    """

    def __init__(self, params, nrestraints):
        self.count = index(nrestraints)
        self.npart = int(params.get("npart", 2))
        if self.count < 0 or self.npart < 1:
            raise ValueError("expected a nonnegative restraint count and positive partition count")
        self.remove = params.get("randremoval", True) and not params.get("contactairs", False)

    @property
    def reported_npart(self):
        """print_coorheader.cns reports zero when removal is disabled."""
        return self.npart if self.remove and self.count >= self.npart else 0

    def draw(self, seed):
        stream = VelocityStream(seed)
        n, k = self.count, self.npart
        active = np.ones(n, dtype=bool)
        if self.remove and n:
            # CNS makes at most eleven complete passes. An empty bin
            # anywhere triggers a redraw. On exhaustion retain pass 11.
            for _ in range(11):
                bins = (k * stream._uniforms(n)).astype(int)
                if n == k:
                    # The draws are consumed, but CNS assigns by position.
                    bins = np.arange(n)
                    break
                if len(set(bins)) == k:
                    break
            if n >= k:
                active = bins != k - 1  # noe cv selects the last bin
        if n < k:
            # Both drivers request part=1 after reading NUMNOE, even
            # when the original partition request was switched off.
            stream._uniforms(n)
        return active, stream


class VelocityStream:
    """Follow the model seed from read_data.cns through consecutive MD stages."""

    def __init__(self, seed):
        self.state = index(seed)
        if not -(_MODULUS + 1) <= self.state <= _MODULUS:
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

    @staticmethod
    def for_model(seed, params, nrestraints):
        """Return the continuation for diagnostics that need only velocities."""
        return RestraintPartition(params, nrestraints).draw(seed)[1]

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
