"""Diagnostic reconstruction of CNS group numbering for human review.

AI-written. Use a fixed partition, with loop closures already removed.
Only membership, atom indices and the ordered bonds are inputs. All atom
indices and the returned group numbers follow the one-based CNS convention.
"""
from numbers import Integral

import numpy as np


def number_groups(partition, bonds):
    """Number the rigid components by surviving provisional label.

    On a collision the previously assigned higher neighbor keeps its
    label. Directed unions implement replacing the current label globally.
    Union by rank or sorting the neighbor list would change the winner.
    """
    group = np.asarray(partition)
    if group.ndim != 1 or not group.size or group.dtype.kind not in "iu":
        raise ValueError("expected an integer partition")
    higher = [[] for _ in group]
    seen = set()
    for a, b in bonds:
        if not isinstance(a, Integral) or not isinstance(b, Integral):
            raise ValueError("expected integer atom IDs")
        i, j = sorted((int(a)-1, int(b)-1))
        if not 0 <= i < j < len(group) or (i, j) in seen:
            raise ValueError("invalid or duplicate bond")
        seen.add((i, j))
        if group[i] == group[j]:
            higher[i].append(j)

    labels = [-1] * len(group)
    parent = []

    def survivor(label):
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    for i, neighbors in enumerate(higher):
        if labels[i] < 0:
            labels[i] = len(parent)
            parent.append(labels[i])
        for j in neighbors:
            if labels[j] < 0:
                labels[j] = labels[i]
            else:
                parent[survivor(labels[i])] = survivor(labels[j])

    # Each merge is internal to one input group. Extra surviving labels
    # therefore mean an input group contained disconnected pieces.
    live = [k for k, p in enumerate(parent) if k == p]
    if len(live) != len(set(group)):
        raise ValueError("disconnected rigid group")
    compact = {label: n for n, label in enumerate(live, 1)}
    return np.array([compact[survivor(label)] for label in labels])
