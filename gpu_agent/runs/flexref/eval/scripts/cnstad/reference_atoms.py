"""Proposed reference and weight rule for the CPU investigation only.

AI-written for human review. All indices, including the ordered bond
endpoints, are zero-based. The tree must already have an unambiguous base.
"""
import numpy as np


def reference_plan(tree, bonds):
    """Build the point lists and relative weights used by cns_reassign.

    Prefer a singleton child. Within each class the last joint in MTF
    record order wins, independent of the order of its two endpoints.
    """
    members = [[] for _ in tree.parent]
    for atom, group in enumerate(tree.group):
        members[group].append(atom)
    if not all(members):
        raise ValueError("empty rigid group")
    joints = {}
    for child, parent in enumerate(tree.parent):
        if parent < 0:
            if len(members[child]) == 1:
                raise ValueError("singleton base")
            continue
        a, b = int(tree.j_in[child]), int(tree.j_out[child])
        key = min(a, b), max(a, b)
        if a not in members[parent] or b not in members[child] or key in joints:
            raise ValueError("inconsistent joint endpoints")
        joints[key] = child

    selected = {}
    seen = set()
    for a, b in bonds:
        key = min(a, b), max(a, b)
        if key not in joints:
            continue
        if key in seen:
            raise ValueError("duplicate joint record")
        seen.add(key)
        child = joints[key]
        parent = tree.parent[child]
        if len(members[parent]) == 1:
            if (parent not in selected or len(members[child]) == 1
                    or len(members[selected[parent]]) > 1):
                selected[parent] = child
    if len(seen) != len(joints):
        raise ValueError("missing joint record")

    shared = {tree.j_out[child] for child in selected.values()}
    points, weights = [], []
    for g, atoms in enumerate(members):
        if len(atoms) == 1:
            if g not in selected:
                raise ValueError("singleton without a child")
            atoms = atoms + [tree.j_out[selected[g]]]
        points.append(np.asarray(atoms, dtype=int))
        weights.append(np.array([0.5 if atom in shared else 1.0 for atom in atoms]))
    return points, weights
