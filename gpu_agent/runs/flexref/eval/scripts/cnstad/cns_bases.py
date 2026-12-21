"""Candidate CNS base rule for the offline flexref audit only.

AI-written reconstruction for human review. Group IDs are zero-based in
order of first member. Neither CNS root labels nor edge directions are inputs.
"""
from numbers import Integral


def predict_bases(sizes, joints):
    """Predict roots in CNS selection order on an already cut forest.

    The initial candidate can be in a different component from the winner.
    Sorting by size and degree, or optimizing each component separately,
    loses that dependence.
    """
    n = len(sizes)
    if not n or any(not isinstance(s, Integral) or s < 1 for s in sizes):
        raise ValueError("expected positive group sizes")
    neighbors = [set() for _ in sizes]
    for i, j in joints:
        if not (0 <= i < n and 0 <= j < n) or i == j or j in neighbors[i]:
            raise ValueError("invalid or duplicate joint")
        neighbors[i].add(j)
        neighbors[j].add(i)
    degree = list(map(len, neighbors))
    if any(d == 0 and s == 1 for d, s in zip(degree, sizes)):
        raise ValueError("isolated singleton outside the reference cases")

    roots = []
    remaining = list(range(n))
    while remaining:
        # Later eligible groups overwrite earlier ones in each CNS pass.
        root = next((i for i in reversed(remaining) if degree[i] and sizes[i] >= 3), None)
        if root is None:
            root = next((i for i in reversed(remaining) if not degree[i]), None)
        if root is None:
            root = next((i for i in reversed(remaining) if sizes[i] >= 2), None)
        if root is None:
            raise ValueError("no suitable base")
        for i in remaining:
            if sizes[i] >= sizes[root] and degree[i] >= degree[root]:
                root = i
        roots.append(root)
        component = set()
        stack = [(root, None)]
        while stack:
            i, parent = stack.pop()
            if i in component:
                raise ValueError("expected a forest after loop cuts")
            component.add(i)
            stack.extend((j, i) for j in neighbors[i] if j != parent)
        remaining = [i for i in remaining if i not in component]
    return roots
