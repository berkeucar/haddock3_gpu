"""AI-written CPU numbering checks for review. No GPU or dynamics steps.

The default reads only development archives. Explicit --cns also runs
the synthetic controls and the two pinned development graphs in CNS.
"""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).absolute().parent
REF = runpy.run_path(str(HERE / "probe_references.py"))
BASE = REF["BASE"]
require = BASE["require"]
number_groups = runpy.run_path(str(HERE / "cns_numbering.py"))["number_groups"]


def observed_ids(components, bases, edges):
    """Read the CNS IDs from its endpoints, without consulting a prediction."""
    labels = {}
    for parent, child, a, b in edges:
        for reported, atom in ((parent, a), (child, b)):
            piece = components[atom-1]
            require(labels.setdefault(piece, reported) == reported, "conflicting CNS labels")
    pieces = set(components)
    unseen = pieces - labels.keys()
    unused = set(range(1, len(pieces)+1)) - set(labels.values())
    # A one-group tree has no endpoints. Only one such label can be
    # recovered by elimination when more than one component is present.
    require(len(unseen) == len(unused) <= 1, "ambiguous CNS labels")
    if unseen:
        (isolated,) = unused
        require(isolated in bases, "unidentified non-base")
        labels[unseen.pop()] = isolated
    return np.array([labels[g] for g in components])


def bridge(swap, flip_a, flip_b):
    """Two equal paths plus a junction. Atom 4 joins the two provisional labels."""
    group = np.array([1, 2, 1, 1, 1, 1, 2, 2, 2, 2, 3])
    middle = [(5, 4) if flip_a else (4, 5), (6, 4) if flip_b else (4, 6)]
    if swap:
        middle.reverse()
    bonds = [(1, 5), *middle, (3, 6), (2, 7), (7, 8), (8, 9), (9, 10), (1, 11), (11, 2)]
    return group, bonds


def independent(seed):
    """Permute atoms, ordered bonds and endpoint orientation on new graphs."""
    rng = np.random.default_rng(seed)
    kind = (seed-110) % 4
    sizes = ((7, 7, 7), (9, 4, 6), (5, 7, 7), (8, 6, 5, 5))[kind]
    group = [1]
    bonds = []
    for k, size in enumerate(sizes, 2):
        start = len(group)+1
        group.extend([k]*size)
        bonds.append((1, start))
        for i in range(1, size):
            parent = (i-1)//2 if kind == 1 or (kind == 3 and k % 2) else i-1
            bonds.append((start+parent, start+i))
        if kind == 2:
            bonds.append((start+size-1, start))
    ids = rng.permutation(len(group))
    scrambled = np.empty(len(group), dtype=int)
    scrambled[ids] = group
    rng.shuffle(bonds)
    links = []
    for a, b in bonds:
        if rng.integers(2):
            a, b = b, a
        links.append((ids[a-1]+1, ids[b-1]+1))
    return scrambled, links


def verify(audit, partition, bonds, archived=None):
    roots, tree = audit["predicted_tree"](partition, bonds, numbering=number_groups)
    plan = REF["reference_plan"](tree, [(a-1, b-1) for a, b in bonds])
    if archived is None:
        text = BASE["reference"](partition, bonds)
        bases, edges = BASE["parse_output"](text, partition, audit)
    else:
        bases, edges, text = archived
    pieces = audit["connected_groups"](len(partition), bonds, bases, edges)
    actual = observed_ids(pieces, bases, edges)
    require(np.array_equal(tree.group + 1, actual), "numbered membership differs")
    audit["check_prediction"](roots, tree, bases, edges)
    REF["check_links"](tree, plan, text, edges)
    # Compare physical root membership as well as the ordered numeric IDs.
    def members(labels, root_ids):
        return [tuple(np.flatnonzero(labels == i)) for i in root_ids]

    physical = members(actual, bases)
    require(members(tree.group + 1, roots) == physical, "physical base differs")
    previous, _ = audit["predicted_tree"](pieces, bonds)
    return Counter(graphs=1, groups=tree.ngroups, bases=len(bases), joints=len(edges),
                   old_label_errors=int(not np.array_equal(pieces, actual)),
                   old_base_errors=int(members(pieces, previous) != physical))


def controls(audit):
    original = Counter()
    for seed in range(10):
        original.update(verify(audit, *REF["interleaved"](seed)))
    require(original["old_label_errors"] == 7 and original["old_base_errors"] == 4,
            "previous numbering alarm was not reproduced")
    print("Original", dict(original))
    bridges = Counter()
    for flags in product((False, True), repeat=3):
        bridges.update(verify(audit, *bridge(*flags)))
    print("Bridge", dict(bridges))
    fresh = Counter()
    for seed in range(110, 142):
        fresh.update(verify(audit, *independent(seed)))
    print("Independent", dict(fresh))


def development(audit, use_cns):
    saved, fresh = Counter(), Counter()
    for spec in BASE["ARCHIVES"]:
        graphs = list(BASE["archive"](audit, *spec))
        for model in spec[2]:
            log = BASE["DEV"] / spec[0] / "inputs" / f"topo_{model}.out"
            dumps = log.read_text().split("TREE TOPOLOGY FOLLOWS:")[1:]
            require(len(dumps) == 3, "incomplete archive")
            for k, dump in enumerate(dumps, 1):
                case, group, bonds, _, bases, edges = graphs.pop(0)
                require(case == f"{spec[0]}/topo_{model}/{k}", "unexpected topology")
                saved.update(verify(audit, group, bonds, (bases, edges, dump)))
                if use_cns and spec[0] != "topo0":
                    fresh.update(verify(audit, group, bonds))
        require(not graphs, "unexpected archive entries")
    require(saved["graphs"] == 18 and saved["joints"] == 1929, "missing archived graphs")
    print("Archived development", dict(saved))
    if use_cns:
        require(fresh["graphs"] == 6 and fresh["joints"] == 835, "missing fresh graphs")
        print("Fresh development", dict(fresh))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cns", action="store_true", help="run CPU zero-step controls")
    args = parser.parse_args()
    require(HERE.resolve() == HERE, "linked diagnostic checkout")
    runpy.run_path(str(BASE["GA"] / "hooks/guard.py"))["check_checkout"]()
    audit = runpy.run_path(str(HERE / "audit_reassignment.py"))
    audit["torch"].set_num_threads(1)
    if args.cns:
        controls(audit)
    development(audit, args.cns)


if __name__ == "__main__":
    run()
