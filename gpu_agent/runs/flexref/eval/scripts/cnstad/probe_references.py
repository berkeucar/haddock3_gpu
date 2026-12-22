"""Check native reference points and weights against the pinned rule and CNS.

AI-written for human review. Only explicit CNS modes launch the pinned
CPU binary. The default reads the private archives.
"""
import argparse
from collections import Counter
from pathlib import Path
import re
import runpy

import numpy as np


HERE = Path(__file__).absolute().parent
VELOCITY = runpy.run_path(str(HERE / "probe_velocities.py"))
BASE = VELOCITY["BASE"]
require = BASE["require"]
reference_plan = runpy.run_path(str(HERE / "reference_atoms.py"))["reference_plan"]


def coefficients(dump, edges):
    """Match every coefficient to its tree, chain, link and directed group."""
    header, marker, tail = dump.partition("More topology information")
    require(marker and tail.count("More topology information") == 0, "ambiguous coefficients")
    keys = []
    for line in header.splitlines():
        if m := re.fullmatch(r"Tree\s+(\d+) has\s+\d+ chains", line.strip()):
            keys.append(("Tree", int(m[1])))
        elif m := re.fullmatch(r"Chain Number\s+(\d+)", line.strip()):
            keys.append(("Chain", int(m[1])))
        elif m := re.match(r"Link\s+(\d+) is group\s+(\d+)", line.strip()):
            if int(m[1]) > 1:
                keys.append(("Link", int(m[1]), int(m[2])))
    require([k[2] for k in keys if k[0] == "Link"] == [e[1] for e in edges],
            "unexpected link order")
    records = tail.strip().splitlines()
    require(len(records) >= len(keys), "truncated coefficient list")
    result = {}
    for key, record in zip(keys, records):
        name, number = key[:2]
        if name != "Link":
            require(re.fullmatch(rf"{name} number\s+{number}", record.strip()), "wrong chain")
            continue
        m = re.fullmatch(rf"Link\s+{number}: COEFIN = (0\.5|1\.0) COEFOUT = (0\.5|1\.0)",
                         record.strip())
        require(m and key[2] not in result, "missing or duplicate coefficient")
        result[key[2]] = tuple(map(float, m.groups()))
    require(tail.count("COEFIN") == tail.count("COEFOUT") == len(result),
            "extra coefficient record")
    return result


def check_links(tree, plan, dump, edges):
    """Verify the printed coefficients and identity of each borrowed point."""
    observed = coefficients(dump, edges)
    points, weights = plan
    sizes = np.bincount(tree.group)
    expected = {}
    for child, parent in enumerate(tree.parent):
        if parent < 0:
            continue
        atom = tree.j_out[child]
        (i,) = np.flatnonzero(points[child] == atom)
        incoming = weights[child][i]
        outgoing = weights[child][-1] if sizes[child] == 1 else 1.
        expected[child+1] = (incoming, outgoing)
        require((atom in points[parent]) == (observed[child+1][0] == .5),
                f"reference mismatch at group {child+1}")
    require(expected == observed, "CNS coefficient mismatch")
    return Counter(observed.values())


def prepare(audit, group, bonds):
    roots, tree = audit["predicted_tree"](group, bonds)
    links = [(i-1, j-1) for i, j in bonds]
    expected = reference_plan(tree, links)
    plan = audit["tad"].reassign_plan(tree, links)
    for name, actual, target in zip(("points", "weights"), plan, expected, strict=True):
        require(len(actual) == len(target) and
                all(np.array_equal(a, b) for a, b in zip(actual, target)),
                f"native {name} differ from pinned rule")
    points, weights = plan
    totals = np.bincount(np.concatenate(points), weights=np.concatenate(weights))
    require(np.array_equal(totals, np.ones(len(group))), "incorrect total weight per atom")
    return roots, tree, plan


def archives(audit):
    totals = Counter()
    cases = 0
    for spec in BASE["ARCHIVES"]:
        graphs = list(BASE["archive"](audit, *spec))
        for model in spec[2]:
            log = BASE["DEV"] / spec[0] / "inputs" / f"topo_{model}.out"
            dumps = log.read_text().split("TREE TOPOLOGY FOLLOWS:")[1:]
            require(len(dumps) == 3, "missing archived coefficient block")
            for k, dump in enumerate(dumps, 1):
                case, group, bonds, _, bases, edges = graphs.pop(0)
                require(case == f"{spec[0]}/topo_{model}/{k}", "wrong archive")
                roots, tree, plan = prepare(audit, group, bonds)
                audit["check_prediction"](roots, tree, bases, edges)
                totals.update(check_links(tree, plan, dump, edges))
                cases += 1
        require(not graphs, "unexpected graph")
    print("Archived topologies", cases, "joints", sum(totals.values()), "coefficients", totals)
    require(cases == 18 and sum(totals.values()) == 1929, "incomplete archive check")


def observe(audit, group, bonds, x, stage, dt, seed):
    roots, tree, plan = prepare(audit, group, bonds)

    def verify(text, edges):
        check_links(tree, plan, text, edges)

    x0, v0, x1, v1 = VELOCITY["reference"](
        audit, group, bonds, roots, tree, x, stage, dt, seed=seed, check_links=verify)
    predicted = VELOCITY["candidate"](audit, tree, bonds, x0, v0, dt, plan=plan)
    return tree, plan, (x0, v0), (x1, v1), predicted


def branch(sizes, order, reverse, permutation):
    """Synthetic branch with a ten-point base and a one-point junction."""
    groups = [1]*10 + [2]
    links = [(i, i+1) for i in range(1, 10)]
    choices = []
    for i, size in enumerate(sizes):
        start = len(groups) + 1
        choices.append((start, 11) if i in reverse else (11, start))
        groups.extend([max(groups)+1]*size)
        if size == 1:
            # A terminal point would merge into the junction.
            groups.extend([max(groups)+1]*3)
        links.extend((j, j+1) for j in range(start, len(groups)))
    bonds = [choices[k] for k in order]
    bonds.insert(1, (10, 11))
    bonds.extend(links)
    group = np.array(groups)
    if permutation is None:
        return group, bonds
    rng = np.random.default_rng(permutation)
    blocks = rng.permutation(np.unique(group))
    indices = np.concatenate([np.flatnonzero(group == g) for g in blocks])
    ids = np.argsort(indices) + 1
    labels = {g: i for i, g in enumerate(blocks, 1)}
    return (np.array([labels[g] for g in group[indices]]),
            [(ids[i-1], ids[j-1]) for i, j in bonds])


def triangle_weight(v, projected):
    """Infer the joint weight in a unit right triangle in the xy plane.

    Weighted centering gives omega_z = ((w+2)A - wB - C) / (2(w+1)).
    A parent's rotation cancels along the incoming z axis. Use two
    independent velocity differences to read the observed rotation.
    """
    a = v[1, 1] - v[2, 0]
    b = v[0, 1] - v[0, 0]
    c = (v[1:, 1] - v[1:, 0]).sum()
    omega = projected[1, 1] - projected[0, 1]
    require(abs(omega - (projected[0, 0] - projected[2, 0])) < 1e-8,
            "inconsistent triangle rotation")
    require(abs(2*omega - a + b) > 1e-6, "weight not observable")
    return (2*a - c - 2*omega) / (2*omega - a + b)


def branch_cases():
    """Yield the same 32 graph inputs for offline and CPU reference checks."""
    for i, sizes in enumerate(((2, 5), (1, 5), (1, 1), (5, 1, 3),
                               (3, 1, 1), (1, 1, 1), (4, 2, 5), (3, 3))):
        order = tuple(range(len(sizes)))
        triangle = sizes == (3, 3)
        for j in range(4):
            seq = order if j % 2 == 0 else order[::-1]
            reverse = (0, 2) if j < 2 else (1,)
            perm = None if triangle or j < 2 else 87+i
            group, bonds = branch(sizes, seq, reverse, perm)
            yield i, triangle, seq, group, bonds


def controls(audit):
    rows = []
    for i, triangle, seq, group, bonds in branch_cases():
        x = np.random.default_rng(254+i).normal(size=(len(group), 3)).round(3)
        if triangle:
            x[9:11] = [[-1, 0, 0], [0, 0, 0]]
            x[11:] = [[0, 0, 1], [1, 0, 1], [0, 1, 1],
                      [0, 0, -1], [1, 0, -1], [0, 1, -1]]
        tree, plan, (x0, v0), expected, predicted = observe(
            audit, group, bonds, x, 3, 0., 14001+i)
        rows.append(VELOCITY["errors"](expected, predicted, tree.ndof))
        differences, _ = VELOCITY["localize"](tree, plan, x0, v0, expected[1], predicted[1])
        require(not differences, "unexpected joint rotation")
        if triangle:
            weights = [triangle_weight(v0[k:k+3], expected[1][k:k+3]) for k in (11, 14)]
            print("Child record order", seq, "inferred weights", *weights)
            require(abs(weights[seq[0]]-1.) < 1e-8 and abs(weights[seq[1]]-.5) < 1e-8,
                    "unexpected triangle weight")
    print("Synthetic controls", len(rows), "max dv/dx/relative KE/T", np.max(rows, axis=0))
    require(len(rows) == 32 and not any(VELOCITY["alarm"](row) for row in rows),
            "control discrepancy")


def interleaved(seed):
    """Three tied eight-point paths and one junction. Atom IDs are one-based."""
    original = np.repeat([1, 2, 3, 4], [8, 1, 8, 8])
    links = [(10, 9), (9, 18)]
    links.insert(seed % 3, (8, 9))
    links.extend((i, i+1) for i in range(1, 25) if original[i-1] == original[i])
    ids = np.random.default_rng(seed).permutation(len(original))
    scrambled = np.empty_like(original)
    scrambled[ids] = original
    by_first = {}
    labels = np.array([by_first.setdefault(g, len(by_first)+1) for g in scrambled])
    return labels, [(ids[i-1]+1, ids[j-1]+1) for i, j in links]


def physical_base(group, bonds, bases, edges):
    """Diagnose a mismatch by endpoints. Never supply remapped IDs to the candidate."""
    expected = {tuple(sorted((i, j))) for i, j in bonds if group[i-1] != group[j-1]}
    actual = {tuple(sorted((i, j))) for _, _, i, j in edges}
    require(len(edges) == 3 and expected == actual, "changed joint partition")
    labels = {}
    for parent, child, i, j in edges:
        for key, atom in ((parent, i), (child, j)):
            require(labels.setdefault(key, group[atom-1]) == group[atom-1],
                    "inconsistent endpoint mapping")
    require(set(labels) == set(labels.values()) == {1, 2, 3, 4}, "ambiguous group mapping")
    (root,) = bases
    require({child for _, child, _, _ in edges} == set(labels) - {root}, "invalid root")
    return int(labels[root]), any(i != j for i, j in labels.items())


def numbering(audit):
    """Separate negative control. Any numbering mismatch still blocks comparison."""
    changed_labels, changed_bases = [], []
    for seed in range(10):
        group, bonds = interleaved(seed)
        # Keep the first-member counterfactual independent of the native builder.
        (predicted,) = audit["predicted_roots"](group, bonds)
        text = BASE["reference"](group, bonds)
        (bases, edges), = audit["topology_dumps"](text)
        physical, changed = physical_base(group, bonds, bases, edges)
        try:
            BASE["check_output"](text, group, bonds, audit)
        except ValueError as exc:
            if not changed or str(exc) != "CNS group numbering or direction mismatch":
                raise
            changed_labels.append(seed)
        else:
            require(not changed, "numbering mismatch went undetected")
        if physical != predicted:
            changed_bases.append(seed)
    print("Numbering conflicts", changed_labels, "physical base conflicts", changed_bases)
    require(not changed_labels and not changed_bases, "interleaved numbering requires review")


def development(audit):
    """Reproduce the old discrepancies and test the new plan on identical inputs."""
    totals = Counter()
    rows = []
    for spec in BASE["ARCHIVES"][:2]:
        graphs = list(BASE["archive"](audit, *spec))
        x = VELOCITY["geometry"](spec)
        for stage, k in enumerate((0, 0, 1, 2)):
            case, group, bonds, split, _, _ = graphs[k]
            require(0 < split < len(group) and
                    all((a <= split) == (b <= split) for a, b in bonds), "component boundary")
            trials = [(0., None), (VELOCITY["DT"], None)]
            if stage != 1:
                trials.append((0., 12401+k))
            for dt, seed in trials:
                tree, _, start, expected, predicted = observe(audit, group, bonds, x, stage, dt, seed)
                if seed is None and dt == 0.:
                    initial = start
                if dt:
                    require(all(np.array_equal(a, b) for a, b in zip(start, initial)),
                            "step inputs differ")
                if seed is not None:
                    require(not np.array_equal(initial[1], start[1]), "repeated velocity draw")
                sections = (slice(None, split), slice(split, None), slice(None))
                dofs = [len(np.unique(group[sel]))+5 for sel in sections[:2]]
                require(sum(dofs) == tree.ndof, "incorrect component degrees of freedom")
                values = [VELOCITY["errors"]((expected[0][s], expected[1][s]),
                                             (predicted[0][s], predicted[1][s]), n)
                          for s, n in zip(sections, dofs + [tree.ndof])]
                rows.extend(values)
                totals["fresh" if seed is not None else "original"] += 1
                print(case, VELOCITY["STAGES"][stage][0], seed or 7243+stage, dt,
                      "dv A/B", *(f"{r[0]:.6g}" for r in values[:2]),
                      "max dx/relative KE/T", *np.max(values, axis=0)[1:])
                if seed is None:
                    legacy = VELOCITY["legacy_plan"](tree, bonds)
                    old = VELOCITY["candidate"](audit, tree, bonds, *start, dt, plan=legacy)
                    control = VELOCITY["errors"](expected, old, tree.ndof)
                    require(np.isfinite(control).all(), "invalid historical comparison")
                    totals["old velocity alerts"] += int(control[0] > 1e-8)
                    print("  original plan max dv", control[0])
    print(totals, "max dv/dx/relative KE/T", np.max(rows, axis=0))
    require(totals == {"original": 16, "fresh": 6, "old velocity alerts": 10},
            "missing case or historical discrepancies not reproduced")
    require(not any(VELOCITY["alarm"](row) for row in rows), "reference plan requires review")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--controls-cns", action="store_true")
    mode.add_argument("--dev-cns", action="store_true")
    mode.add_argument("--numbering-cns", action="store_true",
                      help="isolate the known synthetic numbering discrepancy")
    args = parser.parse_args()
    require(HERE.resolve() == HERE, "linked diagnostic checkout")
    runpy.run_path(str(BASE["GA"] / "hooks/guard.py"))["check_checkout"]()
    audit = runpy.run_path(str(HERE / "audit_reassignment.py"))
    audit["torch"].set_num_threads(1)
    if args.controls_cns:
        controls(audit)
    elif args.numbering_cns:
        numbering(audit)
    else:
        archives(audit)
        if args.dev_cns:
            development(audit)


if __name__ == "__main__":
    run()
