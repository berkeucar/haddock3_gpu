"""Read-only CPU replay of existing development diagnostics. No CNS or jobs.

AI-written diagnostic for human review. Run with python3 -IB. The private
archive is intentionally absent from Git. This script cannot issue a verdict.
It compares predicted and default roots on the same fixed group graph.
It cannot establish that production grouping is correct.
"""
from collections import Counter
from pathlib import Path
import re
import runpy
from types import SimpleNamespace

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
GA = HERE.parents[4]
DEV = GA / "runs/flexref/dev"
FIXTURE = runpy.run_path(str(HERE / "t_reassignment_offline.py"))
tad = FIXTURE["tad"]
topology = FIXTURE["load"]("tad_topology")
predict_bases = runpy.run_path(str(HERE / "cns_bases.py"))["predict_bases"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def topology_dumps(text):
    """Keep the one-based group IDs, directed joint atoms and all bases."""
    for raw in text.split("TREE TOPOLOGY FOLLOWS:")[1:]:
        header, end, _ = raw.partition("More topology information")
        require(end, "truncated tree dump")
        bases = [int(i) for i in re.findall(r"The base is group\s+(\d+)", header)]
        counts = re.findall(r"The number of trees is\s+(\d+)", header)
        trees = re.findall(r"Tree\s+(\d+) has\s+(\d+) chains", header)
        require(counts == [str(len(bases))] and
                [int(i) for i, _ in trees] == list(range(1, len(bases) + 1)),
                "incomplete tree list")
        chains = [int(i) for i in re.findall(r"Chain Number\s+(\d+)", header)]
        require(all(int(count) > 0 for _, count in trees) and
                chains == [i for _, count in trees for i in range(1, int(count) + 1)],
                "incomplete chain list")
        edges = []
        for chain in re.split(r"Chain Number\s+\d+", header)[1:]:
            links = re.findall(r"Link\s+(\d+) is group\s+(\d+) INATM =\s*(\d+) OUTATM =\s*(\d+)", chain)
            rows = [tuple(map(int, link)) for link in links]
            require(rows and rows[0][2] == rows[-1][3] == 0 and
                    [r[0] for r in rows] == list(range(1, len(rows) + 1)),
                    "invalid chain sequence")
            edges.extend((a[1], b[1], a[3], b[2]) for a, b in zip(rows, rows[1:]))
        require(bases and len(set(bases)) == len(bases), "missing or duplicate base")
        yield bases, edges


def connectivity(paths):
    """Read just atom counts and ordered bonds from these archived MTF files."""
    n, bonds = 0, []
    for path in paths:
        text = path.read_text()
        atoms = text.split("_cns_mtf_atom.atom_mass")[1].split("loop_")[0]
        ids = [int(i) for i in re.findall(r"^[ \t]*(\d+)\s", atoms, re.M)]
        require(ids and ids == list(range(1, len(ids) + 1)), "unexpected atom numbering")
        for row in text.split("_cns_mtf_bond.id[2]")[1].split("loop_")[0].splitlines():
            if not row.strip() or row.startswith("#"):
                continue
            i, j = map(int, row.split())
            if i == -1:
                break
            require(1 <= i <= len(ids) and 1 <= j <= len(ids) and i != j, "invalid bond")
            bonds.append((n + i, n + j))
        n += len(ids)
    return n, bonds


def connected_groups(n, bonds, bases, edges):
    """Recover the partition without using the group IDs of the joints."""
    joint = {tuple(sorted((i, j))) for _, _, i, j in edges}
    require(len(joint) == len(edges) and joint <= {tuple(sorted(b)) for b in bonds},
            "duplicate or unknown joint bond")
    neighbors = [[] for _ in range(n + 1)]
    for i, j in bonds:
        if tuple(sorted((i, j))) not in joint:
            neighbors[i].append(j)
            neighbors[j].append(i)
    # Number by first member as in tad_topology.build_tree.
    group = np.zeros(n + 1, dtype=int)
    count = 0
    for i in range(1, n + 1):
        if group[i]:
            continue
        count += 1
        todo = [i]
        while todo:
            atom = todo.pop()
            if not group[atom]:
                group[atom] = count
                todo.extend(neighbors[atom])
    require(count == len(edges) + len(bases), "ambiguous grouping or unrecorded cut")
    require(sorted(bases + [b for _, b, _, _ in edges]) == list(range(1, count + 1)),
            "invalid parent assignment")
    return group[1:]


def grouped(n, bonds, bases, edges):
    """Require the original first-member numbering for the historical audit."""
    group = connected_groups(n, bonds, bases, edges)
    require(all(group[i-1] == a and group[j-1] == b for a, b, i, j in edges),
            "CNS group numbering or direction mismatch")
    return group


class FixedGroups:
    """Supply only the archived graph. Group chemistry is already fixed."""

    def __init__(self, n, bonds):
        self.atoms = SimpleNamespace(name=[""] * n, resname=[""] * n)
        self.bonds = [(i - 1, j - 1) for i, j in bonds]
        self.diheds = self.imprs = ()

    def __len__(self):
        return len(self.atoms.name)


def predicted_tree(group, bonds, *, numbering=None):
    """Use sizes and undirected connectivity only, with no trace labels."""
    if numbering is not None:
        group = numbering(group, bonds)
    # The production builder indexes components by first atom. Compute
    # its index translation entirely from the input before choosing bases.
    ids = np.array(list(dict.fromkeys(group))) - 1
    require(np.array_equal(np.sort(ids), np.arange(len(ids))), "invalid group IDs")
    if numbering is None:
        require(np.array_equal(ids, np.arange(len(ids))), "expected first-member IDs")
    ff = SimpleNamespace(top=FixedGroups(len(group), bonds), dihe_k=(), impr_k=())
    joints = [(group[i-1] - 1, group[j-1] - 1)
              for i, j in bonds if group[i-1] != group[j-1]]
    roots = predict_bases(np.bincount(group)[1:], joints)

    def predicted_root(component):
        hits = [g for g in component if ids[g] in roots]
        require(len(hits) == 1, "expected one predicted root per component")
        return hits[0]

    tree = topology.build_tree(ff, group, base_pref=predicted_root)
    if numbering is not None:
        # Translate the candidate only. Preserve -1 for a base's parent.
        old = np.argsort(ids)
        parent = tree.parent[old].copy()
        parent[parent >= 0] = ids[parent[parent >= 0]]
        tree = topology.Tree(ids[tree.group], parent, tree.j_in[old], tree.j_out[old],
                             ids[tree.order], [ids[g] for g in tree.bases], tree.cut)
    require(not tree.cut and np.array_equal(tree.group + 1, group), "group mismatch")
    # build_tree emits components in first-member order, unlike CNS.
    require(sorted(tree.bases) == sorted(roots), "predicted root lost in tree builder")
    return [g + 1 for g in roots], tree


def check_prediction(roots, tree, bases, edges):
    require(roots == bases, f"predicted bases {roots}, CNS bases {bases}")
    actual = {(tree.parent[g] + 1, g + 1, tree.j_in[g] + 1, tree.j_out[g] + 1)
              for g in tree.order if tree.parent[g] >= 0}
    require(len(actual) == len(edges) and actual == set(edges), "directed joint mismatch")


def compare_trees(n, bonds, bases, edges):
    """Exercise both root choices, holding all group assignments fixed."""
    group = grouped(n, bonds, bases, edges)
    roots, ref = predicted_tree(group, bonds)
    check_prediction(roots, ref, bases, edges)
    ff = SimpleNamespace(top=FixedGroups(n, bonds), dihe_k=(), impr_k=())
    other = topology.build_tree(ff, group)
    require(not other.cut and np.array_equal(other.group + 1, group), "default group mismatch")
    sizes = Counter(group)
    for a, b in zip(ref.bases, other.bases):
        print(f"CNS root {a+1} ({sizes[a+1]} atoms)  default {b+1} ({sizes[b+1]} atoms)")
    return ref, other


def vectors(path, n):
    data = np.loadtxt(path)
    require(data.shape == (n, 4) and np.isfinite(data).all() and
            np.array_equal(data[:, 0], np.arange(1, n + 1)), "invalid vector table")
    return data[:, 1:]


def check_input(path, unit=None):
    """Refuse to pair a dump with an incompatible integration or velocity input."""
    lines = [line.strip() for line in path.read_text().splitlines()]
    for field in ("do (mass=100) (all)", "flag exclude * end", "reassign true",
                  "timestep=0.0000001", "nstep=1", "ntrfrq=0"):
        require(lines.count(field) == 1, f"unexpected {field} in {path.name}")
    require(sum(line.startswith("tcoupling = false ") for line in lines) == 1,
            "unexpected temperature coupling")
    value = "0" if unit else "maxwell(2000)"
    draws = [f"do (v{c} = {value}) (all)" for c in "xyz"]
    if unit:
        c, i = unit
        draws.append(f"do (v{c} = 1) (id {i})")
        require(f"set display=v_{c}{i}.txt end" in lines, "wrong unit output")
    require([line for line in lines if line.startswith("do (v")] == draws,
            "unexpected velocity input")


def replay(tree, bonds, x, inputs):
    """The archived outputs follow ONE tiny force-free step, not just projection."""
    system = tad.TADSystem(tree, np.full(len(x), 100.), device="cpu")
    plan = tad.reassign_plan(tree, [(i - 1, j - 1) for i, j in bonds])
    positions = system.setup(torch.from_numpy(x[None]))
    _, _, a, u = system.frames(*positions)
    rates = np.stack([tad.cns_reassign(system, plan, x, v, a[0].numpy(), u[0].numpy())
                      for v in inputs])

    def zero(coords):
        return torch.zeros_like(coords), coords.new_zeros(len(coords))

    result = []
    for q in torch.from_numpy(rates).split(16):
        positions = system.setup(torch.from_numpy(x[None]).expand(len(q), -1, -1))
        state = tad.TADState(*positions, *system.ydot_from_u(*positions[:2], q))
        tad.rkn4_step(system, state, 1e-7, zero, gamma=0)
        after = system.u_from_ydot(*state.y[:2], *state.yd)
        result.append(FIXTURE["cartesian"](system, state.y, after).numpy())
    return np.concatenate(result)


def run():
    pair = "PeNi4_vs_ompC_ATCC_25922"
    require(pair in (GA / "panels/dev_pairs.txt").read_text().split(), "expected development pair")
    full, small = DEV / "topo/inputs", DEV / "PeNi4"
    require((full / (pair + "_ambig.tbl")).is_file(), "unexpected development archive")
    peptide = "peptide_rechain_haddock.psf"
    require((small / peptide).read_bytes() == (full / peptide).read_bytes(), "topologies differ")
    n, bonds = connectivity([full / "receptor_rechain_haddock.psf", full / peptide])
    dumps = list(topology_dumps((full / "topo_1.out").read_text()))
    require(len(dumps) == 3, "expected three topology dumps")
    for k, (bases, edges) in enumerate(dumps, 1):
        print(f"Topology {k}")
        compare_trees(n, bonds, bases, edges)

    n, bonds = connectivity([small / peptide])
    require(n == 127, "unexpected size of archived velocity probe")
    (bases, edges), = topology_dumps((small / "g3all.out").read_text())
    print("Velocity probe")
    ref, other = compare_trees(n, bonds, bases, edges)
    check_input(small / "R1.inp")
    x = vectors(small / "R1_x0.txt", n)
    inputs = [vectors(small / "R1_v0.txt", n)]
    expected = [vectors(small / "R1_v1.txt", n)]
    for i in range(n):
        for j, c in enumerate("xyz"):
            check_input(small / "reas" / f"p_{c}{i+1}.inp", (c, i+1))
            vector = np.zeros_like(x)
            vector[i, j] = 1.
            inputs.append(vector)
            expected.append(vectors(small / "reas" / f"v_{c}{i+1}.txt", n))
    for tree in (ref, other):
        error = replay(tree, bonds, x, inputs) - np.stack(expected)
        require(np.isfinite(error).all(), "non-finite replay")
        print(f"Root {tree.bases[0]+1}  max absolute velocity difference "
              f"R1 {np.abs(error[0]).max():.6g}  {3*n} unit probes {np.abs(error[1:]).max():.6g}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
