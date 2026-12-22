"""Development-only, topology-only CNS reference check for human review.

AI-written. With no arguments, inspect archived graphs only. --cns also
checks the two fixed development graphs and numbering controls with the
CPU binary at 3105ef38. No archived commands or coordinates are executed
or passed to CNS. No forces, integration, scheduler or campaign writes.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import runpy
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).absolute().parent
GA = HERE.parents[4]
DEV = GA / "runs/flexref/dev"
BINARY = GA.parent / "src/haddock/cns/bin/x86_64-linux.bin"
BINARY_SHA = "ce6b0c6b9d38e09991fb15431402e92cb38c723544b2dcca7a8dc28b66643927"
# Private input fingerprints, in receptor, peptide, then trace order.
ARCHIVES = (
    ("topo_PeNi4_nomd", "PeNi4", (1,),
     "a6391618679c6d0d925be7c813a33c859e2fdf6f3eeca182ba9459283677ac69"),
    ("topo_LoGi1_nomd", "LoGi1", (13,),
     "c0e43e9fbcd72009d5c65349ed19be2207d58239fb63dbe1bca3f6005cf2e689"),
    ("topo0", "PeNi4", (4, 7, 10, 13),
     "8771f1f2c2e6005c1fc2840867b989eb7170a3def218769670fe6d2f2da8e725"),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified(path):
    require(path.resolve(strict=True) == path and path.is_file(), "unexpected input path")
    return sha256(path.read_bytes()).digest()


def archive(audit, directory, pair, models, fingerprint):
    folder = DEV / directory / "inputs"
    panel = (GA / "panels/dev_pairs.txt").read_text().split()
    matches = [p for p in panel if p.startswith(pair + "_vs_")]
    require(len(matches) == 1 and (folder / (matches[0] + "_ambig.tbl")).is_file(),
            "development panel or archive mismatch")
    paths = [folder / (k + "_rechain_haddock.psf") for k in ("receptor", "peptide")]
    logs = [folder / f"topo_{m}.out" for m in models]
    digest = sha256(b"".join(verified(p) for p in paths + logs))
    require(digest.hexdigest() == fingerprint, "development inputs have changed")
    split, _ = audit["connectivity"](paths[:1])
    n, all_bonds = audit["connectivity"](paths)
    for log in logs:
        text = log.read_text()
        dumps = list(audit["topology_dumps"](text))
        require(len(dumps) == 3, "expected three development topologies")
        sections = text.split("TREE TOPOLOGY FOLLOWS:")
        for k, (bases, edges) in enumerate(dumps):
            cuts = [s.strip() for s in sections[k].splitlines() if "Loop detected:" in s]
            bonds = all_bonds
            if cuts:
                # Only the two explicitly documented closure cuts in this
                # fingerprinted input are supported. Resolve both endpoints.
                require(len(cuts) == 1, "unexpected closure count")
                labels = re.findall(r'"([^"]+)"', cuts[0])
                require(len(labels) == 2 and cuts[0].endswith("unfixed."), "ambiguous cut")
                rows = paths[0].read_text().split("_cns_mtf_atom.atom_mass")[1].split("loop_")[0]
                atoms = [row.replace("'", "").split() for row in rows.splitlines() if row.strip()]
                ids = []
                for label in labels:
                    key = [s.strip() for s in label.split("-")]
                    (atom,) = [int(r[0]) for r in atoms if r[1:5] == key]
                    ids.append(atom)
                bonds = [(i, j) for i, j in all_bonds if {i, j} != set(ids)]
                require(len(bonds) == len(all_bonds) - 1, "unknown cut")
            group = audit["grouped"](n, bonds, bases, edges)
            yield f"{directory}/{log.stem}/{k+1}", group, bonds, split, bases, edges


def controls(group, bonds, split):
    """Reindex every atom and group, preserving the retained bond order."""
    require(0 < split < len(group) and all((i <= split) == (j <= split) for i, j in bonds),
            "invalid component boundary")
    yield "original", group, bonds
    first = list(range(1, split + 1))
    second = list(range(split + 1, len(group) + 1))
    for name, order in (("swapped", second + first), ("first-only", first)):
        atom = {old: new for new, old in enumerate(order, 1)}
        labels = {}
        new = [labels.setdefault(group[i-1], len(labels) + 1) for i in order]
        yield name, np.array(new), [(atom[i], atom[j]) for i, j in bonds if i in atom]


def graph_mtf(group, bonds):
    """Numbered vertices and original connectivity, with inert dummy fields."""
    lines = ["data_cns_mtf", "_cns_mtf.title", "; Integer graph", ";", "", "loop_"]
    fields = ("id", "segment_id", "residue_id", "residue_name", "atom_name",
              "chemical_type", "charge", "atom_mass")
    lines.extend("_cns_mtf_atom." + field for field in fields)
    lines.extend(f"{i} 'X' '{g}' 'V' '{i}' 'X' 0.0 100.0" for i, g in enumerate(group, 1))
    lines.append("-1 ' ' ' ' ' ' ' ' ' ' -1.0 -1.0")
    for name, width in (("bond", 2), ("angle", 3), ("dihedral", 4), ("improper", 4)):
        lines.extend(["", "loop_"])
        lines.extend(f"_cns_mtf_{name}.id[{i}]" for i in range(1, width + 1))
        if name == "bond":
            lines.extend(f"{a} {b}" for a, b in bonds)
        lines.append(" ".join(["-1"] * width))
    for key, n in (("explicit_nonbonded_exclusion.inb", 0),
                   ("explicit_nonbonded_exclusion.iblo", len(group)),
                   ("group_linked_list.first_atom_id", 1)):
        lines.extend(["", "loop_", "_cns_mtf_" + key] + ["0"] * n + ["-1"])
    return "\n".join(lines) + "\n"


def topology_commands(group, bonds, *, coordinates=False):
    # Terminal-only groups form automatically. Forcing adjacent groups
    # independently can merge them. Check every resulting joint afterwards.
    degree = Counter(i for pair in bonds for i in pair)
    fixed = {group[i-1] for i, j in bonds
             if group[i-1] == group[j-1] and degree[i] > 1 and degree[j] > 1}
    lines = ["set message=all echo=off end", "structure @graph.mtf end"]
    if coordinates:
        lines.append("coor @points.pdb")
    else:
        lines.extend(["set seed=7243 end", "do (x=random()) (all)",
                      "do (y=random()) (all)", "do (z=random()) (all)"])
    lines.extend(["flag exclude * end", "dyna tors", "nstep=0",
                  "topology", "maxtree 10", "kdihmax=23."])
    lines.extend(f"fix group (resid {i})" for i in sorted(fixed))
    return "\n".join(lines + ["end", "end", ""])


def commands(group, bonds):
    return topology_commands(group, bonds) + "stop\n"


def check_scratch():
    require((GA / "STOP").is_file() and DEV.resolve(strict=True) == DEV,
            "requires paused checkout and private scratch")


def run_graph(wd, group, bonds, script):
    check_scratch()
    require(Path(wd).resolve().parent == DEV, "unexpected graph directory")
    require(verified(BINARY).hex() == BINARY_SHA, "CNS differs from 3105ef38")
    with Path(wd, "graph.mtf").open("x") as f:
        f.write(graph_mtf(group, bonds))
    result = subprocess.run(
        ["/usr/bin/nice", "-n", "19", "/usr/bin/prlimit", "--cpu=4:5", "--core=0",
         "--", str(BINARY)], input=script, text=True, cwd=wd,
        env={"OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=12, check=True)
    return result.stdout


def reference(group, bonds):
    check_scratch()
    with TemporaryDirectory(dir=DEV, prefix="base-check-") as wd:
        return run_graph(wd, group, bonds, commands(group, bonds))


def parse_output(text, group, audit):
    require(text.count("Program stopped at:") == 1 and
            not re.search(r"%|error|abort|fatal|\b(?:nan|inf|infinity)\b", text, re.I),
            "CNS error or incomplete output")
    warnings = [line.strip() for line in text.splitlines() if "WARNING" in line.upper()]
    require(all(line == "WARNING: Current Velocities Taken" for line in warnings),
            "unexpected CNS warning")
    (bases, edges), = audit["topology_dumps"](text)
    for name, total in (("groups", len(set(group))), ("joints", len(edges)),
                        ("closed loops", 0), ("distinct bodies", len(bases))):
        counts = re.findall(r"DTOREST2: total number of " + name + r"\s+(\d+)", text)
        require(counts == [str(total)], "unexpected CNS " + name)
    return bases, edges


def check_output(text, group, bonds, audit):
    bases, edges = parse_output(text, group, audit)
    rebuilt = audit["grouped"](len(group), bonds, bases, edges)
    require(np.array_equal(group, rebuilt), "CNS changed the input partition")
    return bases, edges


def run(use_cns):
    require(HERE.resolve() == HERE, "linked diagnostic checkout")
    runpy.run_path(str(GA / "hooks/guard.py"))["check_checkout"]()
    audit = runpy.run_path(str(HERE / "audit_reassignment.py"))
    audit["torch"].set_num_threads(1)
    totals = Counter()
    for spec in ARCHIVES:
        for case, group, bonds, split, bases, edges in archive(audit, *spec):
            roots, tree = audit["predicted_tree"](group, bonds)
            audit["check_prediction"](roots, tree, bases, edges)
            totals["archives"] += 1
            print(case, "archive", roots, len(edges))
            if not use_cns or spec[0] == "topo0":
                continue
            for name, labels, links in controls(group, bonds, split):
                predicted, tree = audit["predicted_tree"](labels, links)
                observed, directed = check_output(reference(labels, links), labels, links, audit)
                audit["check_prediction"](predicted, tree, observed, directed)
                totals["runs"] += 1
                totals["roots"] += len(observed)
                totals["joints"] += len(directed)
                print(case, name, observed, len(directed))
    require(totals["archives"] == 18 and totals["runs"] == (18 if use_cns else 0),
            "incomplete diagnostic set")
    print("Exact matches", dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cns", action="store_true", help="run the approved zero-step CPU probes")
    run(parser.parse_args().cns)
