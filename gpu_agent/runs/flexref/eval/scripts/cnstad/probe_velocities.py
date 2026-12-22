"""CPU-only replay of the original flexref Cartesian velocity discrepancies.

AI-written diagnostic for human review. Uses numbered graphs and the pinned
development coordinates. No force field, restraints, scoring or GPU path.
The CLI retains the old plan as a negative control. For the integrated
reference-atom plan use probe_references.py.
"""
import argparse
from pathlib import Path
import re
import runpy
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).absolute().parent
BASE = runpy.run_path(str(HERE / "probe_bases.py"))
require = BASE["require"]
DT = 1e-7
STAGES = (("hot", 2000), ("cool1", 2000), ("cool2", 1000), ("cool3", 1000))
COORD_SHA = {
    "PeNi4": "59d9cdd370388dec3ad90374be518f96e617156ddf0ad3f4a8824bf7a95de190",
    "LoGi1": "a1a08d833a2bc8fd01840fc873b22ef0f5166444772bfc5a7a480b07c8d79559",
}


def points(group, x):
    """Losslessly relabel the input three-decimal coordinate file."""
    require(x.shape == (len(group), 3) and np.isfinite(x).all(), "invalid input geometry")
    require(np.array_equal(x, x.round(3)) and np.abs(x).max() < 999, "input precision")
    lines = []
    for i, (g, row) in enumerate(zip(group, x), 1):
        atom = str(i) if i >= 1000 else f" {i:<3}"
        fields = "".join(f"{value:8.3f}" for value in row)
        lines.append(f"ATOM  {i:5} {atom} V   X{g:4}    {fields}  1.00  0.00      X    X")
    return "\n".join(lines + ["END", ""])


# A PDB field has only three decimal places. Carry a signed integer in
# thousandths in each of four files. Power-of-two scaling keeps the residual
# exact in float64. After the first digit its magnitude is at most 2**18.
SCALE, RADIX, DIGITS = 128, 2**19, 4


def dump(label, prefix):
    """Bulk snapshot, saving and restoring the original coordinate registers."""
    lines = []
    for i, c in enumerate("xyz", 1):
        lines.append(f"do (store{i+3}={c}) (all)")
        lines.append(f"do (store{i}={prefix}{c}*{SCALE}.0) (all)")
    for k in range(DIGITS):
        for i, c in enumerate("xyz", 1):
            lines.append(f"do ({c}=nint(store{i})/1000.0) (all)")
        lines.append(f"write coordinates format=pdbo output={label}{k}.pdb end")
        if k + 1 < DIGITS:
            for i in range(1, 4):
                lines.append(f"do (store{i}=(store{i}-nint(store{i}))*{RADIX}.0) (all)")
    lines.extend(f"do ({c}=store{i+3}) (all)" for i, c in enumerate("xyz", 1))
    return "\n".join(lines) + "\n"


def read_dump(wd, label, group):
    values = np.zeros((len(group), 3))
    for k in range(DIGITS):
        path = Path(wd, f"{label}{k}.pdb")
        rows = [s for s in path.read_text().splitlines() if s.startswith("ATOM  ")]
        require(len(rows) == len(group), "missing or extra vector rows")
        digit = np.empty_like(values)
        for i, row in enumerate(rows):
            require(int(row[6:11]) == int(row[12:16]) == i + 1 and
                    int(row[22:26]) == group[i], "vector row identity")
            digit[i] = [float(row[p:p+8]) for p in (30, 38, 46)]
        integer = np.rint(digit * 1000)
        require(np.isfinite(digit).all() and np.array_equal(digit, integer / 1000) and
                np.abs(integer).max() <= (RADIX // 2 if k else 999999), "invalid vector digit")
        values += integer / float(SCALE * RADIX**k)
    return values


def commands(group, bonds, stage, dt, *, seed=None):
    require(dt in (0.0, DT) and 0 <= stage < len(STAGES), "unknown comparison")
    bath = STAGES[stage][1]
    result = BASE["topology_commands"](group, bonds, coordinates=True)
    seed = 7243 + stage if seed is None else seed
    require(isinstance(seed, int) and 0 < seed < 100000, "unexpected diagnostic seed")
    result += f"set seed={seed} end\n"
    result += "".join(f"do (v{c}=maxwell({bath})) (all)\n" for c in "xyz")
    result += dump("x0", "") + dump("v0", "v")
    result += (f"dyna tors\n reassign true\n timestep={dt:.7f}\n nstep=1\n"
               f" nprint=1\n ntrfrq=0\n tcoupling=false temperature={bath}\nend\n")
    return result + dump("x1", "") + dump("v1", "v") + "stop\n"


def geometry(spec):
    directory, pair, (model,), _ = spec
    folder = BASE["DEV"] / directory / "inputs"
    path = folder / f"in_{model}.pdb"
    require(BASE["verified"](path).hex() == COORD_SHA[pair], "changed development geometry")
    io = runpy.run_path(str(BASE["GA"].parent / "src/haddock/modules/sampling/rigidbody/gpu/cnsio.py"))
    top = io["read_mtf"](folder / "receptor_rechain_haddock.psf")
    top.extend(io["read_mtf"](folder / "peptide_rechain_haddock.psf"))
    require(len({top.key(i) for i in range(len(top))}) == len(top), "duplicate MTF identity")
    records = [line for line in path.read_text().splitlines() if line.startswith(("ATOM", "HETATM"))]
    require(len(records) == len(top), "unexpected coordinate count")
    x = io["read_pdb_coords"](path, top)
    require(np.isfinite(x).all(), "missing coordinate")
    return x


def check_step(text, ndof):
    require(re.findall(r"TORMD3: number of degrees of freedom=\s+(\d+)", text) == [str(ndof)],
            "unexpected number of degrees of freedom")
    require(text.count("Initial Conditions") == 1 and
            re.findall(r"\bstep=\s*(\d+)\s+at", text) == ["1"], "unexpected step count")
    energies = re.findall(r"Etotal\s*=\s*(\S+)\s+grad\(E\)=\s*(\S+)", text)
    require(len(energies) == 2 and all(float(e) == float(f) == 0 for e, f in energies),
            "expected zero force and potential energy")


def reference(audit, group, bonds, roots, tree, x, stage, dt, *, seed=None, check_links=None):
    BASE["check_scratch"]()
    with TemporaryDirectory(dir=BASE["DEV"], prefix="velocity-check-") as wd:
        Path(wd, "points.pdb").write_text(points(group, x))
        text = BASE["run_graph"](wd, group, bonds, commands(group, bonds, stage, dt, seed=seed))
        observed, edges = BASE["check_output"](text, group, bonds, audit)
        audit["check_prediction"](roots, tree, observed, edges)
        if check_links is not None:
            check_links(text, edges)
        check_step(text, tree.ndof)
        x0, v0, x1, v1 = [read_dump(wd, key, group) for key in ("x0", "v0", "x1", "v1")]
    require(np.max(np.abs(x - x0)) <= 1e-10, "CNS input geometry changed")
    if dt == 0:
        require(np.max(np.abs(x1 - x0)) <= 1e-10, "zero timestep moved coordinates")
    else:
        require(np.max(np.abs(x1 - x0)) > 1e-10, "no integration observed")
    return x0, v0, x1, v1


def legacy_plan(tree, bonds):
    """Reproduce the pre-integration rule at 9aa60be9 for one-based records."""
    links = [(a-1, b-1) for a, b in bonds]
    members = [[] for _ in tree.parent]
    for atom, group in enumerate(tree.group):
        members[group].append(atom)
    children = [set() for _ in tree.parent]
    for child, parent in enumerate(tree.parent):
        if parent >= 0:
            children[parent].add(tree.j_out[child])
    weights = [np.ones(len(ids)) for ids in members]
    for g, ids in enumerate(members):
        if len(ids) != 1 or not children[g]:
            continue
        # The old code preferred forward records and halved the weight
        # in the owning group only. Preserve both differences.
        atom = ids[0]
        ref = next((b for a, b in links if a == atom and b in children[g]), None)
        if ref is None:
            ref = next((a for a, b in links if b == atom and a in children[g]), None)
        require(ref is not None, "missing historical reference")
        owner = tree.group[ref]
        weights[owner][members[owner].index(ref)] = 0.5
        ids.append(ref)
        weights[g] = np.append(weights[g], 1.)
    return [np.asarray(ids) for ids in members], weights


def candidate(audit, tree, bonds, x, v, dt, *, plan=None):
    """Run the preserved single-model implementation on the reference inputs."""
    fixture, tad, torch = audit["FIXTURE"], audit["tad"], audit["torch"]
    links = [(i - 1, j - 1) for i, j in bonds]
    system, pos, rates = fixture["project"](tree, x, v, links, plan=plan)
    if dt:
        def force_free(coords):
            return torch.zeros_like(coords), coords.new_zeros(len(coords))

        state = tad.TADState(*pos, *system.ydot_from_u(*pos[:2], rates))
        tad.rkn4_step(system, state, dt, force_free, gamma=0.0)
        pos = state.y
        rates = system.u_from_ydot(*pos[:2], *state.yd)
    xyz = system.coords(*system.frames(*pos)[:2])
    velocity = fixture["cartesian"](system, pos, rates)
    return xyz[0].numpy(), velocity[0].numpy()


def errors(expected, actual, ndof):
    x, v = expected
    a, b = actual
    require(x.ndim == 2 and x.shape[1] == 3 and len(x) and ndof > 0 and
            all(y.shape == x.shape and np.isfinite(y).all() for y in (x, v, a, b)),
            "invalid Cartesian observation")
    # Derive both sides with identical constants. CNS log columns are rounded.
    ke = np.array([50. * np.sum(y*y) / 418.4 for y in (v, b)])
    temp = 2 * ke / (ndof * 1.987191e-3)
    require(ke[0] > 0 and np.isfinite(temp).all(), "invalid reference kinetic energy")
    return np.array([np.max(np.abs(b - v)), np.max(np.abs(a - x)),
                     abs(ke[1] / ke[0] - 1), abs(temp[1] / temp[0] - 1)])


def alarm(row):
    return not np.isfinite(row).all() or np.any(row > [1e-8, 1e-10, 1e-9, 1e-9])


def negative_control(audit, group, bonds, x, v, projected, proposed):
    control = audit["largest_tree"](group, bonds)
    _, velocity = candidate(audit, control, bonds, x, v, 0., plan=legacy_plan(control, bonds))
    change = np.max(np.abs(velocity - proposed))
    require(np.isfinite(change) and change > 1e-8, "wrong-base control was insensitive")
    return np.max(np.abs(velocity - projected)), change


def projected_rotation(x, velocity):
    """Recover a rigid angular velocity from observable point velocities."""
    r = x - x.mean(0)
    motion = velocity - velocity.mean(0)
    design = np.cross(np.eye(3)[:, None, :], r[None]).reshape(3, -1).T
    omega, _, rank, _ = np.linalg.lstsq(design, motion.ravel(), rcond=None)
    require(rank == 3 and np.max(abs(design @ omega - motion.ravel())) < 1e-8,
            "unobservable or inconsistent rigid motion")
    return omega


def localize(tree, plan, x, v0, observed, proposed):
    """Post-hoc axis diagnostic only. Never replace the candidate's velocities.

    Both endpoints of each incident joint lie on its axis, so the adjacent
    endpoint shares this group's motion. This also makes a singleton's
    rotation observable. Projection onto the incoming axis cancels the
    inherited parent term in the reassignment recurrence.
    """
    pts, _ = plan
    differences, branches = {}, []
    for g in tree.order:
        own = np.flatnonzero(tree.group == g).tolist()
        children = tree.j_out[tree.parent == g].tolist()
        indices = own + children
        if tree.parent[g] >= 0:
            indices.append(tree.j_in[g])
        seen = projected_rotation(x[indices], observed[indices])
        got = projected_rotation(x[indices], proposed[indices])
        if tree.parent[g] < 0:
            require(np.linalg.norm(seen - got) < 1e-8 and
                    np.max(abs(observed[own] - proposed[own])) < 1e-8,
                    "base motion differs")
            continue
        u = x[tree.j_out[g]] - x[tree.j_in[g]]
        u /= np.linalg.norm(u)
        error = abs((seen - got) @ u)
        if error > 1e-8:
            differences[int(g)+1] = float(error)
            if len(own) == 1 and len(children) == 2:
                (other,) = [i for i in children if i not in pts[g]]
                # Independent two-point minimum-norm rotation using the
                # other child. This does not change the candidate.
                d = x[other] - x[own[0]]
                w = np.cross(d, v0[other] - v0[own[0]]) / (d @ d)
                branches.append((int(g)+1, float(abs((seen - w) @ u))))
    return differences, branches


def compare(audit, graph, x, stage, diagnose):
    case, group, bonds, split, bases, edges = graph
    roots, tree = audit["predicted_tree"](group, bonds)
    audit["check_prediction"](roots, tree, bases, edges)
    plan = legacy_plan(tree, bonds)
    require(len(bases) == 2 and 0 < split < len(group) and
            all((i <= split) == (j <= split) for i, j in bonds), "invalid pair boundary")
    selections = (slice(None, split), slice(split, None), slice(None))
    dofs = [len(set(group[sel])) + 5 for sel in selections[:2]]
    require(sum(dofs) == tree.ndof, "component DOF mismatch")
    rows = []
    print(case, STAGES[stage][0], "dof", tree.ndof)
    for dt in ((0.,) if diagnose else (0., DT)):
        x0, v0, x1, v1 = reference(audit, group, bonds, roots, tree, x, stage, dt)
        if dt == 0:
            start = x0.copy(), v0.copy()
        else:
            require(np.array_equal(start[0], x0) and np.array_equal(start[1], v0),
                    "projection and step inputs differ")
        a, b = candidate(audit, tree, bonds, x0, v0, dt, plan=plan)
        if dt == 0 and stage == 0:
            distance, change = negative_control(audit, group, bonds, x0, v0, v1, b)
            print("  largest-group base max dv vs CNS", distance, "vs candidate", change)
        if diagnose:
            errors_by_group, branches = localize(tree, plan, x0, v0, v1, b)
            print("  local axis differences", errors_by_group, "other child residuals", branches)
        for label, sel, ndof in zip(("A", "B", "all"), selections, dofs + [tree.ndof]):
            row = errors((x1[sel], v1[sel]), (a[sel], b[sel]), ndof)
            rows.append(row)
            print(" ", dt, label, *(f"{n:.6g}" for n in row), "ALARM" if alarm(row) else "")
    return rows


def run(diagnose):
    require(HERE.resolve() == HERE, "linked diagnostic checkout")
    runpy.run_path(str(BASE["GA"] / "hooks/guard.py"))["check_checkout"]()
    BASE["check_scratch"]()
    audit = runpy.run_path(str(HERE / "audit_reassignment.py"))
    audit["torch"].set_num_threads(1)
    rows = []
    print("dt component max_dv max_dx relative_KE relative_T")
    for spec in BASE["ARCHIVES"][:2]:
        graphs = list(BASE["archive"](audit, *spec))
        x = geometry(spec)
        for stage, index in enumerate((0, 0, 1, 2)):
            rows.extend(compare(audit, graphs[index], x, stage, diagnose))
    require(len(rows) == (24 if diagnose else 48), "incomplete velocity checks")
    print("Maximum differences", np.max(rows, axis=0))
    require(not any(alarm(row) for row in rows), "velocity comparison requires review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cns", action="store_true", required=True,
                        help="run the approved CPU reference checks")
    parser.add_argument("--localize", action="store_true",
                        help="inspect the projection only, measuring rotation at each joint")
    run(parser.parse_args().localize)
