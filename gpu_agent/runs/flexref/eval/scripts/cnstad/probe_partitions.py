"""AI-written partition investigation for scientific review. No production imports at startup.

Run with -IB. By default compare the current mask and velocity stream to
a scalar reconstruction on synthetic cases. --cns checks membership and
the next uniform against the pinned CPU binary using inert integer labels.
--dev adds the two fingerprinted development seed/count rosters. No
archived commands, coordinates, or restraint files are given to CNS.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).absolute().parent
BASE = runpy.run_path(str(HERE / "probe_bases.py"))
GA, DEV, require = BASE["GA"], BASE["DEV"], BASE["require"]
MODULES = GA.parent / "src/haddock/modules"
GPU = MODULES / "refinement/flexref/gpu"


@dataclass(frozen=True)
class Case:
    n: int  # number of ambiguity records
    k: int  # requested partition count
    seed: int
    remove: bool = True

    def __post_init__(self):
        require(type(self.n) is int and 0 <= self.n <= 32, "unexpected record count")
        require(type(self.k) is int and 1 <= self.k <= 20, "unexpected partition count")
        require(type(self.seed) is int and 0 <= self.seed < 2147483647, "unexpected seed")
        require(type(self.remove) is bool, "unexpected removal switch")


@dataclass(frozen=True)
class Result:
    held: tuple  # one-based restraint numbers
    retries: int
    following: float  # random() immediately after partition setup


def reconstruct(case):
    """Independent scalar model of the random stream and last test set."""
    state = case.seed

    def draw():
        nonlocal state
        if state == 0:
            state = 991909854
            return 0.4618940059564438
        state = 16807 * state % 2147483647
        return state * 4.656612736467923e-10

    n, k = case.n, case.k
    held = ()
    retries = 0
    if case.remove and n:
        for retries in range(11):
            bins = [1 + int(k * draw()) for _ in range(n)]
            if n == k:
                bins = list(range(1, n + 1))
            if len(set(bins)) == k:
                break
        held = tuple(i for i, b in enumerate(bins, 1) if b == k)
    # flexref.cns tests NUMNOE even if random removal was disabled.
    if n < k:
        for _ in range(n):
            draw()
        held = ()
    return Result(held, retries, draw())


def implemented(cases):
    """Run the shared selector and flexref continuation without initializing
    HADDOCK, a device or a workflow. parity.py imports rigidbody parity.
    """
    name = "haddock.modules.sampling.rigidbody.gpu"
    package = ModuleType(name)
    package.__path__ = [str(MODULES / "sampling/rigidbody/gpu")]
    results = []
    with patch.dict(sys.modules, {name: package}), patch.object(sys, "path", [str(GPU.parent), *sys.path]):
        from gpu.parity import GPUTerms
        selector = GPUTerms.active
        velocity = runpy.run_path(str(GPU / "velocity.py"))
        for case in cases:
            params = dict(npart=case.k, randremoval=case.remove)
            partition = velocity["RestraintPartition"](params, case.n)
            mask, rng = partition.draw(case.seed)
            require(mask.shape == (case.n,) and mask.dtype == bool, "invalid active mask")
            repeated = selector(SimpleNamespace(partition=partition), case.seed)
            require((mask == repeated).all(), "selector disagrees with stage working set")
            control = velocity["VelocityStream"].for_model(case.seed, params, case.n)
            require(rng.state == control.state, "diagnostic stream differs from stage stream")
            held = tuple(i for i, use in enumerate(mask, 1) if not use)
            results.append((held, float(rng._uniforms(1)[0])))
    return results


def commands(i, case):
    """Restrict the harness to numeric inputs and one ambiguous class."""
    lines = [f"display BEGINCASE {i}", "noe reset end", f"set seed={case.seed} end",
             "noe class ambi"]
    # Coordinates are in [0,1]^3. Every dummy record exceeds the print
    # threshold, so absence from both lists is an error.
    lines.extend(f"assign (id {j}) (id {j + 2}) 10.0 0.0 0.0" for j in range(1, case.n + 1))
    lines.append("end")
    if case.remove:
        lines.extend([f"noe part {case.k} end", f"noe cv {case.k} end"])
    lines.extend(["evaluate ($numnoe=999)", "noe ? end", "display NROWS $NUMNOE",
                  f"evaluate ($data.npart={case.k})", "if ($numnoe = 0) then",
                  "evaluate ($data.npart=1)", "end if", "if ($numnoe lt $data.npart) then",
                  "noe part=1 end", "end if", "evaluate ($probe=random())",
                  "display FOLLOWING $probe[F22.15]", "print threshold=0.3 noe",
                  f"display ENDCASE {i}"])
    return "\n".join(lines)


def parse(output, cases):
    """Refuse partial traces and missing or duplicated restraint IDs."""
    require("%" not in output and "ABORT" not in output, "CNS diagnostic error")
    indices = [str(i) for i in range(len(cases))]
    for marker in ("BEGINCASE", "ENDCASE"):
        require(re.findall(rf"^ *{marker} +(\d+) *$", output, re.M) == indices,
                "missing, reordered or repeated case")
    sections = re.findall(r"^ *BEGINCASE +(\d+) *$(.*?)^ *ENDCASE +\1 *$", output, re.M | re.S)
    require(len(sections) == len(cases), "incomplete case")
    results = []
    for (_, text), case in zip(sections, cases, strict=True):
        require(re.findall(r"^ *NROWS +(\d+) *$", text, re.M) == [str(case.n)],
                "wrong restraint count")
        values = re.findall(r"^ *FOLLOWING +(\d+\.\d+) *$", text, re.M)
        require(len(values) == 1 and 0 <= float(values[0]) < 1, "invalid following uniform")
        tests = re.findall(r"\$+ test set \(TEST= *(\d+)\)", text)
        require(tests == ([str(case.k)] if case.remove and case.n else []),
                "unexpected test set")
        working, _, test = text.partition("test set (TEST=")

        def ids(block):
            return [int(s) for s in re.findall(r"=+ restraint +(\d+) +=+", block)]

        held = ids(test)
        require(sorted(ids(working) + held) == list(range(1, case.n + 1)),
                "missing, duplicated or unexpected record")
        results.append(Result(tuple(sorted(held)), text.count("New trial..."), float(values[0])))
    return results


def reference(cases):
    """Bounded serial probes. The existing runner checks STOP and the binary hash."""
    BASE["check_scratch"]()
    results = []
    for start in range(0, len(cases), 24):
        chunk = cases[start:start + 24]
        script = ["set message=all echo=off end", "structure @graph.mtf end",
                  "set seed=7243 end", "do (x=random()) (all)", "do (y=random()) (all)",
                  "do (z=random()) (all)", "flag exclude * end"]
        script.extend(commands(i, case) for i, case in enumerate(chunk))
        script.append("stop\n")
        with TemporaryDirectory(dir=DEV, prefix="partition-check-") as wd:
            output = BASE["run_graph"](wd, [1] * 34, [], "\n".join(script))
        results.extend(parse(output, chunk))
    return results


def synthetic():
    for n, k in [(0, 2), (1, 1), (1, 2), (2, 2), (2, 3), (3, 2), (3, 3),
                 (4, 3), (6, 2), (8, 4), (11, 10), (15, 2), (20, 20), (29, 2), (32, 20)]:
        for seed in (0, 1, 3, 12345, 56411854):
            yield Case(n, k, seed)
    for n in (0, 1, 2, 3, 15):
        yield Case(n, 2, 1, False)


# Hashes of the archived table and sorted (model, seed) metadata from
# original development 03_flexref/io.json, checked independently of starts.
ROSTERS = (
    ("PeNi4", 15, "e25e60fa9c246601c442c50ee991c32ea6b9ba847c2be00cf904e36789f795a1",
     "87224171e3b03d27599da10e7bab147613e432edbff86a97ffc1bbf1b968f9f6"),
    ("LoGi1", 29, "0b527ea5918a1563600388954f8c5714b8da08e39721a958360b8ab29f2054b5",
     "b98467c9cfeb460dd8fc40fed36e026a586e0f79bb2b674962b5e67e31f744c7"),
)


def roster(label, n, table_hash, seed_hash):
    BASE["check_scratch"]()
    pairs = (GA / "panels/dev_pairs.txt").read_text().split()
    pair, = [s for s in pairs if s.startswith(label + "_vs_")]
    require(re.fullmatch(r"[A-Za-z0-9_]+", pair), "invalid development pair")
    require(pair not in (GA / "panels/validation_pairs.txt").read_text().split(),
            "development and validation panels overlap")
    root = DEV / ("try_" + label)
    table = root / "inputs" / (pair + "_ambig.tbl")
    require(BASE["verified"](table).hex() == table_hash, "changed development table")
    require(len(re.findall(rb"\bassi[a-z]*\b", table.read_bytes(), re.I)) == n,
            "changed assignment count")
    path = root / "starts.json"
    require(path.resolve(strict=True) == path, "unexpected starts path")
    starts = json.loads(path.read_text())
    require(set(starts) == {str(i) for i in range(1, 401)}, "incomplete start list")
    seeds = []
    for i in range(1, 401):
        match = re.fullmatch(r"rigidbody_(\d+)\.pdb", starts[str(i)])
        require(match, "unexpected start")
        seeds.append((i, 917 + int(match[1])))
    require(sha256(str(seeds).encode()).hexdigest() == seed_hash, "seed metadata mismatch")
    return [Case(n, 2, seed) for _, seed in seeds]


def compare(label, cases, cns):
    expected = [reconstruct(c) for c in cases]
    if cns:
        for case, exp, obs in zip(cases, expected, reference(cases), strict=True):
            require(exp.held == obs.held and exp.retries == obs.retries and
                    abs(exp.following - obs.following) < 1e-15,
                    f"reference discrepancy for {case}: predicted {exp}, observed {obs}")
    counts = Counter()
    for case, exp, (held, following) in zip(cases, expected, implemented(cases), strict=True):
        require(0 <= following < 1, "invalid stream output")
        counts["records"] += case.n
        counts["held_by_cns_rule"] += len(exp.held)
        counts["retry"] += int(exp.retries > 0)
        counts["mask_diff"] += int(held != exp.held)
        counts["stream_diff"] += int(abs(following - exp.following) >= 1e-15)
    print(label, len(cases), "CNS checked" if cns else "scalar only", dict(counts))
    require(not counts["mask_diff"] and not counts["stream_diff"],
            f"{label} partition discrepancy needs review")
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cns", action="store_true", help="verify with synthetic CPU/CNS probes")
    ap.add_argument("--dev", action="store_true", help="include fixed development seed rosters")
    args = ap.parse_args()
    compare("synthetic", list(synthetic()), args.cns)
    if args.dev:
        for spec in ROSTERS:
            compare(spec[0], roster(*spec), args.cns)
