"""One strict PDB reader for validation completion and metric collection."""
import gzip
import math
from pathlib import Path
import re

TERMS = ["total", "bonds", "angles", "improper", "dihe", "vdw", "elec", "air",
         "cdih", "coup", "rdcs", "vean", "dani", "xpcs", "rg"]


def read_model(path, *, multiple=False, expected=None):
    """Reject ambiguous REMARKs and coordinates before using a pairing key.

    Only rigidbody may describe multiple starting molecules. Refinement
    outputs must identify exactly their own starting model when checked.
    """
    path = Path(path)
    rec = {"model": path.name.removesuffix(".gz")}
    ca = {"A": {}, "B": {}}
    starts = {}

    def store(key, value):
        if key in rec or not math.isfinite(value):
            raise ValueError(f"{path}: duplicate or non-finite {key}")
        rec[key] = value

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for line in stream:
            if line.startswith("REMARK"):
                if "initial structure" in line:
                    match = re.fullmatch(r"REMARK\s+initial structure\s+(\d+)\s*-\s*(.+)", line.strip())
                    if not match or int(match[1]) in starts or (not multiple and int(match[1]) != 1):
                        raise ValueError(f"{path}: ambiguous initial structure")
                    starts[int(match[1])] = Path(match[2]).name
                elif "HADDOCK score:" in line:
                    store("score", float(line.split(":", 1)[1]))
                elif line.startswith("REMARK energies:"):
                    values = line.split(":", 1)[1].split(",")
                    for name, value in zip(TERMS, values):
                        store(name, float(value))
                elif "Desolvation energy:" in line:
                    store("desolv", float(line.split(":", 1)[1]))
                elif "buried surface area:" in line:
                    store("bsa", float(line.split(":", 1)[1]))
            elif line.startswith("ATOM") and line[12:16].strip() == "CA":
                ch = line[21].strip() or line[72:76].strip()[:1]
                if ch in ca:
                    resid = int(line[22:26])
                    xyz = tuple(float(line[i:i + 8]) for i in (30, 38, 46))
                    if resid in ca[ch] or not all(map(math.isfinite, xyz)):
                        raise ValueError(f"{path}: duplicate or non-finite CA {ch}{resid}")
                    ca[ch][resid] = xyz
    if 1 in starts:
        rec["start"] = starts[1]
    if expected is not None and rec.get("start") != expected:
        raise ValueError(f"{path}: initial structure does not match model metadata")
    return rec, ca
