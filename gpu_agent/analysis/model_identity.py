"""One strict PDB reader for validation completion and metric collection."""
import gzip
import math
from pathlib import Path
import re

TERMS = ["total", "bonds", "angles", "improper", "dihe", "vdw", "elec", "air",
         "cdih", "coup", "rdcs", "vean", "dani", "xpcs", "rg"]


def ca_key(line):
    if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() == "CA":
        chain = line[21].strip() or line[72:76].strip()[:1]
        if chain in ("A", "B"):
            return chain, int(line[22:26])


def prepared_keys(path):
    """The validated GPU writers retain the starting model's CA identities."""
    keys = set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for line in stream:
            key = ca_key(line)
            if key is not None:
                if key in keys:
                    raise ValueError(f"{path}: duplicate prepared CA {key}")
                keys.add(key)
    return keys


def read_model(path, *, multiple=False, expected=None, template=None):
    """Reject ambiguous REMARKs and coordinates before using a pairing key.

    Only rigidbody may describe multiple starting molecules. Refinement
    outputs must identify exactly their own starting model when checked.
    """
    path = Path(path)
    rec = {"model": path.name.removesuffix(".gz")}
    ca = {"A": {}, "B": {}}
    starts = {}
    ended = False

    def store(key, value):
        if key in rec or not math.isfinite(value):
            raise ValueError(f"{path}: duplicate or non-finite {key}")
        rec[key] = value

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for line in stream:
            if template is not None:
                if ended and line.strip():
                    raise ValueError(f"{path}: data after END")
                if line.strip() == "END":
                    ended = True
                    continue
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
            elif line.startswith("ATOM") and (key := ca_key(line)) is not None:
                ch, resid = key
                xyz = tuple(float(line[i:i + 8]) for i in (30, 38, 46))
                if resid in ca[ch] or not all(map(math.isfinite, xyz)):
                    raise ValueError(f"{path}: duplicate or non-finite CA {ch}{resid}")
                ca[ch][resid] = xyz
    if 1 in starts:
        rec["start"] = starts[1]
    if expected is not None and rec.get("start") != expected:
        raise ValueError(f"{path}: initial structure does not match model metadata")
    if template is not None:
        keys = {(ch, resid) for ch, coords in ca.items() for resid in coords}
        if not ended or keys != prepared_keys(template):
            raise ValueError(f"{path}: incomplete measurements or coordinate inventory")
    return rec, ca
