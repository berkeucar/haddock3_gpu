"""Parse CNS 'TREE TOPOLOGY FOLLOWS' dumps (message=all) into joint bonds.
Written by an AI agent; diagnostic."""
import re


def joints(text):
    """Set of (atom_a, atom_b) 1-based sorted pairs CNS uses as joints, and
    the number of trees. Several dumps may be present (one per topology
    setup); returns a list with one entry per dump."""
    out = []
    cur = None
    chain = []

    def flush():
        for (g1, i1, o1), (g2, i2, o2) in zip(chain, chain[1:]):
            cur["joints"].add(tuple(sorted((o1, i2))))
    for line in text.splitlines():
        if line.startswith("TREE TOPOLOGY FOLLOWS"):
            if cur is not None:
                flush()
            cur = {"joints": set(), "bases": []}
            chain = []
            out.append(cur)
        elif cur is not None and line.startswith("The base is group"):
            cur["bases"].append(int(line.split()[-1]))
        elif cur is not None and line.startswith("Chain Number"):
            flush()
            chain = []
        elif cur is not None and line.startswith("Link"):
            m = re.match(r"Link\s+\d+ is group\s+(\d+) INATM =\s*(\d+) OUTATM =\s*(\d+)", line)
            if m:
                chain.append(tuple(int(v) for v in m.groups()))
        elif cur is not None and line.startswith(" TOPOLOGY:"):
            flush()
            chain = []
    return out
