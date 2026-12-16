"""Run small CNS probes of torsion-angle dynamics and parse their output.
Written by an AI agent; diagnostics for reverse-engineering CNS TAD (not a gate).
Runs the unmodified reference CNS binary in a scratch dir under runs/flexref/dev."""
import re
import subprocess
from pathlib import Path

M = Path('/projects/btl_scratch/bucar/.conda/envs_dir/docking/lib/python3.11/site-packages/haddock')
CNS = M / 'cns/bin/x86_64-linux.bin'
ENV = dict(MODULE=str(M / 'modules/refinement/flexref/cns'), MODDIR='.', TOPPAR=str(M / 'cns/toppar'))

HEAD = """set message=normal echo=off end
eval ($ligand_param_fname = "")
@MODULE:read_param.cns
structure {psf} end
{coor}
parameter
    nbonds
        nbxmod=5 atom cdie shift
        cutnb=9.5 ctofnb=8.5 ctonnb=6.5 eps=1.0 e14fac=0.4 inhibit 0.25
        wmin=0.5 tolerance  0.5
    end
end
parameter nbonds eps=1.0 rdie shift switch end end
"""

DUMP = """set display={fn} end
for $id in id (all) loop dd
   show element ({a}) (id $id)
   evaluate ($g1=$result)
   show element ({b}) (id $id)
   evaluate ($g2=$result)
   show element ({c}) (id $id)
   evaluate ($g3=$result)
   display $id $g1[F22.12] $g2[F22.12] $g3[F22.12]
end loop dd
set display=OUTPUT end
"""


def dump(fn, what="v"):
    a, b, c = {"v": ("vx", "vy", "vz"), "x": ("x", "y", "z"), "d": ("dx", "dy", "dz")}[what]
    return DUMP.format(fn=fn, a=a, b=b, c=c)


def run(body, wd, name, psf, coor):
    wd = Path(wd)
    inp = HEAD.format(psf=" ".join("@" + p for p in psf), coor="\n".join("coor @" + c for c in coor)) + body + "\nstop\n"
    (wd / f"{name}.inp").write_text(inp)
    with open(wd / f"{name}.inp") as fi, open(wd / f"{name}.out", "w") as fo:
        subprocess.call([str(CNS)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, cwd=wd, env=ENV)
    return (wd / f"{name}.out").read_text()


_NUM = r"([-+]?[\d.]+(?:[eE][-+]?\d+)?)"


def steps(text):
    """List of dicts per printed dynamics record (Initial Conditions + steps)."""
    out = []
    cur = None
    for line in text.splitlines():
        if "Initial Conditions" in line or re.search(r"step=\s+\d+", line):
            cur = {}
            m = re.search(r"step=\s+(\d+)", line)
            cur["step"] = int(m.group(1)) if m else 0
            out.append(cur)
            continue
        if cur is not None and line.strip().startswith("|"):
            for k, v in re.findall(r"([A-Za-z()+ ]+?)=\s*" + _NUM, line):
                cur[k.strip()] = float(v)
        elif cur is not None and line.strip().startswith("---") and len(cur) > 1:
            cur = None
    return out
