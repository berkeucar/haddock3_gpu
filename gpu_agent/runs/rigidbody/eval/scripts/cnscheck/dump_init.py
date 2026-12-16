# Dump CNS's initial (post separate + random_rotations) pose for given models. AI-written diagnostic.
import sys, os, subprocess, numpy as np
from pathlib import Path
from haddock.modules.sampling.rigidbody.gpu import parity, cnsio
pair = sys.argv[1]; models = [int(m) for m in sys.argv[2].split(",")]
work = Path(sys.argv[3])
params, names = parity.setup(pair, work)
d = work / "inputs"
cwd = os.getcwd(); os.chdir(d)
for m in models:
    s = parity.make_input(params, names, m, f"x_{m}.pdb")
    key = "@MODULE:random_rotations.cns"
    i = s.index(key) + len(key)
    s = s[:i] + f"\n    write coordinates format=pdbo output=init_{m}.pdb end\n    stop\n" + s[i:]
    Path(f"init_{m}.inp").write_text(s)
    env = dict(MODULE=str(parity.REF_MODULE), MODDIR=".", TOPPAR=str(parity.TOPPAR))
    with open(f"init_{m}.inp") as fi, open(f"init_{m}.out", "w") as fo:
        subprocess.call([str(parity.CNS_EXE)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
os.chdir(cwd)
