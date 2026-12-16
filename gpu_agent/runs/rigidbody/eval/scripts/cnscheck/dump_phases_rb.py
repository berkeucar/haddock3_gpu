# AI-written diagnostic (variant of dump_phases.py: each dumped pose is READ BACK,
# so CNS continues from the 3-decimal coordinates and a CPU re-run from the same
# file starts from bit-identical coordinates): run the reference CNS rigidbody protocol (unmodified
# except for added `write coordinates` statements) for DEV-pair models, dumping
# the pose at the START of each full-energy minimisation (slots 10-14):
# ph10/ph11/ph12 (rigidtrans block, inlined in the input) and ph13/ph14
# (rotation180.cns, a private copy of the module folder). nprint 1 as in
# run_cns_verbose.py, so the ZXCGR outcome per slot can be read from the .out.
#   python dump_phases.py PAIR M1,M2,... WORKDIR
import os, re, shutil, subprocess, sys
from pathlib import Path
from haddock.modules.sampling.rigidbody.gpu import parity

pair = sys.argv[1]; models = [int(m) for m in sys.argv[2].split(",")]
work = Path(sys.argv[3]); work.mkdir(parents=True, exist_ok=True)
params, names = parity.setup(pair, work)
mod = work / "module_rb"
if not mod.exists():
    shutil.copytree(parity.REF_MODULE, mod)
    for f in mod.glob("*.cns"):
        f.write_text(re.sub(r"nprint\s+10", "nprint 1", f.read_text()))
    r = (mod / "rotation180.cns").read_text()
    parts = r.split("    minimize rigid")
    assert len(parts) == 3, len(parts)
    r = (parts[0] + "    write coordinates format=pdbo output=rb/ph13.pdb end\n    coor @@rb/ph13.pdb\n    minimize rigid" + parts[1]
         + "    write coordinates format=pdbo output=rb/ph14.pdb end\n    coor @@rb/ph14.pdb\n    minimize rigid" + parts[2])
    (mod / "rotation180.cns").write_text(r)
parity.REF_MODULE = mod
d = work / "inputs"
cwd = os.getcwd(); os.chdir(d); Path("rb").mkdir(exist_ok=True)
for m in models:
    s = parity.make_input(params, names, m, f"rb/out_{m}.pdb")
    i0 = s.index("if ($SaProtocol.rigidtrans eq true) then")
    key = "fix sele=(name OO and not resn XAN) end"
    pos = []
    j = i0
    for _ in range(3):
        j = s.index(key, j + 1); pos.append(j)
    for k, p in reversed(list(enumerate(pos))):
        s = s[:p] + f"write coordinates format=pdbo output=rb/ph{10 + k}.pdb end\n        coor @@rb/ph{10 + k}.pdb\n        " + s[p:]
    Path(f"rb/ph_{m}.inp").write_text(s)
    env = dict(MODULE=str(mod), MODDIR=".", TOPPAR=str(parity.TOPPAR))
    with open(f"rb/ph_{m}.inp") as fi, open(f"rb/ph_{m}.out", "w") as fo:
        subprocess.call(["nice", "-n", "15", str(parity.CNS_EXE)], stdin=fi, stdout=fo,
                        stderr=subprocess.STDOUT, env=env)
    for k in range(10, 15):
        if Path(f"rb/ph{k}.pdb").exists():
            os.replace(f"rb/ph{k}.pdb", f"rb/ph{k}_{m}.pdb")
os.chdir(cwd)
