# Re-run CNS rigidbody (reference install, original seeds) with log_level verbose
# for a few DEV-pair models and extract per-minimisation termination info.
# AI-written diagnostic.
import sys, os, re, shutil, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from haddock.modules.sampling.rigidbody.gpu import parity
pair = sys.argv[1]; models = [int(m) for m in sys.argv[2].split(",")]
work = Path(sys.argv[3]); work.mkdir(parents=True, exist_ok=True)
params, names = parity.setup(pair, work)
# private copy of the reference module folder with nprint 1 (printing only)
mod = work / "module_np1"
if not mod.exists():
    shutil.copytree(parity.REF_MODULE, mod)
    for f in mod.glob("*.cns"):
        f.write_text(re.sub(r"nprint\s+10", "nprint 1", f.read_text()))
parity.REF_MODULE = mod
params = dict(params); params["log_level"] = "verbose"
d = work / "inputs"
cwd = os.getcwd(); os.chdir(d)
for m in models:
    Path(f"v_{m}.inp").write_text(parity.make_input(params, names, m, f"v_{m}.pdb"))
os.chdir(cwd)
def run(m):
    env = dict(MODULE=str(parity.REF_MODULE), MODDIR=".", TOPPAR=str(parity.TOPPAR))
    with open(d / f"v_{m}.inp") as fi, open(d / f"v_{m}.out", "w") as fo:
        subprocess.call(["nice", "-n", "15", str(parity.CNS_EXE)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, cwd=d, env=env)
    return m
with ThreadPoolExecutor(4) as ex:
    list(ex.map(run, models))
for m in models:
    txt = (d / f"v_{m}.out").read_text(errors="replace")
    # split at each 'minimize rigid' run: find ZXCGR termination messages and the
    # largest cycle number printed before each
    ev = []
    last = 0
    for line in txt.splitlines():
        mc = re.search(r"cycle=\s*(\d+)", line)
        if mc:
            last = int(mc.group(1))
        if "ZXCGR" in line:
            ev.append((line.strip()[:60], last))
            last = 0
    print(m, len(ev), ev)
