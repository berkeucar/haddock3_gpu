"""Run CNS flexref.cns (reference install) with short MD stages and
log_level verbose on a seletop (rigidbody) model of a DEV pair, to dump the
torsion trees CNS builds per stage. Written by an AI agent; diagnostic.
    mk_topo_run.py PAIR FLEXREF_MODEL WORKDIR [steps]"""
import os, subprocess, sys
from pathlib import Path
from haddock.modules.refinement.flexref.gpu import parity as P
from haddock.modules.sampling.rigidbody.gpu import parity as rbp
from haddock.libs.libcns import load_workflow_params, prepare_multiple_input, write_eval_line
pair, m, w = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]).resolve()
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 10
nomd = len(sys.argv) > 5 and sys.argv[5] == 'nomd'   # build topologies, skip the MD itself
params, names, seeds = P.setup(pair, w)
d = w / 'inputs'
run = Path(rbp.pair_row(pair)['haddock_run'])
start = P.read_remarks(run / '03_flexref' / f'flexref_{m}.pdb.gz')['start']
rbp.gunzip_to(run / '01_rigidbody' / (Path(start).name + '.gz'), d / f'in_{m}.pdb')
p = dict(params)
p.update(nemsteps=0, mdsteps_rigid=steps, mdsteps_cool1=steps, mdsteps_cool2=steps, mdsteps_cool3=steps,
         log_level='verbose')
os.chdir(d)
s = load_workflow_params(**p) + write_eval_line('ambig_fname', names['tbl'])
s += prepare_multiple_input([f'in_{m}.pdb'], names['psf']) + write_eval_line('seed', seeds[m])
s += "\n! Output structure\n" + write_eval_line('output_pdb_filename', f'topo_{m}.pdb') + write_eval_line('count', m)
s += write_eval_line('prot_segid_1', 'A') + write_eval_line('prot_segid_2', 'B')
rec = (Path(os.environ.get('H3GPU_CNS_MODULE', str(P.REF_MODULE))) / 'flexref.cns').read_text()
if nomd:
    import re
    probe = ""
    if len(sys.argv) > 6:   # file with CNS statements to run instead of sa_ltad_cool3
        probe = Path(sys.argv[6]).resolve().read_text()
    rec = rec.replace('@MODULE:sa_ltad_cool3.cns', 'PROBE_HERE')
    rec = re.sub(r'@MODULE:sa_ltad_\w+\.cns', '', rec)
    rec = rec.replace('PROBE_HERE', probe)
s += rec
Path(f'topo_{m}.inp').write_text(s)
env = dict(MODULE=os.environ.get('H3GPU_CNS_MODULE', str(P.REF_MODULE)), MODDIR='.', TOPPAR=str(P.TOPPAR))
with open(f'topo_{m}.inp') as fi, open(f'topo_{m}.out', 'w') as fo:
    subprocess.call([str(P.CNS_EXE)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
print(start, seeds[m])
