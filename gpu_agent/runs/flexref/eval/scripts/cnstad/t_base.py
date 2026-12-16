"""Compare candidate base-selection rules with CNS's choice. AI-written diagnostic.
   t_base.py WORKDIR MODEL..."""
import sys
import numpy as np
from pathlib import Path
from collections import defaultdict, deque
from haddock.modules.refinement.flexref.gpu import forcefield as F, tad_topology as TT
from haddock.modules.sampling.rigidbody.gpu import cnsio
import cnstree
T='/projects/btl_scratch/bucar/.conda/envs_dir/docking/lib/python3.11/site-packages/haddock/cns/toppar'
w=Path(sys.argv[1])/'inputs'
ff=F.build([w/'receptor_rechain_haddock.psf',w/'peptide_rechain_haddock.psf'],T)
a=ff.top.atoms; sel=TT.Sel(ff.top)
for m in sys.argv[2:]:
    x=cnsio.read_pdb_coords(w/f'in_{m}.pdb',a)
    txt=(w/f'topo_{m}.out').read_text()
    dumps=cnstree.joints(txt)
    for k,mode in enumerate(('fle','side','back')):
        st=TT.store5(sel,x,['A','B'],[(1,15,'B')],mode)
        lab=TT.torsiontop_groups(ff.top,st,['A','B'])
        tr=TT.build_tree(ff,lab)
        mine=set(tuple(sorted((int(p)+1,int(q)+1))) for p,q in zip(tr.j_in,tr.j_out) if p>=0)
        same = mine==dumps[k]['joints']
        adj=defaultdict(list)
        for g in range(tr.ngroups):
            p=tr.parent[g]
            if p>=0: adj[g].append(p); adj[p].append(g)
        size=np.bincount(tr.group)
        def bfs(s):
            d={s:0}; q=deque([s])
            while q:
                u=q.popleft()
                for v in adj[u]:
                    if v not in d: d[v]=d[u]+1; q.append(v)
            return d
        out=[]
        for b in dumps[k]['bases']:
            g=b-1; mem=sorted(bfs(g)); e={h:max(bfs(h).values()) for h in mem}
            r1=max(mem,key=lambda h:(size[h],h)); r2=[h for h in mem if e[h]==min(e.values())]
            out.append(f'CNS {b} size {size[g]} ecc {e[g]}/min {min(e.values())} | R1 {r1+1} R2 {[h+1 for h in r2]}')
        print(m,mode,'joints same' if same else 'JOINTS DIFFER',' ; '.join(out))
