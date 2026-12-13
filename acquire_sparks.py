"""Apply the established three-rank acquisition rule to the Task 3 ensemble."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ase.io import read
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from motif_ensemble import input_rows, hull_violation, fingerprint
from partitions import eligible, verify
from task4 import members
from train import graph, collate

@torch.no_grad()
def acquire(root,folder,pool):
    spec=verify(root)
    stamp=fingerprint(root)
    models,scale=members(root,folder)
    training=read(root/'train.xyz',':')
    known=set.union(*(set(a.numbers) for a in training))
    frames,ids,graphs=input_rows(pool,5.,known,set(pd.read_csv(root/'split.csv',dtype=str).structure_id)
                                |{a['structure_id'] for a in spec['calibration']})
    eligible(root,frames,spec['group_key'])
    def predict(items):
        rows=[]
        for net,mu,sd in models:
            outputs=[net.explain(*collate(items[i:i+16],'cpu')) for i in range(0,len(items),16)]
            e,q,p,s=[torch.cat([o[key] for o in outputs]).numpy().reshape(len(items),-1)
                     for key in ('energy','frequency','co','sharing')]
            rows.append((mu+sd*e[:,0],q,p,s))
        energies,q,p,s=[np.stack(a) for a in zip(*rows)]
        p,s=p.mean(0),s.mean(0)
        return energies,q.mean(0),np.column_stack([p,p*s/(1+s)])
    _,q0,x0=predict([graph(a,5.) for a in training])
    energies,q,x=predict(graphs)
    sd=energies.std(0,ddof=1)
    dist=cKDTree(x0).query(x)[0]
    outside=hull_violation(q0,q)
    ranks=np.stack([rankdata(v)/len(ids) for v in (sd,dist,outside)])
    if fingerprint(root)!=stamp:
        raise ValueError('Campaign changed')
    return pd.DataFrame(dict(structure_id=ids,priority=ranks.mean(0),mean_eV_atom=energies.mean(0),
        sd=sd,interval90_halfwidth=1.644853627*scale*np.maximum(.001,sd) if spec['calibration'] else np.nan,
        sro_distance=dist,hull=outside,rank_sd=ranks[0],rank_sro=ranks[1],rank_hull=ranks[2])
        ).sort_values(['priority','structure_id'],ascending=[False,True])

if __name__=='__main__':
    data,folder,pool,path=map(Path,sys.argv[1:])
    acquire(data,folder,pool).to_csv(path,index=False,mode='x')
