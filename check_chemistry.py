"""Validation-geometry diagnostics only. No parameter updates."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from chemical_motif import ChemicalMotif,Sparks
from chemistry_study import data,graph,collate,PIN,ARMS,SEEDS
from partitions import digest,verify

def check(root,work):
    tr,train,v,atoms=data(root)
    assert digest(root/'test.xyz')=='c35501a06d5aa67d93abdbf8866b77c87a58e795668b579c44dc5586d654d656'
    print('PASS frozen manifest, train and historical test hashes')
    for folder,count in [('controls',4),('original',3),('study',len(SEEDS)*len(ARMS))]:
        files=list((work/folder).glob('*-*.csv'))
        assert len(files)==count
        for path in files:
            frame=pd.read_csv(path)
            assert frame.structure_id.tolist()==v.structure_id.tolist()
            np.testing.assert_allclose(frame.energyperatom,v.energyperatom)
        print('PASS validation IDs and targets',folder,count)
    idx=max(v.groupby('composition').indices.values(),key=len)
    # Choose the first two structures of the largest group without looking at energies.
    a,b=(atoms[k] for k in idx[:2])
    rotated=a.copy()
    rotated.rotate(37,'y',rotate_cell=True)
    batch=collate([graph(x,5.) for x in [a,b,a[::-1],a.repeat((2,1,1)),rotated]],'cpu')
    logs=[]
    for arm in ARMS:
        for seed in SEEDS:
            ck=torch.load(work/f'study/{arm}-{seed}.pt',map_location='cpu',weights_only=True)
            assert ck['pin']==PIN
            model=Sparks(arm) if arm in ARMS[:2] else ChemicalMotif(arm)
            model.load_state_dict(ck['state'])
            model.eval()
            result=model.explain(*batch)
            e=result['energy']
            torch.testing.assert_close(e[2:],e[0].expand(3),atol=5e-6,rtol=0.)
            (e[0]-e[1]).backward()
            norms={}
            for name,p in model.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
                    key=name.split('.')[0]
                    norms[key]=norms.get(key,0.)+float(p.grad.square().sum())
            logs.append(dict(model=arm,seed=seed,contrast_meV=float((e[0]-e[1]).detach())*ck['sd']*1000,
                             grad_norm=np.sqrt(sum(norms.values())),**{k:np.sqrt(w) for k,w in norms.items()}))
            if arm in ARMS[2:]:
                assert norms['identity']>0
                if arm=='chemical_sro':
                    assert all(norms[k]>0 for k in ['pair','three','send','order'])
        print('PASS invariant and finite contrast gradients',arm)
    print('Contrast IDs',a.info['structure_id'],b.info['structure_id'])
    pd.DataFrame(logs).to_csv(work/'gradients.csv',index=False)
    verify(root)

if __name__=='__main__':
    torch.set_num_threads(1)
    check(*map(Path,sys.argv[1:]))
