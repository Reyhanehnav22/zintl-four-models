"""Cross-check saved runs. Run with python check_study.py WORK."""
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ase.io import read
from partitions import verify
from train import graph, collate
from sparks_model import Sparks
from task3 import ARMS

def check(work):
    data = work/'ag/data'
    verify(data)
    saved = os.environ.get('ZINTL_MANIFEST_SHA256')
    try:
        os.environ['ZINTL_MANIFEST_SHA256']='0'*64
        try:
            verify(data)
        except ValueError as exc:
            assert 'Unexpected campaign' in str(exc)
        else:
            raise AssertionError('Manifest substitution allowed')
    finally:
        if saved is None:
            del os.environ['ZINTL_MANIFEST_SHA256']
        else:
            os.environ['ZINTL_MANIFEST_SHA256']=saved
    print('PASS external pin rejection')
    split=pd.read_csv(data/'split.csv')
    for part in ('test','validation'):
        ids=sorted(split.loc[split.split==part,'structure_id'])
        files=[work/f'bench/{a}-{s}-{part}.csv' for s in (42,43,44) for a in ARMS]
        files+=[work/f'bench/{a}-0-{part}.csv' for a in ('fcc_pair_ce','ensemble')]
        if part=='test':
            files += [work/f'original/{a}/predictions.csv' for a in ('mpnn','weighted','equivariant','motif','mace')]
        for f in files:
            assert sorted(pd.read_csv(f).structure_id)==ids,f
        print('PASS',part,len(ids),'rows each in',len(files),'prediction files')
    torch.manual_seed(42)
    a=read(data/'train.xyz',index=0)
    net=Sparks()
    batch=collate([graph(x,5.) for x in (a,a[::-1],a.repeat((2,1,1)))],'cpu')
    net.refine(lambda:[batch])
    net.anneal(0,4)
    assert net.tau==.6
    net.anneal(3,4)
    assert net.tau==.15
    output=net.explain(*batch)
    pred=output['energy']
    torch.testing.assert_close(pred,pred[0].expand_as(pred),atol=2e-6,rtol=0.)
    q=output['assignment']
    torch.testing.assert_close(q.sum(-1),torch.ones_like(q[:,0]))
    target=torch.full_like(pred,float(split.set_index('structure_id').loc[a.info['structure_id'],'energyperatom']))
    loss=net.objective(output,target)
    net.variant='no_ubem'
    torch.testing.assert_close(loss-net.objective(output,target),.25*(target-pred).relu().square().mean())
    loss.backward()
    for p in (net.angle_logits,net.radial_logits,net.priors):
        assert torch.isfinite(p.grad).all() and p.grad.abs().max()>0
    print('PASS annealing, assignment gradients, penalty identity, atom permutation and supercell')
    d=work/'thermal/5'
    e=json.loads((d/'enumeration.json').read_text())
    assert sum(e['degeneracies'])==56 and e['max_abs_F_error']<1e-12
    g=pd.read_csv(d/'graph_check.csv')
    assert g.converged.all() and g.query("graph=='tree' and method=='bp'").max_marginal_error.max()<1e-9
    for f in (work/'thermal').glob('*/curves.csv'):
        c=pd.read_csv(f)
        assert c.phase.eq('unresolved').all() and c.Q.isna().all()
        np.testing.assert_allclose(c.filter(regex='^motif_(?!.*_(low|high)$)').sum(axis=1),1,atol=1e-6)
    cpu=sum(json.loads(f.read_text())['cpu_seconds'] for f in (work/'thermal').glob('*/screen.json'))
    print('PASS orbit sum, BP tree, convergence, tied abstentions and motif normalization')
    print('CPU seconds',cpu,'for five small cells')
if __name__=='__main__':
    check(Path(sys.argv[1]))
