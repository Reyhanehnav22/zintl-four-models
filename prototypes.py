"""Compare complete disjoint parent ensembles at identical stoichiometry and cell size."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ase.io import read
from ase.units import kB
from scipy.special import softmax
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
from task4 import members, screen
from orbit_thermo import distribution

def retain(energies,g,n,max_t,scale,tolerance=.001):
    """Bound omitted mass for energies within simultaneous three-scale intervals."""
    m=energies.mean(0)
    width=3*scale*energies.std(0,ddof=1)
    gap=m-width-(m+width).min()
    bound=g*np.exp(-np.maximum(gap,0)*n/(kB*max_t))
    return bound>=tolerance/len(g)

def compare(parents, substitute, count, models, scale, out):
    t=np.arange(10.,1510.,10.)
    out.mkdir(parents=True)
    matcher=StructureMatcher(scale=False,attempt_supercell=True,ltol=1e-4,stol=1e-4,angle_tol=.01)
    seen=[]
    free={}
    checks=[]
    for name,parent,mobile in parents:
        n=len(parent)
        state=AseAtomsAdaptor.get_structure(parent)
        if name in free or any(matcher.fit(s,state) for s in seen):
            raise ValueError('Duplicate parent or name')
        seen.append(state)
        folder=out/name
        reps,groups,mean,_=screen(parent,mobile,count,substitute,models,scale,t,folder)
        formula=reps[0].get_chemical_formula()
        if free and formula!=expected:
            raise ValueError('Need identical unreduced composition')
        expected=formula
        g=np.array(list(map(len,groups)))
        e=np.load(folder/'posterior.npz')['members']
        keep=retain(e,g,n,t.max(),scale)
        p,free[name]=distribution(mean,g,n,t)
        err=p[:,~keep].sum(1).max()
        assert err<=.001
        checks.append(dict(parent=name,retained=int(keep.sum()),total=len(g),max_mass_dropped=err))
    if len(free)<2:
        raise ValueError('Need at least two distinct parents')
    df=pd.DataFrame(free,index=t)
    p=softmax(-df.to_numpy()*n/(kB*t[:,None]),axis=1)
    result=df.add_prefix('F_')
    result['dominant']=df.idxmin(axis=1).where(np.sort(df.values,axis=1)[:,1]-df.min(axis=1)>1e-8,'unresolved')
    for i,name in enumerate(free):
        result['weight_'+name]=p[:,i]
    result.to_csv(out/'prototypes.csv',index_label='T_K')
    pd.DataFrame(checks).to_csv(out/'pruning.csv',index=False)

if __name__=='__main__':
    import json
    from ase.data import atomic_numbers
    parser=argparse.ArgumentParser()
    for key in ('data','models','spec','out'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    models,scale=members(args.data,args.models)
    spec=json.loads(args.spec.read_text())
    known=set.union(*(set(a.numbers) for a in read(args.data/'train.xyz',':')))
    parents=[(f'parent{i}',read(args.spec.parent/r['file']),r['mobile']) for i,r in enumerate(spec['parents'])]
    if any((set(a.numbers)|{atomic_numbers[spec['substitute']]})-known for _,a,_ in parents):
        parser.error('Unseen element')
    compare(parents,spec['substitute'],spec['count'],models,scale,args.out)
