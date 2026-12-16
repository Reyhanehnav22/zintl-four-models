"""Finite-cell screening. The optional Ag-Pd validation joins references only after inference."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from ase.build import bulk
from ase.io import read
from ase.units import kB
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
from scipy.special import softmax
from train import graph, collate
from motif_model import MOTIFS
from motif_ensemble import fingerprint
from sparks_model import Sparks
from partitions import verify
from orbit_thermo import orbits, distribution, disorder, crossing, propagate
from motif_inference import fields, infer


def members(root, folder):
    verify(root)
    stamp=fingerprint(root)
    meta=json.loads((folder/'run.json').read_text())
    if meta['stamp']!=stamp:
        raise ValueError('Different partition')
    result=[]
    for seed in meta['seeds']:
        state=torch.load(folder/f'member-{seed}.pt',map_location='cpu',weights_only=True)
        if state['stamp']!=stamp:
            raise ValueError('Different checkpoint split')
        if meta.get('chemical'):
            from chemical_motif import ChemicalMotif
            net=ChemicalMotif('chemical_sro',meta['elements'])
        else:
            net=Sparks('local_chem' if meta.get('exploratory') else 'full')
        net.load_state_dict(state['state'])
        result.append((net.eval(),state['mu'],state['sd']))
    return result, meta['scale'] if meta['scale'] is not None else 1.


@torch.no_grad()
def screen(parent, mobile, count, substitute, models, scale, t, out, ordered=None, draws=500):
    start=time.process_time()
    out.mkdir(parents=True)
    binary = isinstance(substitute, str)
    species = [substitute] if binary else list(substitute)
    if (len(set(species))!=len(species) or
            (not binary and len(species)!=len(count)) or
            len(set(parent.numbers[mobile]))!=1 or parent[mobile[0]].symbol in species):
        raise ValueError('Specify one initially homogeneous sublattice')
    groups=orbits(parent,mobile,count)
    if len(groups)<2:
        raise ValueError('No contrast between distinct symmetry orbits')
    g=np.array(list(map(len,groups)))
    reps=[]
    occupations=[]
    for orbit in groups:
        a=parent.copy()
        blocks = [(state,) for state in orbit] if binary else orbit
        for symbol, block in zip(species,blocks[0],strict=True):
            for idx in block:
                a[idx].symbol=symbol
        reps.append(a)
        occupations.append([np.mean([s in state[k] for state in blocks])
                            for k in range(len(species)) for s in mobile])
    energies=[]
    features=[]
    names=['motif_'+m for m in MOTIFS]+[f'sro{r}_{a}_{b}' for r in range(2) for a in MOTIFS for b in MOTIFS]
    for net,mu,sd in models:
        es,obs=[],[]
        for start_idx in range(0,len(reps),16):
            batch=collate([graph(a,net.cutoff) for a in reps[start_idx:start_idx+16]],'cpu')
            d=net.explain(*batch)
            es.extend(d['energy'].numpy().astype(float)*sd+mu)
            obs.extend(torch.cat([d['frequency'],d['shells'].flatten(1)],1).numpy())
        energies.append(es)
        features.append(obs)
    energies=np.array(energies)
    mean=energies.mean(0)
    ambiguous = ordered is None and (np.abs(mean-mean.min())<=1e-8).sum()>1
    if ordered is None:
        ordered=int(mean.argmin())
    if not 0<=ordered<len(reps):
        raise ValueError('Invalid ordered reference index')
    ref=np.arange(len(g))==ordered
    obs=np.column_stack([np.mean(features,0),occupations])
    names += [f'site_{i}' if binary else f'site_{i}_{symbol}'
              for symbol in species for i in mobile]
    values,bands,phase,tc=propagate(energies,obs,g,len(parent),t,ref,draws=draws,scale=scale)
    cols=['F_eV_atom','Q']+names
    curves=pd.DataFrame(np.column_stack([t,values,*bands,phase]),columns=['T_K',*cols,
        *[c+'_low' for c in cols],*[c+'_high' for c in cols],'ordered','partial','random'])
    curves['phase']=np.array(['ordered','partial','random'])[phase.argmax(1)]
    tied = (phase == phase.max(1,keepdims=True)).sum(1)>1
    curves.loc[tied,'phase']='unresolved'
    curves['confidence']=phase.max(1)
    if ambiguous:
        curves[['ordered','partial','random','confidence','Q','Q_low','Q_high']] = np.nan
        curves['phase']='unresolved'
        tc[:]=np.nan
    curves.to_csv(out/'curves.csv',index=False)
    finite=tc[1:][np.isfinite(tc[1:])]
    ranking=pd.DataFrame(dict(orbit=np.arange(len(g)),decoration=[str(o[0]) for o in groups],
                        degeneracy=g,mean_eV_atom=mean,sd_eV_atom=energies.std(0,ddof=1),
                        upper_proxy=mean+1.645*scale*energies.std(0,ddof=1)))
    ranking.sort_values('mean_eV_atom').to_csv(out/'ranked.csv',index=False)
    np.savez(out/'posterior.npz',members=energies,features=obs,temperatures=t,crossings=tc)
    summary=dict(composition=reps[0].get_chemical_formula(empirical=True),states=int(sum(g)),
        orbits=len(g),reference=None if ambiguous else int(ordered),crossing_K=float(tc[0]) if np.isfinite(tc[0]) else None,
        crossing_fraction=len(finite)/draws,conditional_interval_K=np.quantile(finite,[.025,.975]).tolist()
        if len(finite) else None,cpu_seconds=time.process_time()-start)
    (out/'screen.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary,flush=True)
    return reps,groups,mean,obs


@torch.no_grad()
def validate(root, out, models, t, reps, groups, mean, obs):
    matcher=StructureMatcher(ltol=1e-4,stol=1e-4,angle_tol=.01,scale=False,attempt_supercell=True)
    convert=AseAtomsAdaptor.get_structure
    test=[a for a in read(root/'test.xyz',':') if a.get_chemical_formula(empirical=True)=='Ag3Pd5']
    def match(a):
        b,=[x for x in test if matcher.fit(convert(a),convert(x))]
        return b.info['structure_id'], b.info['REF_energy']/len(b)
    ids,energy=zip(*map(match,reps))
    energy=np.array(energy)
    g=np.array(list(map(len,groups)))
    p,F=distribution(energy,g,8,t)
    # Independently visit every labeled-site decoration and map it to its matched periodic representative.
    expanded=[]
    for r,orbit in enumerate(groups):
        for state in orbit:
            a=bulk('Ag','fcc',a=4.09,cubic=True).repeat((2,1,1))
            a.numbers[list(state)]=46
            assert matcher.fit(convert(a),convert(reps[r]))
            expanded.append(energy[r])
    W=np.exp(-8*(np.array(expanded)-min(expanded))/(kB*t[:,None]))
    direct=min(expanded)-kB*t*np.log(W.sum(1))/8
    totals=np.add.reduceat(W,np.r_[0,np.cumsum(g)[:-1]],axis=1)
    np.testing.assert_allclose(p,totals/W.sum(1)[:,None],atol=1e-12)
    np.testing.assert_allclose(F,direct,atol=1e-12)
    approx,G=distribution(mean,g,8,t)
    ordered=energy==energy.min()
    Q=disorder(p,g,ordered)
    report=dict(ids=ids,degeneracies=g.tolist(),max_abs_F_error=float(abs(F-direct).max()),
        reference_midpoint_K=float(crossing(t,Q)) if np.isfinite(crossing(t,Q)) else None,
        reference_lowest=int(energy.argmin()),predicted_minima=np.flatnonzero(mean-mean.min()<=1e-8).tolist(),
        energy_mae_eV_atom=float(abs(mean-energy).mean()),max_probability_error=float(abs(p-approx).max()))
    print(report)
    (out/'enumeration.json').write_text(json.dumps(report,indent=2))
    pd.DataFrame(dict(T=t,F_reference=F,F_predicted=G,Q_reference=Q,
        Q_on_reference=disorder(approx,g,ordered))).to_csv(out/'exact.csv',index=False)
    net,mu,sd=models[0]
    batch=collate([graph(reps[0],5.)],'cpu')
    h,edges=fields(net,sd,batch,net.explain(*batch))
    checks=[]
    for label,graph_edges in [('tree',{k:J for k,J in edges.items() if k[1]==k[0]+1}),('full',edges)]:
        for temp in (100,300,800):
            q,f,_=infer(h,graph_edges,temp,'exact')
            for method in ('mf','bp'):
                a,b,ok=infer(h,graph_edges,temp,method)
                if label=='tree' and method=='bp':
                    assert ok and np.max(abs(a-q))<1e-7 and abs(b-f)<1e-7
                checks.append(dict(graph=label,T=temp,method=method,converged=ok,
                              max_marginal_error=abs(a-q).max(),abs_F_error_eV=abs(b-f)))
    pd.DataFrame(checks).to_csv(out/'graph_check.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('models',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--parent',type=Path,help='Parent ASE structure. Omit for the icet benchmark.')
    parser.add_argument('--mobile',nargs='+',type=int)
    parser.add_argument('--substitute')
    parser.add_argument('--count',type=int)
    parser.add_argument('--ordered',type=int)
    parser.add_argument('--grid',type=int,nargs=3,default=[10,1510,10])
    args=parser.parse_args()
    torch.set_num_threads(1)
    models,scale=members(args.data,args.models)
    t=np.arange(*args.grid,dtype=float)
    if not args.parent and json.loads((args.models/'run.json').read_text()).get('exploratory'):
        parser.error('Exploratory model is validation-only. No test benchmark.')
    if args.parent:
        parent=read(args.parent)
        if not args.mobile or not args.substitute or not args.count:
            parser.error('Provide mobile sites, substitute symbol and count')
        known=set.union(*(set(a.numbers) for a in read(args.data/'train.xyz',':')))
        from ase.data import atomic_numbers
        if (set(parent.numbers)|{atomic_numbers[args.substitute]})-known:
            parser.error('Species outside training domain')
        screen(parent,args.mobile,args.count,args.substitute,models,scale,t,args.out,args.ordered)
    else:
        cell=bulk('Ag','fcc',a=4.09,cubic=True).repeat((2,1,1))
        args.out.mkdir(parents=True)
        for count in (2,3,4,5,6):
            folder=args.out/str(count)
            results=screen(cell,list(range(8)),count,'Pd',models,scale,t,folder)
            if count==5:
                validate(args.data,folder,models,t,*results)
