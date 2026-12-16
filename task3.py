"""Matched training and held-out comparisons. Labels are eV/atom internally."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ase.io import read
from ase.neighborlist import neighbor_list
from scipy.stats import norm
from sklearn.linear_model import Ridge

from train import load, graph, collate, metrics
from motif_ensemble import calibration_scale, fingerprint
from partitions import verify, describe
from sparks_model import Sparks
from motif_model import MOTIFS

ARMS = ('full','no_ubem','no_anneal','no_sparse','no_chem','no_pair','no_phi','no_sharing','fixed')


def fcc_features(a):
    if not set(a.get_chemical_symbols()) <= {'Ag','Pd'}:
        raise ValueError('This binary fcc CE is specific to Ag-Pd')
    lattice = (4*a.get_volume()/len(a))**(1/3)
    spin = np.where(a.numbers == 47, 1., -1.)
    i,j,d = neighbor_list('ijd', a, 1.49*lattice)
    vector = [spin.mean()]
    for r, count in zip(np.sqrt([.5,1,1.5,2]), [12,6,24,12]):
        mask = np.isclose(d/lattice, r, atol=1e-4)
        if not np.all(np.bincount(i[mask], minlength=len(a)) == count):
            raise ValueError('Expected ideal periodic fcc sites')
        vector.append((spin[i[mask]]*spin[j[mask]]).mean())
    return vector


def run(root, out, epochs, seeds, ce, exploratory=False, chemical=False):
    if chemical and not exploratory:
        raise ValueError('Chemical workflow is validation-only')
    if epochs < 2 or len(set(seeds)) != len(seeds) or len(seeds)<2:
        raise ValueError('Use at least two unique seeds and two epochs')
    torch.set_num_threads(1)
    out.mkdir(parents=True)
    spec = verify(root)
    stamp = fingerprint(root)
    df, frames, graphs = load(root,5.)
    tr,va,te = (df[df.split==s].reset_index(drop=True) for s in ('train','validation','test'))
    elements = sorted({int(z) for sid in tr.structure_id for z in frames[sid].numbers})
    mu, sd = float(tr.energyperatom.mean()),float(tr.energyperatom.std(ddof=0))
    sd = sd or 1.
    sets = dict(validation=va, test=te)
    if spec['calibration']:
        atoms = read(root/'calibration.xyz',':')
        cal = pd.DataFrame(describe(atoms,spec['group_key'],'calibration'))
        cal['energyperatom'] = [float(a.info['REF_energy'])/len(a) for a in atoms]
        if not np.isfinite(cal.energyperatom).all():
            raise ValueError('Invalid calibration energies')
        for sid,a in zip(cal.structure_id,atoms):
            graphs[sid] = graph(a,5.)
        sets['calibration'] = cal
    def batches(rows):
        for start in range(0,len(rows),16):
            yield collate([graphs[sid] for sid in rows.structure_id.iloc[start:start+16]],'cpu')
    report = []
    def record(label,seed,part,values):
        rows = sets[part]
        scores = metrics(rows,values)
        report.append(dict(model=label,seed=seed,split=part,**scores))
        rows.assign(prediction=values).to_csv(out/f'{label}-{seed}-{part}.csv',index=False)
        print(label,seed,part,scores['MAE'],scores['recall_at_10'],flush=True)
    if exploratory:
        del sets['test']
        if ce:
            raise ValueError('Run the CE separately')
    if ce:
        def features(rows):
            return [fcc_features(frames[s]) for s in rows.structure_id]
        fit = Ridge(alpha=1e-6).fit(features(tr),tr.energyperatom)
        np.save(out/'fcc.npy',np.r_[fit.intercept_,fit.coef_])
        for part in ('validation','test'):
            record('fcc_pair_ce',0,part,fit.predict(features(sets[part])))
    ensemble = {name:[] for name in sets}
    arms = ('chemical_sro',) if chemical else (('local_chem',) if exploratory else ARMS)
    for seed in seeds:
        for arm in arms:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            if chemical:
                from chemical_motif import ChemicalMotif
                net = ChemicalMotif('chemical_sro',elements)
            else:
                net = Sparks(arm)
            net.refine(lambda:batches(tr))
            optimizer = torch.optim.AdamW(net.parameters(),lr=.002)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs)
            for epoch in range(epochs):
                net.anneal(epoch,epochs)
                rows = tr.iloc[rng.permutation(len(tr))]
                for batch,start in zip(batches(rows),range(0,len(rows),16),strict=True):
                    target = torch.tensor((rows.energyperatom.iloc[start:start+16].values-mu)/sd,dtype=torch.float32)
                    optimizer.zero_grad()
                    result = net.explain(*batch)
                    loss = net.objective(result,target)
                    if not torch.isfinite(loss):
                        raise ArithmeticError('Nonfinite loss')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                    optimizer.step()
                schedule.step()
            net.eval()
            if arm in ('full','local_chem','chemical_sro'):
                torch.save(dict(state=net.state_dict(),mu=mu,sd=sd,stamp=stamp),out/f'member-{seed}.pt')
            with torch.no_grad():
                for part,rows in sets.items():
                    if part=='calibration' and arm not in ('full','local_chem','chemical_sro'):
                        continue
                    outputs=[net.explain(*batch) for batch in batches(rows)]
                    pred=torch.cat([v['energy'] for v in outputs]).numpy().astype(float)*sd+mu
                    if arm in ('full','local_chem','chemical_sro'):
                        ensemble[part].append(pred)
                        terms={k:torch.cat([v[k] for v in outputs]).numpy()*sd for k in ('site','pair','phi','baseline')}
                        terms['baseline']+=mu
                        recon=terms['baseline']+terms['site'].sum(1)+terms['pair'].sum((1,2))+terms['phi']
                        if chemical:
                            terms["chemical_energy"]=torch.cat([v["chemical_energy"] for v in outputs]).numpy()*sd
                            recon=recon+terms["chemical_energy"]
                        np.testing.assert_allclose(recon,pred,atol=2e-6)
                        if chemical and part=='validation':
                            columns = {'structure_id':rows.structure_id.to_numpy(),
                                       'baseline':terms['baseline'],'shell':terms['phi'],
                                       'chemical':terms['chemical_energy']}
                            for k,name in enumerate(MOTIFS):
                                columns['site_'+name]=terms['site'][:,k]
                                for l in range(k+1,len(MOTIFS)):
                                    columns[f'pair_{name}_{MOTIFS[l]}']=terms['pair'][:,k,l]
                            breakdown=pd.DataFrame(columns)
                            np.testing.assert_allclose(breakdown.iloc[:,1:].sum(axis=1),pred,atol=2e-6)
                            breakdown.to_csv(out/f'contributions-{seed}-validation.csv',index=False)
                        np.savez(out/f'terms-{seed}-{part}.npz',ids=rows.structure_id.to_numpy(str),**terms)
                    if part!='calibration':
                        record(arm,seed,part,pred)
    scale = None
    if 'calibration' in sets:
        cal = sets['calibration']
        scale, families = calibration_scale(cal.energyperatom.values,np.stack(ensemble['calibration'],1),cal.group.values,.001)
    for part in (('validation',) if exploratory else ('validation','test')):
        y=np.stack(ensemble[part],1)
        record('ensemble',0,part,y.mean(1))
        if scale is not None:
            err=abs(sets[part].energyperatom.values-y.mean(1))
            levels=np.arange(1,10)/10
            width=norm.ppf((1+levels[:,None])/2)*scale*np.maximum(.001,y.std(1,ddof=1))
            observed=(err<=width).mean(1)
            report[-1]['coverage_ECE']=float(abs(observed-levels).mean())
            pd.DataFrame(dict(nominal=levels,observed=observed)).to_csv(out/f'coverage-{part}.csv',index=False)
    assert stamp == fingerprint(root)
    pd.DataFrame(report).to_csv(out/'metrics.csv',index=False)
    (out/'run.json').write_text(json.dumps(dict(stamp=stamp,epochs=epochs,seeds=seeds,scale=scale,exploratory=exploratory,chemical=chemical,elements=elements),allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--epochs',type=int,default=4)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    parser.add_argument('--fcc-ce',action='store_true')
    parser.add_argument('--exploratory',action='store_true')
    a=parser.parse_args()
    run(a.data,a.out,a.epochs,a.seeds,a.fcc_ce,a.exploratory)
