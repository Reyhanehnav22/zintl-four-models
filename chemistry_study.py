"""Validation only. No test scoring path."""
import os
import sys
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import torch
from ase.io import read
from partitions import verify, digest
from train import metrics, graph, collate
from task3 import fcc_features
from sklearn.linear_model import Ridge

SEEDS=(42,43,44)
EPOCHS=4
ARMS=('full','local_chem','species','pair','triplet','message','chemical_sro')
PIN='3126fad4f2e33b60c524114d2f04aa6e4a58c2478fee3759af76228b2168de45'

def data(root):
    if digest(root/'partition_manifest.json')!=PIN:
        raise ValueError('Wrong benchmark')
    verify(root)
    if digest(root/'train.xyz')!='633af906465ef75f84e5eb0634a5f25201a170d8d0f9118813e1cb81d90e5273':
        raise ValueError('Expected original training round')
    def part(role):
        atoms=read(root/(role+'.xyz'),':')
        return pd.DataFrame([dict(structure_id=a.info['structure_id'],composition=a.get_chemical_formula(empirical=True),
                                  energyperatom=a.info['REF_energy']/len(a)) for a in atoms]),atoms
    return *part('train'),*part('validation')

def save(out,name,seed,v,p):
    scores=metrics(v,p)
    df=v.assign(prediction=p)
    for col in ['prediction','energyperatom']:
        df[col+'_centered']=df[col]-df.groupby('composition')[col].transform('mean')
    scores.update(model=name,seed=seed,centered_MAE=abs(df.prediction_centered-df.energyperatom_centered).mean(),
                  pred_sd=df.prediction_centered.std(ddof=0),target_sd=df.energyperatom_centered.std(ddof=0))
    df.to_csv(out/f'{name}-{seed}.csv',index=False)
    print(name,seed,scores['MAE'],scores['centered_MAE'],scores['recall_at_10'],flush=True)
    return scores

def controls(root,out):
    from mace.calculators import MACECalculator
    from mace_run import training_neighborhood
    tr,a,v,b=data(root)
    fit=Ridge(alpha=1e-6).fit(list(map(fcc_features,a)),tr.energyperatom)
    rows=[save(out,'CE',0,v,fit.predict(list(map(fcc_features,b))))]
    avg=training_neighborhood(tr.assign(split='train'),dict(zip(tr.structure_id,a)),5.)
    for seed in SEEDS:
        work=out/f'mace{seed}'
        work.mkdir()
        cmd=[sys.executable,'-m','mace.cli.run_train','--name=zintl_mace',f'--train_file={root}/train.xyz',
             f'--valid_file={root}/validation.xyz','--energy_key=REF_energy','--forces_key=','--virials_key=',
             '--stress_key=','--dipole_key=','--charges_key=','--E0s=average','--model=MACE',
             '--hidden_irreps=32x0e + 32x1o','--max_ell=2','--correlation=3','--num_interactions=2',
             '--r_max=5.0','--compute_avg_num_neighbors=False',f'--avg_num_neighbors={avg}',
             '--batch_size=16','--valid_batch_size=14',f'--max_num_epochs={EPOCHS}','--forces_weight=0',
             '--energy_weight=1','--loss=weighted','--compute_forces=True','--keep_isolated_atoms=True',
             '--scaling=no_scaling','--mean=0','--plot=False','--device=cpu',f'--seed={seed}','--default_dtype=float32']
        (work/'command.json').write_text(json.dumps(cmd))
        with (work/'fit.log').open('w') as f:
            subprocess.run(cmd,cwd=work,stdout=f,stderr=subprocess.STDOUT,check=True)
        calc=MACECalculator(model_paths=str(work/'zintl_mace.model'),device='cpu',default_dtype='float32')
        p=[]
        for x in b:
            x.calc=calc
            p.append(x.get_potential_energy()/len(x))
        rows.append(save(out,'MACE',seed,v,p))
    pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)

def study(root,out):
    from chemical_motif import ChemicalMotif,Sparks
    tr,a,v,b=data(root)
    graphs=[graph(x,5.) for x in a]
    valid=collate([graph(x,5.) for x in b],'cpu')
    y=tr.energyperatom.to_numpy()
    mu,sd=y.mean(),y.std()
    def batches(idx):
        for start in range(0,len(idx),16):
            ids=idx[start:start+16]
            yield collate([graphs[k] for k in ids],'cpu'),torch.tensor((y[ids]-mu)/sd,dtype=torch.float)
    records,curves,diagnostics=[],[],[]
    for seed in SEEDS:
        for arm in ARMS:
            torch.manual_seed(seed)
            rng=np.random.default_rng(seed)
            net=Sparks(arm) if arm in ('full','local_chem') else ChemicalMotif(arm)
            net.refine(lambda:(g for g,_ in batches(np.arange(len(a)))))
            opt=torch.optim.AdamW(net.parameters(),lr=.002)
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
            for epoch in range(EPOCHS):
                net.train()
                net.anneal(epoch,EPOCHS)
                loss_sum=0.
                norms=[]
                for batch,target in batches(rng.permutation(len(a))):
                    opt.zero_grad()
                    result=net.explain(*batch)
                    loss=net.objective(result,target)
                    loss.backward()
                    norms.append(float(torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)))
                    opt.step()
                    loss_sum+=loss.item()*len(target)
                schedule.step()
                net.eval()
                with torch.no_grad():
                    res=net.explain(*valid)
                    p=res['energy'].double().numpy()*sd+mu
                    scores=metrics(v,p)
                    curves.append(dict(model=arm,seed=seed,epoch=epoch+1,loss=loss_sum/len(a),
                                       grad=np.mean(norms),MAE=scores['MAE'],relative=scores['relative_MAE']))
            records.append(save(out,arm,seed,v,p))
            for key in ('frequency','co','shells','site','pair','chemical_features','energy'):
                if key not in res:
                    continue
                x=res[key].double().flatten(start_dim=1) if res[key].ndim>1 else res[key][:,None].double()
                for comp,idx in v.groupby('composition').indices.items():
                    diagnostics.append(dict(model=arm,seed=seed,composition=comp,feature=key,
                                            variance=x[idx].var(0,unbiased=False).mean().item()))
            torch.save(dict(model=arm,state=net.state_dict(),mu=float(mu),sd=float(sd),pin=PIN),out/f'{arm}-{seed}.pt')
            for name,rows in [('scores',records),('curves',curves),('variance',diagnostics)]:
                pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    verify(root)
    # Choose only among chemical arms by mean validation composition-centered MAE.
    score=pd.DataFrame(records).groupby('model').centered_MAE.mean()
    (out/'selection.txt').write_text(score.loc[list(ARMS[2:])].idxmin()+'\n')

if __name__=='__main__':
    torch.set_num_threads(1)
    mode,root,out=sys.argv[1:]
    out=Path(out)
    out.mkdir(parents=True)
    {'study':study,'controls':controls}[mode](Path(root).resolve(),out)
