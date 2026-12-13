"""Original MotifGNN with the same four-epoch budget, no test inference."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from models import make_model
from chemistry_study import data,graph,collate,save,SEEDS,EPOCHS

def run(root,out):
    out.mkdir(parents=True)
    tr,a,v,b=data(root)
    g=[graph(x,5.) for x in a]
    valid=collate([graph(x,5.) for x in b],'cpu')
    y=tr.energyperatom.to_numpy()
    mu,sd=y.mean(),y.std()
    scores=[]
    curves=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=make_model('motif',32,2,5.)
        net.initialize_dictionary(collate(g[i:i+16],'cpu') for i in range(0,len(g),16))
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
        for epoch in range(EPOCHS):
            net.train()
            idx=rng.permutation(len(g))
            total=0.
            for start in range(0,len(g),16):
                ix=idx[start:start+16]
                batch=collate([g[k] for k in ix],'cpu')
                target=torch.tensor((y[ix]-mu)/sd,dtype=torch.float)
                opt.zero_grad()
                loss=torch.nn.functional.smooth_l1_loss(net(*batch),target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                total+=len(ix)*loss.item()
            schedule.step()
            net.eval()
            with torch.no_grad():
                pred=net(*valid).double().numpy()*sd+mu
            curves.append(dict(seed=seed,epoch=epoch+1,loss=total/len(g),MAE=abs(v.energyperatom-pred).mean()))
        scores.append(save(out,'original',seed,v,pred))
    pd.DataFrame(scores).to_csv(out/'scores.csv',index=False)
    pd.DataFrame(curves).to_csv(out/'curves.csv',index=False)

if __name__=='__main__':
    torch.set_num_threads(1)
    run(*map(Path,sys.argv[1:]))
