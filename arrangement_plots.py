"""Summarize only validation predictions, training histories and gradient checks."""
from pathlib import Path
import sys
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from chemistry_study import ARMS,SEEDS

def report(root):
    d=root/'study'
    best=(d/'selection.txt').read_text().strip()
    order=['original',*ARMS,'MACE','CE']
    scores=pd.concat([pd.read_csv(root/k/'scores.csv') for k in ('study','original','controls')])
    scores.to_csv(root/'all_runs.csv',index=False)
    m=scores.groupby('model')[['MAE','centered_MAE','pred_sd','target_sd','recall_at_10','Spearman']].mean().loc[order]
    m['centered_seed_sd']=scores.groupby('model').centered_MAE.std()
    m.to_csv(root/'summary.csv')
    print(m.to_string())
    curves=pd.read_csv(d/'curves.csv')
    orig=pd.read_csv(root/'original/curves.csv').assign(model='original')
    curves=pd.concat([curves,orig])
    colors=dict(zip(order,['#767676','#30315c','#a790c1','#948067','#227a92','#b93e58','#b57520','#008575','#5946b0','#253760']))
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    def page(title):
        fig,axes=plt.subplots(2,2,figsize=(12,9))
        fig.subplots_adjust(left=.15,right=.96,bottom=.13,top=.88,hspace=.48,wspace=.42)
        fig.suptitle(title,fontsize=17,fontweight='bold',color='#30315c')
        return fig,axes.flatten()
    with PdfPages(root/'validation.pdf') as pdf:
        fig,(a,b,c,e)=page('01    Chemical arrangement   /   Ag–Pd validation only')
        for ax,col,scale,title in [(a,'centered_MAE',1000,'Within-formula MAE   ·   meV/atom'),
                (b,'MAE',1000,'Absolute MAE   ·   meV/atom'),(c,'pred_sd',1000,'Within-formula SD   ·   meV/atom'),
                (e,'recall_at_10',100,'Recall@10   ·   one eligible formula (%)')]:
            ax.barh(order,m[col]*scale,color=list(colors.values()),alpha=.8)
            for k,name in enumerate(order):
                x=scores.loc[scores.model==name,col]*scale
                ax.scatter(x,[k]*len(x),color='black',s=9)
            ax.set_title(title)
        c.axvline(m.target_sd.iloc[0]*1000,ls='--',color='black',label='Reference SD')
        c.legend()
        e.axvline(100*10/23,ls='--',color='black',label='Random expectation')
        e.legend()
        fig.text(.10,.035,'Bars show mean metrics. Dots show individual runs. CE is deterministic. Selected by mean centered validation MAE: '+best)
        pdf.savefig(fig)
        fig,(a,b,c,e)=page('02    Training dynamics   /   four epochs, three seeds')
        for name in order[:-2]:
            sub=curves[curves.model==name]
            for ax,col,scale in [(a,'loss',1),(b,'MAE',1000),(c,'grad',1)]:
                if sub[col].isna().all():
                    continue
                q=sub.groupby('epoch')[col].mean()*scale
                ax.plot(q.index,q.values,'o-',label=name,color=colors[name],ms=4)
        for seed in SEEDS:
            log=(root/f'controls/mace{seed}/fit.log').read_text()
            seq=re.findall(r'Epoch (\d+):.*?RMSE_E_per_atom=\s*([\d.]+)',log)
            assert len(seq)==4
            e.plot([int(i)+1 for i,_ in seq],[float(x) for _,x in seq],'o-',label=seed)
        for ax,title in zip([a,b,c,e],['Mean training objective','Validation MAE   ·   meV/atom',
                                         'Mean gradient norm before clipping','MACE validation RMSE   ·   meV/atom']):
            ax.set(title=title,xlabel='Epoch',xticks=[1,2,3,4])
        e.legend()
        fig.legend(*a.get_legend_handles_labels(),loc='lower center',ncol=8,frameon=False)
        fig.text(.11,.055,'Original uses Smooth L1 only. Other motif models include entropy and asymmetric penalties. MACE uses its own checkpoint rule.')
        pdf.savefig(fig)
        fig,axes=page('03    Which arrangements become distinguishable?')
        for name,ax in zip(['full',best,'MACE','CE'],axes):
            folder=d if name in ARMS else root/'controls'
            for path in sorted(folder.glob(name+'-*.csv')):
                frame=pd.read_csv(path)
                ax.scatter(frame.energyperatom_centered*1000,frame.prediction_centered*1000,s=15,alpha=.55)
            ax.plot([-16,18],[-16,18],'--',color='gray')
            ax.set(title=name,xlabel='Centered reference (meV/atom)',ylabel='Centered prediction (meV/atom)')
        fig.text(.11,.04,'All individual validation predictions. Each formula is centered separately. The diagonal is exact agreement.')
        pdf.savefig(fig)
if __name__=='__main__':
    report(Path(sys.argv[1]))
