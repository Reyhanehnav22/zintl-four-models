"""Generate figures from saved predictions and enumeration outputs."""
import json
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def plots(root):
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
                         'axes.titleweight':'bold','axes.titlepad':12})
    blue,red,green='#3757ac','#bd3963','#168474'
    def page(title):
        fig,axes=plt.subplots(2,2,figsize=(12,9))
        fig.subplots_adjust(left=.15,right=.96,bottom=.12,top=.86,hspace=.46,wspace=.48)
        fig.suptitle(title,fontsize=18,fontweight='bold',y=.95,color='#282457')
        return fig,axes.flatten()
    with PdfPages(root/'figures.pdf') as pdf:
        m=pd.read_csv(root/'bench/metrics.csv')
        t=m[m.split=='test'].groupby('model')[['MAE','recall_at_10']].mean()
        for f in (root/'original').glob('*/metrics.json'):
            s=json.loads(f.read_text())
            t.loc[f.parent.name]=[s[k] for k in t.columns]
        t.to_csv(root/'comparison.csv')
        fig,(a,b,c,d)=page('01    Ag–Pd   /   Formula holdout on a common fcc lattice')
        test=t.loc[['mpnn','weighted','equivariant','mace','motif','fixed','fcc_pair_ce','ensemble']]
        a.barh(test.index,test.MAE*1000,color=blue)
        a.set_title('Test MAE   ·   meV / atom')
        b.barh(test.index,test.recall_at_10*100,color=green)
        b.axvline(90,color=red,ls='--')
        b.set(xlim=(0,100),title='Test Recall@10   ·   %   /   3 groups')
        v=m.query("split=='validation' and seed>0").pivot(index='model',columns='seed',values='MAE')
        delta=v.subtract(v.loc['full']).drop('full')*1000
        for seed in delta:
            c.scatter(delta[seed],delta.index,label=seed,s=23)
        c.axvline(0,color='gray',lw=.8)
        c.set_title('Validation MAE minus full   ·   meV / atom')
        c.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.09),frameon=False)
        d.plot([0,1],[0,1],ls='--',color='gray')
        for part in ('validation','test'):
            r=pd.read_csv(root/f'bench/coverage-{part}.csv')
            d.plot(r.nominal,r.observed,'o-',label=part)
        d.set(title='Ensemble interval coverage',xlabel='Nominal',ylabel='Observed')
        d.legend()
        fig.text(.08,.025,'Four epochs. Original models use seed 42. Fixed uses mean metrics over three seeds. Ensemble averages predictions. CE uses ridge regression.')
        pdf.savefig(fig)
        fig,(a,b,c,d)=page('02    Ag₃Pd₅   /   56 decorations, four symmetry orbits')
        folder=root/'thermal/5'
        e=pd.read_csv(folder/'exact.csv')
        r=pd.read_csv(folder/'curves.csv')
        a.plot(e['T'],1000*e.F_reference,label='Reference',color=blue)
        a.plot(e['T'],1000*e.F_predicted,'--',label='Surrogate',color=red)
        a.fill_between(r.T_K,1000*r.F_eV_atom_low,1000*r.F_eV_atom_high,color=red,alpha=.12,label='MC 95%')
        a.set_title('Free energy   ·   meV / atom')
        a.legend()
        b.plot(e['T'],e.Q_reference,color=blue,label='Reference')
        b.plot(e['T'],e.Q_on_reference,'--',color=red,label='Model given reference orbit')
        b.axhline(.5,ls=':',color='gray')
        b.set_title('Normalized KL   ·   diagnostic only')
        b.legend(loc='lower right')
        for col in ['motif_tetrahedral','motif_octahedral','motif_square_planar','motif_trigonal_bipyramidal']:
            c.plot(r.T_K,r[col],label=col[6:].replace('_',' '))
        c.set(title='Predicted motif fractions',ylim=(.22,.28))
        c.legend(fontsize=8,ncol=2)
        for k in [0,1]:
            d.plot(r.T_K,r[f'sro{k}_tetrahedral_tetrahedral'],label=f'Shell {k+1}')
        d.set(title='Tetrahedron pair weight',ylim=(.060,.064))
        d.legend()
        for ax in (a,b,c,d):
            ax.set_xlabel('Temperature (K)')
        fig.text(.08,.025,'Tied model energies yield no independent classification. The reference midpoint is a finite-cell diagnostic, not a measured transition.')
        pdf.savefig(fig)
if __name__=='__main__':
    plots(Path(sys.argv[1]))
