"""Additive site-resolved chemical pathway for the Sparks model."""
import torch
from torch import nn
from motif_model import MOTIFS, scatter_sum
from sparks_model import Sparks

STAGES=('species','pair','triplet','message','chemical_sro')

class ChemicalMotif(Sparks):
    def __init__(self, stage, elements=(47,46)):
        super().__init__('full')
        self.stage=STAGES.index(stage)
        self.register_buffer('elements',torch.tensor(elements))
        d,k=16,len(MOTIFS)
        self.identity=nn.Embedding(119,k*d)
        self.neighbor=nn.Linear(d,d)
        self.local_mix=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,d))
        self.read=nn.Linear(d,k,bias=False)
        self.pair=nn.Linear(2*d,1,bias=False)
        self.three=nn.Linear(d,1,bias=False)
        self.send=nn.Sequential(nn.Linear(2*d+1,d),nn.SiLU(),nn.Linear(d,d))
        self.update=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,d))
        self.order=nn.Linear(2*len(elements)**2,1,bias=False)
        nn.init.zeros_(self.order.weight)

    def explain(self,z,i,j,v,graph,n):
        out=super().explain(z,i,j,v,graph,n)
        q=out['assignment']
        h=(q[:,:,None]*self.identity(z).reshape(len(z),len(MOTIFS),-1)).sum(1)
        d=v.norm(dim=1)
        nearest=d.new_full((len(z),),torch.inf).scatter_reduce(0,i,d,reduce='amin')
        ratio=d/nearest[i]
        cutoff=.5*(1+torch.cos(torch.pi*d/self.cutoff))
        first=cutoff*torch.sigmoid((1.25-ratio)/.06)
        weights=torch.stack([first,cutoff-first],1)
        def aggregate(x):
            return scatter_sum(x,i,len(z))
        w=weights/aggregate(weights)[i].clamp_min(1e-8)
        def mean(x):
            return scatter_sum(x,graph,n)/torch.bincount(graph,minlength=n)[:,None]
        neighbors=aggregate(w[:,:,None]*h[j,None,:])
        u=h+self.local_mix(torch.cat([h,self.neighbor(neighbors[:,0])],1))
        if self.stage>=3:
            msg=self.send(torch.cat([u[i],u[j],d[:,None]/self.cutoff],1))
            u=u+self.update(torch.cat([u,aggregate(w[:,:1]*msg)],1))
        # Project each updated site onto motif channels before averaging.
        site=mean(q*self.read(u))
        correction=site.sum(1)
        features=[site]
        if self.stage>=1:
            pairs=mean((h[:,None,:]*neighbors).flatten(1))
            correction=correction+self.pair(pairs).squeeze(1)
            features.append(pairs)
        if self.stage>=2:
            # Exclude repeated neighbor edges, preserving distinct periodic images.
            w1=w[:,:1]
            den=aggregate(w1).square()-aggregate(w1.square())
            cross=neighbors[:,0].square()-aggregate((w1*h[j]).square())
            triples=mean(h*torch.where(den>1e-6,cross/den.clamp_min(1e-6),0.))
            correction=correction+self.three(triples).squeeze(1)
            features.append(triples)
        if self.stage>=4:
            matches=z[:,None]==self.elements
            if not torch.all(matches.sum(1)==1):
                raise ValueError('Element outside frozen species vocabulary')
            x=matches.to(h.dtype)
            delta=x-mean(x)[graph]
            local=aggregate(w[:,:,None]*delta[j,None,:])
            cov=mean((delta[:,None,:,None]*local[:,:,None,:]).flatten(1))
            correction=correction+self.order(cov).squeeze(1)
            features.append(cov)
        out['chemical_features']=torch.cat(features,1)
        out['chemical_energy']=correction
        out['energy']=out['energy']+correction
        return out
