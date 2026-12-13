"""Frozen-context site motif fields in total eV. Energies have a common offset."""
from itertools import product
import numpy as np
from ase.units import kB
from scipy.special import softmax, logsumexp, xlogy


def fields(model, scale, batch, out, sparse=False):
    """Expand N times Eq. 2 over categorical motif variables, holding GNN heads fixed."""
    z,i,j,v,_,n=batch
    if n!=1:
        raise ValueError('One configuration per graph')
    N=len(z)
    def array(x):
        return x.detach().cpu().double().numpy()
    eps=array(out['epsilon'][0])*scale
    J=array(out['J'][0])*scale
    phi=array(model.sro)*scale*(model.variant!='no_phi')
    h=np.tile(eps,(N,1))
    edges={}
    def add(a,b,W):
        if a==b:
            h[a]+=np.diag(W)
        elif a<b:
            edges[a,b]=edges.get((a,b),0.)+W
        else:
            add(b,a,W.T)
    if not sparse:
        for a,b in product(range(N), repeat=2):
            if a<b:
                add(a,b,J/N)
    dist=array(v.norm(dim=-1))
    c=.5*(1+np.cos(np.pi*np.minimum(dist/model.cutoff,1)))
    for r,mask in enumerate((dist<.7*model.cutoff,dist>=.7*model.cutoff)):
        norm=max(1e-8,c[mask].sum())
        for e in np.flatnonzero(mask):
            add(int(i[e]),int(j[e]),N*c[e]*phi[r]/norm)
    if sparse:
        # Redistribute J over distinct local pairs. This changes the approximation.
        if not edges:
            raise ValueError('No local pairs')
        for edge in edges:
            edges[edge]+=J*(N-1)/(2*len(edges))
    return h,edges


def infer(h,edges,T,method,limit=200000,steps=500,tol=1e-9):
    n,k=h.shape
    if T<=0 or not np.isfinite(T):
        raise ValueError('Positive T required')
    beta=1/(kB*T)
    unary=-beta*h
    if method=='exact':
        if k**n>limit:
            raise ValueError('Exact state cap exceeded')
        states=np.array(list(product(range(k),repeat=n)))
        energy=h[np.arange(n),states].sum(1)
        for (i,j),J in edges.items():
            energy+=J[states[:,i],states[:,j]]
        prob=softmax(-beta*energy)
        return np.stack([np.bincount(x,weights=prob,minlength=k) for x in states.T]), -logsumexp(-beta*energy)/beta, True
    adj=[{} for _ in h]
    for (i,j),J in edges.items():
        adj[i][j]=J
        adj[j][i]=J.T
    q=softmax(unary,1)
    msg={(i,j):np.zeros(k) for i in range(n) for j in adj[i]}
    if method not in ('mf','bp'):
        raise ValueError('Unknown approximation')
    converged=False
    for _ in range(steps):
        if method=='mf':
            logits=np.array([unary[i]-beta*sum(J@q[j] for j,J in adj[i].items()) for i in range(n)])
            fresh=softmax(logits,1)
            err=np.max(abs(fresh-q))
            q=(fresh+q)/2
        else:
            logits=np.array([unary[i]+sum(msg[j,i] for j in adj[i]) for i in range(n)])
            fresh={}
            err=0.
            for (i,j),old in msg.items():
                m=logsumexp((logits[i]-msg[j,i])[:,None]-beta*adj[i][j],axis=0)
                m-=logsumexp(m)
                err=max(err,np.max(abs(m-old)))
                fresh[i,j]=(old+m)/2
            msg=fresh
        if err<tol:
            converged=True
            break
    if method=='bp':
        logits=np.array([unary[i]+sum(msg[j,i] for j in adj[i]) for i in range(n)])
        q=softmax(logits,1)
    free=(q*h).sum()+xlogy(q,q).sum()/beta
    for (i,j),J in edges.items():
        joint=np.outer(q[i],q[j])
        if method=='bp':
            joint=softmax((logits[i]-msg[j,i])[:,None]+(logits[j]-msg[i,j])[None,:]-beta*J)
            free+=(xlogy(joint,joint).sum()-xlogy(q[i],q[i]).sum()-xlogy(q[j],q[j]).sum())/beta
        free+=(joint*J).sum()
    return q,free,converged
