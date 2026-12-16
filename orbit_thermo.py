"""Finite-cell, fixed-composition site disorder. All energy inputs are eV/atom."""
from itertools import combinations
from math import comb
import numpy as np
from ase.units import kB
from scipy.special import logsumexp
import spglib


def orbits(parent, mobile, count, limit=10000, tol=1e-5):
    """Enumerate one mobile sublattice. Scalar counts retain binary output."""
    binary = isinstance(count, (int, np.integer))
    counts = (int(count),) if binary else tuple(count)
    if not counts or any(type(c) is not int or c <= 0 for c in counts):
        raise ValueError('Require positive integer counts')
    mobile = np.array(sorted(mobile), dtype=int)
    m = len(mobile)
    if len(set(mobile)) != m or not 0 < sum(counts) < m or mobile.min()<0 or mobile.max()>=len(parent):
        raise ValueError('Invalid mobile sublattice or substitution count')
    remaining, size = m, 1
    for c in counts:
        size *= comb(remaining,c)
        remaining -= c
        if size > limit:
            raise ValueError('Exact enumeration limit exceeded')
    if not parent.pbc.all():
        raise ValueError('Require periodic cell and tractable exact enumeration')
    numbers = parent.numbers.copy()
    numbers[mobile]=max(numbers)+1
    frac=parent.get_scaled_positions()
    ops=spglib.get_symmetry((parent.cell.array,frac,numbers),symprec=tol)
    if ops is None:
        raise ValueError('No valid symmetry operations')
    perms=set()
    f=frac[mobile]
    for R,t in zip(ops['rotations'],ops['translations']):
        delta=(f@R.T+t)[:,None]-f[None]
        dist=np.linalg.norm((delta-np.rint(delta))@parent.cell.array,axis=-1)
        perm=dist.argmin(1)
        if len(set(perm))!=m or dist.min(1).max()>2*tol:
            raise ValueError('Ambiguous symmetry mapping')
        perms.add(tuple(perm))
    def decorate(available, k=0):
        if k == len(counts):
            yield ()
            return
        for chosen in combinations(sorted(available),counts[k]):
            for rest in decorate(available.difference(chosen),k+1):
                yield (chosen,)+rest
    states=set(decorate(set(range(m))))
    result=[]
    while states:
        rep=min(states)
        orbit={tuple(tuple(sorted(perm[i] for i in block)) for block in rep) for perm in perms}
        if not orbit<=states:
            raise ValueError('Non-closed symmetry action')
        states-=orbit
        mapped = [tuple(tuple(int(mobile[i]) for i in block) for block in state)
                  for state in sorted(orbit)]
        result.append([s[0] for s in mapped] if binary else mapped)
    assert sum(map(len,result))==size
    return result


def distribution(per_atom, g, n, temp):
    per_atom=np.asarray(per_atom,float)
    g=np.asarray(g,float)
    t=np.asarray(temp,float)
    if (per_atom.ndim!=1 or g.shape!=per_atom.shape or not len(g) or not np.isfinite(per_atom).all()
        or not np.isfinite(g).all() or np.any((g<1)|(g%1!=0)) or not np.isfinite(n) or n<1 or n%1
        or t.ndim!=1 or not len(t) or not np.isfinite(t).all() or (t*kB<=0).any() or (np.diff(t)<=0).any()):
        raise ValueError('Invalid ensemble, multiplicity or temperature grid')
    logw=np.log(g)[None,:]-n*(per_atom-per_atom.min())[None,:]/(kB*t[:,None])
    logz=logsumexp(logw,axis=1)
    return np.exp(logw-logz[:,None]),per_atom.min()-kB*t*logz/n


def disorder(p,g,ordered):
    """Normalized KL from uniform ordered-reference microstates to current microstates."""
    g=np.asarray(g,float)
    ref=g*np.asarray(ordered,bool)
    if not 0<ref.sum()<g.sum():
        raise ValueError('Need a nonempty proper subset of ordered microstates')
    r=ref/ref.sum()
    keep=r>0
    kl=(r[keep]*np.log(r[keep]/np.maximum(p[:,keep],1e-300))).sum(1)
    return kl/np.log(g.sum()/ref.sum())


def crossing(t,q):
    hits=np.flatnonzero((q[:-1]<.5)&(q[1:]>=.5))
    if len(hits)!=1:
        return np.nan
    i=hits[0]
    return t[i]+(.5-q[i])*(t[i+1]-t[i])/(q[i+1]-q[i])


def propagate(energies, observables, g, n, t, ordered, draws=500, seed=42, scale=1.):
    """Gaussian ensemble covariance over whole configurations, one energy draw for all T."""
    e=np.asarray(energies,float)
    obs=np.asarray(observables,float)
    if (e.ndim!=2 or len(e)<2 or obs.ndim!=2 or len(obs)!=e.shape[1] or
            not np.isfinite(obs).all() or not np.isfinite(scale) or scale<0 or draws<2):
        raise ValueError('Invalid posterior arguments')
    center=e.mean(0)
    rng=np.random.default_rng(seed)
    samples=center+scale*rng.normal(size=(draws,len(e)))@(e-center)/np.sqrt(len(e)-1)
    values=[]
    tc=[]
    classes=[]
    for v in [center,*samples]:
        p,free=distribution(v,g,n,t)
        q=disorder(p,g,ordered)
        values.append(np.column_stack([free,q,p@obs]))
        tc.append(crossing(t,q))
        classes.append(np.digitize(q,[.2,.8]))
    bands=np.quantile(values[1:],[.025,.975],axis=0)
    phase=np.eye(3)[np.array(classes[1:])].mean(0)
    return values[0],bands,phase,np.array(tc)
