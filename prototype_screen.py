"""Task 4 comparison of explicitly supplied, disjoint finite parent ensembles."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ase.io import read
from ase.units import kB
from scipy.special import softmax
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
from task4 import members, screen
from orbit_thermo import distribution


def compare(data, models, specs, temperatures, out):
    t = np.asarray(temperatures, float)
    nets, scale = members(data, models)
    calibrated = json.loads((models/'run.json').read_text()).get('scale') is not None
    known = set.union(*(set(a.get_chemical_symbols()) for a in read(data/'train.xyz', ':')))
    if len(specs) < 2:
        raise ValueError('Need two or more distinct prototype cells')
    matcher = StructureMatcher(ltol=1e-4, stol=1e-4, angle_tol=.01, scale=False,
                               attempt_supercell=True)
    inputs, parents, names = [], [], []
    for spec in specs:
        name = spec['name']
        a = read(spec['file'])
        sites = spec['mobile']
        sub, count = spec['substitute'], spec['count']
        species, counts = ([sub],[count]) if isinstance(sub,str) else (sub,count)
        if (not name or name in names or not species or len(species)!=len(counts)
                or len(set(species))!=len(species)
                or any(type(c) is not int or c<=0 for c in counts)
                or sum(counts)>=len(sites) or len(set(sites))!=len(sites)
                or any(type(i) is not int or i<0 or i>=len(a) for i in sites)):
            raise ValueError('Invalid template or mobile site specification')
        if (set(a.get_chemical_symbols()) | set(species)) - known:
            raise ValueError('Species outside training domain')
        if len(set(a.numbers[sites]))!=1 or a[sites[0]].symbol in species:
            raise ValueError('Require a homogeneous substitution sublattice')
        decorated = a.copy()
        remaining = iter(sites)
        for symbol, amount in zip(species,counts,strict=True):
            for _ in range(amount):
                decorated[next(remaining)].symbol = symbol
        composition = sorted(decorated.get_chemical_symbols())
        if inputs and composition != target:
            raise ValueError('Need identical composition and atom count')
        target = composition
        # Reject identical unlabeled frameworks, including reordered sites.
        framework = a.copy()
        framework.numbers[:] = 1
        structure = AseAtomsAdaptor.get_structure(framework)
        if any(matcher.fit(s, structure) for s in parents):
            raise ValueError('Potential overlapping prototype ensembles')
        parents.append(structure)
        names.append(name)
        inputs.append((a, sites, count, sub, spec.get('ordered')))
    out.mkdir(parents=True)
    energies, multiplicities, frames, ranks = [], [], [], []
    for idx, (a, sites, count, sub, ref) in enumerate(inputs):
        folder = out / str(idx)
        _, groups, mean, _ = screen(a, sites, count, sub, nets, scale, t, folder, ref)
        g = np.array(list(map(len, groups)))
        energies.append(mean)
        multiplicities.append(g)
        frame = pd.read_csv(folder/'curves.csv').copy()
        frame.insert(0,'prototype',names[idx])
        frame['energy_scale_fitted'] = calibrated
        species, counts = ([sub],[count]) if isinstance(sub,str) else (sub,count)
        occupancies = {}
        for symbol, amount in zip(species,counts,strict=True):
            cols = [f'site_{i}' if isinstance(sub,str) else f'site_{i}_{symbol}' for i in sites]
            if not np.allclose(frame[cols].sum(axis=1),amount):
                raise ValueError('Site probability mass mismatch')
            for i, col in zip(sites,cols):
                occupancies[f'p_{i}_{symbol}'] = frame[col]
        for i in sites:
            host_p = 1-sum(occupancies[f'p_{i}_{s}'] for s in species)
            if (host_p < -1e-8).any():
                raise ValueError('Invalid occupation probability')
            occupancies[f'p_{i}_{a[i].symbol}'] = host_p.clip(0,1)
        frame = pd.concat([frame,pd.DataFrame(occupancies)],axis=1)
        frames.append(frame)
        ranks.append(pd.read_csv(folder/'ranked.csv').assign(prototype=names[idx]))
    n = len(target)
    # One common energy zero across all prototypes, with each orbit counted once.
    p, free = distribution(np.concatenate(energies), np.concatenate(multiplicities), n, t)
    blocks = np.split(p, np.cumsum(list(map(len, energies)))[:-1], axis=1)
    weights = np.column_stack([b.sum(axis=1) for b in blocks])
    conditional = np.stack([f.F_eV_atom for f in frames], axis=1)
    check = softmax(-n*(conditional-conditional.min(1,keepdims=True))/(kB*t[:,None]), axis=1)
    np.testing.assert_allclose(weights, check, atol=1e-9)
    for i, frame in enumerate(frames):
        frame['prototype_probability'] = weights[:,i]
    tied = np.isclose(weights,weights.max(1,keepdims=True),rtol=0,atol=1e-8).sum(1)>1
    best = np.asarray(names,dtype=object)[weights.argmax(1)]
    # Vote only attached to the same ensemble member across all prototypes.
    member_e = np.concatenate([np.load(out/str(i)/'posterior.npz')['members']
                               for i in range(len(inputs))],axis=1)
    votes = []
    for e in member_e:
        mp, _ = distribution(e,np.concatenate(multiplicities),n,t)
        parts = np.split(mp,np.cumsum(list(map(len,energies)))[:-1],axis=1)
        mw = np.column_stack([part.sum(1) for part in parts])
        unique = (abs(mw-mw.max(1,keepdims=True))<=1e-8).sum(1)==1
        votes.append(unique & (mw.argmax(1)==weights.argmax(1)))
    support = np.mean(votes,axis=0)
    support[tied] = np.nan
    leading = best.copy()
    leading[tied] = None
    best[tied | (support < 1)] = None
    summary = pd.DataFrame(dict(T_K=t, F_eV_atom=free, leading=leading, dominant=best, member_agreement=support,
                                tie=tied, max_probability=weights.max(1)))
    summary.to_csv(out/'dominant.csv',index=False)
    pd.concat(frames).to_csv(out/'conditional.csv',index=False)
    pd.concat(ranks).sort_values('mean_eV_atom').to_csv(out/'ranking.csv',index=False)
    (out/'inputs.json').write_text(json.dumps(specs,indent=2))
    return weights


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('data','models','spec','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--temperatures',type=float,nargs='+',required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    compare(args.data,args.models,json.loads(args.spec.read_text()),args.temperatures,args.out)
