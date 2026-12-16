"""Explicit reference conversion and a finite competing-phase hull, in eV/atom."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ase.data import atomic_numbers
from ase.formula import Formula
from ase.io import read, write
from scipy.optimize import linprog

from prepare import metadata_id, total_energy


def reference_id(ref):
    mu = ref['mu_eV_atom']
    if not isinstance(mu, dict) or not mu or not all(
        s in atomic_numbers and atomic_numbers[s] > 0 and type(v) in (float, int)
        and np.isfinite(v) for s, v in mu.items()
    ):
        raise ValueError('Provide finite chemical potentials per element in eV/atom')
    for key in ('protocol', 'source'):
        if not isinstance(ref[key], str) or not ref[key].strip():
            raise ValueError('Specify protocol and reference source')
    return hashlib.sha256(json.dumps(ref, sort_keys=True, allow_nan=False).encode()).hexdigest()


def convert(source, dest, ref):
    """Apply identical physical references before splitting and before calibration."""
    tag = reference_id(ref)
    frames = read(source, ':', format='extxyz')
    if not frames or dest.exists():
        raise ValueError('Need nonempty input and a fresh output file')
    for a in frames:
        sid = metadata_id(a, 'structure_id')
        if 'formation_reference' in a.info or a.info.get('dft_protocol') != ref['protocol']:
            raise ValueError(f'{sid}: already converted or missing/mismatched DFT protocol')
        symbols = a.get_chemical_symbols()
        missing = set(symbols) - ref['mu_eV_atom'].keys()
        if missing:
            raise ValueError(f'{sid}: missing references for {sorted(missing)}')
        energy = total_energy(a, 'REF_energy', False, sid)
        delta = energy - sum(ref['mu_eV_atom'][s] for s in symbols)
        if not np.isfinite(delta):
            raise ValueError('Invalid formation energy')
        a.info.update(REF_energy=delta, formation_reference=tag)
        a.calc = None
    write(dest, frames, format='extxyz', write_results=False)


def hull(table):
    """Minimum energy mixture of supplied phases at each input composition."""
    ids = table['structure_id']
    if ids.isna().any() or ids.duplicated().any() or table.empty:
        raise ValueError('Expected unique phase IDs')
    if table.reference_id.isna().any() or table.reference_id.nunique() != 1:
        raise ValueError('Use one consistent reference convention')
    counts = [Formula(f).count() for f in table.formula]
    elements = sorted(set().union(*counts))
    if not elements or any(s not in atomic_numbers or atomic_numbers[s]==0 for s in elements):
        raise ValueError('Invalid elements')
    x = np.array([[c.get(s, 0) for s in elements] for c in counts], float)
    if np.any(x.sum(1)<=0):
        raise ValueError('Empty formula')
    x /= x.sum(1, keepdims=True)
    y = table.formation_eV_atom.to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError('Invalid phase energies')
    for j in range(len(elements)):
        if not np.any((x[:,j]==1) & (np.abs(y)<=1e-8)):
            raise ValueError('Include every elemental reference at zero formation energy')
    rows = []
    for composition, energy in zip(x,y):
        fit = linprog(y, A_eq=x.T, b_eq=composition, bounds=(0,None), method='highs')
        if not fit.success or fit.fun > energy+1e-7:
            raise ArithmeticError('Hull minimization failed')
        mixture = {str(ids.iloc[i]): float(w) for i,w in enumerate(fit.x) if w>1e-9}
        rows.append((fit.fun,max(0.,energy-fit.fun),json.dumps(mixture)))
    result = table.copy()
    result[['hull_eV_atom','above_hull_eV_atom','mixture']] = pd.DataFrame(
        rows,index=table.index)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--references',type=Path)
    args = parser.parse_args()
    if args.references:
        convert(args.input,args.output,json.loads(args.references.read_text()))
    else:
        hull(pd.read_csv(args.input,dtype={'structure_id':str})).to_csv(args.output,index=False,mode='x')
