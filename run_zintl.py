"""One-command conditional, validation-only Task 3/4 workflow."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from collections import Counter
from ase.io import read
from ase.formula import Formula
from task3 import run
from prototype_screen import compare


def select(formula, library, size):
    counts = Formula(formula).count()
    total = sum(counts.values())
    if not total or size <= 0 or any(v*size % total for v in counts.values()):
        raise ValueError('Formula cannot be represented at this cell size')
    target = Counter({s:v*size//total for s,v in counts.items()})
    result = []
    for row in json.loads(library.read_text()):
        path = library.parent / row['file']
        a = read(path)
        if len(a) != size:
            continue
        sites = row['mobile']
        if not sites or len(set(sites)) != len(sites) or any(type(i)!=int or not 0<=i<size for i in sites):
            raise ValueError('Invalid mobile indices')
        host = a[sites[0]].symbol
        if any(a[i].symbol != host for i in sites):
            raise ValueError('Expected a homogeneous mobile sublattice')
        base = Counter(a.get_chemical_symbols())
        diff = target-base
        if not diff or not set(diff).issubset(row['allowed']) or sum(diff.values())>=len(sites):
            continue
        base[host] -= sum(diff.values())
        base.update(diff)
        if base == target:
            species = sorted(diff)
            counts = [diff[s] for s in species]
            result.append(dict(name=row['name'],file=str(path.resolve()),mobile=sites,
                               count=counts[0] if len(counts)==1 else counts,
                               substitute=species[0] if len(species)==1 else species))
    if len(result)<2:
        raise ValueError('Need at least two compatible templates. No prototypes invented.')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    cfg=json.loads(args.config.read_text())
    root=args.config.resolve().parent
    out=args.out.resolve()
    specs = None
    if 'library' in cfg:
        specs = select(cfg['formula'],root/cfg['library'],cfg['cell_size'])
        from math import isfinite
        grid = cfg['temperatures_K']
        if not grid or not all(isfinite(x) and x>0 for x in grid) or grid!=sorted(set(grid)):
            raise ValueError('Use positive, strictly increasing temperatures in kelvin')
    out.mkdir(parents=True)
    (out/'settings.json').write_text(json.dumps(cfg,indent=2))
    if 'sealed' in cfg:
        if any(k in cfg for k in ('input','calibration','group_key','references')):
            raise ValueError('Sealed partitions already define data, groups and calibration')
        data=root/cfg['sealed']
    else:
        data=out/'data'
        source = root/cfg['input']
        cal = root/cfg['calibration'] if cfg.get('calibration') else None
        if 'references' in cfg:
            from formation import convert
            ref = json.loads((root/cfg['references']).read_text())
            (out/'references.json').write_text(json.dumps(ref, indent=2))
            convert(source, out/'formation.xyz', ref)
            source = out/'formation.xyz'
            if cal:
                convert(cal, out/'formation_cal.xyz', ref)
                cal = out/'formation_cal.xyz'
        command=[sys.executable,'-B',str(Path(__file__).with_name('prepare.py')),
                 str(source),'--out',str(data),'--new-campaign','--seed',str(cfg['split_seed'])]
        if cfg.get('group_key'):
            command+=['--group-key',cfg['group_key']]
        if cal:
            command+=['--calibration',str(cal)]
        subprocess.run(command,check=True)
    run(data,out/'models',cfg['epochs'],cfg['seeds'],False,True,chemical=True)
    if specs is not None:
        compare(data,out/'models',specs,cfg['temperatures_K'],out/'screen')
    else:
        print('Training only. No parent library supplied.')
if __name__=='__main__':
    main()
