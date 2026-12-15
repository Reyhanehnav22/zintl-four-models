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
        if len(diff)!=1:
            continue
        sub, count = next(iter(diff.items()))
        if sub not in row['allowed'] or not 0<count<len(sites):
            continue
        base[host] -= count
        base[sub] += count
        if base == target:
            result.append(dict(name=row['name'],file=str(path.resolve()),mobile=sites,
                               count=count,substitute=sub))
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
    out.mkdir(parents=True)
    (out/'settings.json').write_text(json.dumps(cfg,indent=2))
    if 'sealed' in cfg:
        if 'input' in cfg or 'calibration' in cfg or 'group_key' in cfg:
            raise ValueError('Sealed partitions already define data, groups and calibration')
        data=root/cfg['sealed']
    else:
        data=out/'data'
        command=[sys.executable,'-B',str(Path(__file__).with_name('prepare.py')),
                 str(root/cfg['input']),'--out',str(data),'--new-campaign','--seed',str(cfg['split_seed'])]
        if cfg.get('group_key'):
            command+=['--group-key',cfg['group_key']]
        if cfg.get('calibration'):
            command+=['--calibration',str(root/cfg['calibration'])]
        subprocess.run(command,check=True)
    run(data,out/'models',cfg['epochs'],cfg['seeds'],False,True,chemical=True)
    if 'library' in cfg:
        specs=select(cfg['formula'],root/cfg['library'],cfg['cell_size'])
        compare(data,out/'models',specs,cfg['temperatures_K'],out/'screen')
    else:
        print('Training only. No parent library supplied.')
if __name__=='__main__':
    main()
