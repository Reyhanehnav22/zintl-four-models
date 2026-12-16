"""Geometry and symmetry tests without energy labels."""
from itertools import permutations
from pathlib import Path
import tempfile
import json
import numpy as np
from ase.io import read
from run_zintl import select
from orbit_thermo import orbits

def check():
    library = Path(__file__).parent/'example/library.json'
    specs = json.loads(library.read_text())
    for spec in specs:
        spec['file'] = str((library.parent/spec['file']).resolve())
        spec['allowed'] = ['Pd','Au']
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'parents.json'
        path.write_text(json.dumps(specs))
        chosen = select('Ag4AuPd3',path,8)
        assert len(chosen)==2
        for spec in chosen:
            assert spec['substitute']==['Au','Pd'] and spec['count']==[1,3]
            a = read(spec['file'])
            groups=orbits(a,spec['mobile'],spec['count'])
            unique=set()
            for group in groups:
                for gold,palladium in group:
                    assert not set(gold).intersection(palladium)
                    unique.add(tuple('A' if i in gold else 'P' if i in palladium else 'H'
                                     for i in range(8)))
            assert unique==set(permutations('HHHHAPPP'))
            assert sum(map(len,groups))==280
            print('PASS',spec['name'],len(groups),'orbits, 280 ternary decorations')
            try:
                orbits(a,spec['mobile'],spec['count'],limit=279)
            except ValueError:
                pass
            else:
                raise AssertionError('state cap ignored')
    print('PASS exact enumeration cap')

if __name__=='__main__':
    check()
