"""Unlabeled geometry-only stress test. Second lattice is out of domain."""
from pathlib import Path
import json
import sys
from ase.build import bulk
from ase.io import write
root=Path(sys.argv[1])
root.mkdir(parents=True)
for name,a in [('fcc',bulk('Ag','fcc',a=4.09,cubic=True).repeat((2,1,1))),
               ('hcp',bulk('Ag','hcp',a=4.09/2**.5).repeat((2,2,1)))]:
    write(root/f'{name}.xyz',a)
(root/'spec.json').write_text(json.dumps(dict(substitute='Pd',count=5,
    parents=[dict(file=f'{name}.xyz',mobile=list(range(8))) for name in ('fcc','hcp')])))
