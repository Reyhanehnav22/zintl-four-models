from pathlib import Path
import sys
import torch
import numpy as np
import pandas as pd
from ase.build import bulk
from ase.io import write
from prototype_screen import compare

torch.set_num_threads(1)
root, work = map(Path,sys.argv[1:])
work.mkdir(parents=True)
specs=[]
for lattice,a,repeat in [('fcc',4.09,(2,1,1)),('bcc',4.09/2**(1/3),(2,2,1))]:
    path=work/(lattice+'.xyz')
    write(path,bulk('Ag',lattice,a=a,cubic=True).repeat(repeat))
    specs.append(dict(name=lattice,file=str(path),mobile=list(range(8)),substitute='Pd',count=4))
def run(pair,folder):
    return compare(root/'ag/data',root/'bench',pair,[100,300,600,1000],work/folder)
for key,change,reason in [('duplicate',dict(file=specs[0]['file']),'overlapping'),
                          ('different',dict(count=3),'composition')]:
    try:
        run([specs[0],dict(specs[1],**change)],key)
    except ValueError as exc:
        assert reason in str(exc), exc
        print('PASS',key)
    else:
        raise AssertionError(key)
w=run(specs,'comparison')
np.testing.assert_allclose(w.sum(1),1)
rows=pd.read_csv(work/'comparison/conditional.csv')
for i in range(8):
    np.testing.assert_allclose(rows[f'p_{i}_Ag']+rows[f'p_{i}_Pd'],1)
assert len(rows)==8
print('PASS probability conservation, site complements, independent free-energy calculation')
print(w)
