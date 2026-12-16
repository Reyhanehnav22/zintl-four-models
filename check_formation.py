"""Reproduce the Ca-Ge check using JARVIS DFT-3D, Figshare file 38521619."""
import json
from pathlib import Path
import sys
import zipfile

from ase.io import read, write
import numpy as np
import pandas as pd
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

from formation import convert, hull, reference_id
from partitions import check_references


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Expected rejection')


def check(archive, fixture, out):
    out.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        records = {r['jid']:r for r in json.load(z.open('jdft_3d-12-12-2022.json'))
                   if r['func']=='OptB88vdW' and set(r['atoms']['elements']) <= {'Ca','Ge'}}
    sources = {'Ca':'JVASP-14729','Ge':'JVASP-14658'}
    ref = dict(protocol='OptB88vdW', source=str(sources),
               mu_eV_atom={s:records[j]['optb88vdw_total_energy'] for s,j in sources.items()})
    (out/'ref.json').write_text(json.dumps(ref))
    atoms = read(fixture,':')
    for a in atoms:
        row = records[a.info['structure_id']]
        assert a.get_chemical_symbols()==row['atoms']['elements']
        a.info.update(REF_energy=row['optb88vdw_total_energy']*len(a),dft_protocol=row['func'])
    write(out/'total.xyz',atoms)
    convert(out/'total.xyz',out/'formation.xyz',ref)
    converted = read(out/'formation.xyz',':')
    rejects(lambda:convert(out/'formation.xyz',out/'double.xyz',ref))
    rejects(lambda:convert(out/'total.xyz',out/'wrong.xyz',dict(ref,protocol='mismatch')))
    rejects(lambda:convert(out/'total.xyz',out/'missing.xyz',dict(ref,mu_eV_atom={'Ge':ref['mu_eV_atom']['Ge']})))
    rejects(lambda:check_references(atoms+converted))
    rows = [(jid,s,records[jid]['formation_energy_peratom']) for s,jid in sources.items()]
    errors=[]
    for a in converted:
        jid=a.info['structure_id']
        value=a.info['REF_energy']/len(a)
        errors.append(abs(value-records[jid]['formation_energy_peratom']))
        rows.append((jid,a.get_chemical_formula(),value))
    print('Ca-Ge frames',len(errors),'max absolute discrepancy eV/atom',max(errors))
    assert len(errors)==16 and max(errors)<2e-5
    table=pd.DataFrame(rows,columns=['structure_id','formula','formation_eV_atom'])
    table['reference_id']=reference_id(ref)
    result=hull(table)
    rejects(lambda:hull(table.iloc[1:]))
    entries=[PDEntry(Composition(f),v*Composition(f).num_atoms) for _,f,v in rows]
    pd_ref=PhaseDiagram(entries)
    check_values=[pd_ref.get_e_above_hull(e) for e in entries]
    np.testing.assert_allclose(result.above_hull_eV_atom,check_values,atol=1e-8)
    result.to_csv(out/'hull.csv',index=False)
    print('PASS 18 phase energies vs pymatgen, missing endpoint, double conversion, protocol, reference coverage and mixed labels')


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
