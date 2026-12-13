"""Independent, composition-only transfer benchmark on the icet Ag–Pd tutorial."""
import sys
import subprocess
from pathlib import Path
from ase.db import connect
from ase.io import write
from partitions import digest

URL = ('https://gitlab.com/api/v4/projects/materials-modeling%2Ficet/repository/'
       'files/examples%2Ftutorial%2Freference_data.db/raw?ref=master')
SHA = '70b58e0cede2bec324dcf2fb62b0243d5630ce7a1aff235fc91206513546e0f1'


def prepare(db, out):
    if digest(db) != SHA:
        raise ValueError("Unexpected icet reference database revision")
    out.mkdir(parents=True)
    fit, cal = [], []
    for row in connect(str(db)).select():
        atoms = row.toatoms()
        atoms.info = dict(structure_id=f"icet-{row.id}", REF_energy=float(row.mixing_energy)*len(atoms))
        formula = atoms.get_chemical_formula(empirical=True)
        (cal if formula in {'AgPd3','Ag3Pd','Ag2Pd5','Ag5Pd2'} else fit).append(atoms)
    write(out/'fit.xyz', fit)
    write(out/'cal.xyz', cal)
    subprocess.run([sys.executable, str(Path(__file__).with_name('prepare.py')), str(out/'fit.xyz'),
                    '--new-campaign', '--calibration', str(out/'cal.xyz'), '--out', str(out/'data')], check=True)


if __name__ == '__main__':
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
