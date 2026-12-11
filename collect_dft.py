"""Pair candidate structure IDs with converged VASP relaxations and total energies."""

import argparse
import csv
from math import isfinite
from pathlib import Path

from ase.io import read, write
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.outputs import Vasprun

from prepare import extxyz_string, metadata_id, validate_crystal


def collect(candidates_path, manifest_path):
    candidates = {}
    for atoms in read(candidates_path, index=":", format="extxyz"):
        identifier = metadata_id(atoms, "structure_id")
        if identifier in candidates:
            raise ValueError(f"Duplicate candidate ID {identifier!r}")
        validate_crystal(atoms, identifier)
        candidates[identifier] = atoms

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"structure_id", "vasprun"} <= set(reader.fieldnames or ()):
            raise ValueError("The manifest requires structure_id and vasprun columns.")
        rows = list(reader)
    identifiers = [row["structure_id"] for row in rows]
    if not candidates or len(identifiers) != len(set(identifiers)) or set(identifiers) != candidates.keys():
        raise ValueError("Provide exactly one VASP output for every candidate structure ID.")

    matcher = StructureMatcher(
        ltol=1e-4, stol=1e-3, angle_tol=0.1, primitive_cell=False, scale=False
    )
    frames = []
    used_paths = set()
    for row in rows:
        identifier = row["structure_id"]
        path = (manifest_path.parent / row["vasprun"]).resolve(strict=True)
        if path in used_paths:
            raise ValueError(f"VASP output reused for multiple candidates: {path}")
        used_paths.add(path)
        run = Vasprun(
            path, parse_dos=False, parse_eigen=False, parse_projected_eigen=False,
            parse_potcar_file=False,
        )
        if run.parameters.get("NSW", 0) <= 0 or run.parameters.get("IBRION") not in {1, 2, 3}:
            raise ValueError(f"{identifier!r} is missing an ionic relaxation: {path}")
        if not run.converged:
            raise ValueError(f"Electronic or ionic relaxation failed to converge: {path}")
        candidate = candidates[identifier]
        if not matcher.fit(AseAtomsAdaptor.get_structure(candidate), run.initial_structure):
            raise ValueError(f"VASP starting geometry does not match candidate {identifier!r}")
        energy = float(run.final_energy)
        if not isfinite(energy):
            raise ValueError(f"Nonfinite final energy in {path}")
        atoms = AseAtomsAdaptor.get_atoms(run.final_structure)
        validate_crystal(atoms, identifier)
        parent = metadata_id(candidate, "parent_id") if "parent_id" in candidate.info else identifier
        atoms.info = {
            "structure_id": extxyz_string(identifier),
            "parent_id": extxyz_string(parent),
            "REF_energy": energy,
        }
        frames.append(atoms)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("manifest", type=Path, help="CSV with structure_id and vasprun paths")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frames = collect(args.candidates, args.manifest)
    with args.out.open("x", encoding="utf-8") as handle:
        write(handle, frames, format="extxyz", write_results=False)
    print(f"Recorded {len(frames)} relaxed candidates with total DFT energies.")


if __name__ == "__main__":
    main()
