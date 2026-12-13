"""Validate labeled periodic extxyz data and write shared train/validation/test splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read, write
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.model_selection import GroupShuffleSplit


def metadata_id(atoms, key):
    """Return a nonempty scalar identifier read from ASE metadata."""
    value = atoms.info.get(key)
    if value is None or not np.isscalar(value) or (
        isinstance(value, (float, np.floating)) and not np.isfinite(value)
    ):
        raise ValueError(f"Expected a nonempty scalar {key!r} in structure metadata.")
    identifier = str(value)
    if not identifier.strip():
        raise ValueError(f"Expected a nonempty scalar {key!r} in structure metadata.")
    return identifier


def extxyz_string(value):
    """Encode an ID so ASE will round-trip it as text, even if it looks numeric."""
    return "_JSON " + json.dumps(value).replace("\\", "\\\\")


def validate_crystal(atoms, identifier):
    if not len(atoms) or not atoms.pbc.all():
        raise ValueError(f"{identifier}: expected a nonempty fully periodic crystal.")
    if not np.isfinite(atoms.cell.array).all():
        raise ValueError(f"{identifier}: expected a finite nondegenerate lattice.")
    volume = atoms.cell.volume
    if not np.isfinite(volume) or volume <= 1e-8:
        raise ValueError(f"{identifier}: expected a finite nondegenerate lattice.")
    if not np.isfinite(atoms.positions).all() or not np.all((atoms.numbers >= 1) & (atoms.numbers <= 118)):
        raise ValueError(f"{identifier}: invalid atomic positions or elements.")


def total_energy(atoms, key, per_atom, identifier):
    value = atoms.info.get(key)
    if value is None and atoms.calc is not None:
        # ASE relocates standard extxyz properties such as `energy` into results.
        value = atoms.calc.results.get(key)
    if value is None or np.ndim(value) != 0 or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{identifier}: missing or nonscalar energy {key!r}.")
    try:
        energy = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{identifier}: invalid energy {key!r}.") from exc
    if per_atom:
        energy *= len(atoms)
    if not np.isfinite(energy):
        raise ValueError(f"{identifier}: expected a finite total energy in eV.")
    return energy


def connected_groups(formulas, families):
    """Merge any formula and family that share a structure, transitively."""
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for formula, family in zip(formulas, families):
        parent[find(("formula", formula))] = find(("family", family))
    return np.array([find(("formula", formula))[1] for formula in formulas])


def grouped_split(frames, groups, seed):
    if len(np.unique(groups)) < 5:
        raise ValueError(
            "Automatic split requires at least five independent formula/family components. "
            "Provide a scientifically justified partition if there are fewer."
        )
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    pool, test = next(splitter.split(groups, groups=groups))
    train_in_pool, validation_in_pool = next(splitter.split(pool, groups=groups[pool]))
    train, validation = pool[train_in_pool], pool[validation_in_pool]
    elements = sorted({int(z) for atoms in frames for z in atoms.numbers})
    training_elements = {int(z) for i in train for z in frames[i].numbers}
    if training_elements == set(elements):
        return train, validation, test

    # Preserve the split sizes in components. Binary h_g marks a held-out component.
    # For each element, reserve at least one of its components for training.
    unique_groups, group_index = np.unique(groups, return_inverse=True)
    element_index = {z: i for i, z in enumerate(elements)}
    incidence = np.zeros((len(elements), len(unique_groups)))
    for component, atoms in zip(group_index, frames):
        for z in np.unique(atoms.numbers):
            incidence[element_index[z], component] = 1
    n_validation = len(np.unique(group_index[validation]))
    n_held_out = n_validation + len(np.unique(group_index[test]))
    n_groups = len(unique_groups)
    rng = np.random.default_rng(seed)
    solution = milp(
        c=rng.random(n_groups),
        integrality=np.ones(n_groups),
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(np.ones((1, n_groups)), n_held_out, n_held_out),
            LinearConstraint(incidence, 0, incidence.sum(axis=1) - 1),
        ],
    )
    if solution.status == 2:
        raise ValueError(
            "No disjoint split at the requested component proportions puts all elements "
            "in training. Supply a scientifically justified partition or more data."
        )
    if not solution.success:
        raise RuntimeError(f"Could not solve the split constraints: {solution.message}")
    held_out = rng.permutation(np.flatnonzero(solution.x > 0.5))
    train = np.flatnonzero(~np.isin(group_index, held_out))
    validation = np.flatnonzero(np.isin(group_index, held_out[:n_validation]))
    test = np.flatnonzero(np.isin(group_index, held_out[n_validation:]))
    return train, validation, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Ordered, fully periodic labeled extxyz file")
    parser.add_argument("--out", default="data")
    parser.add_argument("--energy-key", default="REF_energy")
    parser.add_argument("--per-atom", action="store_true", help="Input energies are eV/atom")
    parser.add_argument("--group-key", help="Optional metadata field for related structure families")
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--new-campaign", action="store_true")
    mode.add_argument("--previous", type=Path, help="Previous sealed data directory. Input is additions only.")
    parser.add_argument("--calibration", type=Path, help="Reserve external calibration at campaign creation")
    args = parser.parse_args()
    if args.previous and args.calibration:
        parser.error("Calibration is frozen by the initial campaign.")
    if args.group_key is not None and (not args.group_key.strip() or args.group_key in
            {"structure_id", "REF_energy", "config_type", "config_weight", "config_energy_weight"}):
        parser.error("Choose a stable family metadata field.")

    frames = read(args.input, index=":", format="extxyz")
    if not frames:
        raise ValueError("The input contains no structures.")
    from partitions import eligible, extend, freeze
    if args.previous:
        manifest = eligible(args.previous, frames, args.group_key)
    rows = []
    seen = set()
    for atoms in frames:
        identifier = metadata_id(atoms, "structure_id")
        if identifier in seen:
            raise ValueError(f"Duplicate structure_id {identifier!r}.")
        seen.add(identifier)
        validate_crystal(atoms, identifier)
        energy = total_energy(atoms, args.energy_key, args.per_atom, identifier)
        formula = atoms.get_chemical_formula(mode="hill", empirical=True)
        family = metadata_id(atoms, args.group_key) if args.group_key else formula
        # Keep the canonical target in info, without serializing attached calculator results.
        atoms.info["REF_energy"] = energy
        atoms.info["structure_id"] = extxyz_string(identifier)
        # Official MACE recognizes these fields as a change to the objective
        # or an isolated-atom reference. The shared crystal fit uses unit weights.
        for key in ("config_type", "config_weight", "config_energy_weight"):
            atoms.info.pop(key, None)
        atoms.calc = None
        rows.append((identifier, formula, family, energy / len(atoms)))

    data = pd.DataFrame(rows, columns=["structure_id", "composition", "group", "energyperatom"])
    if args.previous:
        extend(args.previous, Path(args.out), frames, data, manifest)
        return
    groups = connected_groups(data.composition, data.group)
    split_indices = grouped_split(frames, groups, args.seed)
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    for split, indices in zip(("train", "validation", "test"), split_indices):
        data.loc[indices, "split"] = split
        write(root / f"{split}.xyz", [frames[i] for i in indices], format="extxyz", write_results=False)
    data.to_csv(root / "split.csv", index=False)
    freeze(root, data, args.group_key, args.seed, args.calibration)
    print(data.groupby("split").size().to_string())


if __name__ == "__main__":
    main()
