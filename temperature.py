"""Boltzmann reweighting over a sampled fixed-composition configuration ensemble."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ase.units import kB
from scipy.special import logsumexp


def ensemble(rows, temperatures, energy_key, equal_degeneracy=False):
    required = {"structure_id", "parent", "composition", "atom_count", energy_key}
    if not required <= set(rows):
        raise ValueError(f"Missing columns: {sorted(required - set(rows))}")
    if len(rows) < 2 or rows.structure_id.isna().any() or rows.structure_id.duplicated().any():
        raise ValueError("Provide at least two configurations with unique structure IDs.")
    if rows[["parent", "composition"]].isna().any().any() or any(
        rows[key].nunique() != 1 for key in ("parent", "composition", "atom_count")
    ):
        raise ValueError("Use one parent, composition, and supercell atom count at a time.")
    atoms = float(rows.atom_count.iloc[0])
    if not np.isfinite(atoms) or atoms < 1 or not atoms.is_integer():
        raise ValueError("atom_count must be a positive integer.")
    energy = rows[energy_key].to_numpy(dtype=float) * atoms
    if not np.isfinite(energy).all():
        raise ValueError("All energies must be finite values in eV/atom.")
    if "degeneracy" in rows:
        degeneracy = rows.degeneracy.to_numpy(dtype=float)
        if not np.isfinite(degeneracy).all() or (degeneracy < 1).any() or (degeneracy % 1 != 0).any():
            raise ValueError("Each degeneracy must be a positive integer.")
    elif equal_degeneracy:
        degeneracy = np.ones(len(rows))
    else:
        raise ValueError("Supply a degeneracy column or explicitly choose --equal-degeneracy.")
    temperatures = np.asarray(temperatures, dtype=float)
    if not len(temperatures) or not np.isfinite(temperatures).all() or (temperatures <= 0).any():
        raise ValueError("Provide finite temperatures above zero kelvin.")
    if len(np.unique(temperatures)) != len(temperatures):
        raise ValueError("Temperatures must be unique.")

    motif_columns = [column for column in rows if column.startswith("motif_")]
    motifs = rows[motif_columns].to_numpy(dtype=float)
    if motif_columns and (
        not np.isfinite(motifs).all() or (motifs < 0).any()
        or not np.allclose(motifs.sum(axis=1), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("Motif fractions must be finite, nonnegative and sum to one per row.")
    pair_columns = [column for column in rows if column.startswith("cooccurrence_")]
    pairs = rows[pair_columns].to_numpy(dtype=float)
    if pair_columns and (
        not np.isfinite(pairs).all() or (pairs < 0).any()
        or (pairs.sum(axis=1) > 1 + 1e-5).any()
    ):
        raise ValueError("Motif pair frequencies must be finite and nonnegative, with total mass at most one.")
    sharing_columns = [column for column in rows if column.startswith("sharing_")]
    sharing = rows[sharing_columns].to_numpy(dtype=float)
    if sharing_columns and (not np.isfinite(sharing).all() or (sharing < 0).any()):
        raise ValueError("Shared-ligand counts must be finite and nonnegative.")
    delta = energy - energy.min()
    thermal_energy = kB * temperatures
    if (thermal_energy <= 0).any():
        raise ValueError("Temperature is below numerical precision.")
    log_weights = np.log(degeneracy)[None, :] - delta[None, :] / thermal_energy[:, None]
    log_partition = logsumexp(log_weights, axis=1)
    probabilities = np.exp(log_weights - log_partition[:, None])
    summary = pd.DataFrame({
        "temperature_K": temperatures,
        "free_energy_relative_to_reference_eV_atom": -thermal_energy * log_partition / atoms,
        "mean_energy_above_reference_eV_atom": probabilities @ delta / atoms,
        "reference_energy_eV_atom": energy.min() / atoms,
        "configurational_entropy_eV_atom_K": kB * (
            log_partition + (probabilities @ delta) / thermal_energy
        ) / atoms,
    })
    for name, result in zip(motif_columns, (probabilities @ motifs).T, strict=True):
        summary[name] = result
    for name, result in zip(pair_columns, (probabilities @ pairs).T, strict=True):
        summary[name] = result
    for name, result in zip(sharing_columns, (probabilities @ sharing).T, strict=True):
        summary[name] = result
    weights = pd.DataFrame({
        "temperature_K": np.repeat(temperatures, len(rows)),
        "structure_id": np.tile(rows.structure_id.to_numpy(), len(temperatures)),
        "probability": probabilities.ravel(),
    })
    return summary, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--temperature", type=float, nargs="+", required=True, help="Kelvin")
    parser.add_argument("--energy-key", default="predicted_eV_atom")
    parser.add_argument("--equal-degeneracy", action="store_true")
    parser.add_argument("--member-interval", type=float, help="Empirical interval across joint member predictions")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    rows = pd.read_csv(args.predictions, dtype={"structure_id": str, "parent": str, "composition": str})
    summary, weights = ensemble(rows, args.temperature, args.energy_key, args.equal_degeneracy)
    if args.member_interval is not None:
        coverage = args.member_interval
        members = [name for name in rows if name.startswith("member_") and name.endswith("_eV_atom")]
        if not 0 < coverage < 1 or len(members) < 2:
            parser.error("--member-interval requires a coverage between zero and one and two or more member columns")
        scenarios = np.stack([
            ensemble(rows, args.temperature, key, args.equal_degeneracy)[0].to_numpy(dtype=float)
            for key in members
        ])
        for i, name in enumerate(summary.columns):
            if name in {"temperature_K", "reference_energy_eV_atom"}:
                continue
            values = scenarios[:, :, i]
            if name in {"free_energy_relative_to_reference_eV_atom", "mean_energy_above_reference_eV_atom"}:
                reference_col = summary.columns.get_loc("reference_energy_eV_atom")
                values = values + scenarios[:, :, reference_col] - summary.reference_energy_eV_atom.to_numpy()
            low, high = np.quantile(values, [(1 - coverage) / 2, (1 + coverage) / 2], axis=0)
            summary[f"{name}_ensemble_lower"] = low
            summary[f"{name}_ensemble_upper"] = high
    args.out.mkdir(parents=True, exist_ok=False)
    summary.to_csv(args.out / "temperature_summary.csv", index=False)
    weights.to_csv(args.out / "configuration_probabilities.csv", index=False)


if __name__ == "__main__":
    main()
