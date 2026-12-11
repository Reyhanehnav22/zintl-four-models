"""Predict per-atom energies and summarize per-family, per-composition configurations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ase.io import read

from prepare import metadata_id, validate_crystal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structures", help="Ordered, fully periodic extxyz file")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--mace", action="store_true", help="Use an official MACE .model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="screen.csv")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; choose --device cpu explicitly.")
    frames = read(args.structures, index=":", format="extxyz")
    if not frames:
        raise ValueError("The input contains no structures.")

    motif_names = ()
    if args.mace:
        from mace.calculators import MACECalculator

        calculator = MACECalculator(model_paths=[str(args.checkpoint)], device=str(device))
        elements = set(calculator.z_table.zs)

        def predict(atoms):
            atoms.calc = calculator
            return atoms.get_potential_energy() / len(atoms), ()
    else:
        from models import load_model_state, make_model
        from train import collate, graph

        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        cutoff, mean, scale = (checkpoint[key] for key in ("cutoff", "mu", "sd"))
        if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid target normalization in the checkpoint.")
        model = make_model(
            checkpoint["kind"], checkpoint["width"], checkpoint["depth"], cutoff,
            ligand_sharing=checkpoint.get("ligand_sharing", True),
        ).to(device)
        load_model_state(model, checkpoint["state"])
        model.eval()
        if checkpoint["kind"] == "motif":
            from motif_model import MOTIFS

            motif_names = MOTIFS
        elements = set(checkpoint["elements"]) if "elements" in checkpoint else None

        @torch.no_grad()
        def predict(atoms):
            batch = collate([graph(atoms, cutoff)], device)
            if motif_names:
                normalized, frequency, cooccurrence, sharing = model.evaluate_graph(*batch)
                descriptors = torch.cat((frequency.flatten(), cooccurrence.flatten(), sharing.flatten()))
                return normalized.item() * scale + mean, descriptors.tolist()
            return model(*batch).item() * scale + mean, ()

    rows = []
    seen = set()
    for atoms in frames:
        identifier = metadata_id(atoms, "structure_id")
        if identifier in seen:
            raise ValueError(f"Duplicate structure_id {identifier!r}.")
        seen.add(identifier)
        validate_crystal(atoms, identifier)
        if elements is not None:
            unseen = set(atoms.numbers) - elements
            if unseen:
                raise ValueError(f"{identifier}: elements absent from model training: {sorted(unseen)}.")
        formula = atoms.get_chemical_formula(mode="hill", empirical=True)
        parent = metadata_id(atoms, "parent_id") if "parent_id" in atoms.info else formula
        energy, motif_descriptors = predict(atoms)
        if not np.isfinite(energy):
            raise ValueError(f"{identifier}: model returned a nonfinite prediction.")
        rows.append((identifier, parent, formula, energy, len(atoms), *motif_descriptors))

    columns = ["structure_id", "parent", "composition", "predicted_eV_atom", "atom_count"]
    columns.extend(f"motif_{name}" for name in motif_names)
    columns.extend(f"cooccurrence_{left}__{right}" for left in motif_names for right in motif_names)
    columns.extend(f"sharing_{left}__{right}" for left in motif_names for right in motif_names)
    data = pd.DataFrame(rows, columns=columns)
    data.sort_values(["parent", "composition", "predicted_eV_atom"], kind="stable").to_csv(args.out, index=False)
    groups = data.groupby(["parent", "composition"])["predicted_eV_atom"]
    groups.agg(["count", "mean", "std", "min", "max"]).to_csv(args.out + ".ensemble.csv")
    print("Wrote predictions and descriptive statistics across configurations.")


if __name__ == "__main__":
    main()
