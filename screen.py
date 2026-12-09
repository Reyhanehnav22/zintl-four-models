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

    if args.mace:
        from mace.calculators import MACECalculator

        calculator = MACECalculator(model_paths=[str(args.checkpoint)], device=str(device))
        elements = set(calculator.z_table.zs)

        def predict(atoms):
            atoms.calc = calculator
            return atoms.get_potential_energy() / len(atoms)
    else:
        from models import GNN
        from train import collate, graph

        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        cutoff, mean, scale = (checkpoint[key] for key in ("cutoff", "mu", "sd"))
        if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid target normalization in the checkpoint.")
        model = GNN(checkpoint["kind"], checkpoint["width"], checkpoint["depth"], cutoff).to(device)
        model.load_state_dict(checkpoint["state"])
        model.eval()
        elements = set(checkpoint["elements"]) if "elements" in checkpoint else None

        @torch.no_grad()
        def predict(atoms):
            normalized = model(*collate([graph(atoms, cutoff)], device))
            return normalized.item() * scale + mean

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
        energy = predict(atoms)
        if not np.isfinite(energy):
            raise ValueError(f"{identifier}: model returned a nonfinite prediction.")
        rows.append((identifier, parent, formula, energy))

    data = pd.DataFrame(rows, columns=["structure_id", "parent", "composition", "predicted_eV_atom"])
    data.sort_values(["parent", "composition", "predicted_eV_atom"], kind="stable").to_csv(args.out, index=False)
    groups = data.groupby(["parent", "composition"])["predicted_eV_atom"]
    groups.agg(["count", "mean", "std", "min", "max"]).to_csv(args.out + ".ensemble.csv")
    print("Wrote predictions and descriptive statistics across configurations.")


if __name__ == "__main__":
    main()
