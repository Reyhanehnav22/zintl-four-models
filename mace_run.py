"""Train official MACE and score held-out energies in eV per atom."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from train import load, metrics


def training_neighborhood(rows, frames, cutoff):
    """Use the same periodic graph builder as the official fit."""
    from mace.data.neighborhood import get_neighborhood

    train_edges = train_atoms = 0
    for row in rows.itertuples(index=False):
        atoms = frames[row.structure_id]
        if row.split != "test" and (
            atoms.info.get("config_weight", 1) != 1
            or atoms.info.get("config_energy_weight", 1) != 1
            or (len(atoms) == 1 and atoms.info.get("config_type") == "IsolatedAtom")
        ):
            raise ValueError(
                f"Unexpected MACE weighting or isolated-atom metadata in {row.structure_id!r}. "
                "Use prepare.py to write the common energy-only partitions."
            )
        edge_index, shifts, _, _ = get_neighborhood(
            atoms.positions, cutoff, tuple(atoms.pbc), np.array(atoms.cell)
        )
        sender, receiver = edge_index
        vectors = atoms.positions[receiver] - atoms.positions[sender] + shifts
        if np.any(np.linalg.norm(vectors, axis=1) < 1e-7):
            raise ValueError(f"Overlapping periodic atoms in {row.structure_id!r}")
        if row.split == "train":
            train_edges += len(sender)
            train_atoms += len(atoms)
    if train_edges == 0:
        raise ValueError("Training structures have no periodic neighbors within the cutoff")
    return train_edges / train_atoms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.threads < 1:
        parser.error("epochs, batch and threads must be positive")
    if not math.isfinite(args.cutoff) or args.cutoff <= 0:
        parser.error("cutoff must be positive and finite")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be an integer from 0 through 2**32 - 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu for CPU training")

    from mace.calculators import MACECalculator

    root, out = args.data.resolve(), args.out.resolve()
    rows, frames, _ = load(root, args.cutoff, make_graph=False)
    # MACE shuffles training records each epoch and drops an incomplete batch.
    batch = min(args.batch, int((rows.split == "train").sum()))
    # The checkpoint score sums validation batch means. Equal-size batches
    # make its minimizer identical to the per-structure validation MSE.
    n_validation = int((rows.split == "validation").sum())
    valid_batch = next(
        size for size in range(min(args.batch, n_validation), 0, -1) if n_validation % size == 0
    )
    avg_neighbors = training_neighborhood(rows, frames, args.cutoff)

    # MACE 0.3.13's weighted loss evaluates the force term even at zero
    # force weight. It needs computed derivatives and masks absent references.
    # Empty nonenergy keys prevent reading any unrelated reference properties.
    command = [
        sys.executable,
        "-m",
        "mace.cli.run_train",
        "--name=zintl_mace",
        f"--train_file={root / 'train.xyz'}",
        f"--valid_file={root / 'validation.xyz'}",
        "--energy_key=REF_energy",
        "--forces_key=",
        "--virials_key=",
        "--stress_key=",
        "--dipole_key=",
        "--charges_key=",
        "--E0s=average",
        "--model=MACE",
        "--hidden_irreps=32x0e + 32x1o",
        "--max_ell=2",
        "--correlation=3",
        "--num_interactions=2",
        f"--r_max={args.cutoff}",
        "--compute_avg_num_neighbors=False",
        f"--avg_num_neighbors={avg_neighbors}",
        f"--batch_size={batch}",
        f"--valid_batch_size={valid_batch}",
        f"--max_num_epochs={args.epochs}",
        "--forces_weight=0",
        "--energy_weight=1",
        "--loss=weighted",
        "--compute_forces=True",
        "--keep_isolated_atoms=True",
        "--scaling=no_scaling",
        "--mean=0",
        "--plot=False",
        f"--device={args.device}",
        f"--seed={args.seed}",
        "--default_dtype=float32",
    ]
    out.mkdir(parents=True, exist_ok=False)
    (out / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    log_path = out / "execution.log"
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
    with log_path.open("w", encoding="utf-8") as log:
        log.write("Energy-only fit. Upstream force columns use masked placeholders.\n")
        log.flush()
        result = subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f"MACE exited with status {result.returncode}. See {log_path}")

    model_path = out / "zintl_mace.model"
    if not model_path.is_file():
        raise FileNotFoundError(f"MACE did not export {model_path}. See {log_path}")
    torch.set_num_threads(args.threads)
    calculator = MACECalculator(
        model_paths=str(model_path), device=args.device, default_dtype="float32"
    )
    test = rows[rows.split == "test"]
    predictions = []
    for structure_id in test.structure_id:
        atoms = frames[structure_id].copy()
        atoms.calc = calculator
        predictions.append(atoms.get_potential_energy() / len(atoms))
    scores = metrics(test, predictions)
    test.assign(prediction=predictions).to_csv(out / "predictions.csv", index=False)
    report = json.dumps(scores, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
