"""Prepare real labeled crystals and fit the motif GNN and four baselines on a shared split."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Labeled periodic extended XYZ")
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    parser.add_argument("--energy-key", default="REF_energy")
    parser.add_argument("--per-atom", action="store_true")
    parser.add_argument("--group-key")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cutoff", type=float, default=5.0)
    args = parser.parse_args()
    if not args.dataset.is_file():
        parser.error(f"Missing input dataset: {args.dataset}")
    if min(args.epochs, args.batch, args.threads) < 1:
        parser.error("epochs, batch and threads must be positive")

    scripts = Path(__file__).resolve().parent
    output = args.out.resolve()
    data_dir = output / "data"
    if output.exists():
        raise FileExistsError(f"Use a new run directory: {output}")

    def execute(script, *options):
        subprocess.run([sys.executable, str(scripts / script), *map(str, options)], check=True)

    prepare = [
        args.dataset.resolve(), "--out", data_dir, "--energy-key", args.energy_key,
        "--seed", args.seed,
    ]
    if args.per_atom:
        prepare.append("--per-atom")
    if args.group_key is not None:
        prepare.extend(("--group-key", args.group_key))
    execute("prepare.py", *prepare)

    options = [
        "--data", data_dir, "--seed", args.seed, "--device", args.device,
        "--epochs", args.epochs, "--batch", args.batch, "--threads", args.threads,
        "--cutoff", args.cutoff,
    ]
    results = {}
    for model in ("mpnn", "weighted", "equivariant", "mace", "motif"):
        model_dir = output / model
        if model == "mace":
            execute("mace_run.py", *options, "--out", model_dir)
        else:
            execute("train.py", *options, "--model", model, "--out", model_dir)
        results[model] = json.loads((model_dir / "metrics.json").read_text())
    (output / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Completed the four baseline fits and motif GNN fit. Results: {output / 'comparison.json'}")


if __name__ == "__main__":
    main()
