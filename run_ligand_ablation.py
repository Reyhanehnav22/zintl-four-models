"""Fit paired motif GNNs to test the contribution of shared-ligand features."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from motif_ensemble import fingerprint


def labels(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            (row["structure_id"], row["energyperatom"])
            for row in csv.DictReader(handle)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Frozen prepared split directory")
    parser.add_argument("--out", type=Path, required=True, help="New experiment directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds.")
    if any(not 0 <= seed < 2**64 for seed in args.seeds):
        parser.error("Seeds must be unsigned 64-bit integers.")

    data_hash = fingerprint(args.data)
    args.out.mkdir(parents=True, exist_ok=False)
    trainer = Path(__file__).with_name("train.py")
    options = [
        "--model", "motif", "--data", str(args.data), "--device", args.device,
        "--epochs", str(args.epochs), "--batch", str(args.batch), "--width", str(args.width),
        "--depth", str(args.depth), "--cutoff", str(args.cutoff), "--threads", str(args.threads),
    ]
    summary = []
    for seed in args.seeds:
        run = {}
        for name, mode in (("with_sharing", ()), ("without_sharing", ("--no-ligand-sharing",))):
            if fingerprint(args.data) != data_hash:
                raise RuntimeError("The prepared split changed during the paired experiment.")
            output = args.out / f"seed_{seed}" / name
            subprocess.run(
                [sys.executable, str(trainer), *options, "--seed", str(seed),
                 "--out", str(output), *mode],
                check=True,
            )
            run[name] = (
                json.loads((output / "metrics.json").read_text()),
                labels(output / "predictions.csv"),
            )
        full, target_a = run["with_sharing"]
        ablated, target_b = run["without_sharing"]
        if not target_a or target_a != target_b:
            raise RuntimeError(f"The two held-out prediction sets differ for seed {seed}.")
        for metric in ("MAE", "RMSE", "top1_accuracy", "recall_at_10"):
            a, b = full[metric], ablated[metric]
            summary.append({
                "seed": seed, "metric": metric, "with_sharing": a, "without_sharing": b,
                "with_minus_without": a - b if a is not None and b is not None else None,
            })
    if fingerprint(args.data) != data_hash:
        raise RuntimeError("The prepared split changed during the paired experiment.")
    report = args.out / "paired_comparison.csv"
    with report.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.out / "experiment.json").write_text(json.dumps({
        "split_sha256": data_hash, "seeds": args.seeds, "training_options": options,
    }, indent=2) + "\n")
    print(f"Paired results: {report}")


if __name__ == "__main__":
    main()
