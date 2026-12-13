"""Fit independent motif models, calibrate intervals, and queue candidates for DFT."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from ase.io import read
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, cKDTree
from scipy.stats import norm, rankdata
import torch

from models import load_model_state, make_model
from motif_model import MOTIFS
from partitions import MANIFEST, SEAL, digest, eligible, verify
from prepare import metadata_id, total_energy
from train import collate, graph, load


def fingerprint(data):
    digest = hashlib.sha256()
    for name in (MANIFEST, SEAL, "split.csv", "train.xyz", "validation.xyz", "test.xyz"):
        with (data / name).open("rb") as handle:
            digest.update(name.encode())
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
    return digest.hexdigest()


def fit(args):
    if len(set(args.seeds)) < 2 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Provide at least two distinct ensemble seeds.")
    split_digest = fingerprint(args.data)
    args.out.mkdir(parents=True, exist_ok=False)
    members = []
    for seed in args.seeds:
        name = f"seed_{seed}"
        command = [
            sys.executable, str(Path(__file__).with_name("train.py")), "--model", "motif",
            "--data", str(args.data), "--out", str(args.out / name), "--device", args.device,
            "--seed", str(seed), "--epochs", str(args.epochs), "--batch", str(args.batch),
            "--threads", str(args.threads), "--cutoff", str(args.cutoff),
        ]
        subprocess.run(command, check=True)
        members.append(f"{name}/model.pt")
    if fingerprint(args.data) != split_digest:
        raise RuntimeError("The data split changed during the ensemble fit.")
    (args.out / "ensemble.json").write_text(json.dumps({
        "split_sha256": split_digest, "cutoff": args.cutoff, "members": members,
    }, indent=2) + "\n")


def members_at(root, spec, device):
    models = []
    for name in spec["members"]:
        checkpoint = torch.load(root / name, map_location=device, weights_only=True)
        if checkpoint["kind"] != "motif" or checkpoint["cutoff"] != spec["cutoff"]:
            raise ValueError(f"Incompatible motif checkpoint: {name}")
        model = make_model(
            "motif", checkpoint["width"], checkpoint["depth"], spec["cutoff"],
            ligand_sharing=checkpoint.get("ligand_sharing", True),
        ).to(device)
        load_model_state(model, checkpoint["state"])
        models.append((model.eval(), checkpoint["mu"], checkpoint["sd"]))
    if len(models) < 2:
        raise ValueError("Uncertainty estimation requires at least two ensemble members.")
    return models


@torch.no_grad()
def predict(graphs, models, device, batch_size):
    energies, motifs, pairs, sharing = [], [], [], []
    for start in range(0, len(graphs), batch_size):
        batch = collate(graphs[start:start + batch_size], device)
        outputs = [model.evaluate_graph(*batch) for model, _, _ in models]
        energies.append(torch.stack([
            output[0] * scale + mean
            for output, (_, mean, scale) in zip(outputs, models, strict=True)
        ], dim=1).cpu().numpy())
        motifs.append(torch.stack([output[1] for output in outputs]).mean(0).cpu().numpy())
        pairs.append(torch.stack([output[2] for output in outputs]).mean(0).flatten(1).cpu().numpy())
        sharing.append(torch.stack([output[3] for output in outputs]).mean(0).flatten(1).cpu().numpy())
    return tuple(np.concatenate(values) for values in (energies, motifs, pairs, sharing))


def hull_violation(train, candidates, tolerance=1e-6):
    """Measure distance out of the affine span and violation of hull half-spaces."""
    center = train.mean(axis=0)
    _, singular, vectors = np.linalg.svd(train - center, full_matrices=False)
    basis = vectors[singular > tolerance * np.sqrt(len(train))]
    points = (train - center) @ basis.T
    displacement = candidates - center
    query = displacement @ basis.T
    off_span = np.linalg.norm(displacement - query @ basis, axis=1)
    if len(basis) == 0:
        return off_span
    if len(basis) == 1:
        outside = np.maximum(0, np.maximum(points.min() - query[:, 0], query[:, 0] - points.max()))
    else:
        planes = ConvexHull(points).equations
        outside = np.maximum(0, (query @ planes[:, :-1].T + planes[:, -1]).max(axis=1))
    return np.hypot(off_span, outside)


def calibration_scale(reference, predictions, groups, floor):
    """Calibrate a scalar Gaussian spread with equal weight per calibration family."""
    center = predictions.mean(axis=1)
    spread = np.maximum(predictions.std(axis=1, ddof=1), floor)
    scores = pd.Series(((reference - center) / spread) ** 2).groupby(groups).mean()
    return float(np.sqrt(scores.mean())), len(scores)


def input_rows(source, cutoff, training_elements, skip_ids):
    frames = read(source, index=":", format="extxyz")
    if not frames:
        raise ValueError(f"Empty input: {source}")
    ids, graphs = [], []
    for atoms in frames:
        sid = metadata_id(atoms, "structure_id")
        if sid in skip_ids:
            raise ValueError(f"Structure {sid!r} is already in a labeled split or calibration set.")
        if set(atoms.numbers) - training_elements:
            raise ValueError(f"Structure {sid!r} contains elements absent from training.")
        ids.append(sid)
        graphs.append(graph(atoms, cutoff))
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate structure IDs in {source}")
    return frames, ids, graphs


def score(args):
    if args.top < 1 or args.batch < 1 or args.threads < 1:
        raise ValueError("top, batch and threads must be positive.")
    if not 0 < args.coverage < 1 or not np.isfinite(args.spread_floor) or args.spread_floor <= 0:
        raise ValueError("Coverage must be between zero and one and the spread floor must be positive.")
    if args.out.exists():
        raise FileExistsError(f"Use a new output directory: {args.out}")
    torch.set_num_threads(args.threads)
    spec = json.loads((args.ensemble / "ensemble.json").read_text())
    if fingerprint(args.data) != spec["split_sha256"]:
        raise ValueError("Prepared data differs from the split used to fit this ensemble.")
    manifest = verify(args.data)
    if args.group_key != manifest["group_key"]:
        raise ValueError("Grouping key must match the frozen campaign.")
    if args.calibration is not None and digest(args.calibration) != manifest["fixed"].get("calibration.xyz"):
        raise ValueError("Calibration must match the frozen campaign.")
    cutoff = spec["cutoff"]
    rows, structures, graphs = load(args.data, cutoff)
    train_ids = rows.loc[rows.split == "train", "structure_id"].tolist()
    elements = {int(z) for sid in train_ids for z in structures[sid].numbers}
    models = members_at(args.ensemble, spec, args.device)
    _, train_motifs, train_pairs, train_sharing = predict([graphs[sid] for sid in train_ids], models, args.device, args.batch)
    labeled_ids = set(rows.structure_id)
    calibration = {"status": "uncalibrated", "ensemble_members": len(models)}
    scale = None
    if args.calibration is not None:
        frames, ids, cal_graphs = input_rows(args.calibration, cutoff, elements, labeled_ids)
        labeled_ids.update(ids)
        formulas = [atoms.get_chemical_formula(mode="hill", empirical=True) for atoms in frames]
        if args.group_key is None and "group" in rows and (rows.group != rows.composition).any():
            raise ValueError("Supply the same --group-key used for the fitted split.")
        groups = [metadata_id(atoms, args.group_key) for atoms in frames] if args.group_key else formulas
        known_groups = set(rows.group) if "group" in rows else set(rows.composition)
        if set(formulas) & set(rows.composition) or set(groups) & known_groups:
            raise ValueError("Calibration compositions and families must be separate from every fitted split.")
        references = np.array([
            total_energy(atoms, args.energy_key, args.per_atom, sid) / len(atoms)
            for atoms, sid in zip(frames, ids, strict=True)
        ])
        predictions, _, _, _ = predict(cal_graphs, models, args.device, args.batch)
        scale, group_count = calibration_scale(references, predictions, np.asarray(groups), args.spread_floor)
        multiplier = norm.ppf((1 + args.coverage) / 2)
        test = rows.loc[rows.split == "test"]
        test_pred, _, _, _ = predict([graphs[sid] for sid in test.structure_id], models, args.device, args.batch)
        half_width = multiplier * scale * np.maximum(test_pred.std(axis=1, ddof=1), args.spread_floor)
        test_error = np.abs(test.energyperatom.to_numpy() - test_pred.mean(axis=1))
        in_interval = test_error <= half_width
        nominal_levels = np.linspace(.1, .9, 9)
        intervals = norm.ppf((1 + nominal_levels) / 2)[:, None] * (
            scale * np.maximum(test_pred.std(axis=1, ddof=1), args.spread_floor)
        )
        coverages = (test_error <= intervals).mean(axis=1)
        calibration.update({
            "status": "gaussian_scale_fitted",
            "scale": scale,
            "calibration_families": group_count,
            "calibration_structures": len(ids),
            "nominal_coverage": args.coverage,
            "heldout_empirical_coverage": float(in_interval.mean()),
            "heldout_structures": len(test),
            "heldout_mean_absolute_coverage_error": float(np.abs(coverages - nominal_levels).mean()),
            "spread_floor_eV_atom": args.spread_floor,
        })

    frames, ids, pool_graphs = input_rows(args.candidates, cutoff, elements, labeled_ids)
    eligible(args.data, frames, args.group_key)
    energies, motifs, pairs, sharing = predict(pool_graphs, models, args.device, args.batch)
    center = energies.mean(axis=1)
    spread = energies.std(axis=1, ddof=1)
    train_sro = np.column_stack((train_pairs, train_pairs * train_sharing / (1 + train_sharing)))
    pool_sro = np.column_stack((pairs, pairs * sharing / (1 + sharing)))
    sro_distance = cKDTree(train_sro).query(pool_sro)[0]
    outside = hull_violation(train_motifs, motifs)
    priority = sum(rankdata(values) for values in (spread, sro_distance, outside)) / (3 * len(ids))
    report = pd.DataFrame({
        "structure_id": ids,
        "parent": [metadata_id(atoms, "parent_id") if "parent_id" in atoms.info
                   else atoms.get_chemical_formula(mode="hill", empirical=True) for atoms in frames],
        "atom_count": [len(atoms) for atoms in frames],
        "composition": [atoms.get_chemical_formula(mode="hill", empirical=True) for atoms in frames],
        "mean_eV_atom": center,
        "ensemble_sd_eV_atom": spread,
        "hull_violation": outside,
        "outside_motif_hull": outside > 1e-6,
        "nearest_training_cooccurrence_distance": sro_distance,
        "priority": priority,
    }).sort_values(["priority", "structure_id"], ascending=[False, True])
    for index, values in enumerate(energies.T, 1):
        report[f"member_{index}_eV_atom"] = pd.Series(values)
    for name, values in zip(MOTIFS, motifs.T, strict=True):
        report[f"motif_{name}"] = pd.Series(values)
    pair_types = [(left, right) for left in MOTIFS for right in MOTIFS]
    for (left, right), frequency, count in zip(pair_types, pairs.T, sharing.T, strict=True):
        report[f"cooccurrence_{left}__{right}"] = pd.Series(frequency)
        report[f"sharing_{left}__{right}"] = pd.Series(count)
    if scale is not None:
        bounds = multiplier * scale * np.maximum(spread, args.spread_floor)
        report = report.assign(
            lower_eV_atom=pd.Series(center - bounds), upper_eV_atom=pd.Series(center + bounds)
        )
    args.out.mkdir(parents=True, exist_ok=False)
    report.to_csv(args.out / "candidate_scores.csv", index=False)
    report.head(args.top).to_csv(args.out / "dft_queue.csv", index=False)
    (args.out / "calibration.json").write_text(json.dumps(calibration, indent=2, allow_nan=False) + "\n")
    print(f"Ranked {len(report)} candidates and queued {min(len(report), args.top)} for external DFT.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    training = sub.add_parser("fit", help="Fit independent motif ensemble members")
    training.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--cutoff", type=float, default=5.0)
    scoring = sub.add_parser("score", help="Calibrate optional intervals and rank unlabeled candidates")
    scoring.add_argument("--ensemble", type=Path, required=True)
    scoring.add_argument("--candidates", type=Path, required=True)
    scoring.add_argument("--calibration", type=Path)
    scoring.add_argument("--group-key")
    scoring.add_argument("--energy-key", default="REF_energy")
    scoring.add_argument("--per-atom", action="store_true")
    scoring.add_argument("--coverage", type=float, default=0.90)
    scoring.add_argument("--spread-floor", type=float, default=0.001, help="Calibration floor in eV/atom")
    scoring.add_argument("--top", type=int, default=10)
    for subparser in (training, scoring):
        subparser.add_argument("--data", type=Path, required=True)
        subparser.add_argument("--out", type=Path, required=True)
        subparser.add_argument("--batch", type=int, default=16)
        subparser.add_argument("--threads", type=int, default=4)
        subparser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    (fit if args.action == "fit" else score)(args)


if __name__ == "__main__":
    main()
