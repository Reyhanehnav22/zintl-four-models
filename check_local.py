"""Exercise the production ASE graph builder and three custom GNNs on CPU."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import zipfile

from ase import Atoms
from ase.io import read
import numpy as np
import torch
from torch.nn import functional as F

from models import GNN
from train import collate, graph


KINDS = ("mpnn", "weighted", "equivariant")
CUTOFF = 4.8


def verify_geometry():
    # One atom in a cubic periodic cell has six nearest periodic images of
    # itself. Only the zero-displacement self-edge is excluded.
    cubic = Atoms("Na", positions=[[0, 0, 0]], cell=[2.5] * 3, pbc=True)
    z, i, j, vectors = graph(cubic, 2.7)
    expected = 2.5 * np.vstack((np.eye(3), -np.eye(3)))
    assert len(z) == 1 and not i.any() and not j.any()
    assert {tuple(row) for row in vectors.tolist()} == {tuple(row) for row in expected}

    # Low-symmetry geometry exercises angular channels and multi-image edges.
    # These are geometry fixtures without energy labels.
    triclinic = Atoms(
        "NaZnSb",
        scaled_positions=[[0.05, 0.17, 0.22], [0.46, 0.32, 0.61], [0.91, 0.73, 0.11]],
        cell=[[3.71, 0, 0], [0.61, 4.23, 0], [0.28, 1.12, 4.59]],
        pbc=True,
    )
    base = graph(triclinic, CUTOFF)
    cell = triclinic.cell.array
    # Independent exhaustive enumeration. For fractional coordinates in [0,1),
    # |S_k| < 1 + cutoff * ||(C^-1)[:, k]|| for every included image shift.
    bounds = np.ceil(1 + CUTOFF * np.linalg.norm(np.linalg.inv(cell), axis=0)).astype(int)
    shifts = np.stack(np.meshgrid(*(np.arange(-b, b + 1) for b in bounds), indexing="ij"), axis=-1).reshape(-1, 3)
    positions = triclinic.positions
    displacements = positions[None, :, None, :] - positions[:, None, None, :] + shifts @ cell
    lengths = np.linalg.norm(displacements, axis=-1)
    receivers, senders, images = np.where((lengths > 1e-7) & (lengths < CUTOFF))

    def edge_counts(i, j, vectors):
        return Counter((int(a), int(b), *np.round(v.astype(np.float64), 5)) for a, b, v in zip(i, j, vectors))

    assert edge_counts(base[1], base[2], base[3].numpy()) == edge_counts(
        receivers, senders, displacements[receivers, senders, images],
    )
    translated = triclinic.copy()
    translated.positions += [0.79, 0.66, 0.1]
    translated.positions[0] += 3 * cell[0] - 2 * cell[2]
    translated.wrap()
    wrapped = graph(translated, CUTOFF)
    assert edge_counts(wrapped[1], wrapped[2], wrapped[3].numpy()) == edge_counts(base[1], base[2], base[3].numpy())
    supercell = graph(triclinic.repeat((2, 1, 2)), CUTOFF)
    assert len(supercell[1]) == 4 * len(base[1])
    isolated = graph(Atoms("He", positions=[[0, 0, 0]], cell=[12] * 3, pbc=True), CUTOFF)
    assert isolated[3].shape == (0, 3)
    return triclinic, base, wrapped, supercell, isolated


def check_model(kind, fixtures):
    atoms, base, wrapped, supercell, isolated = fixtures
    width = 8
    model = GNN(kind, width=width, cutoff=CUTOFF)
    batch = collate([base], "cpu")
    z, i, j, vectors, groups, count = batch
    result = {}

    def agree(name, lhs, rhs):
        torch.testing.assert_close(lhs, rhs, rtol=2e-5, atol=2e-6)
        result[f"{name}_max_abs_difference"] = (lhs - rhs).abs().max().item()

    rotation = torch.linalg.qr(torch.tensor([[0.7, 0.1, 0.4], [-0.2, 0.9, 0.3], [0.1, -0.5, 0.7]]))[0]
    rotation[:, 0] *= torch.linalg.det(rotation).sign()
    plane_normal = F.normalize(torch.tensor([1.0, 2.0, -1.0]), dim=0)
    reflection = torch.eye(3) - 2 * torch.outer(plane_normal, plane_normal)
    permutation = torch.tensor([2, 0, 1])
    shuffled_edges = torch.arange(len(i) - 1, -1, -1)
    model.eval()
    with torch.no_grad():
        prediction = model(*batch)
        hidden = model.features(z, i, j, vectors)
        if kind == "equivariant":
            assert hidden[:, width:].abs().max() > 1e-7, "The covariance check needs nonzero tensor features"
        for name, transform in (("rotation", rotation), ("reflection", reflection)):
            transformed = atoms.copy()
            matrix = transform.numpy()
            transformed.set_cell(atoms.cell.array @ matrix.T, scale_atoms=False)
            transformed.positions = atoms.positions @ matrix.T
            new_batch = collate([graph(transformed, CUTOFF)], "cpu")
            agree(name, prediction, model(*new_batch))
            transformed_hidden = model.features(*new_batch[:4])
            expected_hidden = hidden @ model.ir.D_from_matrix(transform).T if kind == "equivariant" else hidden
            agree(f"{name}_hidden", transformed_hidden, expected_hidden)
        permuted = collate([graph(atoms[permutation.numpy()], CUTOFF)], "cpu")
        agree("atom_permutation", prediction, model(*permuted))
        agree("atom_permutation_hidden", model.features(*permuted[:4]), hidden[permutation])
        agree("edge_order", prediction, model(z, i[shuffled_edges], j[shuffled_edges], vectors[shuffled_edges], groups, count))
        agree("cell_wrapping", prediction, model(*collate([wrapped], "cpu")))
        supercell_prediction = model(*collate([supercell], "cpu"))
        agree("supercell", prediction, supercell_prediction)
        isolated_batch = collate([isolated], "cpu")
        isolated_prediction = model(*isolated_batch)
        assert torch.isfinite(isolated_prediction).all()
        far_i = torch.tensor([0, 0])
        far_vectors = torch.tensor([[CUTOFF, 0, 0], [0, 0, CUTOFF + 1]])
        agree("cutoff", isolated_prediction, model(isolated[0], far_i, far_i, far_vectors, far_i[:1], 1))
        agree("batch", model(*collate([base, isolated, supercell], "cpu")), torch.cat((prediction, isolated_prediction, supercell_prediction)))

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    optimizer.zero_grad()
    vectors = vectors.detach().requires_grad_()
    # Differentiate the model's own outputs so this check creates no energy targets.
    model(z, i, j, vectors, groups, count).sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert torch.isfinite(vectors.grad).all() and vectors.grad.norm() > 0
    parameters = dict(model.named_parameters())
    active = ["emb.weight"]
    if kind == "weighted":
        active.append("layers.0.gate.weight")
    if kind == "equivariant":
        active.extend(("layers.0.rad.2.weight", "layers.0.pair.weight", "layers.0.outgate.weight"))
    for name in active:
        gradient = parameters[name].grad
        assert gradient is not None and gradient.norm() > 0, f"No gradient in {kind} {name}"
    before = model.emb.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.emb.weight)
    return {**result, "edge_vector_gradient_norm": vectors.grad.norm().item(), "adamw_step_passed": True}


def check_reference_data(archive):
    # Optional compatibility with the earlier V3 public-data archive. Its
    # published energy labels are used as supplied, with no synthetic fallback.
    with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "train.xyz"
        path.write_bytes(source.read("data/train.xyz"))
        atoms = read(path, format="extxyz", index=":8")
    if len(atoms) < 2:
        raise ValueError("The reference archive needs at least two frame records")
    ids = [str(frame.info["structure_id"]) for frame in atoms]
    if len(set(ids)) != len(ids):
        raise ValueError("The reference archive contains duplicate structure IDs")
    energies = torch.tensor([float(frame.info["REF_energy"]) / len(frame) for frame in atoms], dtype=torch.float32)
    if not torch.isfinite(energies).all() or energies.std(unbiased=False) <= 0:
        raise ValueError("The reference labels must be finite and vary across structures")
    targets = (energies - energies.mean()) / energies.std(unbiased=False)
    batch = collate([graph(frame, 5.0) for frame in atoms], "cpu")
    losses = {}
    for kind in KINDS:
        model = GNN(kind, width=16)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        losses[kind] = []
        for _ in range(5):
            optimizer.zero_grad()
            loss = F.smooth_l1_loss(model(*batch), targets)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            losses[kind].append(loss.item())
    return {"source_ids": ids, "normalized_training_batch_huber_losses": losses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", help="Optional public V3 ZIP with data/train.xyz and published labels")
    parser.add_argument("--out", type=Path, help="Write the executed checks as JSON")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    fixtures = verify_geometry()
    result = {
        "device": "cpu",
        "versions": {name: version(name) for name in ("torch", "ase", "e3nn")},
        "test_scope": "Geometry, symmetry and gradient checks using unlabeled fixtures",
        "geometry_checks_passed": ["periodic self-images", "triclinic image enumeration", "atom wrapping", "supercell edge count", "empty edges"],
        "models": {kind: check_model(kind, fixtures) for kind in KINDS},
    }
    if args.archive is not None:
        result["published_label_smoke_test"] = check_reference_data(args.archive)
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.out is not None:
        args.out.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
