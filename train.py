"""Periodic graph construction, split validation, and custom GNN fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ase.io import read
from ase.neighborlist import neighbor_list
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.nn import functional as F

from models import make_model
from ranking import ranking_metrics

SPLITS = ('train', 'validation', 'test')


def validate_structure(atoms):
    if not len(atoms) or not np.all((atoms.numbers >= 1) & (atoms.numbers <= 118)):
        raise ValueError('Expected a nonempty crystal with valid atomic numbers.')
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise ValueError('Crystal positions and cell must be finite.')
    volume = atoms.cell.volume
    if not atoms.pbc.all() or not np.isfinite(volume) or volume <= 1e-8:
        raise ValueError('Expected a fully periodic crystal with a nondegenerate cell.')


def validate_cutoff(cutoff):
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('Cutoff must be finite and positive.')


def graph(atoms, cutoff):
    """Return species, receivers, senders, and directed Cartesian edge vectors."""
    validate_cutoff(cutoff)
    validate_structure(atoms)
    # ASE returns D = positions[j] - positions[i] + shift @ cell.
    # Excluding the central self-edge preserves nonzero periodic self-images.
    i, j, vectors = neighbor_list('ijD', atoms, cutoff, self_interaction=False)
    if np.any(np.linalg.norm(vectors, axis=1) < 1e-7):
        raise ValueError('Crystal has overlapping atoms or periodic images.')
    return (
        torch.tensor(atoms.numbers, dtype=torch.long),
        torch.as_tensor(i, dtype=torch.long),
        torch.as_tensor(j, dtype=torch.long),
        torch.as_tensor(vectors, dtype=torch.float32),
    )


def collate(graphs, device):
    """Batch disjoint graphs by offsetting node indices and tracking membership."""
    if not graphs:
        raise ValueError('Cannot batch an empty list of crystal graphs.')
    sizes = [len(z) for z, _, _, _ in graphs]
    counts = torch.tensor(sizes, dtype=torch.long)
    offsets = (counts.cumsum(0) - counts).tolist()
    z, i, j, vectors = zip(*graphs, strict=True)
    batch = (
        torch.cat(z),
        torch.cat([indices + offset for indices, offset in zip(i, offsets, strict=True)]),
        torch.cat([indices + offset for indices, offset in zip(j, offsets, strict=True)]),
        torch.cat(vectors),
        torch.repeat_interleave(torch.arange(len(graphs)), counts, output_size=sum(sizes)),
    )
    return tuple(value.to(device) for value in batch) + (len(graphs),)


def load(root, cutoff, make_graph=True):
    """Validate the common external split, and optionally precompute custom graphs."""
    from partitions import verify
    root = Path(root)
    verify(root)
    validate_cutoff(cutoff)
    text_columns = ('structure_id', 'composition', 'group', 'split')
    csv_types = {name: str for name in (*text_columns, 'energyperatom')}
    df = pd.read_csv(root / 'split.csv', dtype=csv_types, keep_default_na=False)
    required = {'structure_id', 'composition', 'split', 'energyperatom'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing split.csv columns: {sorted(missing)}.')
    for name in text_columns:
        if name in df and df[name].str.strip().eq('').any():
            raise ValueError(f'Empty values in split.csv column {name}.')
    if not df.structure_id.is_unique:
        raise ValueError('Split structure IDs must be unique.')
    if set(df.split) != set(SPLITS):
        raise ValueError('split.csv must contain all and only train, validation, and test rows.')
    df['energyperatom'] = pd.to_numeric(df.energyperatom, errors='raise').astype(float)
    if not np.isfinite(df.energyperatom).all():
        raise ValueError('All reference energies per atom must be finite.')
    for name in ('composition', 'group'):
        if name in df and df.groupby(name).split.nunique().gt(1).any():
            raise ValueError(f'Values of {name} must not cross data splits.')

    frames = {}
    graphs = {}
    for split in SPLITS:
        rows = df.loc[df.split == split].set_index('structure_id')
        atoms_list = read(root / f'{split}.xyz', index=':', format='extxyz')
        if len(atoms_list) != len(rows):
            raise ValueError(f'{split}.xyz and split.csv disagree on structure count.')
        for atoms in atoms_list:
            raw_id = atoms.info.get('structure_id')
            if not np.isscalar(raw_id):
                raise ValueError(f'Missing or invalid structure_id in {split}.xyz.')
            sid = str(raw_id)
            if sid not in rows.index or sid in frames:
                raise ValueError(f'Unexpected or repeated structure_id {sid!r} in {split}.xyz.')
            if make_graph:
                graphs[sid] = graph(atoms, cutoff)
            else:
                validate_structure(atoms)
            composition = atoms.get_chemical_formula(mode='hill', empirical=True)
            if composition != rows.loc[sid, 'composition']:
                raise ValueError(f'Composition of {sid!r} disagrees with split.csv.')
            raw_energy = atoms.info.get('REF_energy')
            if not np.isscalar(raw_energy) or isinstance(raw_energy, (bool, np.bool_)):
                raise ValueError(f'Missing or invalid REF_energy for {sid!r} in {split}.xyz.')
            try:
                energy = float(raw_energy) / len(atoms)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f'Invalid REF_energy for {sid!r} in {split}.xyz.') from exc
            if not np.isclose(energy, rows.loc[sid, 'energyperatom'], rtol=0, atol=1e-8):
                raise ValueError(f'REF_energy per atom of {sid!r} disagrees with split.csv.')
            frames[sid] = atoms

    train_elements = {
        int(z) for sid in df.loc[df.split == 'train', 'structure_id'] for z in frames[sid].numbers
    }
    all_elements = {int(z) for atoms in frames.values() for z in atoms.numbers}
    if missing_elements := all_elements - train_elements:
        raise ValueError(f'Elements absent from training (atomic numbers): {sorted(missing_elements)}.')
    return df, frames, graphs


def metrics(rows, predictions):
    """Evaluate one finite eV/atom prediction per structure on the supplied split."""
    target = rows.energyperatom.to_numpy(dtype=float)
    pred = np.asarray(predictions, dtype=float)
    if pred.shape != target.shape or not len(target):
        raise ValueError('Metrics require one prediction per nonempty reference row.')
    if not np.isfinite(target).all() or not np.isfinite(pred).all():
        raise ValueError('Reference energies and predictions must be finite.')
    # R² has a zero denominator for a constant target and is undefined for N < 2.
    r2 = float(r2_score(target, pred)) if len(target) >= 2 and np.any(target != target[0]) else None
    return {
        'MAE': float(mean_absolute_error(target, pred)),
        'RMSE': float(np.sqrt(mean_squared_error(target, pred))),
        'R2': r2,
        **ranking_metrics(target, pred, rows.composition.to_numpy()),
    }


def predict(net, rows, graphs, batch_size, device, mu, sd):
    net.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch_ids = rows.structure_id.iloc[start:start + batch_size]
            batch = collate([graphs[sid] for sid in batch_ids], device)
            standardized = net(*batch).cpu().numpy().astype(np.float64)
            predictions.append(standardized * sd + mu)
    return np.concatenate(predictions)


def symmetry_errors(net, crystal_graph, device, sd):
    """Audit the selected model under a rotation and a reflection of edge vectors."""
    z, i, j, vectors, groups, count = collate([crystal_graph], device)
    transforms = {
        'rotation': vectors.new_tensor([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]]),
        'reflection': vectors.new_tensor([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    }
    net.eval()
    with torch.no_grad():
        base = net(z, i, j, vectors, groups, count)
        equivariant = net.kind == 'equivariant'
        if equivariant:
            base_features = net.features(z, i, j, vectors)
        results = {}
        for name, transform in transforms.items():
            moved = vectors @ transform.T
            transformed = net(z, i, j, moved, groups, count)
            errors = {'energy_max_abs_eV_atom': float((transformed - base).abs().max() * sd)}
            if equivariant:
                expected = base_features @ net.ir.D_from_matrix(transform).T
                errors['feature_max_abs'] = float((net.features(z, i, j, moved) - expected).abs().max())
            results[name] = errors
    return {
        **{key: max(err[key] for err in results.values()) for key in results['rotation']},
        'edge_count': len(vectors),
        **results,
    }


def train(args):
    ligand_sharing = not getattr(args, "no_ligand_sharing", False)
    if not ligand_sharing and args.model != "motif":
        raise ValueError("--no-ligand-sharing is available only for the motif model.")
    if min(args.epochs, args.batch, args.depth, args.threads) < 1 or args.width < 4:
        raise ValueError('Epochs, batch size, depth, and threads must be positive, and width at least four.')
    if not 0 <= args.seed < 2**64:
        raise ValueError('Seed must be an unsigned 64-bit integer.')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use --device cpu for CPU training.')

    df, frames, graphs = load(args.data, args.cutoff)
    tr, va, te = [df.loc[df.split == split].reset_index(drop=True) for split in SPLITS]
    train_targets = tr.energyperatom.to_numpy()
    mu = float(train_targets.mean())
    sd = float(train_targets.std(ddof=0))
    if np.all(train_targets == train_targets[0]):
        mu, sd = float(train_targets[0]), 1.0
    if not np.isfinite(mu) or not np.isfinite(sd):
        raise ValueError('Training energies produce invalid normalization statistics.')
    if sd == 0:
        sd = 1.0
    elements = sorted({int(z) for sid in tr.structure_id for z in frames[sid].numbers})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(vars(args), indent=2, default=str) + '\n')
    net = make_model(
        args.model, args.width, args.depth, args.cutoff, ligand_sharing=ligand_sharing
    ).to(device)
    if args.model == 'motif':
        batches = (
            collate([graphs[sid] for sid in tr.structure_id.iloc[start:start + args.batch]], device)
            for start in range(0, len(tr), args.batch)
        )
        training_mass = net.initialize_dictionary(batches)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_error = float('inf')
    best_state = None
    history = []
    stale = 0
    for epoch in range(args.epochs):
        net.train()
        order = rng.permutation(len(tr))
        epoch_loss = 0.0
        for start in range(0, len(tr), args.batch):
            rows = tr.iloc[order[start:start + args.batch]]
            batch = collate([graphs[sid] for sid in rows.structure_id], device)
            targets = torch.tensor((rows.energyperatom.to_numpy() - mu) / sd, dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(net(*batch), targets)
            loss_value = loss.item()
            if not np.isfinite(loss_value):
                raise FloatingPointError(f'Nonfinite training loss at epoch {epoch + 1}.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            epoch_loss += loss_value * len(rows)
        scheduler.step()
        validation = predict(net, va, graphs, args.batch, device, mu, sd)
        validation_mae = float(mean_absolute_error(va.energyperatom, validation))
        history.append({'epoch': epoch + 1, 'loss': epoch_loss / len(tr), 'validation_MAE': validation_mae})
        pd.DataFrame(history).to_csv(out / 'history.csv', index=False)
        print(history[-1], flush=True)
        if validation_mae < best_error:
            best_error = validation_mae
            stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
            temp_checkpoint = out / 'model.pt.tmp'
            torch.save({
                'state': best_state, 'kind': args.model, 'width': args.width, 'depth': args.depth,
                'cutoff': args.cutoff, 'mu': mu, 'sd': sd, 'elements': elements,
                'ligand_sharing': ligand_sharing,
            }, temp_checkpoint)
            temp_checkpoint.replace(out / 'model.pt')
        else:
            stale += 1
        if stale >= 20:
            break

    if best_state is None:
        raise RuntimeError('Fitting ended without a finite validation checkpoint.')
    net.load_state_dict(best_state)
    if args.model == 'motif':
        dictionary = json.dumps(net.dictionary(training_mass), indent=2, allow_nan=False)
        (out / 'motif_dictionary.json').write_text(dictionary + '\n')
    test_predictions = predict(net, te, graphs, args.batch, device, mu, sd)
    test_metrics = metrics(te, test_predictions)
    te.assign(prediction=test_predictions).to_csv(out / 'predictions.csv', index=False)
    (out / 'metrics.json').write_text(json.dumps(test_metrics, indent=2, allow_nan=False) + '\n')
    # Prefer a graph with edges so the post-fit angular diagnostic exercises messages.
    diagnostic_sid = max(te.structure_id, key=lambda sid: len(graphs[sid][1]))
    errors = symmetry_errors(net, graphs[diagnostic_sid], device, sd)
    (out / 'symmetry.json').write_text(json.dumps({'structure_id': diagnostic_sid, **errors}, indent=2, allow_nan=False) + '\n')
    print(json.dumps(test_metrics, indent=2), flush=True)
    return test_metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data')
    parser.add_argument('--out', required=True)
    parser.add_argument('--model', choices=['mpnn', 'weighted', 'equivariant', 'motif'], required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--cutoff', type=float, default=5.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--no-ligand-sharing', action='store_true',
                        help='Ablation for --model motif. Exclude shared-ligand features throughout training and inference.')
    return train(parser.parse_args(argv))


if __name__ == '__main__':
    main()
