"""Write-once campaign records and train-only extensions for periodic crystals."""
import hashlib
import os
import json
from pathlib import Path
from shutil import copyfile

import pandas as pd
from ase.io import read, write
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor

from prepare import connected_groups, metadata_id, validate_crystal

MANIFEST = "partition_manifest.json"
SEAL = "round.json"
FIXED = ("validation.xyz", "test.xyz")
VARIABLE = ("train.xyz", "split.csv")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lock(path, record):
    with path.open("x") as handle:
        json.dump(record, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    path.chmod(0o444)


def seal(root, index, previous=None):
    lock(root / SEAL, {
        "round": index, "previous_sha256": previous,
        "hashes": {name: digest(root / name) for name in (*VARIABLE, MANIFEST)},
    })


def check_references(frames):
    tags = {a.info.get('formation_reference') for a in frames}
    protocols = {a.info.get('dft_protocol') for a in frames}
    if len(tags)>1 or len(protocols)>1:
        raise ValueError('Mixed energy references or DFT protocols')


def verify(root):
    root = Path(root)
    record = json.loads((root / SEAL).read_text())
    for name in (*VARIABLE, MANIFEST):
        if digest(root / name) != record["hashes"][name]:
            raise ValueError(f"Changed campaign file: {name}")
    anchor = os.environ.get("ZINTL_MANIFEST_SHA256")
    if anchor and digest(root / MANIFEST) != anchor:
        raise ValueError("Unexpected campaign manifest")
    manifest = json.loads((root / MANIFEST).read_text())
    required = set(FIXED)
    if manifest["calibration"]:
        required.add("calibration.xyz")
    if set(manifest["fixed"]) != required:
        raise ValueError("Incomplete protected files")
    for name, expected in manifest["fixed"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Changed frozen partition: {name}")
    rows = pd.read_csv(root / "split.csv", dtype=str, keep_default_na=False)
    initial = manifest["members"]
    if membership(rows.iloc[:len(initial)]) != initial or (rows.iloc[len(initial):].split != "train").any():
        raise ValueError("Original assignments changed or non-training rows appended.")
    records = membership(rows) + manifest["calibration"]
    actual = []
    frames = []
    for name in ("train.xyz", *manifest["fixed"]):
        batch = read(root / name, ":", format="extxyz")
        frames.extend(batch)
        actual.extend(describe(batch,
                               manifest["group_key"], Path(name).stem))
    check_references(frames)
    if sorted(actual, key=lambda x: x["structure_id"]) != sorted(records, key=lambda x: x["structure_id"]):
        raise ValueError("Family metadata disagrees with campaign records.")
    check_components(records)
    return manifest


def membership(rows):
    return rows[["structure_id", "composition", "group", "split"]].to_dict("records")


def describe(frames, key, role):
    records = []
    for atoms in frames:
        sid = metadata_id(atoms, "structure_id")
        validate_crystal(atoms, sid)
        formula = atoms.get_chemical_formula(mode="hill", empirical=True)
        records.append(dict(structure_id=sid, composition=formula, split=role,
                            group=metadata_id(atoms, key) if key else formula))
    return records


def check_components(records):
    # Rebuild the full bipartite graph including every pending row at once.
    data = pd.DataFrame(records)
    if data.structure_id.duplicated().any():
        raise ValueError("Repeated structure ID in campaign or proposed batch.")
    components = connected_groups(data.composition, data.group)
    for _, part in data.groupby(components):
        if part.split.nunique() != 1:
            raise ValueError(f"Protected component crosses partitions: {part.structure_id.tolist()}")


def duplicates(frames, boundary):
    """Report historical matches and reject matches involving a new frame."""
    matcher = StructureMatcher(ltol=1e-4, stol=1e-4, angle_tol=.01, scale=False,
                               primitive_cell=True, attempt_supercell=True)
    by_formula = {}
    pending = {a.get_chemical_formula(mode="hill", empirical=True) for a in frames[boundary:]}
    matches = []
    for index, atoms in enumerate(frames):
        formula = atoms.get_chemical_formula(mode="hill", empirical=True)
        bucket = by_formula.setdefault(formula, [])
        sid = metadata_id(atoms, "structure_id")
        if index < boundary and boundary != len(frames):
            # For append/score, compare new rows only, including against one another.
            if formula not in pending:
                continue
        structure = AseAtomsAdaptor.get_structure(atoms)
        if boundary == len(frames) or index >= boundary:
            for other_id, other in bucket:
                if matcher.fit(structure, other):
                    if index >= boundary:
                        raise ValueError(f"Crystallographic duplicate: {sid} matches {other_id}")
                    matches.append([sid, other_id])
        bucket.append((sid, structure))
    return matches


def freeze(root, rows, key, seed, calibration):
    fixed = list(FIXED)
    members = membership(rows)
    frames = [a for name in (*FIXED, "train.xyz") for a in read(root / name, ":")]
    reserved = []
    if calibration:
        extra = read(calibration, ":", format="extxyz")
        if not extra:
            raise ValueError("Empty calibration set")
        reserved = describe(extra, key, "calibration")
        frames.extend(extra)
        fixed.append("calibration.xyz")
        copyfile(calibration, root / "calibration.xyz")
    check_references(frames)
    check_components(members + reserved)
    matches = duplicates(frames, len(frames))
    if matches:
        print("Existing equivalent structures within partitions:", matches)
    lock(root / MANIFEST, dict(version=1, group_key=key, seed=seed, members=members,
         calibration=reserved, original_duplicates=matches,
         fixed={name: digest(root / name) for name in fixed}))
    seal(root, 0)
    verify(root)


def eligible(root, frames, key):
    manifest = verify(root)
    if key != manifest["group_key"]:
        raise ValueError("Grouping key must match the frozen campaign.")
    data = pd.read_csv(root / "split.csv", dtype=str, keep_default_na=False)
    records = membership(data) + manifest["calibration"]
    additions = describe(frames, key, "train")
    check_components(records + additions)
    old = [a for name in ("train.xyz", *manifest["fixed"]) for a in read(root / name, ":", format="extxyz")]
    elements = {int(z) for a in old[:sum(data.split == "train")] for z in a.numbers}
    if any(set(a.numbers) - elements for a in frames):
        raise ValueError("New elements require a separate campaign.")
    duplicates(old + list(frames), len(old))
    return manifest


def extend(previous, root, frames, rows, manifest):
    check_references(read(previous / "train.xyz", ":") + list(frames))
    old = json.loads((previous / SEAL).read_text())
    root.mkdir(parents=True, exist_ok=False)
    for name in (*manifest["fixed"], *VARIABLE, MANIFEST):
        copyfile(previous / name, root / name)
    (root / MANIFEST).chmod(0o444)
    write(root / "train.xyz", frames, format="extxyz", append=True, write_results=False)
    rows.assign(split="train").to_csv(root / "split.csv", mode="a", index=False, header=False)
    seal(root, old["round"] + 1, digest(previous / SEAL))
    verify(root)


def adopt(source, root, key, calibration):
    """Seal a copy of a pre-manifest split without sampling or editing its files."""
    from train import load

    if any((source / name).exists() for name in (MANIFEST, SEAL, "calibration.xyz")):
        raise ValueError("Use --previous for a sealed campaign. Supply legacy calibration separately.")
    rows = pd.read_csv(source / "split.csv", dtype=str, keep_default_na=False)
    actual = []
    for name in (*FIXED, "train.xyz"):
        actual.extend(describe(read(source / name, ":"), key, Path(name).stem))
    if sorted(actual, key=lambda x: x["structure_id"]) != sorted(membership(rows), key=lambda x: x["structure_id"]):
        raise ValueError("Legacy grouping key or membership disagrees with the XYZ files.")
    root.mkdir(parents=True, exist_ok=False)
    for name in (*FIXED, *VARIABLE):
        copyfile(source / name, root / name)
    freeze(root, rows, key, None, calibration)
    load(root, 5.0, make_graph=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=adopt.__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group-key")
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    adopt(args.legacy, args.out, args.group_key, args.calibration)
