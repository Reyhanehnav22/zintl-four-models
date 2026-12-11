"""Sample ordered, unlabeled supercells of a fully occupied mixed-site CIF."""

import argparse
import json
from math import comb, prod
from pathlib import Path

import numpy as np
from ase.io import write
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element, Structure
from pymatgen.io.ase import AseAtomsAdaptor

from prepare import extxyz_string


def site_assignments(site, copies):
    occupancy = {}
    for species, fraction in site.species.items():
        element = getattr(species, "element", species)
        if not isinstance(element, Element) or not np.isfinite(fraction) or fraction < 0:
            raise ValueError(f"Unsupported species or occupancy: {species} {fraction}.")
        occupancy[element.symbol] = occupancy.get(element.symbol, 0) + fraction

    symbols = sorted(occupancy)
    fractions = np.array([occupancy[symbol] for symbol in symbols])
    total = fractions.sum()
    if not np.isclose(total, 1, rtol=0, atol=1e-6):
        raise ValueError("Vacancies or non-unit occupancy require an explicit sampling policy.")
    # Apportion the finite copies by the largest fractional remainders.
    expected = copies * fractions / total
    counts = np.floor(expected).astype(int)
    remainder = copies - counts.sum()
    order = np.argsort(-(expected - counts), kind="stable")
    counts[order[:remainder]] += 1
    return np.repeat(symbols, counts), dict(zip(symbols, counts.tolist()))


def assignment_limit(site_counts, requested):
    """Count distinct assignments of labeled sites, capped at the requested count."""
    limit = 1
    for counts in site_counts:
        remaining = sum(counts.values())
        for count in counts.values():
            limit *= comb(remaining, count)
            if limit >= requested:
                return requested
            remaining -= count
    return limit


def choose_repeat(parent):
    """Choose a diagonal repeat with 50–100 atoms and low occupancy error."""
    max_copies = 100 // len(parent)
    candidates = []
    errors_by_size = {}
    for a in range(1, max_copies + 1):
        for b in range(1, max_copies // a + 1):
            for c in range(1, max_copies // (a * b) + 1):
                repeat = (a, b, c)
                copies = prod(repeat)
                if copies * len(parent) < 50:
                    continue
                if copies not in errors_by_size:
                    assignments = [site_assignments(site, copies)[1] for site in parent]
                    errors = []
                    for site, occupancy in zip(parent, assignments, strict=True):
                        for element in occupancy:
                            target = sum(
                                fraction for species, fraction in site.species.items()
                                if getattr(species, "element", species).symbol == element
                            )
                            errors.append(abs(occupancy[element] / copies - target))
                    errors_by_size[copies] = round(max(errors), 12)
                shape = np.linalg.cond(parent.lattice.matrix * np.array(repeat)[:, None])
                candidates.append((errors_by_size[copies], shape, copies, repeat))
    if not candidates:
        raise ValueError("No diagonal repeat produces a 50–100 atom cell for this parent.")
    return min(candidates)[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif", type=Path)
    parser.add_argument("--repeat", type=int, nargs=3, help="Override the automatic 50–100 atom repeat")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="candidates.xyz")
    args = parser.parse_args()
    if (args.repeat is not None and min(args.repeat) <= 0) or args.count <= 0:
        parser.error("--repeat and --count require positive integers")

    parent = Structure.from_file(args.cif)
    automatic = args.repeat is None
    if automatic:
        args.repeat = choose_repeat(parent)
    copies = prod(args.repeat)
    site_options, counts = zip(*(site_assignments(site, copies) for site in parent))
    max_attempts = 100 * args.count
    assignment_count = assignment_limit(counts, max_attempts + 1)
    target = min(args.count, assignment_count)
    repeat = np.array(args.repeat)
    lattice = parent.lattice.matrix * repeat[:, None]
    translations = np.array(list(np.ndindex(*args.repeat)))
    coordinates = np.concatenate([(site.frac_coords + translations) / repeat for site in parent])
    rng = np.random.default_rng(args.seed)
    matcher = StructureMatcher(ltol=1e-4, stol=1e-3, angle_tol=0.1, primitive_cell=False, scale=False)
    frames, accepted, seen = [], [], set()
    for _ in range(max_attempts):
        if len(seen) == assignment_count:
            break
        species = tuple(symbol for options in site_options for symbol in rng.permutation(options))
        if species in seen:
            continue
        seen.add(species)
        structure = Structure(lattice, species, coordinates)
        if any(matcher.fit(previous, structure) for previous in accepted):
            continue
        accepted.append(structure)
        atoms = AseAtomsAdaptor.get_atoms(structure)
        identifier = f"{args.cif.stem}_{len(frames):05d}"
        atoms.info = {"structure_id": extxyz_string(identifier), "parent_id": extxyz_string(args.cif.stem)}
        frames.append(atoms)
        if len(frames) == target:
            break

    if automatic and len(frames) < args.count:
        raise ValueError(f"Found {len(frames)} of {args.count} symmetry-distinct configurations for repeat {args.repeat}. Try another repeat or a smaller count.")
    write(args.out, frames, format="extxyz", write_results=False)
    report = {
        "requested": args.count,
        "generated": len(frames),
        "counts_per_parent_site": counts,
        "repeat": args.repeat,
        "seed": args.seed,
        "atom_count": copies * len(parent),
        "symmetry_tolerances": {"ltol": 1e-4, "stol": 1e-3, "angle_tol_deg": 0.1},
        "warning": "Rounded occupancy. Configurations require DFT relaxation and labels.",
    }
    if len(frames) < args.count:
        report["shortfall"] = (
            "All labeled assignments examined. Fewer symmetry-distinct arrangements exist."
            if len(seen) == assignment_count else "Sampling attempt limit reached."
        )
    Path(args.out + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Generated {len(frames)} of {args.count} requested configurations with no energy labels.")
    if "shortfall" in report:
        print(report["shortfall"])


if __name__ == "__main__":
    main()
