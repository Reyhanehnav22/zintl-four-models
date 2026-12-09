"""Sample ordered, unlabeled supercells of a fully occupied mixed-site CIF."""

import argparse
import json
from math import comb, prod
from pathlib import Path

import numpy as np
from ase.io import write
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif", type=Path)
    parser.add_argument("--repeat", type=int, nargs=3, required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="candidates.xyz")
    args = parser.parse_args()
    if min(args.repeat) <= 0 or args.count <= 0:
        parser.error("--repeat and --count require positive integers")

    parent = Structure.from_file(args.cif)
    copies = prod(args.repeat)
    site_options, counts = zip(*(site_assignments(site, copies) for site in parent))
    target = assignment_limit(counts, args.count)
    repeat = np.array(args.repeat)
    lattice = parent.lattice.matrix * repeat[:, None]
    translations = np.array(list(np.ndindex(*args.repeat)))
    coordinates = np.concatenate([(site.frac_coords + translations) / repeat for site in parent])
    rng = np.random.default_rng(args.seed)
    frames, seen = [], set()
    for _ in range(100 * target):
        species = tuple(symbol for options in site_options for symbol in rng.permutation(options))
        if species in seen:
            continue
        seen.add(species)
        structure = Structure(lattice, species, coordinates)
        atoms = AseAtomsAdaptor.get_atoms(structure)
        identifier = f"{args.cif.stem}_{len(frames):05d}"
        atoms.info = {"structure_id": extxyz_string(identifier), "parent_id": extxyz_string(args.cif.stem)}
        frames.append(atoms)
        if len(frames) == target:
            break

    write(args.out, frames, format="extxyz", write_results=False)
    report = {
        "requested": args.count,
        "generated": len(frames),
        "counts_per_parent_site": counts,
        "repeat": args.repeat,
        "seed": args.seed,
        "warning": "Rounded occupancy; no symmetry deduplication, relaxation, or DFT labels.",
    }
    if len(frames) < target:
        report["shortfall"] = "Sampling attempt limit reached."
    elif target < args.count:
        report["shortfall"] = "All distinct assignments at the rounded site counts were generated."
    Path(args.out + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Generated {len(frames)} of {args.count} requested configurations with no energy labels.")
    if "shortfall" in report:
        print(report["shortfall"])


if __name__ == "__main__":
    main()
