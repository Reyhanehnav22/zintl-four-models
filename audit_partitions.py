"""Integration audit. Run with the unmodified 16-frame JARVIS Ca-Ge fixture and a new directory."""
import argparse
import itertools
from pathlib import Path
import shutil
import subprocess
import sys

from ase.io import read, write
import pandas as pd

from prepare import connected_groups, grouped_split
from partitions import check_components, describe, digest, eligible, verify
from motif_ensemble import score
from train import load


def reject(label, fn, reason):
    try:
        fn()
    except ValueError as exc:
        assert reason in str(exc), exc
        print("PASS", label, str(exc))
    else:
        raise AssertionError(f"Unexpected acceptance: {label}")


def run(script, *args):
    command = [sys.executable, str(Path(__file__).with_name(script)), *map(str, args)]
    print("RUN", *command, flush=True)
    subprocess.run(command, check=True)


def audit(source, work):
    work.mkdir(parents=True)
    x = read(source, ":")
    assert len(x) == 16 and x[11].info["structure_id"] == "JVASP-129849"
    for j, a in enumerate(x):
        a.info["parent_id"] = "bridge" if j in (0, 7) else "P" + str(j)
        a.info["REF_energy"] = a.info.pop("JARVIS_formation_energy_peratom") * len(a)
    key = "parent_id"
    fit, cal = x[:-2], x[-2:]
    assert {a.get_chemical_formula() for a in [x[0], x[3]]} == {"CaGe2", "Ca2Ge4"}
    for mode in (None, key):
        rows = pd.DataFrame(describe(fit, mode, "train"))
        groups = connected_groups(rows.composition, rows.group)
        assert groups[0] == groups[3]
        if mode:
            assert groups[0] == groups[7] == groups[3]
        for seed in range(100):
            for left, right in itertools.combinations(grouped_split(fit, groups, seed), 2):
                for col in ("composition", "group"):
                    assert set(rows[col][left]).isdisjoint(rows[col][right])
        print("PASS 100 seeds", mode, "components", len(set(groups)))

    write(work / "fit.xyz", fit)
    calibration = work / "cal.xyz"
    write(calibration, cal)
    opts = ["--group-key", key]
    initial = ["--new-campaign", "--calibration", calibration, *opts]
    full = work / "five"
    run("run_pipeline.py", work / "fit.xyz", *initial, "--out", full, "--epochs", 1, "--threads", 1)
    data = full / "data"
    manifest = verify(data)
    df = pd.DataFrame(manifest["members"] + manifest["calibration"])
    for a, b in itertools.combinations(df.split.unique(), 2):
        for col in ("structure_id", "composition", "group"):
            assert set(df[df.split == a][col]).isdisjoint(df[df.split == b][col])
        print("PASS disjoint IDs/compositions/parents", a, b)
    for part in ("train", "validation", "test"):
        ids = sorted(df[df.split == part].structure_id)
        assert sorted(a.info["structure_id"] for a in read(data / (part + ".xyz"), ":")) == ids
        print(part, ids)
    assert ids == ["JVASP-129849"]
    for name in ("mpnn", "weighted", "equivariant", "mace", "motif"):
        pred = pd.read_csv(full / name / "predictions.csv")
        assert sorted(pred.structure_id) == ids
        print("PASS test IDs", name, ids)
    for j in (0, 11, 12):
        for field in ("composition", "group"):
            row = manifest["calibration"][0].copy()
            row[field] = manifest["members"][j][field]
            reject(f"calibration {field} vs {j}", lambda: check_components(manifest["members"]+[row]),
                   "Protected component")

    def alias(j, sid, parent=None):
        a = x[j].copy()
        a.info = dict(structure_id=sid, parent_id=parent or x[j].info[key])
        return a

    for a in (alias(0, "renamed"), alias(0, "permuted")[::-1], alias(0, "larger").repeat((2, 1, 1))):
        reject(a.info["structure_id"], lambda: eligible(data, [a], key), "Crystallographic duplicate")
    # First row only reaches the test family through the second row.
    bridge = [alias(0, "indirect", "new"), alias(11, "direct", "new")]
    reject("transitive", lambda: eligible(data, bridge, key), "indirect")
    damaged = work / "damaged"
    shutil.copytree(data, damaged)
    with (damaged / "train.xyz").open("a") as out:
        out.write("\n")
    reject("changed training data", lambda: load(damaged, 5), "Changed campaign")
    # Hold back two distinct real training polymorphs for two successive additions.
    base = work / "base.xyz"
    write(base, [a for j, a in enumerate(fit) if j not in (3, 5)])
    prev = work / "r0"
    run("prepare.py", base, *initial, "--out", prev)
    assert digest(prev / "test.xyz") == digest(data / "test.xyz")
    for number, j in enumerate((3, 5), 1):
        folder = work / f"r{number}"
        ens = work / f"ens{number}"
        run("motif_ensemble.py", "fit", "--data", prev, "--out", ens, "--epochs", 1,
            "--seeds", 42, 43, "--threads", 1)
        def select(a, label, group=key, external=calibration):
            pool = work / f"pool{number}-{label}.xyz"
            write(pool, a)
            out = work / f"score{number}-{label}"
            score(argparse.Namespace(data=prev, ensemble=ens, out=out, device="cpu", batch=16,
                  threads=1, calibration=external, candidates=pool, group_key=group,
                  energy_key="REF_energy", per_atom=False, coverage=.9, spread_floor=.001, top=10))
            return pd.read_csv(out / "dft_queue.csv")
        for idx in (11, 12, 14):
            reject(f"round {number} protected alias {idx}",
                   lambda: select(alias(idx, "alias", "different"), str(idx), external=None), "Protected component")
        reject("parent only", lambda: select(alias(j, "parent", "P11"), "parent"), "Protected component")
        reject("wrong key", lambda: select(alias(j, "wrong"), "wrong", "structure_id"), "Grouping key")
        reject("missing key", lambda: select(alias(j, "none"), "none", None), "Grouping key")
        reject("changed calibration", lambda: select(alias(j, "swap"), "swap", key, base), "Calibration must")
        reject("same ID", lambda: select(x[11], "old"), "already in")
        reject("duplicate in pool", lambda: select([alias(j,"a"),alias(j,"b")], "dup"), "duplicate")
        sid = x[j].info["structure_id"]
        queue = select(alias(j, sid), "ok")
        assert list(queue.structure_id) == [sid]
        addition = work / f"add{number}.xyz"
        write(addition, x[j])
        run("prepare.py", addition, "--previous", prev, *opts, "--seed", 1, "--out", folder)
        assert digest(folder / "partition_manifest.json") == digest(prev / "partition_manifest.json")
        for filename in manifest["fixed"]:
            assert digest(folder / filename) == digest(data / filename)
        split, _, _ = load(folder, 5, make_graph=False)
        assert set(split[split.split=="train"].structure_id) == set(pd.read_csv(prev/"split.csv").query(
            "split == 'train'").structure_id) | {sid}
        run("train.py", "--model", "motif", "--data", folder, "--epochs", 1, "--device", "cpu",
            "--threads", 1, "--out", work / f"refit{number}")
        assert list(pd.read_csv(work / f"refit{number}/predictions.csv").structure_id) == ids
        print("PASS round", number, "added", sid, "test SHA256", digest(folder / "test.xyz"))
        prev = folder
    print("PASS complete")


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
