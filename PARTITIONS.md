# Partition protocol for Zintl active learning

## Scientific methodology

We assign each ordered configuration to its reduced empirical Hill formula and, when available, a stable parent identifier. Each configuration connects its formula and parent in a bipartite graph. Without parent metadata the formula serves as both labels. The indivisible sampling unit is the connected component, including transitive links. This measures generalization to unseen compositions and, with reliable parent labels, unseen parent families. A new split reserves 20% of components for testing and 20% of the remainder for validation, rounded up at each step. The training set must cover all elements. External calibration configurations are reserved separately before fitting. No ID, formula or enabled family may cross these roles.

The initial campaign manifest contains the grouping key, original assignments, seed (unknown on migration), calibration membership, original duplicate pairs and SHA-256 digests of the fixed files. Each round copies this manifest unchanged, stores the previous round record's digest and seals the current training XYZ, split CSV and manifest. Before fitting we verify current file hashes and original assignments. Candidate screening uses the same grouping key even if calibration intervals are omitted. For a proposed batch we rebuild components over the full history, calibration and all pending rows together. We reject the entire batch if a component touches a protected role, an ID repeats, or a duplicate geometry is found. Labeled additions undergo the same checks after relaxation. Only training grows. Candidate ranking, energy losses, architectures and temperature formulas are unchanged.

Within each reduced formula, pymatgen StructureMatcher compares periodic species and sites with primitive reduction, supercell attempts, no volume rescaling, fractional lattice tolerance 0.0001, normalized site tolerance 0.0001 and angle tolerance 0.01 degrees. Site tolerance is relative to the average free length per atom. Historical equivalents within a partition are reported in the manifest and retained to preserve membership. Review those pairs before interpreting sample counts. New equivalents, including within a single incoming pool, are rejected. This is a geometric equivalence check, not a similarity-based prototype split.

## Commands

Use one of these initializations. Use the same group key on every invocation, or omit it throughout for formula-only grouping. Reserve calibration at initialization if needed. The calibration XYZ must be distinct from the main labeled input. Keep stable IDs, consistent energy conventions and the original metadata across relaxations.

```bash
# Preserve an existing pre-manifest split by sealing a separate copy.
python partitions.py original/data --out sealed/data --group-key parent_id --calibration calibration.xyz

# Alternatively start an independent campaign with fresh data.
python run_pipeline.py labeled.xyz --new-campaign --out round0 --group-key parent_id --calibration calibration.xyz
```

For the migrated case substitute sealed/data for round0/data. Legacy files must have the original group column and consistent metadata. Existing ensembles require refitting because the fingerprint includes both manifest and round record.

```bash
python motif_ensemble.py fit --data round0/data --out ensemble0
python motif_ensemble.py score --data round0/data --ensemble ensemble0 --group-key parent_id \
  --calibration round0/data/calibration.xyz --candidates candidates.xyz --out selection0

# Supply only newly labeled and relaxed structures after external DFT.
python run_pipeline.py additions1.xyz --previous round0/data --group-key parent_id --out round1
python run_pipeline.py additions2.xyz --previous round1/data --group-key parent_id --out round2
```

Use a new output directory each time. Resolve rejected rows and rerun with a clean batch. Never pass a combined dataset as additions. Changing the training seed does not redraw partitions with --previous. In Colab, set PREVIOUS_DATA to the prior data directory for an extension and choose a new DATA_DIR and output path. CALIBRATION is for initialization only.

## Limits and reproducibility

- Archive the initial manifest digest and round records independently. Read-only files and hashes detect accidental edits. A writer with filesystem control can replace both data and seals. There is no global registry, external signature or protection against starting a separate campaign, branching from an older round, or concurrent modification. Keep one authoritative round history.
- Parent IDs must be curated. Different structures with unrelated metadata or distortions beyond tolerance can escape matching. Checks within a composition can require quadratic work. This protocol assumes ordered periodic structures and a common DFT convention.
- Withhold test results from model development. Software isolation of records cannot prevent tuning to repeatedly viewed test metrics. Shared folds do not imply identical minibatch order.
- Run `python audit_partitions.py /path/to/jarvis_ca_ge_smoke.xyz /new/audit/directory` using the pinned CPU environment and the audit bundle's 16-frame fixture in its original order. Fixture SHA-256 is `b372536a6d509b2e51b4224e76430ad47a53e849adb2b0ff76de7ff272d0933c`. Public JARVIS formation energies supply all targets. Controlled parent IDs exercise the grouping logic. The two additions replay existing labels that were held back from training. No new DFT calculation or prediction-accuracy claim is involved.
