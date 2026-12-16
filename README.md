# Modeling chemical disorder in Zintl phases

[Open Tasks 3 and 4 in Colab](https://colab.research.google.com/github/Reyhanehnav22/zintl-four-models/blob/main/Zintl_Tasks_3_4.ipynb) · [Open the five-model comparison in Colab](https://colab.research.google.com/github/Reyhanehnav22/zintl-four-models/blob/main/Zintl_Four_Models_Visible_GNN.ipynb)

The first notebook runs the public Ag–Pd example on CPU by default. Choose `research` in the first cell for project data. The second notebook compares the five models on a labeled dataset.

**Start here for Sparks–Gorai Tasks 3 and 4** · [Input format, training and temperature screening](START_HERE.md)

After installing the requirements and preparing your periodic structures and reference energies, run `python run_zintl.py zintl.json first_run`. The default configuration trains the chemical motif ensemble and reports validation metrics. For temperature screening, supply a compatible parent library and a target composition as shown in [the public example](example/check.json). Project-specific Zintl accuracy and transition temperatures remain unverified.

[Chemical arrangement study and validation curves](ARRANGEMENTS.md)

[Tasks 3 and 4 — methods, results, limitations and replay](STUDY.md) · [Frozen partitions](PARTITIONS.md)

This project implements parts of the Gorai–Sparks proposal for learning how local structural motifs affect the energetics of disordered Zintl phases. Its main model is a motif-based graph neural network. It softly assigns each atomic environment to learned motif archetypes and passes messages using motif populations, co-occurrence, distances, and shared ligands across periodic boundaries. Four atom-level baselines (MPNN, weighted MPNN, an equivariant e3nn GNN, and official MACE) use the same data split for comparison.

[Formation energies, competing phases and motif contributions](START_HERE.md#formation-energies-and-competing-phases)

## How the code maps to the proposal

| Proposal stage | Current implementation |
| --- | --- |
| **Task 1 · Prototype selection** | Start with a supplied parent CIF. Database mining and automatic Wyckoff-based prototype classification remain external. |
| **Task 2 · Ordered and disordered DFT data** | Generate four candidate supercells of 50–100 atoms by default and filter symmetry-equivalent arrangements. After external VASP relaxation, import the converged geometry and total energy for each candidate. |
| **Task 3 · Motif-based energy model** | Refine four archetypes on training structures, learn soft assignments and motif interactions, and compare the motif GNN against four baselines. Independently fitted motif models estimate energy spread. Separate labeled families support interval calibration. |
| **Task 4 · Temperature-dependent screening** | Enumerate symmetry orbits on one mobile sublattice, including multiple substituting species. Compare equal-size templates of identical composition and report occupations, motif statistics and configurational free energies. |
| **Task 5 · DFT validation loop** | Rank candidate structures using model disagreement and motif novelty to form a queue for external DFT. Return converged labels to the next training round. |

The workflow has been tested with public data. The project still needs its research DFT dataset for assessment of energy accuracy, uncertainty calibration, and transition temperatures. The five-model notebook includes the model code and the upstream MACE source and license.

## Train on your dataset

For already-relaxed Zintl structures with DFT energies, use `run_pipeline.py` to prepare a shared split and train all five models. If you have individual VASP outputs, use [the DFT collection workflow](#optional-configuration-workflow-and-packaging) first.

```bash
python run_pipeline.py labeled.xyz --new-campaign --group-key parent_id --out results/full_run
```

Read the [frozen partition protocol](PARTITIONS.md) before retraining. Reserve external calibration with `--calibration calibration.xyz` at initialization. Pass `--previous results/full_run/data` with additions only for the next round, replacing `--new-campaign`.

Include `--group-key parent_id` when the structures carry a parent-family ID. This keeps supercells from the same family together.

Use an ordered, fully periodic extended XYZ file with a unique `structure_id` for each record and a finite reference energy in electronvolts. The default key is `REF_energy`, in total eV per cell. Use `--energy-key KEY` for another key and `--per-atom` when the source reports eV/atom. Preparation multiplies per-atom labels by the number of atoms to write canonical cell targets. Use the same DFT protocol and energy reference across all frames. For numeric-looking IDs whose leading zeros are meaningful, store them as string metadata in ASE extended XYZ.

The automatic split holds out reduced compositions. With `--group-key parent_id`, every connected composition and family component stays in one partition, even if a family spans multiple compositions or a composition spans multiple families. The default split reserves about 20% of components for test and then 20% of the remainder for validation. It requires at least five independent components and at least one training structure containing every element. If the seeded draw misses an element, preparation solves a binary assignment with the same component counts and element coverage. That solver uses only group membership and species. If the dataset is from one parent or one composition, establish a grouping and holdout protocol suitable for that research question before fitting.

For the five-model notebook in Colab, use Python 3.12 and run the notebook in order. Set the dataset path or upload one file in the data cell, confirm the energy and grouping settings, then run each model. `BACKEND = "auto"` selects CUDA when an NVIDIA device is visible. The pinned CUDA 12.4 wheel is intended for compatible devices such as T4, L4 and A100. CPU is available for smoke checks or fitting. Each model run requires a fresh output directory.

For Linux CPU execution outside Colab, use a fresh Python 3.12 environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.5.1+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python check_local.py --out local_check.json

python prepare.py taylor_labeled.xyz --new-campaign --out data
python train.py --model mpnn --device cpu --out results/mpnn
python train.py --model weighted --device cpu --out results/weighted
python train.py --model equivariant --device cpu --out results/equivariant
python mace_run.py --device cpu --out results/mace
python train.py --model motif --device cpu --out results/motif
```

For CUDA, use the `torch==2.5.1+cu124` wheel from `https://download.pytorch.org/whl/cu124` and pass `--device cuda`. The notebook runs an actual e3nn tensor product and backward pass on the selected device before training. The five models share the split, cutoff and held-out metric definitions. Custom defaults are width 32, depth two, a 5 Å cutoff and at most 100 epochs. MACE uses two interactions with `32x0e + 32x1o`, angular order through 2 and correlation order 3. Optimizers, losses, MACE's parameter count and checkpoint criteria differ across architectures.

## Audit findings and changes

### Periodic graphs and model math

- **`train.py` and `prepare.py`.** Both validate nonempty periodic cells, finite geometry, IDs and labels. The shared loader checks CSV membership, reduced formula and energy against each XYZ frame, checks composition and family separation, and verifies training element coverage before fitting. Preparation accepts standard ASE `energy` values stored in the calculator results and writes the same labels under `REF_energy`. It round-trips string IDs and removes upstream MACE weighting and isolated-atom tags so those metadata cannot change the fit.
- **Directed edges and batching.** The ASE neighbor list enumerates distinct periodic images within the cutoff, including nonzero images of the same atom. For receiving atom $i$, sending image $j$ and lattice shift $S$, the edge vector is $\mathbf r_j-\mathbf r_i+S C$, with lattice vectors stored as rows of $C$. Overlapping atoms fail validation. Batching offsets both edge index arrays and records each node's graph, keeping messages within their own structures. MACE uses its own matscipy neighbor path and its own edge orientation convention.
- **`models.py`, MPNN and Weighted MPNN.** Both form scalar messages from the receiver, sender and 16 Gaussian radial features and pool by receiver. The cosine cutoff multiplies each edge message and goes to zero with zero slope at the cutoff. The weighted variant multiplies by a learned sigmoid of the same invariant inputs. The denominator is the sum of geometric cutoff weights, floored at one. This preserves edge attenuation by the learned gate and gives zero pooled messages for empty neighborhoods. Both retain residual node updates.
- **`models.py`, equivariant GNN.** Even scalars initialize the atomic features. The edge tensor product couples sender features to $Y_l(\hat{\mathbf r}_{ij})$ for $l=0,1,2$ using radial weights that depend only on distance. Its result has the declared even-scalar, odd-vector and even-rank-two irreps. The quadratic node tensor product uses the same O(3) coupling rules on pooled features. SiLU acts on even scalars and each nonscalar irrep copy is gated by one invariant scalar across all $2l+1$ components. The revision makes those activation and gating paths explicit and preserves the existing checkpoint layout. The energy head reads even scalars and all three models average atomic contributions to predict eV/atom. Accordingly, replicating a cell preserves the prediction up to floating-point error.

### Fitting and metrics

- **Custom fitting in `train.py`.** Standardization uses the training mean and population standard deviation. Constant training targets use a unit scale. Smooth L1 with AdamW and cosine learning-rate decay fits standardized eV/atom. Batches follow the configured size and include the short final batch. The epoch loss is averaged over structures, and nonfinite loss or gradients raise an error. Early stopping uses validation MAE in eV/atom with a patience of 20 epochs. The best validation weights are saved atomically, reloaded for test inference and exported with their normalization and training elements. The post-fit diagnostic evaluates a rotation and a reflection.
- **Official MACE in `mace_run.py`.** The published CLI instantiates `ScaleShiftMACE` and fits total cell reference energies. Its energy loss averages squared per-atom errors, $(E_{\rm pred}-E_{\rm ref})^2/N^2$, across configurations. The elemental reference coefficients minimize the squared error between training cell energies and the composition count matrix times those coefficients. These offsets follow the supplied target convention. The interaction readout is unscaled. Interaction normalization uses the mean directed neighbor count over all training atoms. The pinned weighted loss accesses computed forces even when their weight is zero. The wrapper enables those derivatives to satisfy the official API, disables nonenergy reference keys and sets the force weight to zero. The upstream force columns use masked placeholders. The reported project metrics use only reference energies. The wrapper caps the training batch at the number of available training records and the official trainer shuffles and drops an incomplete training tail. It uses equal-sized validation batches so summing batch means gives the same checkpoint ordering as per-structure validation MSE. Test inference is run afterward using the exported official `.model` through the ASE calculator.
- **Shared reporting in `ranking.py` and `train.py`.** MAE is the mean absolute error per structure and RMSE is the square root of the mean squared error, both in eV/atom. R² is `null` for a constant target or a single observation. Tolerance-based ties use $10^{-8}$ eV/atom. Top-1 gives expected success across all tied predicted minima. Top-5 uses the exact probability of drawing at least one true minimum when places at the cutoff are tied. Regret is the expected selected energy minus the reference minimum. Relative MAE centers predictions and references independently within each composition. Spearman uses average ranks for exact ties and skips effectively constant groups. Ranking statistics are macro-averaged over eligible compositions, and singleton, unrankable and rankable groups are reported. The metrics include uniform random ranking baselines and the fractions within 0.05 and 0.10 eV/atom. Recall at ten reports the expected overlap between predicted and reference top-ten sets under independent uniform tie-breaking, divided by ten. It covers only compositions with more than ten structures and reports their count. Removed unused grouped minibatching, since the current objective is energy regression.

### Optional configuration workflow and packaging

- **`supercells.py`.** With default settings, the generator chooses a diagonal repeat with 50–100 atoms and requests four random arrangements. Repeat selection prioritizes lower maximum site-occupancy rounding error, then a lower condition number of the supercell lattice. Largest-remainder rounding preserves the number of copies of each site. A species-aware periodic structure comparison rejects symmetry-equivalent candidates at the tolerances recorded in the output report. If fewer than four candidates are found in the default mode, the command fails without writing a partial dataset. Use `--repeat A B C` and `--count N` for explicit sampling. Sites with actual vacancies require a separate occupancy policy.
- **`screen.py`.** Each candidate is checked for geometry, a unique ID and element coverage when checkpoint metadata is available. Custom predictions use the saved normalization. MACE uses its exported model precision and divides cell energy by atom count. The CSV and its ensemble summary group by parent and reduced composition. Their spread is descriptive of the sampled configurations.
- **`requirements.txt` and notebook.** Pinned the numerical and upstream packages tested together on Python 3.12. The notebook installs the appropriate PyTorch wheel in an isolated runtime and checks package consistency, keeping Colab's preinstalled Torch, NumPy and associated packages out of the training environment. Visible source cells match the standalone project files. Each model writes held-out predictions and metrics, and the notebook exports a comparison only after all five complete.

```bash
python supercells.py parent.cif --out candidates.xyz
python screen.py candidates.xyz results/weighted/model.pt --device cpu --out screening.csv
python screen.py candidates.xyz results/mace/zintl_mace.model --mace --device cpu --out mace_screening.csv
```

For the proposal's DFT dataset, relax each candidate externally. To ingest VASP relaxations, make a CSV with columns `structure_id,vasprun` and one path to `vasprun.xml` or `vasprun.xml.gz` for each candidate ID. Relative paths are resolved from the CSV directory.

```bash
python collect_dft.py candidates.xyz dft_runs.csv --out labeled.xyz
python run_pipeline.py labeled.xyz --new-campaign --group-key parent_id --out results/full_run
```

The collector checks convergence and matches each VASP starting geometry to its candidate before recording the final relaxed geometry and total energy. To start from an existing labeled extended XYZ, run `run_pipeline.py` directly. Pass `--energy-key KEY --per-atom` for a source labeled in eV/atom. Use a single compatible DFT protocol and energy convention across the full dataset, including any ordered records you merge. The pipeline trains all five models and writes shared-split metrics and a comparison JSON.

## Motif graph and temperature screening

The experimental motif GNN starts with four ideal coordination environments: tetrahedral, octahedral, trigonal bipyramidal and square planar. For each atom, a soft first-shell filter weights the periodic neighbors. Gaussian bins encode neighbor-distance ratios and pairwise angle cosines. The model combines a coordination mismatch with Sinkhorn approximations to entropy-regularized transport between histograms. Learnable prototypes, channel weights and priors turn dissimilarities into fixed-softness motif assignments.

Average assignment weights define motif populations. Products of neighboring assignments, weighted by the radial cutoff, give motif-pair co-occurrences. The motif GNN sends messages between motif nodes using co-occurrences, mean edge distances and effective shared-ligand counts. A ligand is shared only if both centers connect to the same Cartesian periodic image, checked by closing the displacement triangle within 0.0001 Å. Smooth first-shell weights turn that shared-neighbor list into an effective count. It fits population-weighted motif energies, pair energies and an elemental baseline on the same labels and held-out splits as the comparison models.

```bash
python screen.py candidates.xyz results/full_run/motif/model.pt --device cpu --out motif_screen.csv
python temperature.py motif_screen.csv --temperature 300 600 900 --equal-degeneracy --out temperature_results
```

Temperature screening accepts one parent, composition and atom count per run. It converts predicted eV/atom to eV per configuration for the Boltzmann factor. Supply a `degeneracy` column with known multiplicities, or use `--equal-degeneracy` to explicitly assume equal weights. The outputs contain probabilities, configurational free energy relative to the minimum energy in the sampled set, and weighted averages of motif fractions and co-occurrences. Assignment softness is a model setting distinct from the physical temperature. The result describes the supplied finite ensemble. The model uses one training-refined template for each of the four archetypes. Expanded motif sets, entropy annealing, discrete corner/edge/face annotations, UBEM and validated transition temperatures remain future work.

## Motif dictionary, uncertainty and DFT selection

The ideal archetypes seed the motif dictionary. The initializer updates normalized angle, radius and coordination descriptions using only training geometries with fractional memberships. An ideal-template pseudo-observation anchors each type. Then the training objective refines the prototypes jointly with the message network. Each motif fit records its descriptor bins, initial training-site support and final prototypes in `motif_dictionary.json`.

```bash
# This example assumes the initial run reserved calibration.xyz.
python motif_ensemble.py fit --data results/full_run/data --out results/ensemble
python motif_ensemble.py score --data results/full_run/data --ensemble results/ensemble \
  --candidates candidates.xyz --calibration results/full_run/data/calibration.xyz --group-key parent_id \
  --top 10 --out results/active_round
python temperature.py results/active_round/candidate_scores.csv \
  --energy-key mean_eV_atom --temperature 300 600 900 \
  --equal-degeneracy --member-interval 0.90 --out ensemble_temperature
```

The ensemble fits the same motif architecture with different seeds on a frozen split. Omit `--calibration` to rank by raw spread and structural novelty without prediction intervals. To calibrate a Gaussian spread multiplier, provide real energy labels from a separate calibration set whose formulas and families are absent from training, early stopping and testing. Specify the same group key as the fitted partition and match its energy convention. The report includes sample counts, nominal coverage, observed coverage and mean absolute coverage error on the test split. The latter averages coverage errors over nine nominal levels from 10% to 90%.

Candidate priority averages three percentile ranks: ensemble energy standard deviation, nearest training distance in co-occurrence and ligand-sharing features, and motif-population convex-hull violation. The queue is a ranked list of proposed external DFT jobs. After obtaining real labels, submit the additions with `--previous` as described in the partition protocol. For temperature screening, filter the candidate table to one parent, composition and atom count. The optional member interval propagates each model’s configuration energies together and reports empirical ensemble quantiles. It uses the ensemble-average motif descriptors and does not inherit the Gaussian calibration multiplier.

## Test the value of shared-ligand features

Run the motif GNN twice per seed on one frozen split. Both fits use the same initialization seed, data order, hyperparameters and validation checkpoint criterion. The ablated fit skips the periodic ligand join and passes zero for its sharing features. Distance and motif co-occurrence still enter both models. Checkpoints record the setting and prediction uses it automatically.

```bash
python run_ligand_ablation.py --data results/full_run/data --seeds 42 43 44 --out results/ligand_ablation
```

`paired_comparison.csv` reports MAE, RMSE, Top-1 and Recall@10 for each seed and the difference (with minus without). A negative error difference favors sharing. A positive ranking-score difference favors sharing. Undefined ranking metrics remain blank. The script checks exact agreement of held-out structure IDs and reference labels and records the split fingerprint and training options.

## Verification

| Scope | Executed checks |
| --- | --- |
| Environment and notebook | Fresh Linux Python 3.12 CPU environment, `pip check`, an e3nn tensor product backward pass, notebook format validation, and local IPython execution of all notebook code cells with a file path for dataset input. |
| Periodic geometry | Compared ASE against explicit lattice-image enumeration on 16 real JARVIS Ca–Ge cells. The 2,384 directed edges included 274 nonzero periodic self-images. All matched, with maximum edge-vector error of about $2.4\times10^{-7}$ Å after float32 conversion. The official MACE neighbor builder matched the ASE directed image multiset for these cells. |
| Custom GNNs | Verified rotation, reflection, atom and edge permutations, periodic wrapping, supercell replication, empty neighborhoods, cutoff masking, disjoint batching, nonzero gradients and AdamW updates. `local_check.json` records the actual CPU run with unlabeled geometry. Original checkpoint layouts loaded strictly and reproduced the original forward outputs within numerical tolerance. |
| Energy fitting and evaluation | All four models completed a CPU smoke fit using published DFT formation energies and the same 12 train, 1 validation and 3 test structures. Verified checkpoint export, finite metrics, prediction alignment and comparison export. An additional two-epoch equivariant fit reproduced its three held-out predictions after checkpoint reload. A two-epoch official MACE fit completed four optimizer steps. MACE energy predictions passed held-out rotation, inversion, lattice reimaging and atom permutations, and differed by at most $1.59\times10^{-7}$ eV/atom on a doubled cell. |
| Ranking and optional workflows | Checked tie probabilities on real CaGe₂ labels, split integrity and unseen-element handling, mixed CIF assignment counts, and screening with all four fitted checkpoints. Screening the three held-out geometries without labels reproduced the evaluation predictions to within $3.0\times10^{-9}$ eV/atom. |

The same JARVIS subset was used for a one-epoch CPU workflow test of all five models. The motif GNN passed rotation, atom-permutation and replicated-cell checks and produced nonzero gradients through its matching and message layers. Configuration probabilities from the temperature script matched an independent Boltzmann calculation on published reference energies. These are implementation checks. A separate two-seed CPU run refined the motif dictionary, fit an uncertainty scale on two genuine records from one separate CaGe₃ composition, and ranked four unlabeled supercells. The calibration sample is too small to establish predictive coverage. Periodic shared-ligand counts matched explicit enumeration on a public JARVIS crystal, and the new sharing weights received gradients in the motif network. Older motif checkpoints remain readable with sharing weights set to zero.

The smoke data came from the December 2022 JARVIS-DFT release. The selection used every record with exactly Ca and Ge, at most 24 atoms, and a finite `formation_energy_peratom` label. The default seed was 42. The Figshare ZIP file ID is `38521619` and its SHA-256 is `d4c64660e9e1fa45c82bd8868a96ec10162195eed69636445972c05550d8d0d6`. The notebook contains no DFT labels or smoke scores. The project includes no research dataset. [JARVIS-DFT dataset](https://doi.org/10.6084/m9.figshare.6815699) · [JARVIS-DFT paper](https://doi.org/10.1038/s41524-020-00440-1)

**Pending verification** includes Colab's hosted upload and CUDA execution, the separate optional V3 archive check, full-size training and all performance claims on your research dataset. The JARVIS fits were short implementation checks. Use energy predictions within a common composition and reference convention for configuration ranking. Force or stress validation would require corresponding reference data.
