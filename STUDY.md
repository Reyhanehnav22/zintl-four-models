# Sparks–Gorai Tasks 3 and 4 · review notes

Scope follows CDSE_disorder_2.pdf, pp. 10–13, especially Eqs. 1–2 and Fig. 9. This branch is a research prototype. No independent disordered Zintl benchmark, paired relaxation series, electronic properties or measured transition labels were supplied. No synthetic energies were used.

## Stage 0 · partition integrity

Main (3f1a1e1) grouped reduced compositions and optional parents for a split. The review adds persistent connected components, external calibration reservation, duplicate checks and training-only extension. See [protocol](PARTITIONS.md), partitions.py lines 40–123 and 125–205. Live XYZ metadata must match. Store the initial manifest digest independently and export ZINTL_MANIFEST_SHA256 on later runs. Local files alone cannot protect against deliberate replacement of both data and hashes. Different campaigns require different pins.

JARVIS Ca–Ge, 16 records, formation energy per atom. Parent IDs are controlled test metadata, not measured provenance. audit_partitions.py lines 34–146 covers seven groups of checks. Reduced formulas including CaGe2/Ca2Ge4 and parent grouping passed 100 seeds per mode. Pairwise disjointness passed all six role pairs. Five training paths agreed on test JVASP-129849. Calibration key and data substitution, changed IDs, transitive bridges and crystallographic equivalents were rejected. Two retrains admitted JVASP-78706 then JVASP-36374 while retaining test SHA256 a35c597b1e2a9050e300b6ca3052d1deb12bb7b4d9c4620f0a8856a650fe4d1f. check_acquire.py repeats candidate checks with the new model. A pool with a single eligible candidate tests admission only. Historical within-role duplicates remain. Unknown parents, loose similarity across families, repeated inspection of held-out metrics and transformations beyond matching tolerance remain risks. Preserve an independent future blind set.

## Stage 1 · Task 3 mapping

| Proposal | Starting implementation | Review implementation and limits |
|---|---|---|
| Motif dictionary and near equivalence | motif_model.py 19–72,129–199. Tetrahedral, octahedral, trigonal bipyramidal and square planar seeds, soft local histograms, refinement | sparks_model.py 33–76 adds weighted length moments and chemical centroids from training only. Four types remain. No automatic discovery of new motifs from Tasks 1–2. |
| Annealed, sparse assignments | Fixed assignment temperature | sparks_model.py 30–59,128–137. Positive learned weights, prior, entropy penalty. Encourages concentration without enforcing zeros. |
| Motif graph and Eq. 2 | Learned pooled energy, periodic sharing and weighted messages | sparks_model.py 77–127 exposes motif terms, symmetric interactions and two-shell SRO. Smooth sharing bins approximate topology. No exact corner/edge/face classifier. |
| UBEM, outliers, relaxation bias | Original model objectives retained | Directional penalty plus robust residual and upper screening proxy. The proposal specifies a direction, no unique loss. This variant gives no certified bound. Paired unrelaxed/relaxed correction and targeted DFT remain pending. |
| Uncertainty, acquisition | motif_ensemble.py 90–115,194–219 | Independent matching and energy parameters per member. Scale on a separate calibration role. acquire_sparks.py applies the same three ranks. No new DFT acquired. |
| Interpretation and datasets | Existing graph descriptors | Per-member terms saved with IDs. task4.py outputs SRO and motif curves. Empirical property correlations, new labeled disordered ensembles, systematic data-efficiency curves and transfer across chemistries remain pending. |
| Comparisons | Five original models including atom-only controls | task3.py 18–147 and run_baselines.sh. Fixed hard geometric labels fused with an atom MPNN are AMDNet-style only. Binary ideal fcc CE is lattice-specific. No Zintl CE fitted. |

Let c be the cosine cutoff and u=c sigmoid((1.25−d/d_min)/0.06). Degree D=Σu. The division by six scales coordination relative to the octahedral seed. It is unrelated to stoichiometry. L contains the u-weighted mean and standard deviation of bond lengths divided by cutoff. C concatenates the central one-hot species with u-weighted neighbor fractions. Train-only weighted means use initial assignments. With positive softplus weights,

    d_ik = α[(D_i/6−μ_k)² + λL ||L_i−L_k||²] + βWθ + γWr + λC ||C_i−C_k||²
    W = Σπ_ab [|x_a−x_b| + 0.1 log(π_ab / (p_a q_b))]
    a_ik = softmax_k((b_k−d_ik)/τ),   τ = 0.6 × 0.25^(epoch/(epochs−1))
    w_k = Σ_i a_ik/N,   S^r_kl = Σ_edges in r c_ij a_ik a_jl / max(Σ_edges in r c_ij, 1e−8)

W uses 20 log-Sinkhorn iterations with 1e−8 input floors. The two radial shells split at 0.7 times the 5 Å cutoff. Empty shells contribute zero. Assignment temperature is a training schedule. Physical temperature enters through configuration weights. For train-only energy mean μ and standard deviation σ, y=(e−μ)/σ,

    f = B + Σ_k w_k ε_k + Σ_{k<l} w_k w_l J_kl + Σ_rkl S^r_kl φ^r_kl
    e_pred = μ + σ f
    loss = mean SmoothL1(f,y) + 0.25 mean max(y−f,0)² + 0.005 mean_i H(a_i)/ln(4)

B is the mean learned element offset. J is symmetrized with zero diagonal. The decomposition is context dependent and nonunique. Files terms-*.npz contain baseline including μ, site, upper-triangle pair and phi in eV/atom. Reconstruction checked to 2e−6 absolute tolerance plus NumPy relative tolerance. AdamW uses cosine scheduling, initial rate 0.002, gradient norm cap 5. Removing J or Φ removes that explicit term only. Other graph channels can still carry correlations. Fixed control changes both assignment and readout. The CE fits intercept, mean spin (Ag +1, Pd −1) and four shell averages of spin products with ridge 1e−6, requiring 12/6/24/12 neighbors.

Calibration scale s is the square root of the family-average mean squared standardized residual using sample SD floored at 0.001 eV/atom. ECE averages absolute central Gaussian coverage errors over 10% through 90% in 10-point steps. Priority is the mean ascending midrank divided by pool size for raw spread, nearest training distance of concatenated [P, P·sharing/(1+sharing)] and motif hull deviation. Sharing is part of the second criterion. Existing acquisition logic is preserved.

## Stage 2 · numerical evidence

[icet tutorial database](https://gitlab.com/materials-modeling/icet/-/tree/master/examples/tutorial) SHA256 pinned by alloy_data.py. Mixing energies in eV/atom, 625 Ag–Pd decorations on a common fcc lattice. Formula-only split 322 train, 42 validation, 134 calibration, 127 test. No parent transfer claim. All runs used the same files. Post-run ID checks passed 34 test and 29 validation prediction files. Original paths use seed 42, four epochs and their own checkpoint rules. Nine new arms use seeds 42–44 and four final epochs. Split control does not equalize architecture capacity or optimization.

| Ag–Pd test | MAE meV/atom | Recall@10 % |
|---|---:|---:|
| MPNN |10.23|50.00|
| Weighted |9.52|50.00|
| e3nn |8.51|36.67|
| Official MACE |4.35|76.67|
| Original motif |9.20|35.18|
| Fixed fusion, mean of metrics |8.71|45.56|
| Pair CE |5.97|83.33|
| New ensemble, mean predictions |8.79|35.18|

Test mean individual MAE in meV/atom was 8.972 full, 10.033 without directional penalty, 8.972 without annealing, 8.972 without sparsity, 8.972 without chemistry, 9.257 without J, 8.974 without Φ and 8.966 without sharing. Every one tied at random expected recall. Identical geometry can collapse soft centroids and erase chemical arrangement. A post-hoc site chemistry prior and embedding reached validation MAE 4.761 meV/atom and 30% recall. Its test predictions were withheld. Do not select a model from these test results.

| Target | Observed | Assessment |
|---|---|---|
| Disordered validation ≤25 meV/atom | Ag–Pd 4.724. JARVIS Ca–Ge 214.47 on two validation rows | Neither measures the intended population |
| Recall@10 ≥90% | Ensemble validation 43.48% (one eligible group), test 35.18% (three), Ca–Ge undefined | Missed on alloy. Ties receive fractional credit |
| ECE ≤0.05 | Alloy validation 0.1402, test 0.1080, Ca–Ge validation 0.300 | Missed. Four alloy calibration formulas, one Ca–Ge calibration family |
| >1,000 compositions/CPU-day | 2.0823 CPU seconds for five eight-site counts with resident models | Timing only. Same binary system, mixed roles, tiny cells, no production throughput claim |
| Known transitions | No independent temperature labels. All five inferred orderings unresolved | Pending |

## Stage 3 · Task 4 mapping

Main temperature.py weights supplied configurations. orbit_thermo.py 10–100 and task4.py 42–156 add explicit multiplicities, predictions, site occupancy, motif/SRO curves, uncertainty and exact checks. One homogeneous binary mobile set, fixed spectator species, periodic symmetry at 1e−5 Å. Enumerate at most 10,000 decorations, partition into orbits, require Σg=binomial(M,m). This counts labeled sites in the specified finite cell, excluding defects and external entropies. Site fractions average over symmetry images. General multisublattice Wyckoff discovery and arbitrary composition-to-parent search are pending.

    log w_c = log g_c − N(e_c−e_min)/(k_B T)
    p = softmax(log w),   F/N = e_min − (k_B T/N) logsumexp(log w)
    <A> = Σ p_c A_c,   Q = KL(r || p) / log(Σg / g_ordered)

Use total cell differences, e in eV/atom, ASE k_B in eV/K, T positive increasing Kelvin. r is uniform over ordered microstates aggregated to orbits. Q uses a 1e−300 floor and can exceed one. Proposal leaves KL direction and thresholds open. Classes use 0.2 and 0.8, a unique upward 0.5 crossing is linearly interpolated. Tied minima within 1e−8 eV/atom cause abstention unless an ordered reference is provided. A finite midpoint is not a thermodynamic singularity.

500 joint energy draws use ensemble mean plus s times centered member vectors weighted by independent standard normals divided by sqrt(members−1). Same draw across T. Pointwise 2.5/97.5 percentiles and class fractions condition on fixed mean descriptors and reference. No calibration floor on the low-rank covariance. Upper proxy is mean + 1.645 s SD. Three members cannot establish posterior reliability.

motif_inference.py 8–100 freezes GNN outputs for one graph. The categorical energy in eV uses site ε, J/N on distinct pairs and oriented N c φ/Σc within each shell, all scaled by σ. Constants drop out. Mean field updates q_i ∝ exp[−(h_i+Σ_j V_ij q_j)/k_BT]. Sum-product BP marginalizes source labels with incoming messages except the destination. Bethe and product free energies are conditional approximations. Neither solves chemical occupancy constraints. Against 65,536 assignments at 100, 300, 800 K the tree BP maximum marginal error was 5.46e−13. Full graph BP 7.69e−7, mean field 7.88e−6. Weak interactions limit generalization. Sparse redistribution is optional and unverified.

Ag3Pd5 test cell, icet IDs 594/596/593/595. Orbit counts 16/8/16/16 reproduced direct summation over 56 decorations within 1.39e−17 eV/atom. Energy labels were reused across equivalent decorations. Surrogate maximum probability error 0.7143. The reference midpoint 159.35 K depends on the finite grid and chosen definition. Model abstained. Q_on_reference uses the known lowest orbit only for diagnosis.

prototypes.py compares supplied disjoint parents of identical unreduced composition by exp(−NF_parent/k_BT) with equal priors. Confirm disjoint states and common energy references externally. The unlabeled fcc/hcp demonstration tests execution only. Hcp is outside training support. Conditional pruning uses lower and upper three-scaled-SD energy envelopes. A state whose maximum relative weight versus the best upper envelope at maximum T is below 0.001/orbit_count may be omitted. This diagnostic retained all seven orbits. Full sums are reported. No speedup, experimental phase identification, vibrational correction, electronic-property optimization or Zintl demonstration is established.

## Replay

Python 3.12 with requirements.txt and a compatible torch CPU wheel. Extract evidence.zip into a separate directory and set E to its absolute path. Use a fresh W. Run from the repository. The audit uses controlled parents and never modifies the original reference. The supplied sealed copy is for the full Ca–Ge run. Set independent campaign pins as described above when reusing partitions.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
W=$(mktemp -d)
python audit_partitions.py "$E/jarvis_ca_ge_smoke.xyz" "$W/audit"
python task3.py "$E/migration" "$W/zintl"
for r in 0 1; do
  python task3.py "$W/audit/r$r" "$W/round$r" --epochs 2 --seeds 42 43
done
python check_acquire.py "$W"
curl -fLs "$(python -c 'from alloy_data import URL; print(URL)')" -o "$W/reference_data.db"
python alloy_data.py "$W/reference_data.db" "$W/ag"
D="$W/ag/data"
bash run_baselines.sh "$D" "$W/original"
python task3.py "$D" "$W/bench" --fcc-ce
python task3.py "$D" "$W/explore" --exploratory
python task4.py "$D" "$W/bench" "$W/thermal"
python demo_parents.py "$W/parents"
python prototypes.py "$D" "$W/bench" "$W/parents/spec.json" "$W/proto"
python check_study.py "$W"
python study_plots.py "$W"
```

For another campaign use task4.py with --parent FILE --mobile INDEX ... --count M --substitute ELEMENT and optionally --ordered ORBIT. Use zero-based indices. Run python acquire_sparks.py DATA MODEL_DIR CANDIDATES.xyz NEW.csv for protected selection. Obtain external DFT labels before following PARTITIONS.md to extend the training role. Refit and recalibrate each round. The screen command is inference only and cannot authorize admission to training.
