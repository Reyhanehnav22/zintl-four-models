# Chemical arrangement study

## Design and isolation

Revision 2945a5d supplies the existing models. This experiment adds a residual chemical pathway and leaves those implementations untouched. The only study inputs are the pinned icet campaign training and validation frames (322 and 42). Verification checks hashes and metadata of the full campaign. The model runners never evaluate calibration or historical test rows. The old test is no longer blind. Its outcomes were not used for selection. This is exploratory validation on three already used formulas, all sharing an fcc parent.

The six Ag–Pd JARVIS records overlap existing formulas. No fresh in-domain test is available. The [external reserve](reserved_transfer.json) freezes all 14 Ca–Si IDs in the specified JARVIS archive for future chemistry transfer. Only metadata selected the reserve. No labels were used or predictions made. The study runner accepts only the pinned Ag–Pd campaign. The reserve is a protocol for future work, not a universal exclusion in unrelated programs. Future transfer training must cover Ca and Si separately, exclude the whole Ca–Si system and related parent components, check matching reference conventions and repeat duplicate screening. Independent disordered Zintl data remain necessary.

## Mechanism

On a uniform lattice nearly identical motif assignments q make the old pooled feature proportional to the sum of species embeddings. Rearranging species at fixed counts preserves that sum. The new branch in [chemical_motif.py](chemical_motif.py) keeps the old prediction and adds the following terms in standardized energy units. The temperature schedule, scaling, loss and optimizer follow [Task 3](STUDY.md).

* Species. Site i embeds its central species Z and motif weights as h_i = Σ_k q_ik E[Z_i,k]. With cosine taper c, define u = sigmoid((1.25 − d/d_min)/0.06). Normalize c u and c(1−u) separately over outgoing edges at each site to obtain w_ijr. These are soft radial channels. Let b_ir = Σ_j w_ijr h_j. Mix the central and first-channel neighbor embeddings by u_i = h_i + MLP([h_i, Linear(b_i1)]). Sum the site readout Σ_k q_ik (W u_i)_k and average over sites.
* Pair. Add a learned linear projection of the site mean of h_i ⊙ b_ir for both channels. A species exchange can change this product even if the global fractions agree.
* Triplet. Add a linear projection of mean_i h_i ⊙ Σ_{j≠l} w_ij1 w_il1 (h_j ⊙ h_l) / Σ_{j≠l} w_ij1 w_il1. Distinct periodic images count as distinct edges. Squaring the neighbor sum and subtracting diagonal contributions avoids a quadratic loop. Set the term to zero for negligible denominator. These are factorized three-body correlations without an explicit angle.
* Message. Before site readout replace u_i with u_i + MLP([u_i, Σ_j w_ij1 MLP([u_i,u_j,d_ij/R])]). This updates a site before pooling.
* Chemical SRO. For centered one-hot occupations δ_i = onehot(Z_i) − x with cell fractions x, add a linear projection of C_r = mean_i δ_i ⊗ Σ_j w_ijr δ_j. This covariance measures departures from independent mixing. It differs from Warren–Cowley normalization and is partly redundant with learned pairs.

Each stage retains previous additions. Identical initial weights for common parameters, batches, four epochs and seeds 42–44 control comparisons. New arms use final epochs. The original MotifGNN uses its original Smooth L1 with final epoch. MACE uses official checkpoint selection and drops incomplete batches. CE uses four fcc pair shells and one deterministic ridge fit. Capacity and optimization differ. No claim of converged model superiority is warranted.

Choose the lowest mean centered validation MAE among the five cumulative variants. For each structure subtract its validation formula's mean separately from prediction and label before measuring absolute error. This diagnostic uses labels for evaluation only. Average over rows then seeds. Recall@10 uses fractional ties and only the 23-row AgPd2 group qualifies. Seed variation measures initialization sensitivity, not independent families.

## Results

Validation means in meV/atom. SD measures predictions after within-formula centering. The reference SD was 5.444. See [training curves and predictions](validation.pdf).

|Model|MAE|Centered MAE|SD|Recall@10|
|---|---:|---:|---:|---:|
|Original MotifGNN|5.395|4.265|<0.001|43.48%|
|Sparks full|4.888|4.265|<0.001|43.48%|
|Previous local chemistry|4.926|4.184|0.385|30.00%|
|Species|4.909|4.240|0.109|30.00%|
|+ pairs|4.164|3.542|1.781|63.33%|
|+ triples|4.159|3.541|1.735|66.67%|
|+ site messages|4.096|3.528|1.796|63.33%|
|+ chemical SRO|3.951|3.364|2.200|63.33%|
|MACE|5.844|5.262|7.310|46.67%|
|Pair CE|7.024|3.663|7.025|70.00%|

Chemical SRO won the specified criterion in all three seeds. Its centered MAE sample SD across seeds was 0.186 meV/atom. CE ranked best on the single eligible Recall@10 group. Triplets and message passing add little centered accuracy beyond pairs at this budget. Only cumulative effects were tested. Selection and reporting on the same validation families introduce optimism.

Mean within-formula variance across motif frequencies was 2.39e−16 for Sparks and 2.80e−16 for the selected model. The new chemical feature variance was 0.00487 in its own units. The correction bypasses the geometric collapse. Geometric frequencies themselves remain effectively constant. For the fixed contrast icet-4 minus icet-6 the mean L2 norm of the standardized energy difference gradient over all parameters was about 1e−6 for Sparks and 1.057 for chemical SRO. Pair, triplet, send and covariance parameter norms were 0.683, 0.500, 0.0226 and 0.273. A single contrast is a diagnostic only. Gradient magnitude depends on parameterization. The original model still learned composition trends. All 21 study checkpoints passed atom reversal, rotation and doubled-supercell checks on one validation geometry. All 28 prediction files shared the validation IDs and targets.

## Replay

Python 3.12 and requirements.txt. Supply the original protected Ag–Pd data directory as D (ag/data from the previous evidence archive). The script checks the exact campaign and training hashes. Set JARVIS to the archived JARVIS DFT-3D 2022 zip for optional reserve verification.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
W=$(mktemp -d)
python chemistry_study.py controls "$D" "$W/controls"
python original_control.py "$D" "$W/original"
python chemistry_study.py study "$D" "$W/study"
python check_chemistry.py "$D" "$W"
python arrangement_plots.py "$W"
python reserve_transfer.py "$JARVIS" "$W/reserved.json"
cmp reserved_transfer.json "$W/reserved.json"
```

Checkpoints use plain float normalization metadata and weights-only loading. During the study NumPy scalar metadata were reserialized as Python floats without changing weights. The new branch is for energy discrimination experiments. It is not integrated into the temperature or active-learning command paths. Do not infer validated transition temperatures or deploy on unseen species.
