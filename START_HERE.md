# Motif training and temperature screening

[Open Tasks 3 and 4 in Colab](https://colab.research.google.com/github/Reyhanehnav22/zintl-four-models/blob/main/Zintl_Tasks_3_4.ipynb)

Choose a mode in the first cell, then select **Runtime → Run all**.

- **public** downloads the icet Ag–Pd database and verifies its checksum. Two short training runs exercise the workflow on CPU.
- **research** opens a file picker. Select `zintl.xyz`, `calibration.xyz` and your optional `zintl.json` together. For temperature screening include the catalog and parent structures. Use plain filenames without subdirectories. Upload research data only if your group permits using Colab.

Keep the downloaded results archive private. It contains checkpoints and, for new research campaigns, copies of the data splits. Save it before disconnecting. The five-model comparison has its own notebook linked from the README.

## Local execution

Use Python 3.12 in a fresh environment.

    python -m pip install -r requirements.txt
    python run_zintl.py zintl.json first_run

For the optional public benchmark, download the database and build the protected split in a fresh directory. The preparation script verifies the database SHA-256 before use.

    curl -fL 'https://gitlab.com/api/v4/projects/materials-modeling%2Ficet/repository/files/examples%2Ftutorial%2Freference_data.db/raw?ref=606063d462d95e1ed516b70124f3e19ed4ce1a25' -o reference_data.db
    python alloy_data.py reference_data.db example/benchmark
    python run_zintl.py example/check.json replay

The public example reproduces a short CPU smoke test with a copy of the frozen public icet Ag–Pd benchmark (https://doi.org/10.1002/adts.201900015). The zintl.json command requires your own inputs. Use a fresh output directory every time.

## Real data contract
Place zintl.xyz beside zintl.json. Supply ordered fully periodic extended XYZ records with unique string structure_id, stable parent_id and finite REF_energy in **total eV per cell**, with a consistent DFT protocol and energy reference. Provide independent calibration.xyz in the same format, with disjoint families. When unavailable remove the calibration field and treat intervals as uncalibrated. If no parent IDs exist remove group_key and document weaker composition-only grouping. Do not mix the public data into this campaign. Raw VASP files need separate conversion. The 100 epochs in zintl.json are an adjustable starting point.

For reruns replace input, group_key, split_seed, references and calibration with "sealed": "first_run/data". Never regenerate splits to select a favorable score. The workflow loads data for integrity checking, trains the chemical_sro ensemble on training records and reports validation metrics. It does not score the blind test or submit DFT jobs. No five-model comparison is launched here.

## Optional temperature inference
To enable screening add library, formula, cell_size and temperatures_K as in example/check.json. Provide your own catalog in the format of example/library.json. Each file path is relative to that catalog. Mobile sites are zero-based, initially the same species. Allowed substitutions must be chemically justified by the user. Requires at least two distinct compatible equal-size structures, one mobile sublattice with a retained host species and one or more substituting elements, up to 10,000 decorations per parent, and species seen in training. Formula matching selects pre-existing templates only. Never feed screened structures into training without the protected admission checks.

Read models/metrics.csv and models/terms-*.npz for validation and energy components. screen/ranking.csv lists predicted configurations. screen/conditional.csv gives conditional occupations of all mobile species on mobile sites, motif fractions, shell pair statistics, and model-sampled class scores. Q thresholds 0.2 and 0.8 are heuristics. A tied ordered reference gives unresolved class and no transition. screen/dominant.csv compares configurational partition sums with equal parent priors. Dominant denotes unanimous member preference, not experimentally validated stability. No vibrational, electronic or magnetic free energies. The Ag-Pd templates are ideal FCC/HCP geometries, not reference energies. HCP is outside the FCC training domain. This is a pipeline check only. No claims about Zintl accuracy, calibrated transition temperatures or screening throughput.

The workflow checks additive reconstruction including the site chemistry correction. The Ag-Pd split was also rebuilt separately and its manifest matched the source SHA256 3126fad4f2e33b60c524114d2f04aa6e4a58c2478fee3759af76228b2168de45.

## Formation energies and competing phases

By default the model fits the supplied cell energy divided by atom count. For total DFT energies, add `"references": "references.json"` to a new campaign. Include that file in the Colab upload. It must contain a nonempty `source`, a `protocol` matching every frame's `dft_protocol`, and `mu_eV_atom` mapping each chemical symbol to its reference energy in eV per atom. Supply physically compatible DFT references independently of any holdout. Matching metadata alone cannot establish compatibility.

The workflow subtracts the sum of elemental references from each cell total before preparing training and calibration files. Original files stay untouched. Do not enable this option for previously referenced data. For additions to a sealed formation-energy campaign, convert new total energies with exactly the original reference file before using `prepare.py --previous`.

    python formation.py additions.xyz additions_formation.xyz --references references.json
    python formation.py phases.csv hull.csv

The second command requires CSV columns `structure_id,formula,formation_eV_atom,reference_id`. Include each pure element at zero formation energy and all relevant competing phases under one reference ID. The linear program reports the lowest energy mixture and distance above the supplied hull. Missing phases can make candidates appear stable. This calculation excludes entropy and does not establish synthesizability.

Each validation contributions CSV reports the learned baseline, motif, pair, shell and chemical terms in eV/atom. Their sum is checked against the prediction for each seed. The decomposition is nonunique. Its signs alone do not prove a chemical mechanism.

## Checks

    python check_formation.py jarvis-dft3d.zip jarvis_ca_ge_smoke.xyz fresh_results
    python check_screening.py

The first check uses the JARVIS DFT-3D archive (Figshare file 38521619) and the 16-record Ca-Ge subset in the README. JVASP-14729 and JVASP-14658 reproduce this dataset's reference convention. They are not defaults for other calculations. The second check counts ternary occupations on two ideal templates without creating energy labels. The enumeration limit applies to the full multinomial count. For multiple substitutions the decoration blocks follow the element order in screen/inputs.json. Calibration status appears in screen/conditional.csv. The reported class frequencies depend on the assumed uncertainty model.
