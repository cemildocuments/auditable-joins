# Auditable Similarity Joins

A reproducible implementation of residual set-similarity joins with recall guarantees during exact and random processing.

The operator performs an exact short-prefix pass, removes its exhausted candidate region from a countable implicit frame, and certifies the growing output while processing the residual. Exact scans and uniform samples share progress; each residual slot is evaluated at most once. The default target is 95% recall with a 5% per-workload error probability.

## Environment

Use Python 3.12 in a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The reference environment used Python 3.12.1, NumPy 1.26.3, SciPy 1.11.4, Numba 0.60.0, and openpyxl 3.1.2 on a 12-core ARM64 system with 18 GB RAM. Each timed join used one computational thread. Independent correctness and sensitivity workloads use multiple worker processes. A GPU is not required.

## Data and workload preparation

```sh
python download_data.py
python prepare_data.py
python third_party/fast/run_baselines.py --phase prepare --data-dir data/prepared --out-dir data/workloads
```

The eight collections are Retail, Kosarak, Accidents, Pumsb, Enron, KOS, NIPS, and Online Retail. `data/source_manifest.json` provides source URLs and original checksums; `data/prepared_manifest.json` fixes transformations and processed checksums. `DATA_SOURCES.md` gives provenance, attribution, and data terms. Data and third-party software retain their own licenses.

The workload driver constructs 24 principal cases, 18 scaling cases, and eight distinct-record controls. The KOS and NIPS controls match their original inputs, so these 50 configurations contain 48 unique input-threshold conditions. Source order is preserved after deterministic sampling. Every measured input is checked against its SHA-256 value.

## Correctness

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
python verification/residual_theory_check.py
python verification/hybrid_theory_check.py
python verification/large_population_check.py
```

Tests use independent Python-set predicates, exact rational likelihoods, exhaustive small-population paths, unique-owner checks, and uniform remaining-slot sampling. The verification programs record their complete check counts and outcomes in `results/verification`.

## Processing-time and scaling study

Run timing studies with other experiment workers stopped. `third_party/fast/BUILD_RETAINED.txt` describes how to build the pinned FAST implementation and its retained-output variant. The original plan logic is preserved; retention costs may affect timing-dependent plan selection.

The recorded selection phase in `results/fast/retained-sorted` contains three repetitions of each of five configurations on every workload: prefix, Palloc, partition, prefix–Palloc portfolio, and the default three-plan portfolio. It has 750 cases. The smallest complete three-run median chooses a configuration separately for each workload. Selection cost is not charged to the external comparator.

The primary study interleaves fresh selected-FAST runs, ASJ, a matched exact partition scan, and a complete positional prefix scan in one fixed shuffled schedule: 50 configurations × four methods × three repetitions, or 600 cases. To repeat this study, supply the built binary:

```sh
python run_paired_study.py --workload-dir data/workloads --fast-reference results/fast --fast-binary /path/to/fast_retained --out-dir results/reproduced_paired
python verify_reproduction.py --reference results/paired_study/methods --reproduced results/reproduced_paired/methods
```

Processing starts from normalized in-memory token sets and includes frequency encoding, index construction, initial processing, residual processing, and sorted output assembly. Data parsing, process startup, compilation warmup, checksums, and validation are outside the interval. FAST reports its build and join timers; small wrapper and plan-enumeration gaps outside these timers are excluded. Recorded process memory includes loaded inputs and runtime initialization. Time and memory vary by environment; fixed seeds and inputs determine the numerical outputs. Audited timing repetitions use seeds 4000–4002, and the controlled studies use seeds starting at 5000.

`--suite main`, `--suite scale`, and `--suite distinct` select a predefined subset. `--resume` requires a matching source and configuration manifest. A per-process 1,800-second deadline records failures explicitly. `run_strengthened.py` also supports individual methods and workloads for focused reproduction.

The primary output contract includes sorting all retained pair identifiers. Separate measurements of the original prefix–Palloc and default streaming portfolios consume each native batch and use a different storage contract; these 300 cases are reported separately.

## Execution-policy timing comparison

A separate isolated schedule compares ASJ with uniform residual-only auditing on all 24 principal workloads, with three fresh repetitions per policy (144 cases). The random-only driver retains its two-million-draw cap. All cap exits remain in the results, and certified-latency comparisons use only workloads where both methods certify in every repetition. This measures the complete default policy, including routing and pilot behavior.

```sh
python run_policy_timing.py --workload-dir data/workloads --out-dir results/reproduced_policy_timing
python run_policy_timing.py --workload-dir data/workloads --out-dir results/reproduced_policy_timing --run
python summarize_policy_timing.py --workload-dir data/workloads --results results/reproduced_policy_timing
```

## Numerical summaries and trajectory replay

```sh
python summarize_strengthened.py --method-results results/paired_study/methods --fast-results results/fast --paired-fast-results results/paired_study/fast --workload-protocol data/workloads/protocol.json --output results/reproduced_summary.json
python summarize_controls.py --workload-protocol data/workloads/protocol.json
python run_restart_replay.py --reference results/paired_study/methods/asj --kind timing --truth results/numerical_summary.json --output results/reproduced_restart_timing.json
python run_restart_replay.py --reference results/components --kind components --output results/reproduced_restart_components.json
```

The timing summary checks exact counts and pair checksums, verifies certified recall, and reports both all 50 configurations and the 48 unique input–threshold conditions. `summarize_controls.py` validates complete seed/configuration matrices and computes the component, sensitivity, and calibration summaries. Primary speedups use fresh selected-FAST measurements; the five-plan selection envelope is an additional comparison.

`run_restart_replay.py` compares the mixed-progress certificate with a valid restarted confidence sequence on the same recorded histories. The restarted method spends error probabilities across its random epochs. Results distinguish all histories, histories with exact and random actions, and histories with multiple random epochs. Replay compares certificate information at observed checkpoints; it does not invent additional execution time or draws beyond the recorded stopping point.

## Component and parameter experiments

```sh
python run_ablation.py --workload-dir data/workloads --suite components --seeds 10 --workers 6 --out-dir results/reproduced_controls/components
python run_ablation.py --workload-dir data/workloads --suite sensitivity --seeds 5 --workers 6 --out-dir results/reproduced_controls/sensitivity
python run_ablation.py --workload-dir data/workloads --suite scheduling --seeds 5 --workers 6 --out-dir results/reproduced_controls/scheduling
python verify_reproduction.py --kind components --reference results/components --reproduced results/reproduced_controls/components
```

The component study has 1,200 runs. All five policies receive the same cap of two million newly revealed slots, counting exact and randomized observations. It compares ASJ, uniform residual auditing, removal of positional frame cropping, uniform full-frame auditing without subtraction, and interleaving without initial routing. The subtraction contrast is the pair of uniform-auditing methods. A budget exit remains recorded with `certified: false`.

The 360 target/prefix runs cross three recall targets, three prefix fractions, eight collections, and five seeds. The 360 scheduling runs vary exact-scan widths, routing thresholds, or random-pilot caps. These studies report correctness and work counts; the isolated processing study supplies runtime comparisons.

## Statistical calibration

```sh
python run_hybrid_statistical.py --workers 4 --output-dir results/reproduced_controls/hybrid_statistical
```

The frozen protocol covers 75,000 paths from finite populations of 1,000 slots, five positive counts, and three label orders. It alternates uniform samples with deterministic prefix advances and checks evidence after both actions. A deliberately invalid diagnostic treats exact observations as uniform samples. A fixed subset is replayed through production inference. Per-path events, seeds, uncertainty intervals, and numerical-agreement results are retained.

After the three controlled studies and calibration finish, summarize their reproduced results with:

```sh
python summarize_controls.py --results results/reproduced_controls --workload-protocol data/workloads/protocol.json --timing-summary results/numerical_summary.json --output results/reproduced_controls/control_summary.json
```

## Implementation and result fields

- `src/auditable_joins/residual.py`: native token encoding, shared initial/residual frames, positional cropping, canonical ownership, and exact verification.
- `src/auditable_joins/hybrid_inference.py`: conditional evidence with exact reveals between random segments, logical count bounds, and confidence endpoints.
- `src/auditable_joins/progressive.py`: remaining-slot sampling, exact-frontier processing, routing, bounded pilots, repair, and stopping.
- `src/auditable_joins/core.py` and `inference.py`: frame data structures and finite-population utilities.
- `results/paired_study`: interleaved processing and scaling measurements, selected external configurations, and frozen source hashes.
- `results/components`, `results/sensitivity`, and `results/scheduling`: seeded algorithmic studies.
- `results/hybrid_statistical`: calibration summaries and path-level arrays.
- `results/fast`: five-configuration external selection measurements, streaming comparisons, and validation records.
- `run_paired_study.py` and `summarize_strengthened.py`: isolated interleaved execution and numerical comparisons.
- `verify_reproduction.py`: deterministic result-field and output-checksum comparisons.
- `verification`: independent exhaustive mathematical checks.

Each output pair is encoded as `i*n+j` for original record identifiers `i<j`. Integer division and remainder recover the two identifiers. `initial` counts pairs from the exhausted short-prefix region. `residual_slots` or `frame_size` counts the audit population, including nonowner zero slots. `samples` counts uniform draws; `exact_slots` counts fresh exact reveals; `revealed` is their sum. `repaired` counts additional distinct matches. `upper` bounds the original omitted-match count, and `lower` bounds the returned output's recall. The lower bound is not an unbiased recall estimate. `true_recall` is only populated when an exact reference is supplied.

`total_seconds` in the processing study includes encoding through sorted output assembly. The component drivers' internal `seconds` values are diagnostic and are not the isolated timing comparison. `target` records the requested comparison target; `execution_target` is one for the exact controls.

## Citation and license

`CITATION.cff` supplies a machine-readable software citation. Original experiment software is provided under the MIT license in `LICENSE`. Dataset terms and the external FAST license are retained with their respective provenance and source records.
