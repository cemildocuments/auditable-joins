Independent exact verification

Run these commands from the project root with Python 3.12:

  python verification/residual_theory_check.py --output results/verification/reproduced_residual_theory_check.json
  python verification/hybrid_theory_check.py --output results/verification/reproduced_hybrid_theory_check.json
  python verification/large_population_check.py --output results/verification/reproduced_large_population_check.json

The first two programs use the Python standard library. The --output argument selects
the JSON destination. Its default is results/verification/<program_name>.json.

residual_theory_check.py enumerates all nonempty subsets of a seven-token
universe, five rational Jaccard thresholds, and several independent per-record
prefix cutpoints. It checks short-prefix exhaustion, unique residual positive
ownership, positional feasibility, and equivalent integer partner-length
bounds. The recorded report contains 274,246 pair/cutpoint cases with no failures.

hybrid_theory_check.py enumerates every binary population of sizes 1 through 7
under five exact/random reveal schedules, including feedback-based switching.
Random branches enumerate unseen record identifiers uniformly; exact branches
use a fixed identifier priority. Fraction arithmetic checks the conditional
evidence mean, support boundaries, deterministic count feasibility, and full-path
crossing probabilities at error levels 0.05, 0.20, and 0.50. The recorded report
contains 1,270 population/policy cases and 128,266 randomized paths, with no failures.

The reference reports are in results/verification/residual_theory_check.json
and results/verification/hybrid_theory_check.json. These enumerations are
deterministic and have no random seeds. Their finite checks complement the
general proof and are independent of the production frame and inference code.

large_population_check.py compares the production hybrid upper endpoint with
an independent exact-rational endpoint at population sizes 10^6, 10^9, and
10^12. Three prescribed histories at each size interleave random batches with
large exact reveals: zero discoveries, sparse discoveries, and dense
discoveries. The oracle uses integer math.comb likelihoods, Fraction arithmetic,
and exact adjacent-count likelihood ratios for its mode and endpoint searches.
It records the difference between the production and exact upper endpoints,
using the logical upper bound when the exact accepted set is empty. The
comparison imports the installed experiment dependencies to call production
inference; the independent oracle itself uses only standard-library arithmetic.
The default report is results/verification/large_population_check.json.
These nine numerical checks complement the general proof and do not establish
floating-point correctness for all population sizes or observation histories.
