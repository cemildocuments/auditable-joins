Full-pipeline execution-policy comparison

This follow-up compares the default ASJ policy with residual-random processing
on every one of the 24 main-suite workloads. Each policy uses three fresh
processes with sampler seeds 4000, 4001, and 4002. A separate fixed shuffle
interleaves all 144 processes. The operator, source files, inputs, prior exact
truth, and prior ASJ outcomes are frozen in a portable JSON protocol.

The measured interval starts with in-memory raw integer sets and ends with a
sorted retained pair array. It includes encoding, frames, initial exact
processing, residual verification, inference, and output assembly. Input
parsing, compilation warmup, and output checks are outside this interval for
both policies. The per-process 1800-second deadline includes those phases.

The residual-random policy has a two-million-slot reveal budget. The default
ASJ policy may finish the finite residual population. This comparison therefore
reports completion, certification, and budget exits separately from latency.
Certified-latency ratios use only workloads where all three repetitions of
both policies complete and certify. Every excluded workload is listed with
its reason. Cap-exit costs are reported but do not enter certified-latency
ratios. The comparison concerns complete execution policies, including
routing and pilot choices.

Run all commands from the project root, after preparing the workload files.
Replace the optional directory arguments when using another layout. The
default primary reference is results/paired_study/methods; its parent folder
must contain the corresponding primary protocol.json. Plain or gzip-compressed
reference and result records are accepted.

1. Freeze a reviewable protocol without starting measurements:

   python run_policy_timing.py --workload-dir data/workloads --out-dir results/reproduced_policy_timing

2. Stop other experiment, simulation, and document-rendering workers, then
   launch the fresh serial study:

   python run_policy_timing.py --workload-dir data/workloads --out-dir results/reproduced_policy_timing --run

   To continue an interrupted study, add --resume. Completed attempts, cap
   exits, failures, and deadlines are retained. A RUNNING.lock prevents two
   copies of this study from using the same result directory concurrently.
   If the process was forcibly terminated, first confirm that its children
   have stopped before removing the stale lock.

3. Validate the complete matrix and regenerate its numerical summary:

   python summarize_policy_timing.py --workload-dir data/workloads --results results/reproduced_policy_timing

These commands write new results in results/reproduced_policy_timing. The
recorded reference study is in results/policy_timing. protocol.json records
the input/source checksums, randomized schedule, exact truth, and deterministic
primary ASJ references. methods/ contains every measured outcome. progress.jsonl
records process completion order and deadline outcomes. summary.json reports
the 144-run accounting, source/input checks, exact-output checks, deterministic
ASJ reproduction, all budget exits, false certificates if observed, eligible
latency comparisons, and all excluded workloads. Missing, duplicate, extra,
or inconsistent records cause validation to fail. Recorded process failures
remain explicit outcomes and prevent those workloads from entering latency
comparisons.
