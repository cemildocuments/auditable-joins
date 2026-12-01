# Author FAST baseline

The baseline is the author implementation accompanying Daniel Schmitt, Thomas Hütter, and Nikolaus Augsten, “Extensible and Robust Evaluation of Similarity Queries,” *Proceedings of the VLDB Endowment*, 18(11), 3868–3882, 2025, DOI [10.14778/3749646.3749660](https://doi.org/10.14778/3749646.3749660).

Source: <https://github.com/DatabaseGroup/fast-similarity-evaluation>, commit `3722c056e5f0c60d12711597f9fef04f82ff0259`. Its MIT license is retained as `FAST-LICENSE`.

## Configuration and measurement

The experiment evaluates five configurations: prefix, Palloc, partition, the prefix–Palloc portfolio used by the author's static script, and the full default portfolio. The `time-static` mode uses a 0.2-second timeslice. `fast/BUILD_RETAINED.txt` gives the retained-output patch, exact commands, five-configuration selection stage, fresh interleaved comparison, and separate streaming study.

The processing total sums the author's `timing.build_time` and `timing.join_time`. It includes token-frequency encoding and index construction. The retained-output variant also sorts all original-row pair identifiers before the join timer stops. Small wrapper and plan-enumeration gaps outside these timers remain excluded. `subprocess_wall_seconds` additionally includes input parsing, process startup, checksum calculation, and reporting. The baseline uses one computational thread. Peak process memory and CPU times come from POSIX `wait4`; memory is converted from operating-system units to bytes.

Inputs contain one normalized integer-token set per line. Tokens are deduplicated inside each record; distinct record identifiers are retained for identical sets except in the explicit distinct-record controls. The preparation driver fixes sampling seed 20261201, preserves source order after sampling, and records input SHA-256 values. Both implementations receive the same input rows.

Independent rational-arithmetic fixtures check original-row pair counts and sorted-pair checksums under all five retained configurations. The earlier pair-emission validation target also permits pair-for-pair checks on small inputs. Instrumentation for this target is absent from timed binaries.

## Local dependency build

The following commands install everything inside the source checkout. They require a C++20 compiler, Python 3 with `venv`, Git, `curl`, and `tar`. Build jobs are capped at two. The build does not require administrator rights or a system package installation.

From the supplementary project directory:

```sh
git clone https://github.com/DatabaseGroup/fast-similarity-evaluation.git third_party/fast-similarity-evaluation
cd third_party/fast-similarity-evaluation
git checkout 3722c056e5f0c60d12711597f9fef04f82ff0259
git apply ../FAST-portability.patch
python3 -m venv .buildenv
.buildenv/bin/python -m pip install cmake==4.5.1 ninja==1.13.2
mkdir -p .deps/include .deps/prefix
curl -L --fail https://archives.boost.io/release/1.87.0/source/boost_1_87_0.tar.gz -o .deps/boost_1_87_0.tar.gz
curl -L --fail https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz -o .deps/json.tar.xz
curl -L --fail https://github.com/abseil/abseil-cpp/archive/refs/tags/20240722.1.tar.gz -o .deps/abseil.tar.gz
tar -xf .deps/boost_1_87_0.tar.gz -C .deps
tar -xf .deps/json.tar.xz -C .deps
tar -xf .deps/abseil.tar.gz -C .deps
git clone https://frosch.cosy.sbg.ac.at/dschmitt/tree-similarity.git .deps/tree-similarity
git -C .deps/tree-similarity checkout 41a9ffc22d7f1087a8790f9c97080019eea7a6c7
ln -s ../tree-similarity/src .deps/include/tsim
FAST_ROOT="$PWD"
cd .deps/boost_1_87_0
./bootstrap.sh --with-libraries=program_options --prefix="$FAST_ROOT/.deps/prefix"
./b2 --with-program_options -j2 variant=release link=static threading=multi cxxstd=20 stage
cd "$FAST_ROOT"
.buildenv/bin/cmake -S .deps/json -B .deps/json-build -DJSON_BuildTests=OFF -DCMAKE_INSTALL_PREFIX="$FAST_ROOT/.deps/prefix" -DCMAKE_POLICY_VERSION_MINIMUM=3.5
.buildenv/bin/cmake --install .deps/json-build
.buildenv/bin/cmake -S .deps/abseil-cpp-20240722.1 -B .deps/abseil-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 -DABSL_PROPAGATE_CXX_STD=ON -DABSL_BUILD_TESTING=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_PREFIX="$FAST_ROOT/.deps/prefix"
.buildenv/bin/cmake --build .deps/abseil-build -j2
.buildenv/bin/cmake --install .deps/abseil-build
.buildenv/bin/cmake -S src -B .build -G Ninja -DCMAKE_MAKE_PROGRAM="$FAST_ROOT/.buildenv/bin/ninja" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$FAST_ROOT/.deps/prefix" -DBOOST_ROOT="$FAST_ROOT/.deps/boost_1_87_0" -DBOOST_LIBRARYDIR="$FAST_ROOT/.deps/boost_1_87_0/stage/lib" -DBoost_NO_BOOST_CMAKE=ON -DCMAKE_POLICY_DEFAULT_CMP0167=OLD
.buildenv/bin/cmake --build .build --target fast_stats fast_test -j2
```

Verified source archive SHA-256 values:

- Boost 1.87.0: `f55c340aa49763b1925ccf02b2e83f35fdcf634c9d5164a2acb87540173c741d`.
- nlohmann JSON 3.11.3: `d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d`.

The executed build used Apple Clang 15.0.0, CMake 4.5.1, Ninja 1.13.2, Boost 1.87.0, nlohmann JSON 3.11.3, and the same Abseil version 20240722.1 already present in the environment. Its existing Abseil libraries were discovered with `CMAKE_PREFIX_PATH=/opt/homebrew;<checkout>/.deps/prefix`. The entirely local Abseil commands above provide a portable alternative. Performance measurements should identify which compiler and dependency configuration was actually used.

The patch makes three changes: local tree-similarity header discovery; explicit aggregate construction `UCTConfig{...}` for C++ compiler compatibility; and a validation-only target guarded by `FAST_TEST_PAIRS`. It changes no similarity predicate, candidate generation rule, query-plan selection rule, or timed output.

## Execute the revised studies

Return to the experiment project root after building. Follow `fast/BUILD_RETAINED.txt` to apply the separate retention patch, build `fast_retained`, prepare all 50 workloads, validate the five configurations, and reproduce selection, interleaved, and streaming measurements. The original `fast_stats` target supplies the streaming comparison. Both executables use the same pinned source and dependencies.
