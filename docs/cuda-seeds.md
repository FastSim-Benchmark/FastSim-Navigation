# CUDA trajectory seeds, systematic SE(2) search, and API migration

The existing `HybridAStar` public API now finds feasible SE(2) paths with a
CUDA batched-seed engine. The original Hybrid A* search implementation has been
removed. Seed failure now continues into deterministic SE(2) frontier expansion
with GPU-batched swept-edge checking. `CudaSeedPlanner` exposes advanced settings for the same
engine. Both are native C++/CUDA and independent of FastSim, Mission, cuRobo,
PyTorch, and simulator SDKs. Inputs remain the immutable `Costmap`,
`PlanRequest`, and full circular/polygon/multipolygon footprint.

## Environment compatibility

| Environment / GPU | Support in this source version |
|---|---|
| NVIDIA Turing / RTX 20 (SM 75) | Native kernel in the default build |
| NVIDIA Ampere / RTX 30, A100 (SM 86 / 80) | Native kernels in the default build |
| NVIDIA Ada / RTX 40, Hopper (SM 89 / 90) | Native kernels in the default build |
| NVIDIA Blackwell / RTX 50 (SM 100 / 120) | Native kernels with CUDA 12.8+; retained PTX provides a JIT route |
| Future NVIDIA architectures | PTX forward compatibility, subject to driver support; not hardware-validated here |
| NVIDIA devices below SM 75 | Explicitly rejected by this implementation |
| AMD, Intel, Apple GPUs or no visible NVIDIA GPU | No navigation backend; explicit error, no CPU fallback |
| C++ consumers | Existing headers, call signatures and CMake target; recompile against the new library |
| Python | Current package targets CPython 3.12 and Linux x86-64; no promise for other ABIs/platforms |

Actual GPU execution has been tested on RTX 5090 only. Native and forced-PTX
execution are checked separately; this does not replace tests on other physical
cards. CUDA supports native code per GPU architecture and forward-compatible
PTX, as described in [NVIDIA's compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/)
and [GPU capability table](https://developer.nvidia.com/cuda-gpus).

The NVIDIA driver must support the GPU and runtime; PTX JIT additionally needs a
driver supporting the PTX version emitted by the build toolkit. Merely having
another CUDA-capable application or PyTorch installed does not establish this
compatibility. Runtime errors are surfaced with the failing CUDA operation.
Containers need the host GPU/driver exposed through the NVIDIA container runtime.
Building does not require a visible GPU; running planning tests does.

This source change does not publish a wheel, replace an already installed
package, or change Mission. Previously published CPU wheels still contain the
previous implementation. Local wheels depend on their native runtime libraries;
portable release packaging must separately audit/bundle redistributable native
libraries. An existing C++ binary must be rebuilt: source/API compatibility does
not imply compatibility with the former class layout or binary ABI.

## Build and select a GPU

A source build needs the normal C++ dependencies, CUDA Toolkit 12 or newer,
and a driver compatible with that toolkit and GPU. RTX 5090 native compilation
needs CUDA 12.8 or newer and architecture `120`. This workspace uses `isaac6`:

```bash
conda activate isaac6
cmake -S . -B /tmp/navigation-cuda-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFASTSIM_SE2_BUILD_CUDA=ON \
  -DFASTSIM_OMPL_ROOT="$CONDA_PREFIX" \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build /tmp/navigation-cuda-build -j 4
ctest --test-dir /tmp/navigation-cuda-build --output-on-failure
```

CUDA is enabled by default. Without an architecture override, CMake builds
`75-real;80-real;86-real;89-real;90-real;75-virtual`, adding `100-real;120-real`
when the CUDA compiler is at least 12.8. The retained SM 75 PTX permits forward
JIT on newer GPUs with a suitable driver. A single deployment may explicitly
use `-DCMAKE_CUDA_ARCHITECTURES=120` for an RTX 5090, but that resulting binary
will not run on older cards. An override replaces the default architecture set.
Avoid `native` for distributable builds because it only targets the build host.

`device_id=0` selects the first CUDA-visible device. `CUDA_VISIBLE_DEVICES` may
restrict/reorder that list; ordinals refer to the resulting visible list.
The established `HybridAStar(costmap)` selects ordinal 0, so use
`CUDA_VISIBLE_DEVICES` before starting the process to select its GPU. The advanced
API permits `CudaSeedPlanner(costmap, device_id)`.
The planner restores the calling thread's previously selected CUDA device and
uses a private nonblocking stream. It does not change process-wide PyTorch
settings, reserve the entire GPU, or synchronize unrelated streams.

`FASTSIM_SE2_BUILD_CUDA=OFF` needs no CUDA compiler/runtime and builds costmap,
collision, kinematics, IO and other non-planning utilities. Constructing
`HybridAStar` in that build raises an explicit error. CUDA builds also fail
explicitly on missing devices, allocations or kernel errors. Neither build
retains the old CPU search or silently substitutes another planner.

## C++ and Python

Existing C++ callers continue including `fastsim/se2/planner.hpp` and linking
`fastsim::fastsim_se2_planner`. Existing Python callers continue using
`fastsim_navigation.HybridAStar(costmap).plan(request, config, cancellation)`;
both Costmap and array constructors, result classes, arrays, enum values,
revision fields and serialization schemas are unchanged.

```cpp
fastsim::se2::HybridAStar planner(costmap);
fastsim::se2::PlannerConfig config;
// Defaults: rotation allowed with a penalty; reverse prohibited.
const auto result = planner.plan(request, config);
```

Advanced callers include `fastsim/se2/cuda_seed_planner.hpp` or import
`fastsim_navigation.cuda`. The additional installed target
`fastsim::fastsim_se2_cuda` links the same implementation, without a second
planner backend or dependency cycle.

For an independent build-tree Python experiment, import both extensions from
the selected build directory. No replacement of an installed package is needed:

```bash
PYTHONPATH=/tmp/navigation-cuda-build python - <<'PY'
import numpy as np
import _se2_planner as se2
from _se2_cuda import CudaSeedConfig, CudaSeedPlanner

costmap = se2.Costmap(np.zeros((160, 160), dtype=np.uint8), 0.05, 0.0, 0.0)
planner = CudaSeedPlanner(costmap, device_id=0)
request = se2.PlanRequest()
request.start = se2.Pose2D(1.0, 1.0, 0.0)
request.goal = se2.Pose2D(5.0, 4.0, 1.5707963267948966)
request.footprint = se2.CircleFootprint(0.15)
result = planner.plan(request, CudaSeedConfig())
print(planner.device_name, result.status)
print(result.cuda.gpu_time_ms, result.cuda.graph_replays)
print(result.path_array, result.directions_array)
PY
```

A CUDA-enabled Python wheel can also be built locally without installing it:

```bash
python -m pip wheel . --no-deps --no-build-isolation -w /tmp/navigation-wheels \
  -Cbuild-dir=/tmp/navigation-wheel-build \
  -Ccmake.define.FASTSIM_SE2_BUILD_CUDA=ON \
  -Ccmake.define.FASTSIM_OMPL_ROOT="$CONDA_PREFIX" \
  -Ccmake.define.CMAKE_PREFIX_PATH="$CONDA_PREFIX"
```

After installing such a build, import `fastsim_navigation` and then
`from fastsim_navigation.cuda import CudaSeedPlanner, CudaSeedConfig`.
The local source wheel requires its native OMPL/Boost and CUDA runtime libraries;
the project does not claim this development wheel is an audited portable CUDA
release or bundle a driver. Previously published CPU wheels do not contain
this engine. The existing `fastsim-se2-plan` CLI now uses the same CUDA engine.
`--forward-only` and `--allow-rotation` remain valid and match the defaults;
`--allow-reverse` and `--no-rotation` explicitly override those defaults.

Reuse a planner for the same map: construction initializes CUDA and uploads the
map once. Calls reuse device allocations and graphs when their layout is
unchanged. A new costmap requires a new planner. Footprint bytes are refreshed
per request, including changed shapes with an unchanged component count. Map,
goal, and robot revision fields are propagated unchanged in the result.
Concurrent calls on one planner serialize; separate instances have separate
streams and workspaces. Python releases the GIL while planning.

## Preserved configuration and diagnostics

`PlannerConfig` retains every field and its Python binding. Its motion defaults
are `allow_in_place_rotation=true` and `allow_reverse=false`. The default planning
deadline is now 20 seconds and the evaluated-pose budget is 20,000,000; the engine
also permits up to 1,000,000 search records. Explicit caller overrides still apply.

| Existing configuration | Seed-planner behavior |
|---|---|
| Turning radius, reverse/rotation/unknown permissions | Enforced throughout planning and final validation; turning radius must now be finite and positive in every mode |
| Collision step, output spacing | Upper bounds on dense sampling, including rotation-induced footprint travel |
| Planning time | Per-call deadline, at most one day; in-flight kernels cannot be preempted |
| `max_expanded_nodes` | Budget of dense candidate poses evaluated; rejects complete seeds that cannot fit, returning the existing `MAX_NODES_EXCEEDED` status when limiting progress |
| Cost/reverse/non-straight penalties | Additional score per metre (curved metres for non-straight), with cost scaled by maximum cell cost / 252 |
| Direction-switch/steering-change penalties | Additional score at each corresponding segment transition |
| Position/yaw tolerance | Exact requested goal is returned, satisfying any non-negative tolerance; no early approximate goal acceptance |
| `angle_bins` | Heading bins for systematic search (8–720), also used by standalone motion utilities |
| `cache_obstacle_heuristic` | Reuse the systematic search's point-goal distance field for an unchanged immutable map, goal cell, unknown policy and cost penalty |
| Analytic-expansion fields, `retrospective_penalty`, `terminal_check_interval` | Retained for source/configuration compatibility and standalone utilities; do not tune the removed search. Cancellation is checked each batch and during preparation |
| `smooth_path`, `smoother_*` | Retained for the standalone `PathSmoother` utility; the seed planner returns its validated sampled curves without a separate smoothing pass |

The remaining legacy analytic-expansion, retrospective and smoothing options
retain input validation but do not control this planner. Use the advanced `CudaSeedConfig` to tune batch/sample counts, random seed, graph replay
and the in-place rotation penalty. The standard API uses penalty `4.0` metres per
radian for in-place rotation. Allowing rotation is a soft preference, not a
promise that every returned path has the fewest possible rotations.

Diagnostics keep their existing schema. `expanded_nodes` counts evaluated dense
candidate poses; `generated_nodes` also includes candidates omitted by the sample
budget. `collision_checks` counts evaluated poses. `search_time_ms` is CPU seed
preparation plus seed GPU execution and total systematic-search time;
`collision_check_time_ms` includes all GPU rollout / collision kernels and final
validation. These timers overlap. The obstacle-heuristic time/cache fields are
populated when systematic search runs; unused analytic, kinematic and smoothing
timers remain zero. Advanced results additionally
expose separately measured `result.cuda` timings.

## What runs on the GPU

1. CPU generates a bounded batch of sparse route proposals, including direct
   connections and deterministic random intermediate points. OMPL's public
   Dubins API supplies compact arc/straight segment descriptors.
2. CUDA expands those descriptors into dense trajectories in parallel over
   seeds and samples, then checks them against the resident map in parallel
   over seeds, samples, and footprint components. It checks complete polygon
   interiors, concave polygons, cells touched by edges, and map bounds.
3. Only per-seed collision/cost summaries return to the CPU. Among feasible
   seeds in that batch, the planner selects the lowest score, downloads the
   candidate, and independently validates its motion and full footprint using
   the native CPU checker. It returns the first candidate passing this check.
4. If the batch fails, a CPU point-robot A* guide with a clearance preference
   supplies additional route proposals. Subsequent batches perturb that guide
   as well as sample other routes. The guide never authorizes a path itself.
5. If complete-route seeds do not succeed, a retained SE(2) frontier supplies
   short forward/curved motions and permitted rotations/reverse motions. CUDA
   checks these edges in batches; validated edges grow the frontier. A checked
   connection to the exact goal triggers backtracking and the same independent
   final CPU validation.

The engine combines sampled complete-route seeds with systematic SE(2) frontier
search. It returns the first independently validated route within the configured
budget, without a global optimality or completeness guarantee. The CPU owns route
proposals and the search frontier; CUDA batches rollout and collision checking.
CPU seed preparation, GPU execution,
and CPU final validation are separately timed. CUDA Graph replay captures the
repeated clear/rollout/collision kernel sequence; host uploads happen before the
graph and candidate summaries are downloaded once per batch. No Python loop
dispatches individual pose collision queries to CUDA.

## Turn while moving; rotate in place when useful

Continuous Dubins curves remain present when `allow_in_place_rotation=true`.
Three quarters of each batch propose translating curves; the remaining quarter
also proposes rotate/translate/rotate routes. With rotation disabled, the entire
batch uses translating curves. Optional reverse seeds use backward curves or
straight segments. They do not implement a full mixed-gear Reeds-Shepp optimizer.

The score within one feasible batch is:

```text
translation_length
+ in_place_rotation_penalty * total_in_place_rotation_radians
+ reverse_penalty * reverse_translation_length
+ cost_penalty * translation_length * maximum_sampled_cost / 252
+ non_straight_penalty * curved_translation_length
+ direction_switch_penalty * direction_transitions
+ steering_change_penalty * steering_transitions
```

The default rotation penalty is `4.0` metres of score per radian, making smooth
travel preferable in open space while allowing rotation in confined space.
Set the penalty to zero to remove the preference, or disable rotation to make
it a hard prohibition. A positive minimum turning radius always applies to
translating curves, even when in-place rotation is allowed. Returned paths end
at the requested pose; each output direction describes the segment leaving
that pose (`+1` forward, `-1` reverse, `0` in-place rotation), with the last value
repeating the preceding segment's direction.

The planner stops after a successful seed batch or systematic-search goal
connection and final validation. It does not
continue searching for a globally shortest path or for a theoretical minimum
number of rotations. Full footprint safety takes precedence over the score.

## Fast systematic expansion after seed failure

Systematic search is enabled by default and is not entered when seeds already
return a validated path. It keeps alternative frontier states instead of simply
resampling a failed full route. CPU scheduling uses accumulated motion cost plus
a weighted point-goal distance field. It processes several frontier states at
once, while CUDA evaluates their short motions over poses and footprint parts.
The point field orders exploration; it never replaces full-footprint admission.
A disconnected point field rejects the request only if the footprint contains
its own reference point. Offset footprints continue to be explored.

Short edges use at most three segment descriptors instead of the full-route
buffer's 96. The default search batch holds 512 edges and 256 samples per edge
(3 MiB for poses); each edge uses only the samples required by its swept motion.
Collision queries stop at their first lethal overlap. Only per-edge summaries
return to the CPU during expansion; an accepted route is reconstructed once
from immutable parent records and independently validated. The costmap stays on
the GPU, and CUDA Graphs replay the fixed short-edge layout within the search.

Defaults are 0.1 m position bins, 72 heading bins, and at most 1,000,000 stored
search records. Node storage and hash indexing start at up to 4,096 records and
grow on demand, without restarting the frontier. A larger configured limit does
not allocate the whole capacity on entry. All frontier alternatives remain queued within those bounds;
there is no fixed-width beam pruning. One cheapest representative pose per bin
is a discretization approximation: different continuous poses in the same bin
may have different future reachability. Therefore even exhausting this search
is **not proof of continuous-space infeasibility**. It is not a shortest-path
solver, and it does not guarantee that every feasible continuous route is found.
Reducing position-bin size or increasing heading bins may recover tight passages
at the cost of more states. The fixed motion set and conservative sweep margin
also limit coverage.

When systematic search is enabled, the seed phase uses at most the configured
batch count and checks an elapsed-time boundary between batches: the smaller of
one second and 40% of the overall deadline. Its pose-work allowance is the smaller
of 1,000,000 and half the total budget. Thus increasing the overall limits expands
the search's opportunity without proportionally prolonging seed resampling.
The rest remains available for expansion. Seed-only mode uses its explicit
overall time/work limits without these search-reservation caps.
An in-flight GPU batch cannot be preempted. Goal-field construction checks the
same deadline/cancellation callback every 256 queue operations, and incomplete
fields cannot be queried or cached. Both phases share the overall deadline and
`max_evaluated_samples` budget (mapped from `PlannerConfig.max_expanded_nodes`).

Advanced controls in `CudaSeedConfig`:

| Setting | Default | Meaning |
|---|---:|---|
| `enable_systematic_search` | true | Continue after complete-route seed failure; false isolates seed-only behavior |
| `search_xy_resolution` | 0.1 m | Position bin width |
| `search_angle_bins` | 72 | Heading bins, range 8–720 |
| `search_batch_size` | 512 | Maximum short edges per GPU batch, range 32–1024 |
| `search_max_states` | 1000000 | Stored search records, range 16–1000000; allocated on demand |
| `cache_search_heuristic` | true | Cache only completed point-goal fields |

Local motions include forward straight/curved edges and, when enabled, in-place
rotations and backward edges. Search can combine motion types along a route;
reverse still requires explicit permission. Rotation and direction/steering
changes retain their configured penalties. Edge sampling is capped at the
smaller of 256 and `max_samples_per_seed`; full reconstructed routes must fit
`max_samples_per_seed`. Capacity exclusions never become partial successes.

`result.cuda` reports whether search ran, expanded/discovered state counts,
search batches, search GPU time, total search time and goal-field cache hits.
`MAX_NODES_EXCEEDED` includes state capacity or dense-pose work exhaustion;
`TIMEOUT`/`CANCELLED` remain distinct and carry no path. Other exhausted searches
return `NO_PATH` with a message describing the search limitation.

## Collision and resource bounds

The sampling step is the minimum of `collision_check_step`,
`path_output_spacing`, and half the map resolution. Segment subdivision bounds
translation plus the rotation-induced displacement of the farthest footprint
point by that step, and also limits angle increments to five degrees. A derived
half-step collision margin conservatively covers the motion between samples:
polygon queries expand obstacle cells, circle queries expand the queried radius,
and map edges receive the same guard. This can reject routes with clearance
smaller than the sampling guard; reduce the step and increase the sample budget
for very tight passages. It does not replace the supplied moving geometry with
a circle or drop payload components. The downloaded path is checked again with
the independent CPU validator before `SUCCESS`.

Native cost semantics are preserved: `0` free, `1..253` soft costs, `254`
lethal, and `255` unknown (blocked unless `allow_unknown=true`). No map inflation
or scene projection is performed in a simulator or Mission module.

Advanced `CudaSeedConfig` defaults are 128 seeds per batch, 8 batches, 4096
samples per seed, 20 seconds and 20,000,000 evaluated poses. The standard
`PlannerConfig` uses the same time/work defaults. Supported limits are 4–1024 seeds, 1–64 batches,
16–16384 samples, maps of at most 4096 cells per dimension and 4,194,304 total
cells, and 1024 footprint components / 100,000 vertices. The primary pose buffer
uses `seeds * max_samples * 24` bytes (12 MiB at the defaults); segment and result
buffers add a small bounded overhead. Oversized candidates are discarded, never
truncated into partial successes, and are counted in diagnostics.

The larger work budget reuses these GPU buffers for more batches; it does not
store twenty million poses simultaneously. Search records live in CPU memory.
On the tested x86-64 ABI each record is 120 bytes before hash/queue overhead:
one million populated records alone use about 114 MiB. Index/queue capacity and
temporary allocations during growth add to this. Small searches use less.

Both phases return after the first independent final validation succeeds.
Systematic search validates checked goal connections before inserting unrelated
children from that batch. It performs no subsequent search batches, smoothing,
or path-length optimization after success. A GPU batch already in flight must
finish before its collision results are available; the same-batch motion scores
preserve the preference for moving turns when choosing a validation candidate.

Timeouts and cancellation are checked before GPU submission, after each batch,
during CPU guide/seed generation, and before/after final validation. An already
running GPU batch or native validation operation drains before returning;
there is no hard real-time preemption of a CUDA kernel. Construction is measured
separately and is outside the per-plan deadline. `NO_PATH` means the configured
seed/search budgets found no validated route; read the message for the failure
reason rather than interpreting all `NO_PATH` results as an infeasibility proof.

## Independent verification and performance

For success rates across distinct known-feasible tasks, see the
[180-task evaluation and failure diagnosis](cuda-success-rate.md). Repeated
timing fixtures below measure latency, not overall planning reliability.

```bash
ctest --test-dir /tmp/navigation-cuda-build --output-on-failure
CUDA_FORCE_PTX_JIT=1 ctest --test-dir /tmp/navigation-cuda-build --output-on-failure
python benchmarks/cuda_seeds.py --build-dir /tmp/navigation-cuda-build \
  --device 0 --runs 10 --public-api --public-timeout 2 \
  --output /tmp/navigation-cuda-benchmark.json
python benchmarks/cuda_search.py --build-dir /tmp/navigation-cuda-build \
  --device 0 --runs 10 --output /tmp/navigation-search-benchmark.json
```

Tests exercise 8,192 CPU/GPU single-pose comparisons (circle, polygon, concave
polygon, multipolygon, unknown policy, eager and graph execution), graph reuse,
turning preferences, reverse admission, rotation sweeps, no-path cases,
input/capacity rejection, timeouts, cancellation, revisions, and Python arrays.
The established C++/Python constructors and plan signatures, CLI flags, JSON/CSV/SVG
contracts, node-budget status, and missing-device rejection are also exercised.
Planning successes are independently checked with 5 mm CPU interpolation.
Search regressions establish feasible corner routes independently, confirm that
four seeds in one batch fail, then require deterministic search to recover them.
Coverage includes an external payload, five alternating walls, rotation disabled,
cache reuse/invalidation, eager/graph parity, pose-work and state capacity limits,
and cancelled goal-field construction. The recovery benchmark deliberately uses
poor seeds to isolate this phase; it is not a statistical success-rate study.

The benchmark constructs empty, single-wall, and opposing-wall maps at the
type-1e scale, with either one chassis polygon or 54 synthetic components
including an assembly extending 0.8 m forward. These are independent fixtures,
not the live scene015 map or an exact G2 projection. Repeated deterministic runs
measure latency, not statistical success rates across unseen maps. Report
constructor, first plan, warm median/p95, GPU event time, seed preparation,
validation, and failure status separately. The optional public-API comparison calls the same CUDA engine through the
established `HybridAStar` interface; it is no longer a CPU baseline. Synthetic
results do not establish an end-to-end speedup on real 1e.
Common path statistics and total time use `result.diagnostics`; CUDA-specific
timings use `result.cuda`. Heuristic time/cache fields apply to systematic search; unused smoothing timers remain zero.

### Measured recovery from poor seeds

RTX 5090, CUDA 12.8, Release build. Each case uses four seeds in one batch, which
return `NO_PATH` with systematic search disabled. Enabling search recovers all
eleven attempts per case (first search plus ten repetitions), with independent
5 mm CPU validation and a shared 1,000,000-pose work budget.

| Synthetic recovery case | Footprint components | Warm median | Warm p95 | Expanded states |
|---|---:|---:|---:|---:|
| Right-angle corridor | 1 circle | 2.72 ms | 3.13 ms | 1885 |
| Right-angle corridor with protruding payload | 2 polygons | 43.58 ms | 44.96 ms | 1734 |
| Same payload, additional chassis components | 54 polygons | 51.61 ms | 53.74 ms | 1734 |
| Five alternating walls | 1 circle | 12.96 ms | 13.21 ms | 9369 |

Times include the failed seed attempt, search, and final native validation;
constructor/CUDA initialization is separate (about 96 ms for the process's first
planner). The first search includes goal-field construction; repetitions reuse
the field. These intentionally poor seeds isolate recovery performance; the
measurements are not live 1e timings or a guarantee for arbitrary maps.

### Historical development baseline before switching the standard API

The CPU timeout column below was recorded before removing the CPU search. It
cannot be reproduced by the current `HybridAStar` class, which now executes CUDA.
The advanced engine settings and synthetic fixtures are otherwise the same.

Release build, RTX 5090 (architecture 120), driver 595.84, CUDA 12.8.93,
GCC 13.4, Python 3.12 in `isaac6`. Each row uses one first plan followed by ten
timed repetitions of the same deterministic input, independently validated on
the CPU at 5 mm. The 54-component fixture includes the protruding assembly.

| Synthetic case | Components | Warm median | Warm p95 | Hybrid A*, 2 s budget |
|---|---:|---:|---:|---|
| Empty | 1 | 1.58 ms | 1.97 ms | Timeout |
| Empty | 54 | 6.23 ms | 6.60 ms | Timeout |
| Wall with gap | 1 | 4.80 ms | 5.34 ms | Timeout |
| Wall with gap | 54 | 12.20 ms | 12.87 ms | Timeout |
| Two opposing walls | 1 | 30.29 ms | 31.57 ms | Timeout |
| Two opposing walls | 54 | 92.77 ms | 93.26 ms | Timeout |

All eleven CUDA plans per fixture returned validated paths. The first constructor
in the process took about 118 ms, including CUDA initialization; subsequent map
constructors took about 1.2–1.4 ms. These are development measurements, not a
latency guarantee. NVIDIA Compute Sanitizer and Nsight Systems were unavailable
in the validation environment; GPU execution was verified through native CUDA
tests, CUDA event timings, and graph replay counters.
