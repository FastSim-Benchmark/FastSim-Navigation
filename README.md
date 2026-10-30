# FastSim Navigation

[![PyPI](https://img.shields.io/pypi/v/fastsim-navigation.svg)](https://pypi.org/project/fastsim-navigation/)

FastSim Navigation is a simulator-independent C++17/CUDA SE(2) navigation library combining batched trajectory seeds with systematic search. The core library has no dependency on ROS, Nav2, Isaac, USD, or the Python runtime, so it can be embedded directly in robotics applications. Python bindings are available as an optional module.

Features include:

- GPU-parallel trajectory rollout and full-footprint collision checking
- Continuous Dubins curves and deterministic route seeds
- Batched systematic SE(2) expansion after seed failure, with first-feasible return
- Forward motion by default; in-place rotation allowed but penalized, reverse opt-in
- Circular, polygon, and multipolygon robot footprints
- `uint8` costmaps, unknown-space policies, and costmap inflation
- Resident costmaps, reusable CUDA Graphs, and independent CPU path validation
- Standalone kinematics, heuristics, smoothing, and resampling utilities
- A 20-second default deadline, bounded work, cancellation, and map/goal/robot revisions
- Complete paths with per-pose directions, status, messages, and performance diagnostics
- Continuous-motion preference with collision-checked Bezier transitions and
  explicit retained stops when refinement is unsuitable
- Analytic straight/arc/rotation/blend segments retained for curvature-aware timing;
  see [segment and playback contract](docs/analytic-segments.md)
- C++, Python, and CLI interfaces
- CSV and PGM map input, CSV and JSON path output, and SVG path rendering
- Existing C++/Python/CLI interfaces, including the historical `HybridAStar` name;
  see [CUDA planning and GPU setup](docs/cuda-seeds.md)

## Planning algorithm

The planner uses two stages under a shared time and work budget:

1. **Batched trajectory seeds.** The CPU proposes complete routes using continuous
   Dubins curves, deterministic sampling, and a point-robot route guide. CUDA rolls
   out the trajectories and checks the full robot footprint against the costmap.
2. **Systematic SE(2) search.** If the seed stage finds no validated route, the CPU
   maintains a position/heading frontier while CUDA checks candidate motion edges
   in batches. A validated goal connection reconstructs the route.

Both stages independently validate the final route on the CPU. A bounded optional
refinement prefers continuous motion while retaining the admitted route if
refinement is unsuitable. The planner seeks a feasible path within its
budget; it does not guarantee a globally optimal path or completeness.

The default seed policy first checks a small direct-connection batch, then mixes
50% coarse-route guidance, 30% global sampling, and 20% start/goal corridor
sampling. Guidance has its own 20 ms budget; coarse failure triggers finer grids
and never establishes infeasibility. Analytic shortcuts may improve a validated
path within a short additional budget. See [household guidance and evaluation](docs/household-guidance.md)
for configuration, real-robot asset extraction, and reproducible comparisons.

### GoalSet requests

`PlanRequest.goals` accepts up to 256 world `(x, y, yaw)` poses. An empty vector
preserves the existing `goal` field; a nonempty vector is the authoritative set.
All goals share the map, deadline, work budget, seeds and systematic search. The
obstacle heuristic is a multi-source distance field and the frontier can connect
to any goal. This is one planning problem, not a loop of single-goal requests.

The planner excludes colliding/out-of-map endpoints and returns the first fully
validated candidate path. It does not keep searching for the cheapest goal.
Nonfinite goals, more than 256 candidates, or no usable endpoints fail explicitly.
`PlannerResult.goal_index` identifies the original request index, including when
earlier endpoints were excluded; it is `0` for single-goal success and `-1` on
failure. Successful paths end at that exact candidate (modulo yaw periodicity).

```python
request.goals = [Pose2D(2.0, 1.0, 0.0), Pose2D(2.0, 1.2, 0.1)]
result = planner.plan(request, config)
if result.status == PlannerStatus.SUCCESS:
    selected_goal = request.goals[result.goal_index]
```

Both `HybridAStar` and `CudaSeedPlanner` expose this contract. Rebuild the native
library and Python bindings together when upgrading an existing installation.

`HybridAStar` is the historical C++ and Python API name. It now delegates to the
same CUDA engine as `CudaSeedPlanner`; the original CPU Hybrid A* implementation
has been removed. See [algorithm details and GPU setup](docs/cuda-seeds.md) and
[the synthetic evaluation and its limits](docs/cuda-success-rate.md).

## Installation

Navigation now requires an NVIDIA GPU with compute capability 7.5 or newer,
a compatible NVIDIA driver, and CUDA runtime libraries. The old CPU Hybrid A*
search has been removed. Existing `HybridAStar`, `PlannerConfig`, request/result,
Python array constructors, and CLI calls now execute the CUDA seed engine.

Default limits are 20 seconds, 20 million evaluated poses and one million search
records. The planner can spend a bounded interval improving the first validated
route; these limits never require it to exhaust its budget. Optional continuity
refinement is capped at 50 ms and 10% of the remaining deadline.
Search storage grows on demand and GPU batch buffers are reused.

Use a source build for this development change. Previously published CPU wheels
and already installed packages are not changed by editing this repository.
Python packaging currently targets CPython 3.12, Linux x86-64; other Python
versions and platforms are not validated or advertised as binary-compatible.
See [environment and GPU compatibility](docs/cuda-seeds.md#environment-compatibility)
for driver, architecture, wheel, and no-GPU behavior.

### Build the C++ library from source

The CMake project is intended for maintainers and applications that embed the C++ library. It is not included in the PyPI wheel and is not part of the installation process for Python users. Building it requires CMake 3.20 or newer, a C++17 compiler, Eigen3 headers, OMPL 1.7, and CUDA Toolkit 12 or newer. Building the Python module also requires pybind11.

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFASTSIM_SE2_BUILD_CUDA=ON \
  -DFASTSIM_OMPL_ROOT=/path/to/ompl/prefix \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Omit `FASTSIM_OMPL_ROOT` when OMPL is installed in a system search path. Disable targets that are not needed:

```bash
cmake -S . -B build \
  -DFASTSIM_SE2_BUILD_PYTHON=OFF \
  -DFASTSIM_SE2_BUILD_BENCHMARKS=OFF \
  -DFASTSIM_SE2_BUILD_EXAMPLES=OFF
```

After installation, downstream CMake projects can use:

```cmake
find_package(fastsim_se2_planner CONFIG REQUIRED)
target_link_libraries(my_robot PRIVATE fastsim::fastsim_se2_planner)
```

## C++ API

The umbrella header is `fastsim/se2/planner.hpp`:

```cpp
#include <fastsim/se2/planner.hpp>

using namespace fastsim::se2;

std::vector<std::uint8_t> cells(width * height, 0);  // row-major, y=0 first
Costmap map(width, height, resolution, origin_x, origin_y, std::move(cells));

PlanRequest request;
request.start = {1.0, 1.0, 0.0};           // meters, meters, radians
request.goal = {7.0, 7.0, 0.0};
request.footprint = CircleFootprint{0.20};
request.map_revision = 10;
request.goal_revision = 20;
request.robot_revision = 30;

PlannerConfig config;
config.minimum_turning_radius = 0.40;
config.allow_reverse = false;
config.allow_in_place_rotation = true;  // allowed, with a preference for moving turns
config.max_planning_time_seconds = 2.0;

HybridAStar planner(map);                  // reuse resident map and CUDA workspace
CancellationToken token;
PlannerResult result = planner.plan(request, config, &token);

if (result.status == PlannerStatus::SUCCESS) {
  // result.path: Pose2D{x, y, yaw}
  // result.directions: +1 forward, -1 reverse, 0 rotation
  savePathCsv(result, "path.csv");
  saveResultJson(result, "result.json");
  savePlanSvg(map, request, result, "plan.svg");
}
```

Polygon and multipolygon footprints:

```cpp
request.footprint = PolygonFootprint{{
    {-0.30, -0.20}, {0.30, -0.20}, {0.30, 0.20}, {-0.30, 0.20}}};

request.footprint = MultiPolygonFootprint{{front_polygon, rear_polygon}};
```

Public interfaces are organized by responsibility under `include/fastsim/se2/`:

| Interface | Purpose |
|---|---|
| `Costmap` | Array-backed costmaps and world/grid coordinate conversion |
| `PlanRequest` / `PlannerConfig` | Start and goal poses, footprint, revisions, and all planner parameters |
| `HybridAStar::plan` | Planning and cancellation |
| `PlannerResult` | Status, path, directions, analytic segments, diagnostics, and revisions |
| `CollisionChecker` | Collision checks for a single pose or a complete path |
| `inflateCostmap` | Costmap inflation |
| `KinematicStateSpace` | Dubins/Reeds-Shepp distance and interpolation |
| `PathSmoother` | Smoothing, resampling, and minimum-turning-radius validation |
| `loadCostmapCsv/Pgm` | File-based map input |
| `savePathCsv/saveResultJson` | Path and complete-result output |
| `renderPlanSvg/savePlanSvg` | Rendering to an in-memory string or an SVG file |

Costmap values use the following convention: `0` is free space, `1..252` are soft costs, `253` is also a soft cost, `254` is lethal, and `255` is unknown space. Map arrays are row-major, with the first row representing `y=0`. PGM files are read in the usual image order with the top row first, then flipped so the first stored row represents world-coordinate `y=0`. Pixel values are scaled to `0..255` using the PGM maximum value without inverting black and white.

## CLI: map input, path output, and rendering

```bash
./build/fastsim-se2-plan \
  --map examples/map.csv --resolution 0.1 \
  --origin 0 0 \
  --start 0.25 0.25 0 --goal 1.75 1.75 0 \
  --radius 0.08 \
  --max-time 2 \
  --path-csv path.csv \
  --result-json result.json \
  --svg plan.svg
```

Use `--polygon footprint.csv` instead of a circular footprint. Pass the option more than once to create a multipolygon footprint. Run with `--help` to list all CLI options. JSON and SVG output is still produced when planning fails, making it possible to inspect the status, start and goal poses, and map.

## Python API

The pip package exposes bindings corresponding to the C++ API:

```python
import numpy as np
import fastsim_navigation as se2

cells = np.zeros((80, 80), dtype=np.uint8)
costmap = se2.Costmap(cells, 0.1, 0.0, 0.0)
planner = se2.HybridAStar(costmap)

request = se2.PlanRequest()
request.start = se2.Pose2D(1.0, 1.0, 0.0)
request.goal = se2.Pose2D(7.0, 7.0, 0.0)
request.footprint = se2.CircleFootprint(0.2)

config = se2.PlannerConfig()
result = planner.plan(request, config)
poses = result.path_array          # shape: (N, 3), float64
directions = result.directions_array  # shape: (N,), int8
se2.save_result_json(result, "result.json")
se2.save_plan_svg(costmap, request, result, "plan.svg")
```

The Python API also provides `cells_array`, CSV/PGM loading, collision checking, inflation, kinematic interpolation, smoothing, cancellation, status names, and SVG string rendering.

Reuse a planner with `planner.update_costmap(next_costmap)` (C++:
`updateCostmap`). With unchanged grid coordinates, only changed contiguous cell
ranges are uploaded; an identical map does no device update. A changed grid frame
requires a full upload, while retaining the planner and its stream. Grid storage
is reserved for up to 4,194,304 cells, with at most 4096 cells on either axis.
Changed maps invalidate route heuristics. Invalid dimensions are rejected before
mutation; a CUDA update failure makes the planner unusable and requires disposal.

## Tests and example

CUDA is enabled by default. `HybridAStar` keeps the established public name and
calls the same engine as the advanced `CudaSeedPlanner` API. See [the CUDA guide](docs/cuda-seeds.md)
for preserved configuration fields, device selection, independent tests, and
benchmarks. `FASTSIM_SE2_BUILD_CUDA=OFF` builds non-planning utilities; constructing
a planner in that build raises an explicit error. There is no CPU planning fallback.

See the [synthetic success-rate evaluation](docs/cuda-success-rate.md) for 180
known-feasible tasks, seed-only comparisons, and the limits of the measured rates.

```bash
ctest --test-dir build --output-on-failure
./build/se2_planner_example
PYTHONPATH=build python -c "import _se2_planner; print(_se2_planner.__doc__)"
```

The example writes `example_path.csv`, `example_result.json`, and `example_plan.svg` to the current directory. See `THIRD_PARTY_NOTICES.md` for third-party dependencies and design references.

### Continuous yaw bounds

`PlanRequest.yaw_bounds = (lower, upper)` optionally constrains continuous world
heading lifted from `start.yaw`, in radians. Goal headings remain modulo `2*pi`;
any equivalent goal heading inside the interval is eligible. Infinite endpoints
support one-sided bounds. NaN, reversed intervals and out-of-range starts are
invalid requests. Omitting the interval preserves the existing SE(2) contract.

Seeds, search edges, goal connectors and final analytic segments obey the
interval. Search retains distinct full-turn windings. Bounded requests retain
the collision-validated straight/arc/rotation route without optional Bezier
refinement, whose interior heading extrema are not yet certified. The usual
collision, deadline and work limits still apply. A bounded request may therefore
fail within its budget even when an unbounded route exists. Rebuild the Python
bindings when adopting this request field.
