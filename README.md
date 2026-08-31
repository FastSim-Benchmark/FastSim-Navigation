# FastSim C++ SE(2) Navigation

[![PyPI](https://img.shields.io/pypi/v/fastsim-navigation.svg)](https://pypi.org/project/fastsim-navigation/)

FastSim C++ SE(2) Navigation is a simulator-independent C++17 Hybrid A* navigation library extracted from FastSim. The core library has no dependency on ROS, Nav2, Isaac, USD, or the Python runtime, so it can be embedded directly in robotics applications. Python bindings are available as an optional module.

Features include:

- Dubins and Reeds-Shepp kinematics with analytic expansion
- Forward and reverse motion, direction changes, and optional in-place rotation
- Circular, polygon, and multipolygon robot footprints
- `uint8` costmaps, unknown-space policies, and costmap inflation
- Cached obstacle heuristics, path smoothing, resampling, and curvature validation
- Timeouts, node limits, thread-safe cancellation, and map/goal/robot revision propagation
- Complete paths with per-pose directions, status, messages, and performance diagnostics
- C++, Python, and CLI interfaces
- CSV and PGM map input, CSV and JSON path output, and SVG path rendering

## Installation

You can install the prebuilt [`fastsim-navigation` package from PyPI](https://pypi.org/project/fastsim-navigation/) or build the C++ library from this repository. Both options provide the same navigation implementation. The PyPI package is recommended for Python users because it includes the command-line tool and all required native runtime libraries. Build from source when embedding the C++ library or developing the project.

### Recommended: PyPI package

The package supports CPython 3.12 on Linux x86-64 with glibc 2.35 or newer. Only prebuilt wheels are published. OMPL, ODE, CCD, and the required Boost runtime libraries are bundled in the wheel, so installation and use do not require CMake, a C++ compiler, Eigen3, OMPL, or pybind11:

```bash
python3.12 -m pip install --only-binary=:all: fastsim-navigation
```

After installation:

```python
import fastsim_navigation as se2
```

On an unsupported Python version or platform, pip reports that no compatible distribution is available; it does not fall back to CMake or a local source build.

### Alternative: build the C++ library from source

The CMake project is intended for maintainers and applications that embed the C++ library. It is not included in the PyPI wheel and is not part of the installation process for Python users. Building it requires CMake 3.20 or newer, a C++17 compiler, Eigen3 headers, and OMPL 1.5 or newer. Building the Python module also requires pybind11.

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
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
config.allow_reverse = true;
config.max_planning_time_seconds = 2.0;

HybridAStar planner(map);                  // reuse to retain heuristic cache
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
| `PlannerResult` | Status, path, directions, diagnostics, and revisions |
| `CollisionChecker` | Collision checks for a single pose or a complete path |
| `inflateCostmap` | Costmap inflation |
| `KinematicStateSpace` | Dubins/Reeds-Shepp distance and interpolation |
| `PathSmoother` | Smoothing, resampling, and minimum-turning-radius validation |
| `loadCostmapCsv/Pgm` | File-based map input |
| `savePathCsv/saveResultJson` | Path and complete-result output |
| `renderPlanSvg/savePlanSvg` | Rendering to an in-memory string or an SVG file |

Costmap values use the following convention: `0` is free space, `1..252` are soft costs, `253/254` are obstacles, and `255` is unknown space. Map arrays are row-major, with the first row representing `y=0`. PGM files are read in the usual image order with the top row first, then flipped so the first stored row represents world-coordinate `y=0`. Pixel values are scaled to `0..255` using the PGM maximum value without inverting black and white.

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

## Tests and example

```bash
ctest --test-dir build --output-on-failure
./build/se2_planner_example
PYTHONPATH=build python -c "import _se2_planner; print(_se2_planner.__doc__)"
```

The example writes `example_path.csv`, `example_result.json`, and `example_plan.svg` to the current directory. See `THIRD_PARTY_NOTICES.md` for third-party dependencies and design references.
