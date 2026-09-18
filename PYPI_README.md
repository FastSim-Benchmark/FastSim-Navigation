# fastsim-navigation

Source version 0.1.7 adds collision-checked continuous-motion transitions and retains
analytic straight, circular-arc and rotation
primitives in `PlannerResult.segments` for curvature-aware trajectory timing.
See the repository's analytic-segment contract for the required sampling bound
and the position-playback collision envelope. Existing native consumers must
be rebuilt for the new result layout.

FastSim's simulator-independent C++17/CUDA SE(2) navigation package combines batched trajectory seeds with systematic search, with a Python API and the `fastsim-se2-plan` command-line tool.

The CPU proposes routes and maintains the search frontier; CUDA performs batched
trajectory rollout and full-footprint collision checks. Both planning stages
require independent final CPU validation and return on the first validated route.
Planning is bounded by time and work limits, without a global optimality or
completeness guarantee. `HybridAStar` remains the historical API name for this
CUDA engine.

## Installation

This development version requires an NVIDIA GPU (compute capability 7.5+), a
compatible driver and CUDA runtime, and native OMPL/Boost libraries. Build from
the source repository using `docs/cuda-seeds.md`. CUDA is enabled by default.
Source defaults allow 20 seconds, 20 million evaluated poses and one million
search records, with immediate return after a fully validated route is found.
Previously published CPU wheels are not upgraded by this source change.

The Python package currently targets CPython 3.12 and Linux x86-64. Locally built
wheels require their native runtime libraries and are not automatically portable
release artifacts. No source distribution is published. C++ consumers can build
from the repository without Python.

The historical `HybridAStar` class name, constructors, configuration fields,
request/result schemas, and CLI entry point are preserved. The original CPU
search is removed; these calls now run the CUDA seed engine. Missing GPUs fail
explicitly. Defaults allow penalized in-place rotation and prohibit reverse.

## Python API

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
config.minimum_turning_radius = 0.4
config.allow_reverse = False
config.allow_in_place_rotation = True

result = planner.plan(request, config)
if result.status == se2.PlannerStatus.SUCCESS:
    print(result.path_array)       # shape: (N, 3), float64
    print(result.directions_array) # shape: (N,), int8
```

Key features include:

- Batched route seeds, continuous Dubins curves, and GPU collision checking
- Systematic position/heading exploration after seed failure, sharing the same deadline
- Forward motion by default, penalized in-place rotation, and opt-in reverse
- Circular, polygon, and multipolygon robot footprints
- `uint8` costmaps, unknown-space policies, and costmap inflation
- Resident maps and CUDA Graph reuse; independent CPU validation
- Standalone heuristic, kinematics, smoothing, and resampling utilities
- Timeouts, node limits, cancellation, diagnostics, and revision propagation
- CSV and PGM map input, CSV and JSON path output, and SVG path rendering

## CLI

```bash
fastsim-se2-plan \
  --map map.csv --resolution 0.1 \
  --origin 0 0 \
  --start 0.25 0.25 0 \
  --goal 1.75 1.75 0 \
  --radius 0.08 \
  --path-csv path.csv \
  --result-json result.json \
  --svg plan.svg
```

Run with `--help` to list all options. Costmap values use `0` for free space, `1..253` for soft costs, `254` for lethal obstacles, and `255` for unknown space.

Third-party component and license information is included in the wheel under `fastsim_navigation/licenses/`.

## GPU configuration

Default CMake builds contain native kernels for multiple NVIDIA architectures
and PTX for forward JIT compatibility. Use `CUDA_VISIBLE_DEVICES` to select the
GPU used by existing calls, or the advanced `fastsim_navigation.cuda` API's
`device_id`. See `docs/cuda-seeds.md` for the compatibility matrix, source build,
configuration mapping, and benchmarks.
