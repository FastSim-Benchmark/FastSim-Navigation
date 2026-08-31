# fastsim-navigation

FastSim's standalone Hybrid A* SE(2) navigation package, with a Python API and the `fastsim-se2-plan` command-line tool.

## Installation

Installing the prebuilt PyPI package is the recommended option for Python users. The same navigation implementation can also be built from the source repository for C++ embedding or project development.

The published distribution supports:

- CPython 3.12
- Linux x86-64
- glibc 2.35 or newer

Only prebuilt wheels are published; there is no source distribution. OMPL, ODE, CCD, and the required Boost runtime libraries are bundled in the wheel, so users do not need a local build environment or system navigation libraries.

```bash
python3.12 -m pip install --only-binary=:all: fastsim-navigation
```

On an unsupported Python version or platform, pip reports that no compatible distribution is available and does not attempt to compile the package locally.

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
config.allow_reverse = True

result = planner.plan(request, config)
if result.status == se2.PlannerStatus.SUCCESS:
    print(result.path_array)       # shape: (N, 3), float64
    print(result.directions_array) # shape: (N,), int8
```

Key features include:

- Dubins and Reeds-Shepp kinematics with analytic expansion
- Forward and reverse motion, direction changes, and optional in-place rotation
- Circular, polygon, and multipolygon robot footprints
- `uint8` costmaps, unknown-space policies, and costmap inflation
- Cached obstacle heuristics, path smoothing, resampling, and curvature validation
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

Run with `--help` to list all options. Costmap values use `0` for free space, `1..252` for soft costs, `253/254` for obstacles, and `255` for unknown space.

Third-party component and license information is included in the wheel under `fastsim_navigation/licenses/`.
