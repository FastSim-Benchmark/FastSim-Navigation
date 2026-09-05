# Third-Party Notices

This file records the third-party design references and linked runtime
dependencies used by the completed FastSim native SE(2) planner.

## Navigation2 Smac Planner

- Project: Navigation2
- Repository: <https://github.com/ros-navigation/navigation2>
- Package: `nav2_smac_planner`
- Fixed reference commit: `d64b616421e82427bbd67414a125986b60594a52`
- License: Apache License 2.0
- Current use: algorithm and behavior reference only. The FastSim planner is
  an independent implementation; no Nav2 source is copied or linked.
- Files reviewed initially:
  - `include/nav2_smac_planner/a_star.hpp`
  - `include/nav2_smac_planner/node_hybrid.hpp`
  - `include/nav2_smac_planner/analytic_expansion.hpp`

No copied or modified Nav2 upstream files are present in this implementation.

## Open Motion Planning Library (OMPL)

- Project: Open Motion Planning Library
- Website: <https://ompl.kavrakilab.org/>
- Intended use: native Dubins and Reeds-Shepp state spaces only.
- Version: 1.7.0 (official source tag `1.7.0`).
- Linkage: source builds dynamically link the supplied OMPL and Boost runtime
  libraries. Previously released CPU wheels bundled these libraries through
  release repair; local CUDA source wheels do not automatically bundle them.
- License: BSD-3-Clause. The redistributed binary notice is included at
  `fastsim_navigation/licenses/OMPL.txt` in the wheel.

## Boost C++ Libraries

- Previous CPU release version: 1.74.0 (Ubuntu Jammy package `1.74.0-14ubuntu3`).
  Source builds use the Boost runtime required by the supplied OMPL build.
- Purpose: OMPL runtime `serialization` and `filesystem` dependencies.
- License: Boost Software License 1.0. The license notice is bundled at
  `fastsim_navigation/licenses/Boost.txt`.

## NVIDIA CUDA Toolkit

- Website: <https://developer.nvidia.com/cuda-toolkit>
- Purpose: compilation and runtime execution of the independent CUDA seed
  planner's own trajectory and footprint-checking kernels.
- Enabled by default with `FASTSIM_SE2_BUILD_CUDA=ON`. Disabling it builds
  non-planning utilities only. The planner links the CUDA runtime; no NVIDIA
  driver is bundled by this repository.
- CUDA Toolkit components are supplied under NVIDIA's CUDA Toolkit license,
  independently of this repository's license.
- cuRobo is a design reference for batched seeds and GPU execution. No cuRobo
  code, private implementation, or runtime dependency is copied or linked.
