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
- Version: 1.5.2 (Ubuntu Jammy package `1.5.2+ds1-1`).
- Linkage: dynamically linked; wheel bundles `libompl.so.16` plus its ODE/CCD
  runtime dependencies under `fastsim/.libs` with relative RPATH.
- License: BSD-3-Clause. The redistributed binary notice is included at
  `fastsim_navigation/licenses/OMPL.txt` in the wheel.

## Open Dynamics Engine / libccd

- Purpose: transitive runtime dependencies of the Ubuntu OMPL binary.
- Versions: ODE 0.16.2, libccd 2.1.
- Redistributed binary copyright/license notices are bundled at
  `fastsim_navigation/licenses/ODE.txt` and
  `fastsim_navigation/licenses/libccd.txt`.

## Boost C++ Libraries

- Version: 1.74.0.
- Purpose: OMPL runtime `serialization` and `filesystem` dependencies.
- License: Boost Software License 1.0. The license notice is bundled at
  `fastsim_navigation/licenses/Boost.txt`.
