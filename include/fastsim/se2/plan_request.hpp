#pragma once

#include <cstdint>
#include <array>
#include <optional>
#include <vector>

#include "fastsim/se2/footprint.hpp"
#include "fastsim/se2/pose2d.hpp"

namespace fastsim::se2 {

struct PlanRequest {
  Pose2D start;
  Pose2D goal;
  Footprint footprint{CircleFootprint{0.25}};
  std::uint64_t map_revision{0};
  std::uint64_t goal_revision{0};
  std::uint64_t robot_revision{0};
  // Empty preserves the single goal API. Otherwise these 1..256 world poses
  // form one disjunction, sharing the deadline, search and sample budget.
  std::vector<Pose2D> goals;
  // Continuous world yaw, lifted from start.yaw. Goals remain modulo 2*pi.
  // Infinite endpoints permit one-sided bounds. Empty preserves SE(2) behavior.
  std::optional<std::array<double, 2>> yaw_bounds;
};

}  // namespace fastsim::se2
