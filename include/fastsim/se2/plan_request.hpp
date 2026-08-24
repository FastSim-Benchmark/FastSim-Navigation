#pragma once

#include <cstdint>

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
};

}  // namespace fastsim::se2
