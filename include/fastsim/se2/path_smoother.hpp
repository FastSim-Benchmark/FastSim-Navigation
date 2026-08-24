#pragma once

#include <vector>

#include "fastsim/se2/collision_checker.hpp"
#include "fastsim/se2/planner_config.hpp"

namespace fastsim::se2 {

class PathSmoother {
 public:
  static std::vector<Pose2D> smooth(
      const std::vector<Pose2D>& path, const CollisionChecker& checker,
      const Footprint& footprint, const PlannerConfig& config);
  static std::vector<Pose2D> resample(const std::vector<Pose2D>& path,
                                      double spacing);
  static bool respectsTurningRadius(const std::vector<Pose2D>& path,
                                    double minimum_turning_radius);
};

}  // namespace fastsim::se2
