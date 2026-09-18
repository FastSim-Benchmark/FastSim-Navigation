#pragma once

#include <functional>
#include "fastsim/se2/collision_checker.hpp"
#include "fastsim/se2/planner_result.hpp"

namespace fastsim::se2 {
struct ContinuityResult {
  std::uint32_t blends{0}, stops{0}, collision_rejections{0}, geometry_rejections{0};
  bool budget_exhausted{false};
};
// Optional refinement of an already admitted route. Failure retains that route.
ContinuityResult preferContinuousPath(
    std::vector<PathSegment>& segments, std::vector<Pose2D>& path,
    const CollisionChecker& checker, const Footprint& footprint,
    double footprint_radius, double step, double minimum_radius,
    std::size_t max_samples, const std::function<bool()>& stopped, bool enabled = true);
}
