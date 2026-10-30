#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "fastsim/se2/costmap.hpp"
#include "fastsim/se2/footprint.hpp"

namespace fastsim::se2 {

struct CollisionResult {
  bool collision{false};
  bool outside_map{false};
  std::uint8_t max_cost{0};
};

class CollisionChecker {
 public:
  explicit CollisionChecker(const Costmap& costmap, bool allow_unknown = false)
      : costmap_(costmap), allow_unknown_(allow_unknown) {}

  CollisionResult check(const Pose2D& pose, const Footprint& footprint) const;
  // Internal hot-path entry after the caller has validated the footprint once.
  CollisionResult checkValidated(const Pose2D& pose,
                                 const Footprint& footprint) const;
  CollisionResult validatePath(const std::vector<Pose2D>& path,
                               const Footprint& footprint,
                               double interpolation_step) const;
  // Internal bounded validation. Interruption returns collision=true: an
  // incompletely checked path must never be admitted as collision-free.
  CollisionResult validatePathUntil(const std::vector<Pose2D>& path,
                                   const Footprint& footprint,
                                   double interpolation_step,
                                   const std::function<bool()>& stopped) const;

 private:
  CollisionResult checkCircle(const Pose2D& pose,
                              const CircleFootprint& circle) const;
  CollisionResult checkPolygon(const Pose2D& pose,
                               const PolygonFootprint& polygon) const;
  CollisionResult checkMultiPolygon(
      const Pose2D& pose, const MultiPolygonFootprint& multi_polygon) const;
  bool blocked(std::uint8_t cost) const noexcept;

  const Costmap& costmap_;
  bool allow_unknown_;
};

Costmap inflateCostmap(const Costmap& source, double inflation_radius,
                       double inscribed_radius, double cost_scaling_factor);

}  // namespace fastsim::se2
