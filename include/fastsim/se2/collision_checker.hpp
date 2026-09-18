#pragma once

#include <cstdint>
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
  explicit CollisionChecker(const Costmap& costmap, bool allow_unknown = false);

  CollisionResult check(const Pose2D& pose, const Footprint& footprint) const;
  // Internal hot-path entry after the caller has validated the footprint once.
  CollisionResult checkValidated(const Pose2D& pose,
                                 const Footprint& footprint) const;
  CollisionResult validatePath(const std::vector<Pose2D>& path,
                               const Footprint& footprint,
                               double interpolation_step) const;

 private:
  CollisionResult checkCircle(const Pose2D& pose,
                              const CircleFootprint& circle) const;
  CollisionResult checkPolygon(const Pose2D& pose,
                               const PolygonFootprint& polygon) const;
  CollisionResult checkMultiPolygon(
      const Pose2D& pose, const MultiPolygonFootprint& multi_polygon) const;
  bool hasNonzeroCost(std::size_t min_x, std::size_t min_y,
                      std::size_t max_x, std::size_t max_y) const noexcept;
  bool blocked(std::uint8_t cost) const noexcept;

  const Costmap& costmap_;
  bool allow_unknown_;
  std::vector<std::size_t> nonzero_cost_prefix_;
};

Costmap inflateCostmap(const Costmap& source, double inflation_radius,
                       double inscribed_radius, double cost_scaling_factor);

}  // namespace fastsim::se2
