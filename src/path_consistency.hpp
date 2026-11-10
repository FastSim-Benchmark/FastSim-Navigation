#pragma once

#include <cmath>
#include <vector>

#include "fastsim/se2/planner_result.hpp"

namespace fastsim::se2::detail {

// A sampled endpoint may have been replaced by the exact requested goal.
// That is valid only when the retained analytic primitive still describes it.
// Use a Euclidean position bound so a consumer's rigid frame rotation cannot
// turn an accepted discrepancy into a larger per-coordinate discrepancy.
inline bool samplesMatchSegments(const std::vector<Pose2D>& path,
                                 const std::vector<PathSegment>& segments) {
  constexpr double tolerance = 1e-7;
  if (path.empty()) return false;
  if (segments.empty()) return path.size() == 1;
  std::size_t offset = 0;
  for (const auto& segment : segments) {
    if (!segment.sample_count || segment.sample_count >= path.size() - offset)
      return false;
    for (std::uint32_t i = 0; i <= segment.sample_count; ++i) {
      const auto expected = samplePathSegment(
          segment, static_cast<double>(i) / segment.sample_count);
      const auto actual = path[offset + i];
      const double position_error = std::hypot(actual.x - expected.x, actual.y - expected.y);
      const double yaw_error = std::abs(normalizeYaw(actual.yaw - expected.yaw));
      if (!std::isfinite(position_error) || !std::isfinite(yaw_error) ||
          position_error > tolerance || yaw_error > tolerance)
        return false;
    }
    offset += segment.sample_count;
  }
  return offset == path.size() - 1;
}

}  // namespace fastsim::se2::detail
