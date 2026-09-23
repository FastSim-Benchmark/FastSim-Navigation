#pragma once

#include <cmath>
#include "fastsim/se2/plan_request.hpp"

namespace fastsim::se2::cuda_detail {
inline bool withinYawBounds(const PlanRequest& request, double yaw) {
  return std::isfinite(yaw) && (!request.yaw_bounds ||
      (yaw >= (*request.yaw_bounds)[0] && yaw <= (*request.yaw_bounds)[1]));
}

// Straight, constant-curvature and rotation segments have monotonic yaw.
// Checking their exact endpoints certifies the entire analytic motion.
template<class Segment>
bool boundedYawSegments(const PlanRequest& request, double start,
                        const Segment* segments, int count, double& end) {
  end=start;
  if(!withinYawBounds(request,end)) return false;
  for(int i=0;i<count;++i) {
    const auto& segment=segments[i];
    end+=segment.rotation!=0.0?segment.rotation:segment.length*segment.curvature;
    if(!withinYawBounds(request,end)) return false;
  }
  return true;
}
}  // namespace fastsim::se2::cuda_detail
