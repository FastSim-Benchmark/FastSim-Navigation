#include "fastsim/se2/path_smoother.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fastsim::se2 {

bool PathSmoother::respectsTurningRadius(const std::vector<Pose2D>& path,
                                         double minimum_radius) {
  // Derive curvature from chord length and the path's SE(2) heading change.
  // A three-position circumcircle is not invariant under linear densification:
  // inserting a midpoint around a source vertex halves its inferred radius.
  for(std::size_t i=1;i<path.size();++i) {
    const double chord=std::hypot(
        path[i].x-path[i-1].x,path[i].y-path[i-1].y);
    const double heading_change=std::abs(normalizeYaw(
        path[i].yaw-path[i-1].yaw));
    if(heading_change<1e-10) continue;
    if(chord<1e-12) return false;
    const double radius=chord/(2.0*std::sin(heading_change*0.5));
    // OMPL interpolation and chord discretization differ from the analytic
    // radius by a small second-order term; allow 1%, far below one yaw bin.
    if(radius+std::max(1e-6,minimum_radius*1e-2)<minimum_radius) return false;
  }
  return true;
}

std::vector<Pose2D> PathSmoother::smooth(
    const std::vector<Pose2D>& original,const CollisionChecker& checker,
    const Footprint& footprint,const PlannerConfig& config) {
  if(original.size()<3) return original;
  std::vector<Pose2D> current=original;
  for(std::uint32_t iteration=0;iteration<config.smoother_max_iterations;++iteration) {
    auto candidate=current; double change=0.0;
    for(std::size_t i=1;i+1<candidate.size();++i) {
      const double old_x=candidate[i].x,old_y=candidate[i].y;
      candidate[i].x+=config.smoother_weight_data*(original[i].x-candidate[i].x)+
                      config.smoother_weight_smooth*(current[i-1].x+current[i+1].x-2.0*candidate[i].x);
      candidate[i].y+=config.smoother_weight_data*(original[i].y-candidate[i].y)+
                      config.smoother_weight_smooth*(current[i-1].y+current[i+1].y-2.0*candidate[i].y);
      change+=std::abs(candidate[i].x-old_x)+std::abs(candidate[i].y-old_y);
    }
    for(std::size_t i=1;i+1<candidate.size();++i)
      candidate[i].yaw=std::atan2(candidate[i+1].y-candidate[i-1].y,
                                  candidate[i+1].x-candidate[i-1].x);
    if(checker.validatePath(candidate,footprint,config.collision_check_step).collision ||
       !respectsTurningRadius(candidate,config.minimum_turning_radius)) break;
    current=std::move(candidate);
    if(change<config.smoother_tolerance) break;
  }
  return current;
}

std::vector<Pose2D> PathSmoother::resample(const std::vector<Pose2D>& path,
                                           double spacing) {
  if(!std::isfinite(spacing)||spacing<=0) throw std::invalid_argument("path spacing must be positive");
  if(path.size()<2) return path;
  // Preserve every source vertex and only densify segments.  Carrying sample
  // spacing across vertices can omit a corner and replace it by a chord; that
  // both permits a 2*spacing gap and may cut through an obstacle/cusp.
  std::vector<Pose2D> output{path.front()};
  for(std::size_t i=1;i<path.size();++i) {
    const Pose2D from=path[i-1],to=path[i]; const double length=std::hypot(to.x-from.x,to.y-from.y);
    if(length<1e-12) {
      if(std::abs(normalizeYaw(to.yaw-output.back().yaw))>1e-12) output.push_back(to);
      continue;
    }
    const auto steps=static_cast<std::size_t>(std::ceil(length/spacing));
    for(std::size_t step=1;step<=steps;++step) {
      const double t=static_cast<double>(step)/static_cast<double>(steps);
      output.push_back({from.x+t*(to.x-from.x),from.y+t*(to.y-from.y),
                        normalizeYaw(from.yaw+t*normalizeYaw(to.yaw-from.yaw))});
    }
  }
  return output;
}

}  // namespace fastsim::se2
