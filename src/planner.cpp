#include "fastsim/se2/hybrid_astar.hpp"

#include <chrono>
#include <stdexcept>
#include <utility>

#ifdef FASTSIM_SE2_HAS_CUDA
#include "fastsim/se2/cuda_seed_planner.hpp"
#endif

namespace fastsim::se2 {

class HybridAStar::Impl {
 public:
#ifdef FASTSIM_SE2_HAS_CUDA
  explicit Impl(Costmap map) : planner(std::move(map), 0) {}
  CudaSeedPlanner planner;
#else
  explicit Impl(Costmap) {
    throw std::runtime_error("navigation requires FASTSIM_SE2_BUILD_CUDA=ON and a visible NVIDIA GPU; this build provides utilities only");
  }
#endif
};

HybridAStar::HybridAStar(Costmap map) : impl_(std::make_unique<Impl>(std::move(map))) {}
HybridAStar::~HybridAStar() = default;

void HybridAStar::updateCostmap(Costmap map) {
#ifdef FASTSIM_SE2_HAS_CUDA
  impl_->planner.updateCostmap(std::move(map));
#else
  (void)map;
  throw std::runtime_error("CUDA navigation is unavailable in this utilities-only build");
#endif
}

PlannerResult HybridAStar::plan(const PlanRequest& request, const PlannerConfig& config,
                               const CancellationToken* cancellation) const {
#ifdef FASTSIM_SE2_HAS_CUDA
  const auto started = std::chrono::steady_clock::now();
  const auto errors = config.validate();
  if (!errors.empty()) {
    PlannerResult result;
    result.status = PlannerStatus::INVALID_REQUEST;
    result.message = errors.front();
    result.map_revision = request.map_revision;
    result.goal_revision = request.goal_revision;
    result.robot_revision = request.robot_revision;
    result.diagnostics.total_time_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    return result;
  }
  CudaSeedConfig settings;
  settings.enable_guided_sampling = config.enable_guided_sampling;
  settings.guide_resolution = config.guide_resolution;
  settings.guide_time_budget_seconds = config.guide_time_budget_seconds;
  settings.guided_seed_fraction = config.guided_seed_fraction;
  settings.global_seed_fraction = config.global_seed_fraction;
  settings.guide_corridor_width = config.guide_corridor_width;
  settings.quality_time_budget_seconds = config.quality_time_budget_seconds;
  settings.in_place_rotation_penalty = config.in_place_rotation_penalty;

  settings.minimum_turning_radius = config.minimum_turning_radius;
  settings.allow_in_place_rotation = config.allow_in_place_rotation;
  settings.prefer_continuous_motion = config.prefer_continuous_motion;
  settings.allow_reverse = config.allow_reverse;
  settings.allow_unknown = config.allow_unknown;
  settings.collision_check_step = config.collision_check_step;
  settings.path_output_spacing = config.path_output_spacing;
  settings.cost_penalty = config.cost_penalty;
  settings.reverse_penalty = config.reverse_penalty;
  settings.non_straight_penalty = config.non_straight_penalty;
  settings.direction_switch_penalty = config.direction_switch_penalty;
  settings.steering_change_penalty = config.steering_change_penalty;
  settings.search_angle_bins = config.angle_bins;
  settings.cache_search_heuristic = config.cache_obstacle_heuristic;
  settings.max_evaluated_samples = config.max_expanded_nodes;
  settings.max_planning_time_seconds = config.max_planning_time_seconds;
  PlannerResult result = impl_->planner.plan(request, settings, cancellation);
  result.diagnostics.total_time_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - started).count();
  return result;
#else
  (void)request; (void)config; (void)cancellation;
  throw std::runtime_error("CUDA navigation is unavailable in this utilities-only build");
#endif
}

}  // namespace fastsim::se2
