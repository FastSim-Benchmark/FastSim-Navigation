#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "fastsim/se2/pose2d.hpp"

namespace fastsim::se2 {

enum class PlannerStatus {
  SUCCESS,
  NO_PATH,
  TIMEOUT,
  CANCELLED,
  INVALID_REQUEST,
  START_OUT_OF_BOUNDS,
  GOAL_OUT_OF_BOUNDS,
  START_IN_COLLISION,
  GOAL_IN_COLLISION,
  MAX_NODES_EXCEEDED,
  INTERNAL_ERROR,
};

struct PlannerDiagnostics {
  double first_solution_time_ms{0.0};
  double guide_time_ms{0.0};
  double shortcut_time_ms{0.0};
  double shortcut_gpu_time_ms{0.0};
  std::uint32_t shortcut_candidates{0};
  std::uint32_t shortcut_accepts{0};
  double first_path_length{0.0};
  std::uint32_t guide_attempts{0};
  std::uint32_t guide_failures{0};
  std::uint32_t guide_timeouts{0};
  std::uint32_t guided_seeds{0};
  std::uint32_t global_seeds{0};
  std::uint32_t corridor_seeds{0};

  std::uint32_t continuity_blends{0};
  std::uint32_t continuity_stops{0};
  std::uint32_t continuity_collision_rejections{0};
  std::uint32_t continuity_geometry_rejections{0};
  bool continuity_budget_exhausted{false};
  bool obstacle_heuristic_cache_hit{false};
  double total_time_ms{0.0};
  double search_time_ms{0.0};
  double obstacle_heuristic_time_ms{0.0};
  double kinematic_heuristic_time_ms{0.0};
  double collision_check_time_ms{0.0};
  double analytic_expansion_time_ms{0.0};
  double smoothing_time_ms{0.0};
  std::uint64_t expanded_nodes{0};
  std::uint64_t generated_nodes{0};
  std::uint64_t collision_checks{0};
  double path_length{0.0};
  std::uint32_t reverse_count{0};
  std::uint32_t direction_switch_count{0};
  std::uint32_t in_place_rotation_count{0};
};

// Analytic geometry used by GPU rollout, in path order. length is signed
// travel; curvature is d(yaw)/d(length). rotation is an in-place yaw change.
// sample_count is the number of validated intervals, excluding the start.
// Consumers using position interpolation must advance at most 1/sample_count
// in normalized segment progress per frame to retain the swept-path envelope.
struct PathSegment {
  Pose2D start;
  double length{0.0};
  double curvature{0.0};
  double rotation{0.0};
  std::uint32_t sample_count{0};
  // Optional degree-seven Cartesian Bezier in world coordinates.
  // For a blend, length is signed parameter span, not geometric arc length.
  std::vector<Point2D> control_points{};
};

Pose2D samplePathSegment(const PathSegment& segment, double progress);

struct PlannerResult {
  PlannerStatus status{PlannerStatus::INTERNAL_ERROR};
  std::string message;
  std::vector<Pose2D> path;
  // One motion direction per output pose: +1 forward, -1 reverse, 0 rotation.
  std::vector<std::int8_t> directions;
  PlannerDiagnostics diagnostics;
  std::uint64_t map_revision{0};
  std::uint64_t goal_revision{0};
  std::uint64_t robot_revision{0};
  std::vector<PathSegment> segments;
  // Original request.goals index, or 0 for a single goal; -1 on failure.
  std::int32_t goal_index{-1};

  bool matchesRevisions(std::uint64_t current_map_revision,
                        std::uint64_t current_goal_revision,
                        std::uint64_t current_robot_revision) const noexcept {
    return map_revision == current_map_revision &&
           goal_revision == current_goal_revision &&
           robot_revision == current_robot_revision;
  }
};

}  // namespace fastsim::se2
