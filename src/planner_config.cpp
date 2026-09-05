#include "fastsim/se2/planner_config.hpp"

#include <cmath>

namespace fastsim::se2 {
namespace {
void positive(double value, const char* name, std::vector<std::string>& errors) {
  if (!std::isfinite(value) || value <= 0.0) {
    errors.emplace_back(std::string(name) + " must be finite and positive");
  }
}

void nonNegative(double value, const char* name,
                 std::vector<std::string>& errors) {
  if (!std::isfinite(value) || value < 0.0) {
    errors.emplace_back(std::string(name) + " must be finite and non-negative");
  }
}
}  // namespace

std::vector<std::string> PlannerConfig::validate() const {
  std::vector<std::string> errors;
  positive(minimum_turning_radius, "minimum_turning_radius", errors);
  if (angle_bins < 8) errors.emplace_back("angle_bins must be at least 8");
  nonNegative(position_tolerance, "position_tolerance", errors);
  nonNegative(yaw_tolerance, "yaw_tolerance", errors);
  positive(collision_check_step, "collision_check_step", errors);
  positive(path_output_spacing, "path_output_spacing", errors);
  nonNegative(cost_penalty, "cost_penalty", errors);
  nonNegative(non_straight_penalty, "non_straight_penalty", errors);
  nonNegative(reverse_penalty, "reverse_penalty", errors);
  nonNegative(direction_switch_penalty, "direction_switch_penalty", errors);
  nonNegative(steering_change_penalty, "steering_change_penalty", errors);
  nonNegative(retrospective_penalty, "retrospective_penalty", errors);
  if (max_expanded_nodes == 0) errors.emplace_back("max_expanded_nodes must be positive");
  positive(max_planning_time_seconds, "max_planning_time_seconds", errors);
  if (max_planning_time_seconds > 86400.0)
    errors.emplace_back("planning budget must not exceed one day");
  if (terminal_check_interval == 0) errors.emplace_back("terminal_check_interval must be positive");
  positive(analytic_expansion_ratio, "analytic_expansion_ratio", errors);
  positive(analytic_expansion_max_length, "analytic_expansion_max_length", errors);
  if (smoother_max_iterations == 0) errors.emplace_back("smoother_max_iterations must be positive");
  nonNegative(smoother_weight_data, "smoother_weight_data", errors);
  nonNegative(smoother_weight_smooth, "smoother_weight_smooth", errors);
  positive(smoother_tolerance, "smoother_tolerance", errors);
  return errors;
}

}  // namespace fastsim::se2
