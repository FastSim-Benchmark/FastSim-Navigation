#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace fastsim::se2 {

struct PlannerConfig {
  double minimum_turning_radius{0.4};
  double in_place_rotation_penalty{4.0};
  bool allow_in_place_rotation{true};
  bool allow_reverse{false};
  bool prefer_continuous_motion{true};
  // Search/smoothing utility parameters remain source-compatible. See
  // docs/cuda-seeds.md for their scope in the seed planner.
  std::uint32_t angle_bins{72};
  double position_tolerance{0.1};
  double yaw_tolerance{0.1};
  double collision_check_step{0.025};
  double path_output_spacing{0.05};
  double cost_penalty{2.0};
  double non_straight_penalty{1.05};
  double reverse_penalty{2.0};
  double direction_switch_penalty{2.0};
  double steering_change_penalty{0.05};
  double retrospective_penalty{0.0};
  // Capacity/deadline ceilings; return immediately after a validated solution.
  std::uint64_t max_expanded_nodes{20000000};
  double max_planning_time_seconds{20.0};
  std::uint32_t terminal_check_interval{256};
  bool allow_unknown{false};
  bool cache_obstacle_heuristic{true};
  double analytic_expansion_ratio{3.5};
  double analytic_expansion_max_length{3.0};
  std::uint8_t analytic_expansion_max_cost{200};
  bool smooth_path{true};
  std::uint32_t smoother_max_iterations{1000};
  double smoother_weight_data{0.2};
  double smoother_weight_smooth{0.3};
  double smoother_tolerance{1e-10};

  // Optional bounded route guidance. Disable to retain legacy seed generation.
  bool enable_guided_sampling{true};
  double guide_resolution{0.2};
  double guide_time_budget_seconds{0.02};
  double guided_seed_fraction{0.5};
  double global_seed_fraction{0.3};
  double guide_corridor_width{0.6};
  double quality_time_budget_seconds{0.03};

  std::vector<std::string> validate() const;
};

}  // namespace fastsim::se2
