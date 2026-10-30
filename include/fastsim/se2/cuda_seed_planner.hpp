#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fastsim/se2/hybrid_astar.hpp"

namespace fastsim::se2 {

// Advanced seed settings; the historical HybridAStar API uses the same engine.
struct CudaSeedConfig {
  double minimum_turning_radius{0.4};
  bool allow_reverse{false};
  bool prefer_continuous_motion{true};
  bool allow_in_place_rotation{true};
  bool allow_unknown{false};
  double in_place_rotation_penalty{4.0};  // metres of score per radian
  double reverse_penalty{1.0};           // extra score per reverse metre
  double cost_penalty{2.0};
  double non_straight_penalty{0.0};  // extra score per curved metre
  double direction_switch_penalty{0.0};
  double steering_change_penalty{0.0};
  double collision_check_step{0.025};   // maximum sampled footprint displacement
  double path_output_spacing{0.05};
  double max_planning_time_seconds{20.0};
  std::uint32_t seeds_per_batch{128};
  std::uint32_t max_batches{8};
  std::uint32_t max_samples_per_seed{4096};
  std::uint64_t random_seed{7};
  std::uint64_t max_evaluated_samples{20000000};
  bool use_cuda_graph{true};
  bool enable_systematic_search{true};
  bool cache_search_heuristic{true};
  double search_xy_resolution{0.1};
  std::uint32_t search_angle_bins{72};
  std::uint32_t search_batch_size{512};
  std::uint32_t search_max_states{1000000};  // storage grows only as exploration needs it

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

struct CudaSeedDiagnostics {
  int device_id{0};
  std::uint32_t batches{0};
  std::uint32_t seeds_evaluated{0};
  std::uint32_t feasible_seeds{0};
  std::uint32_t oversized_seeds{0};
  std::uint32_t graph_replays{0};
  double gpu_time_ms{0.0};
  double upload_time_ms{0.0};
  double seed_generation_time_ms{0.0};
  double validation_time_ms{0.0};
  double in_place_rotation_radians{0.0};
  bool systematic_search_used{false};
  bool search_heuristic_cache_hit{false};
  std::uint32_t search_expanded_states{0};
  std::uint32_t search_discovered_states{0};
  std::uint32_t search_batches{0};
  double systematic_search_time_ms{0.0};
  double search_gpu_time_ms{0.0};
};

struct CudaSeedResult : PlannerResult {
  CudaSeedDiagnostics cuda;
};

// Requires a CUDA build (enabled by default). Construction selects a device,
// creates a private stream, and uploads the initial costmap. CUDA errors
// are exceptions, never an implicit CPU fallback. Calls on one instance serialize.
class CudaSeedPlanner {
 public:
  explicit CudaSeedPlanner(Costmap costmap, int device_id = 0);
  ~CudaSeedPlanner();
  // Preserve planner/stream buffers; upload only changed cells for a stable grid.
  void updateCostmap(Costmap costmap);
  CudaSeedPlanner(const CudaSeedPlanner&) = delete;
  CudaSeedPlanner& operator=(const CudaSeedPlanner&) = delete;

  CudaSeedResult plan(const PlanRequest& request,
                      const CudaSeedConfig& config = {},
                      const CancellationToken* cancellation = nullptr) const;
  std::string deviceName() const;
  int deviceId() const noexcept;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fastsim::se2
