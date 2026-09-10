#pragma once

#include <atomic>
#include <memory>

#include "fastsim/se2/collision_checker.hpp"
#include "fastsim/se2/plan_request.hpp"
#include "fastsim/se2/planner_config.hpp"
#include "fastsim/se2/planner_result.hpp"

namespace fastsim::se2 {

class CancellationToken {
 public:
  void cancel() noexcept { cancelled_.store(true, std::memory_order_relaxed); }
  void reset() noexcept { cancelled_.store(false, std::memory_order_relaxed); }
  bool cancelled() const noexcept {
    return cancelled_.load(std::memory_order_relaxed);
  }

 private:
  std::atomic<bool> cancelled_{false};
};

// Historical public name. Planning uses the CUDA batched-seed engine.
// Construction requires a CUDA-enabled build and a visible NVIDIA device.
class HybridAStar {
 public:
  explicit HybridAStar(Costmap costmap);
  ~HybridAStar();
  // Preserve planner/stream buffers; upload only changed cells for a stable grid.
  void updateCostmap(Costmap costmap);
  PlannerResult plan(const PlanRequest& request, const PlannerConfig& config,
                     const CancellationToken* cancellation = nullptr) const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fastsim::se2
