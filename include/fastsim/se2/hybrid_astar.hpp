#pragma once

#include <atomic>
#include <memory>
#include <mutex>

#include "fastsim/se2/collision_checker.hpp"
#include "fastsim/se2/plan_request.hpp"
#include "fastsim/se2/planner_config.hpp"
#include "fastsim/se2/planner_result.hpp"
#include "fastsim/se2/obstacle_heuristic.hpp"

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

class HybridAStar {
 public:
  explicit HybridAStar(Costmap costmap);
  ~HybridAStar();
  PlannerResult plan(const PlanRequest& request, const PlannerConfig& config,
                     const CancellationToken* cancellation = nullptr) const;

 private:
  class Workspace;
  struct HeuristicCacheKey {
    std::uint64_t map_revision;
    std::size_t goal_x;
    std::size_t goal_y;
    bool allow_unknown;
    double cost_penalty;
    bool operator==(const HeuristicCacheKey& other) const noexcept {
      return map_revision == other.map_revision && goal_x == other.goal_x &&
             goal_y == other.goal_y && allow_unknown == other.allow_unknown &&
             cost_penalty == other.cost_penalty;
    }
  };
  Costmap costmap_;
  mutable std::mutex planning_mutex_;
  mutable std::unique_ptr<Workspace> workspace_;
  mutable std::mutex cache_mutex_;
  mutable std::unique_ptr<HeuristicCacheKey> cache_key_;
  mutable std::shared_ptr<const ObstacleHeuristic> cached_obstacle_heuristic_;
};

}  // namespace fastsim::se2
