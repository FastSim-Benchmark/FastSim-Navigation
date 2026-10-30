#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "fastsim/se2/costmap.hpp"

namespace fastsim::se2 {

class ObstacleHeuristic {
 public:
  ObstacleHeuristic(const Costmap& costmap, GridIndex goal, bool allow_unknown,
                    double cost_penalty);
  // Cancellable construction for callers with an existing deadline. Incomplete
  // fields must not be used or cached; the original constructor always completes.
  ObstacleHeuristic(const Costmap& costmap, GridIndex goal, bool allow_unknown,
                    double cost_penalty, const std::function<bool()>& stopped);
  ObstacleHeuristic(const Costmap& costmap, const std::vector<GridIndex>& goals,
                    bool allow_unknown, double cost_penalty,
                    const std::function<bool()>& stopped = {});
  // Optional clearance preference only orders search; it never inflates the
  // collision map or removes a free cell from the reachability graph.
  ObstacleHeuristic(const Costmap& costmap, const std::vector<GridIndex>& goals,
                    bool allow_unknown, double cost_penalty,
                    const std::function<bool()>& stopped, double preferred_clearance);
  bool complete() const noexcept { return complete_; }
  double distance(std::size_t x, std::size_t y) const;

 private:
  std::size_t width_;
  std::size_t height_;
  std::vector<double> distances_;
  bool complete_{false};
};

}  // namespace fastsim::se2
