#pragma once

#include <cstddef>
#include <vector>

#include "fastsim/se2/costmap.hpp"

namespace fastsim::se2 {

class ObstacleHeuristic {
 public:
  ObstacleHeuristic(const Costmap& costmap, GridIndex goal, bool allow_unknown,
                    double cost_penalty);
  double distance(std::size_t x, std::size_t y) const;

 private:
  std::size_t width_;
  std::size_t height_;
  std::vector<double> distances_;
};

}  // namespace fastsim::se2
