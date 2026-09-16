#include "fastsim/se2/obstacle_heuristic.hpp"

#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace fastsim::se2 {

ObstacleHeuristic::ObstacleHeuristic(const Costmap& map, GridIndex goal,
                                     bool allow_unknown, double cost_penalty)
    : ObstacleHeuristic(map,goal,allow_unknown,cost_penalty,{}) {}

ObstacleHeuristic::ObstacleHeuristic(const Costmap& map, GridIndex goal,
                                     bool allow_unknown, double cost_penalty,
                                     const std::function<bool()>& stopped)
    : ObstacleHeuristic(map,std::vector<GridIndex>{goal},allow_unknown,cost_penalty,stopped) {}

ObstacleHeuristic::ObstacleHeuristic(const Costmap& map, const std::vector<GridIndex>& goals,
                                     bool allow_unknown, double cost_penalty,
                                     const std::function<bool()>& stopped)
    : width_(map.width()), height_(map.height()),
      distances_(width_ * height_, std::numeric_limits<double>::infinity()) {
  if (goals.empty()) throw std::invalid_argument("heuristic requires a goal");
  using Entry=std::tuple<double,std::size_t,std::size_t>;
  std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> queue;
  for(const auto goal:goals) {
    if (!map.isInside(goal.x, goal.y)) throw std::out_of_range("heuristic goal outside map");
    if(distances_[goal.y*width_+goal.x]==0.0) continue;
    distances_[goal.y*width_+goal.x]=0.0; queue.emplace(0.0,goal.y,goal.x);
  }
  constexpr int offsets[8][2]={{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
  std::size_t expanded=0;
  while(!queue.empty()) {
    if((expanded++%256)==0 && stopped && stopped()) return;
    const auto [distance,y,x]=queue.top(); queue.pop();
    if(distance!=distances_[y*width_+x]) continue;
    for(const auto& offset:offsets) {
      const auto nx=static_cast<long>(x)+offset[0], ny=static_cast<long>(y)+offset[1];
      if(nx<0||ny<0||nx>=static_cast<long>(width_)||ny>=static_cast<long>(height_)) continue;
      const auto cost=map.getCost(static_cast<std::size_t>(nx),static_cast<std::size_t>(ny));
      if(cost==254||(cost==255&&!allow_unknown)) continue;
      const double base=(offset[0]&&offset[1]?std::sqrt(2.0):1.0)*map.resolution();
      const double normalized=cost==255?1.0:static_cast<double>(cost)/252.0;
      const double candidate=distance+base*(1.0+cost_penalty*normalized);
      auto& stored=distances_[static_cast<std::size_t>(ny)*width_+static_cast<std::size_t>(nx)];
      if(candidate<stored) { stored=candidate; queue.emplace(candidate,static_cast<std::size_t>(ny),static_cast<std::size_t>(nx)); }
    }
  }
  complete_=true;
}

double ObstacleHeuristic::distance(std::size_t x,std::size_t y) const {
  if(!complete_) throw std::logic_error("incomplete obstacle heuristic");
  if(x>=width_||y>=height_) throw std::out_of_range("heuristic index outside map");
  return distances_[y*width_+x];
}

}  // namespace fastsim::se2
