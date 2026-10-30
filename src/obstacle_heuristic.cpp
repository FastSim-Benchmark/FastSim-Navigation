#include "fastsim/se2/obstacle_heuristic.hpp"

#include <algorithm>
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
    : ObstacleHeuristic(map,goals,allow_unknown,cost_penalty,stopped,0.0) {}

ObstacleHeuristic::ObstacleHeuristic(const Costmap& map, const std::vector<GridIndex>& goals,
                                     bool allow_unknown, double cost_penalty,
                                     const std::function<bool()>& stopped,double preferred_clearance)
    : width_(map.width()), height_(map.height()),
      distances_(width_ * height_, std::numeric_limits<double>::infinity()) {
  if (goals.empty()) throw std::invalid_argument("heuristic requires a goal");
  if(!std::isfinite(preferred_clearance) || preferred_clearance<0.0)
    throw std::invalid_argument("heuristic clearance must be finite and non-negative");
  const auto blocked=[&](std::size_t x,std::size_t y) {
    const auto cost=map.getCost(x,y);
    return cost==254 || (cost==255&&!allow_unknown);
  };
  std::vector<double> clearance;
  if(preferred_clearance>0.0) {
    clearance.resize(width_*height_);
    for(std::size_t y=0;y<height_;++y) {
      if(stopped && stopped()) return;
      for(std::size_t x=0;x<width_;++x) {
        auto& d=clearance[y*width_+x];
        d=blocked(x,y)?0.0:static_cast<double>(std::min({x+0.5,y+0.5,width_-x-0.5,height_-y-0.5}));
        if(d==0.0) continue;
        if(x) d=std::min(d,clearance[y*width_+x-1]+1.0);
        if(y) {
          d=std::min(d,clearance[(y-1)*width_+x]+1.0);
          if(x) d=std::min(d,clearance[(y-1)*width_+x-1]+1.414214);
          if(x+1<width_) d=std::min(d,clearance[(y-1)*width_+x+1]+1.414214);
        }
      }
    }
    for(std::size_t y=height_;y-->0;) {
      if(stopped && stopped()) return;
      for(std::size_t x=width_;x-->0;) {
        auto& d=clearance[y*width_+x];
        if(x+1<width_) d=std::min(d,clearance[y*width_+x+1]+1.0);
        if(y+1<height_) {
          d=std::min(d,clearance[(y+1)*width_+x]+1.0);
          if(x) d=std::min(d,clearance[(y+1)*width_+x-1]+1.414214);
          if(x+1<width_) d=std::min(d,clearance[(y+1)*width_+x+1]+1.414214);
        }
      }
    }
  }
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
      // Keep the legacy optimistic point field for the anchor queue. Only the
      // clearance-biased guidance avoids diagonal contacts between obstacles.
      if(preferred_clearance>0.0 && offset[0] && offset[1]) {
        if(blocked(static_cast<std::size_t>(nx),y) ||
           blocked(x,static_cast<std::size_t>(ny))) continue;
      }
      const double base=(offset[0]&&offset[1]?std::sqrt(2.0):1.0)*map.resolution();
      const double normalized=cost==255?1.0:static_cast<double>(cost)/252.0;
      // Penalize only cells whose every reference position is too close for
      // the contained body disk. Chamfer distance reaches an obstacle centre
      // (or map boundary); adding the cell half diagonal is an upper bound for
      // any reference position in the cell. Valid narrow passages receive no
      // clearance surcharge. Cells remain traversable in this heuristic graph.
      const double upper_distance=clearance.empty()?0.0:
          (clearance[static_cast<std::size_t>(ny)*width_+static_cast<std::size_t>(nx)]+
           std::sqrt(0.5)+1e-4)*map.resolution();
      const double bias=!clearance.empty() && upper_distance<preferred_clearance?100.0:0.0;
      const double candidate=distance+base*(1.0+cost_penalty*normalized+bias);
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
