#include <cstdint>
#include <vector>

#include <fastsim/se2/planner.hpp>
#ifdef FASTSIM_CONSUMER_CUDA
#include <fastsim/se2/cuda_seed_planner.hpp>
#endif

int main() {
  std::vector<std::uint8_t> cells(100, 0);
  fastsim::se2::Costmap map(10, 10, 0.1, 0.0, 0.0, std::move(cells));
#ifdef FASTSIM_CONSUMER_CUDA
  fastsim::se2::CudaSeedPlanner planner(map);
  if(planner.deviceName().empty()) return 1;
#endif
#ifdef FASTSIM_SE2_HAS_CUDA
  // Existing consumers link only the original target and call the original API.
  fastsim::se2::HybridAStar public_planner(map);
  fastsim::se2::PlanRequest request;
  request.start={0.2,0.5,0.0}; request.goal={0.7,0.5,0.0};
  request.footprint=fastsim::se2::CircleFootprint{0.05};
  fastsim::se2::PlannerConfig config;
  if(!config.allow_in_place_rotation || config.allow_reverse) return 1;
  if(public_planner.plan(request,config).status!=fastsim::se2::PlannerStatus::SUCCESS) return 1;
#endif
  return map.width() == 10 ? 0 : 1;
}
