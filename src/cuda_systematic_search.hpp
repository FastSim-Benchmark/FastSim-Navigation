#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "fastsim/se2/cuda_seed_planner.hpp"
#include "cuda_seed_device.hpp"

namespace fastsim::se2::cuda_detail {

struct SearchOutcome { PlannerStatus status; std::string message; };

// CPU schedules a retained SE(2) frontier; the GPU checks short swept motions.
// One representative pose per bin is a resolution approximation, not a proof
// of continuous-space infeasibility. The map and heuristic cache belong here.
class SystematicSearch {
 public:
  explicit SystematicSearch(const Costmap& map);
  ~SystematicSearch();
  SearchOutcome run(DeviceBatch& device,const PlanRequest& request,
                    const CudaSeedConfig& config,double footprint_radius,double step,
                    CudaSeedResult& result,const std::function<bool()>& stopped,
                    const std::function<bool(std::vector<Pose2D>,double,std::vector<PathSegment>)>& accept,
                    bool lattice = false);
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fastsim::se2::cuda_detail
