#pragma once

#include <cstddef>
#include <string>

#include "fastsim/se2/costmap.hpp"
#include "fastsim/se2/plan_request.hpp"
#include "fastsim/se2/planner_result.hpp"

namespace fastsim::se2 {

struct SvgRenderOptions {
  std::size_t pixels_per_cell{8};
  bool draw_grid{false};
  bool draw_footprints{true};
  std::size_t footprint_stride{10};
  std::string path_color{"#1565c0"};
  std::string forward_color{"#1565c0"};
  std::string reverse_color{"#ef6c00"};
  std::string rotation_color{"#8e24aa"};
};

std::string renderPlanSvg(const Costmap& costmap, const PlanRequest& request,
                          const PlannerResult& result,
                          const SvgRenderOptions& options = {});
void savePlanSvg(const Costmap& costmap, const PlanRequest& request,
                 const PlannerResult& result, const std::string& path,
                 const SvgRenderOptions& options = {});

}  // namespace fastsim::se2
