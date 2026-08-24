#pragma once

#include <string>

#include "fastsim/se2/costmap.hpp"
#include "fastsim/se2/planner_result.hpp"

namespace fastsim::se2 {

Costmap loadCostmapCsv(const std::string& path, double resolution,
                       double origin_x = 0.0, double origin_y = 0.0);
Costmap loadCostmapPgm(const std::string& path, double resolution,
                       double origin_x = 0.0, double origin_y = 0.0);
void savePathCsv(const PlannerResult& result, const std::string& path);
void saveResultJson(const PlannerResult& result, const std::string& path);
const char* plannerStatusName(PlannerStatus status) noexcept;

}  // namespace fastsim::se2
