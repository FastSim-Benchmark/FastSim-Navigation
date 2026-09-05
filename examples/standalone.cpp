#include <cstdint>
#include <iostream>
#include <vector>

#include "fastsim/se2/planner.hpp"

int main() {
  using namespace fastsim::se2;
  constexpr std::size_t width = 80;
  constexpr std::size_t height = 80;
  std::vector<std::uint8_t> cells(width * height, 0);
  for (std::size_t y = 20; y < 60; ++y) cells[y * width + 40] = 254;
  for (std::size_t y = 33; y < 48; ++y) cells[y * width + 40] = 0;

  Costmap map(width, height, 0.1, 0.0, 0.0, std::move(cells));
  PlanRequest request;
  request.start = {1.0, 1.0, 0.0};
  request.goal = {7.0, 7.0, 0.0};
  request.footprint = CircleFootprint{0.2};
  request.map_revision = 1;

  PlannerConfig config;
  config.allow_in_place_rotation = true;  // prefer translating turns
  config.allow_reverse = false;
  config.max_planning_time_seconds = 2.0;

  HybridAStar planner(map);
  const PlannerResult result = planner.plan(request, config);
  savePathCsv(result, "example_path.csv");
  saveResultJson(result, "example_result.json");
  savePlanSvg(map, request, result, "example_plan.svg");
  std::cout << plannerStatusName(result.status) << ": " << result.message
            << ", poses=" << result.path.size() << '\n';
  return result.status == PlannerStatus::SUCCESS ? 0 : 1;
}
