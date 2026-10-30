#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "fastsim/se2/costmap.hpp"
#include "fastsim/se2/collision_checker.hpp"
#include "fastsim/se2/footprint.hpp"
#include "fastsim/se2/planner_config.hpp"
#include "fastsim/se2/planner_result.hpp"
#include "fastsim/se2/path_smoother.hpp"
#include "fastsim/se2/pose2d.hpp"
#include "fastsim/se2/motion_primitives.hpp"
#include "fastsim/se2/kinematic_heuristic.hpp"
#include "fastsim/se2/obstacle_heuristic.hpp"
#include "fastsim/se2/hybrid_astar.hpp"
#include "fastsim/se2/plan_request.hpp"
#include "fastsim/se2/io.hpp"
#include "fastsim/se2/visualization.hpp"

using namespace fastsim::se2;

#undef assert
#define assert(condition)                                                     \
  do {                                                                        \
    if (!(condition)) {                                                       \
      std::cerr << "CHECK failed at " << __FILE__ << ':' << __LINE__ << ": " \
                << #condition << '\n';                                       \
      std::abort();                                                           \
    }                                                                         \
  } while (false)

int main() {
  Costmap map(3, 2, 0.5, -1.0, -2.0, {0, 1, 2, 3, 4, 254});
  GridIndex index;
  assert(map.worldToMap(-0.99, -1.99, index));
  assert(index.x == 0 && index.y == 0);
  assert(map.worldToMap(0.49, -1.01, index));
  assert(index.x == 2 && index.y == 1);
  assert(!map.worldToMap(0.5, -1.0, index));
  assert(map.getCost(2, 1) == 254);
  const auto center = map.mapToWorld(0, 0);
  assert(std::abs(center.x + 0.75) < 1e-12);
  assert(std::abs(center.y + 1.75) < 1e-12);

  bool rejected = false;
  try {
    Costmap bad(2, 2, 0.1, 0.0, 0.0, {0});
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);

  // Clearance guidance avoids diagonal contacts; the legacy point anchor
  // remains optimistic and never serves as a footprint collision certificate.
  Costmap corner_contact(2,2,0.1,0,0,{0,254,254,0});
  ObstacleHeuristic optimistic_corner(corner_contact,{1,1},false,2.0);
  assert(std::isfinite(optimistic_corner.distance(0,0)));
  ObstacleHeuristic disconnected_corner(corner_contact,std::vector<GridIndex>{{1,1}},false,2.0,{},0.1);
  assert(!std::isfinite(disconnected_corner.distance(0,0)));
  Costmap unknown_corner(2,2,0.1,0,0,{0,255,255,0});
  ObstacleHeuristic unknown_blocked(unknown_corner,std::vector<GridIndex>{{1,1}},false,2.0,{},0.1);
  ObstacleHeuristic unknown_guidance_allowed(unknown_corner,std::vector<GridIndex>{{1,1}},true,2.0,{},0.1);
  assert(!std::isfinite(unknown_blocked.distance(0,0)));
  assert(std::isfinite(unknown_guidance_allowed.distance(0,0)));

  // Clearance changes ordering, never point-free connectivity. A preference
  // wider than this corridor must still leave its source reachable.
  std::vector<std::uint8_t> narrow_cells(7*3,254);
  for(int x=0;x<7;++x) narrow_cells[7+x]=0;
  Costmap narrow_field_map(7,3,0.1,0,0,std::move(narrow_cells));
  ObstacleHeuristic ordinary_narrow(narrow_field_map,{6,1},false,2.0);
  ObstacleHeuristic preferred_narrow(narrow_field_map,std::vector<GridIndex>{{6,1}},false,2.0,{},0.8);
  assert(std::isfinite(preferred_narrow.distance(0,1)));
  assert(preferred_narrow.distance(0,1)>ordinary_narrow.distance(0,1));
  ObstacleHeuristic cancelled_preference(narrow_field_map,std::vector<GridIndex>{{6,1}},false,2.0,
      [] {return true;},0.8);
  assert(!cancelled_preference.complete());

  PlannerConfig config;
  assert(config.validate().empty());
  assert(config.allow_in_place_rotation);
  assert(!config.allow_reverse);
  assert(config.max_expanded_nodes==20000000);
  assert(config.max_planning_time_seconds==20.0);
  config.angle_bins = 7;
  config.collision_check_step = -1.0;
  assert(config.validate().size() == 2);
  PlannerConfig rotation_config;
  rotation_config.allow_in_place_rotation = true;
  rotation_config.minimum_turning_radius =
      std::numeric_limits<double>::quiet_NaN();
  assert(!rotation_config.validate().empty());

  assert(validateFootprint(CircleFootprint{0.4}).empty());
  assert(!validateFootprint(CircleFootprint{0.0}).empty());
  assert(validateFootprint(PolygonFootprint{{{0, 0}, {1, 0}, {0, 1}}}).empty());
  assert(!validateFootprint(PolygonFootprint{{{0,0},{1,1},{0,1},{1,0}}}).empty());
  assert(!validateFootprint(PolygonFootprint{{{0,0},{1,0},{2,0}}}).empty());
  MultiPolygonFootprint multi{{
      PolygonFootprint{{{-0.2,-0.2},{0.2,-0.2},{0.2,0.2},{-0.2,0.2}}},
      PolygonFootprint{{{0.8,-0.1},{1.2,-0.1},{1.2,0.1},{0.8,0.1}}},
  }};
  assert(validateFootprint(multi).empty());
  assert(!validateFootprint(MultiPolygonFootprint{}).empty());

  ObstacleHeuristic interrupted_field(map,{0,0},false,2.0,[] { return true; });
  assert(!interrupted_field.complete());
  rejected=false;
  try { (void)interrupted_field.distance(0,0); }
  catch(const std::logic_error&) { rejected=true; }
  assert(rejected);

  constexpr double kPi = 3.14159265358979323846;
  assert(std::abs(normalizeYaw(kPi) + kPi) < 1e-12);

  PlannerResult result;
  result.map_revision = 4;
  result.goal_revision = 5;
  result.robot_revision = 6;
  assert(result.matchesRevisions(4, 5, 6));
  assert(!result.matchesRevisions(4, 5, 7));

  Costmap collision_map(7, 7, 1.0, 0.0, 0.0,
                        {0,0,0,0,0,0,0, 0,0,0,0,0,0,0,
                         0,0,0,254,0,0,0, 0,0,0,0,0,0,0,
                         0,0,0,0,255,0,0, 0,0,0,0,0,0,0,
                         0,0,0,0,0,0,0});
  CollisionChecker checker(collision_map, false);
  assert(checker.check({3.5, 1.6, 0.0}, CircleFootprint{0.5}).collision);
  assert(!checker.check({1.5, 1.5, 0.0}, CircleFootprint{0.4}).collision);
  assert(checker.check({4.5, 4.5, 0.0}, CircleFootprint{0.2}).collision);
  CollisionChecker unknown_allowed(collision_map, true);
  assert(!unknown_allowed.check({4.5, 4.5, 0.0}, CircleFootprint{0.2}).collision);
  PolygonFootprint rectangle{{{-0.8,-0.2},{0.8,-0.2},{0.8,0.2},{-0.8,0.2}}};
  assert(checker.check({2.5,2.5,0.0}, rectangle).collision);
  assert(!checker.check({2.5,2.5,1.5707963267948966}, rectangle).collision);
  assert(checker.check({2.5,2.5,0.0}, multi).collision);
  assert(!checker.check({1.0,1.0,0.0}, multi).collision);
  assert(checker.validatePath({{1.5,2.5,0.0},{5.5,2.5,0.0}},
                              CircleFootprint{0.2},0.25).collision);
  // Free-space acceleration must retain soft/unknown costs and follow map
  // replacement even when an existing checker still refers to that map.
  Costmap changing(4,4,1.0,0.0,0.0,std::vector<std::uint8_t>(16,0));
  CollisionChecker changing_checker(changing,true);
  assert(!changing_checker.check({2.5,2.5,0.0},CircleFootprint{.2}).collision);
  for(std::uint8_t value:{std::uint8_t{42},std::uint8_t{253},std::uint8_t{254},std::uint8_t{255}}) {
    std::vector<std::uint8_t> occupied(16,0); occupied[10]=value;
    changing=Costmap(4,4,1.0,0.0,0.0,std::move(occupied));
    const auto observed=changing_checker.check({2.5,2.5,0.0},CircleFootprint{.2});
    assert(observed.max_cost==value);
    assert(observed.collision==(value==254));
  }
  assert(changing_checker.check({-.1,1.,0.0},rectangle).outside_map);
  int probes=0;
  assert(changing_checker.validatePathUntil({{.5,.5,0.0},{2.5,.5,0.0}},
      CircleFootprint{.1},.01,[&]{return ++probes==3;}).collision);
  assert(probes==3);
  const Costmap inflated=inflateCostmap(collision_map,2.0,0.5,1.0);
  assert(inflated.getCost(3,2)==254);
  assert(inflated.getCost(3,3)>inflated.getCost(3,4));
  assert(inflated.getCost(4,4)==255);
  YawBinFootprintTemplates templates(rectangle, 8);
  assert(templates.angleBins()==8);
  assert(templates.yawToBin(-3.14159265358979323846)==4);
  assert(templates.yawToBin(3.14159265358979323846)==4);
  assert(std::get<PolygonFootprint>(templates.at(2)).points.size()==4);
  YawBinFootprintTemplates multi_templates(multi, 8);
  assert(std::get<MultiPolygonFootprint>(multi_templates.at(2)).polygons.size()==2);
  PlannerConfig primitive_config;
  primitive_config.allow_in_place_rotation=false;
  primitive_config.allow_reverse=false;
  primitive_config.collision_check_step=0.05;
  MotionPrimitiveTable forward_table(0.1,primitive_config);
  assert(forward_table.generate({0,0,0}).size()==3);
  primitive_config.allow_reverse=true;
  MotionPrimitiveTable reverse_table(0.1,primitive_config);
  const auto generated=reverse_table.generate({0,0,0});
  assert(generated.size()==6);
  assert(generated[0].samples.size()>1);
  assert(generated[3].direction==Direction::REVERSE);
  assert(generated[3].samples.back().x<0.0);
  rotation_config.minimum_turning_radius = 0.4;
  rotation_config.allow_reverse = true;
  rotation_config.collision_check_step = 0.05;
  MotionPrimitiveTable rotation_table(0.1, rotation_config);
  const auto rotation_primitives = rotation_table.generate({0,0,0});
  assert(rotation_primitives.size() == 4);
  assert(rotation_primitives[2].direction == Direction::ROTATION);
  assert(rotation_primitives[2].samples.back().x == 0.0);
  assert(rotation_primitives[2].samples.back().y == 0.0);
  assert(rotation_primitives[2].samples.back().yaw > 0.0);
  const auto resampled=PathSmoother::resample(
      {{0.0,0.0,0.0},{0.05,0.0,0.0},{0.10,0.0,0.0}},0.05);
  assert(resampled.size()==3);
  for(std::size_t i=1;i<resampled.size();++i) {
    assert(std::hypot(resampled[i].x-resampled[i-1].x,
                      resampled[i].y-resampled[i-1].y)<=0.050000001);
  }
  KinematicStateSpace reeds_shepp(0.5, true);
  const auto cusp_path=reeds_shepp.interpolate(
      {3.0,3.0,0.0},{3.0,3.0,kPi},0.05);
  assert(cusp_path.size()>2);
  assert(PathSmoother::respectsTurningRadius(cusp_path,0.5));

#ifdef FASTSIM_SE2_HAS_CUDA
  std::vector<std::uint8_t> open_cells(20 * 20, 0);
  HybridAStar rotation_planner(
      Costmap(20, 20, 0.1, 0.0, 0.0, std::move(open_cells)));
  PlanRequest rotation_request;
  rotation_request.start = {1.0, 1.0, 0.0};
  rotation_request.goal = {1.0, 1.0, kPi};
  rotation_request.footprint = CircleFootprint{0.05};
  rotation_config.minimum_turning_radius = 2.0;  // chamber requires in-place rotation
  rotation_config.angle_bins = 72;
  rotation_config.position_tolerance = 0.01;
  rotation_config.yaw_tolerance = 0.05;
  rotation_config.smooth_path = true;
  const auto rotation_result = rotation_planner.plan(
      rotation_request, rotation_config);
  assert(rotation_result.status == PlannerStatus::SUCCESS);
  assert(rotation_result.path.size() == rotation_result.directions.size());
  assert(rotation_result.diagnostics.in_place_rotation_count > 0);
  assert(std::find(rotation_result.directions.begin(),
                   rotation_result.directions.end(), 0) !=
         rotation_result.directions.end());
  CancellationToken cancelled;
  cancelled.cancel();
  const auto cancelled_result = rotation_planner.plan(
      rotation_request, rotation_config, &cancelled);
  assert(cancelled_result.status == PlannerStatus::CANCELLED);
#else
  rejected = false;
  try { HybridAStar unavailable(collision_map); }
  catch (const std::runtime_error&) { rejected = true; }
  assert(rejected);
#endif

  const auto temporary = std::filesystem::temp_directory_path() /
                         "fastsim_se2_planner_io_test";
  std::filesystem::create_directories(temporary);
  const auto csv_map_path = temporary / "map.csv";
  {
    std::ofstream stream(csv_map_path);
    stream << "0, 1, 2\n3, 4, 254\n";
  }
  const Costmap csv_map = loadCostmapCsv(csv_map_path.string(), 0.5, -1.0, -2.0);
  assert(csv_map.width() == 3 && csv_map.height() == 2);
  assert(csv_map.getCost(2, 1) == 254);
  const auto pgm_map_path = temporary / "map.pgm";
  {
    std::ofstream stream(pgm_map_path, std::ios::binary);
    stream << "P2\n# top row first\n3 2\n255\n0 1 2\n3 4 254\n";
  }
  const Costmap pgm_map = loadCostmapPgm(pgm_map_path.string(), 0.5);
  assert(pgm_map.getCost(0, 0) == 3);
  assert(pgm_map.getCost(2, 1) == 2);
  PlannerResult output_result;
  output_result.status = PlannerStatus::SUCCESS;
  output_result.message = "planned \"successfully\"";
  output_result.path = {{0.5, 0.5, 0.0}, {1.5, 1.5, 0.25}};
  output_result.directions = {1, -1};
  PlanRequest output_request;
  output_request.start = output_result.path.front();
  output_request.goal = output_result.path.back();
  output_request.footprint = CircleFootprint{0.1};
  const std::string svg = renderPlanSvg(pgm_map, output_request, output_result);
  assert(svg.find("<svg") != std::string::npos);
  assert(svg.find("#ef6c00") != std::string::npos);
  savePathCsv(output_result, (temporary / "path.csv").string());
  saveResultJson(output_result, (temporary / "result.json").string());
  savePlanSvg(pgm_map, output_request, output_result,
              (temporary / "plan.svg").string());
  assert(plannerStatusName(output_result.status) == std::string("SUCCESS"));
  return 0;
}
