#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "fastsim/se2/costmap.hpp"
#include "fastsim/se2/collision_checker.hpp"
#include "fastsim/se2/footprint.hpp"
#include "fastsim/se2/hybrid_astar.hpp"
#include "fastsim/se2/io.hpp"
#include "fastsim/se2/kinematic_heuristic.hpp"
#include "fastsim/se2/motion_primitives.hpp"
#include "fastsim/se2/obstacle_heuristic.hpp"
#include "fastsim/se2/path_smoother.hpp"
#include "fastsim/se2/plan_request.hpp"
#include "fastsim/se2/planner_config.hpp"
#include "fastsim/se2/planner_result.hpp"
#include "fastsim/se2/pose2d.hpp"
#include "fastsim/se2/visualization.hpp"

namespace py = pybind11;
using namespace fastsim::se2;

namespace {
Costmap costmapFromArray(py::array cells, double resolution, double origin_x,
                         double origin_y) {
  if (!py::dtype::of<std::uint8_t>().is(cells.dtype())) {
    throw py::type_error("costmap cells dtype must be uint8");
  }
  auto contiguous = py::array_t<std::uint8_t,
      py::array::c_style | py::array::forcecast>(cells);
  const auto info = contiguous.request();
  if (info.ndim != 2) {
    throw std::invalid_argument("costmap cells must be a 2D array");
  }
  const auto* begin = static_cast<const std::uint8_t*>(info.ptr);
  std::vector<std::uint8_t> copied(begin, begin + info.size);
  return Costmap(static_cast<std::size_t>(info.shape[1]),
                 static_cast<std::size_t>(info.shape[0]), resolution,
                 origin_x, origin_y, std::move(copied));
}
}  // namespace

PYBIND11_MODULE(_se2_planner, module) {
  module.doc() = "FastSim simulator-independent C++17 SE(2) planner primitives";

  py::class_<Pose2D>(module, "Pose2D")
      .def(py::init<double, double, double>(), py::arg("x") = 0.0,
           py::arg("y") = 0.0, py::arg("yaw") = 0.0)
      .def_readwrite("x", &Pose2D::x)
      .def_readwrite("y", &Pose2D::y)
      .def_readwrite("yaw", &Pose2D::yaw);

  py::class_<Point2D>(module, "Point2D")
      .def(py::init<double, double>(), py::arg("x") = 0.0, py::arg("y") = 0.0)
      .def_readwrite("x", &Point2D::x)
      .def_readwrite("y", &Point2D::y);

  py::class_<GridIndex>(module, "GridIndex")
      .def(py::init<std::size_t, std::size_t>(), py::arg("x") = 0,
           py::arg("y") = 0)
      .def_readwrite("x", &GridIndex::x)
      .def_readwrite("y", &GridIndex::y);

  py::class_<CircleFootprint>(module, "CircleFootprint")
      .def(py::init<double>(), py::arg("radius"))
      .def_readwrite("radius", &CircleFootprint::radius);

  py::class_<PolygonFootprint>(module, "PolygonFootprint")
      .def(py::init<std::vector<Point2D>>(), py::arg("points"))
      .def_readwrite("points", &PolygonFootprint::points);

  py::class_<MultiPolygonFootprint>(module, "MultiPolygonFootprint")
      .def(py::init<std::vector<PolygonFootprint>>(), py::arg("polygons"))
      .def_readwrite("polygons", &MultiPolygonFootprint::polygons);

  py::class_<YawBinFootprintTemplates>(module, "YawBinFootprintTemplates")
      .def(py::init<Footprint, std::uint32_t>(), py::arg("footprint"),
           py::arg("angle_bins"))
      .def_property_readonly("angle_bins", &YawBinFootprintTemplates::angleBins)
      .def("yaw_to_bin", &YawBinFootprintTemplates::yawToBin)
      .def("at", &YawBinFootprintTemplates::at,
           py::return_value_policy::reference_internal);

  py::class_<Costmap>(module, "Costmap")
      .def(py::init([](py::array cells,
                       double resolution, double origin_x, double origin_y) {
             return costmapFromArray(
                 cells, resolution, origin_x, origin_y);
           }),
           py::arg("cells"), py::arg("resolution"), py::arg("origin_x"),
           py::arg("origin_y"))
      .def_property_readonly("width", &Costmap::width)
      .def_property_readonly("height", &Costmap::height)
      .def_property_readonly("resolution", &Costmap::resolution)
      .def_property_readonly("origin_x", &Costmap::originX)
      .def_property_readonly("origin_y", &Costmap::originY)
      .def_property_readonly("cells_array", [](const Costmap& map) {
        py::array_t<std::uint8_t> array({map.height(), map.width()});
        auto values = array.mutable_unchecked<2>();
        for (std::size_t y = 0; y < map.height(); ++y) {
          for (std::size_t x = 0; x < map.width(); ++x) {
            values(y, x) = map.getCost(x, y);
          }
        }
        return array;
      })
      .def("world_to_map", [](const Costmap& map, double x, double y) -> py::object {
        GridIndex index;
        if (!map.worldToMap(x, y, index)) return py::none();
        return py::make_tuple(index.x, index.y);
      })
      .def("map_to_world", [](const Costmap& map, std::size_t x, std::size_t y) {
        const Pose2D pose = map.mapToWorld(x, y);
        return py::make_tuple(pose.x, pose.y);
      })
      .def("get_cost", &Costmap::getCost);

  py::class_<CollisionResult>(module, "CollisionResult")
      .def_readonly("collision", &CollisionResult::collision)
      .def_readonly("outside_map", &CollisionResult::outside_map)
      .def_readonly("max_cost", &CollisionResult::max_cost);

  py::class_<CollisionChecker>(module, "CollisionChecker")
      .def(py::init<const Costmap&, bool>(), py::arg("costmap"),
           py::arg("allow_unknown") = false, py::keep_alive<1, 2>())
      .def("check", &CollisionChecker::check)
      .def("validate_path", &CollisionChecker::validatePath,
           py::arg("path"), py::arg("footprint"),
           py::arg("interpolation_step"));

  py::class_<PlannerConfig>(module, "PlannerConfig")
      .def(py::init<>())
      .def_readwrite("minimum_turning_radius", &PlannerConfig::minimum_turning_radius)
      .def_readwrite("allow_in_place_rotation", &PlannerConfig::allow_in_place_rotation)
      .def_readwrite("prefer_continuous_motion", &PlannerConfig::prefer_continuous_motion)
      .def_readwrite("allow_reverse", &PlannerConfig::allow_reverse)
      .def_readwrite("angle_bins", &PlannerConfig::angle_bins)
      .def_readwrite("position_tolerance", &PlannerConfig::position_tolerance)
      .def_readwrite("yaw_tolerance", &PlannerConfig::yaw_tolerance)
      .def_readwrite("collision_check_step", &PlannerConfig::collision_check_step)
      .def_readwrite("path_output_spacing", &PlannerConfig::path_output_spacing)
      .def_readwrite("cost_penalty", &PlannerConfig::cost_penalty)
      .def_readwrite("non_straight_penalty", &PlannerConfig::non_straight_penalty)
      .def_readwrite("reverse_penalty", &PlannerConfig::reverse_penalty)
      .def_readwrite("direction_switch_penalty", &PlannerConfig::direction_switch_penalty)
      .def_readwrite("steering_change_penalty", &PlannerConfig::steering_change_penalty)
      .def_readwrite("retrospective_penalty", &PlannerConfig::retrospective_penalty)
      .def_readwrite("max_expanded_nodes", &PlannerConfig::max_expanded_nodes)
      .def_readwrite("max_planning_time_seconds", &PlannerConfig::max_planning_time_seconds)
      .def_readwrite("terminal_check_interval", &PlannerConfig::terminal_check_interval)
      .def_readwrite("allow_unknown", &PlannerConfig::allow_unknown)
      .def_readwrite("cache_obstacle_heuristic", &PlannerConfig::cache_obstacle_heuristic)
      .def_readwrite("analytic_expansion_ratio", &PlannerConfig::analytic_expansion_ratio)
      .def_readwrite("analytic_expansion_max_length", &PlannerConfig::analytic_expansion_max_length)
      .def_readwrite("analytic_expansion_max_cost", &PlannerConfig::analytic_expansion_max_cost)
      .def_readwrite("smooth_path", &PlannerConfig::smooth_path)
      .def_readwrite("smoother_max_iterations", &PlannerConfig::smoother_max_iterations)
      .def_readwrite("smoother_weight_data", &PlannerConfig::smoother_weight_data)
      .def_readwrite("smoother_weight_smooth", &PlannerConfig::smoother_weight_smooth)
      .def_readwrite("smoother_tolerance", &PlannerConfig::smoother_tolerance)
      .def_readwrite("enable_guided_sampling", &PlannerConfig::enable_guided_sampling)
      .def_readwrite("guide_resolution", &PlannerConfig::guide_resolution)
      .def_readwrite("guide_time_budget_seconds", &PlannerConfig::guide_time_budget_seconds)
      .def_readwrite("guided_seed_fraction", &PlannerConfig::guided_seed_fraction)
      .def_readwrite("global_seed_fraction", &PlannerConfig::global_seed_fraction)
      .def_readwrite("guide_corridor_width", &PlannerConfig::guide_corridor_width)
      .def_readwrite("quality_time_budget_seconds", &PlannerConfig::quality_time_budget_seconds)
      .def_readwrite("in_place_rotation_penalty", &PlannerConfig::in_place_rotation_penalty)
      .def("validate", &PlannerConfig::validate);

  py::class_<PlanRequest>(module, "PlanRequest")
      .def(py::init<>())
      .def_readwrite("start", &PlanRequest::start)
      .def_readwrite("goal", &PlanRequest::goal)
      .def_readwrite("goals", &PlanRequest::goals)
      .def_readwrite("yaw_bounds", &PlanRequest::yaw_bounds)
      .def_readwrite("footprint", &PlanRequest::footprint)
      .def_readwrite("map_revision", &PlanRequest::map_revision)
      .def_readwrite("goal_revision", &PlanRequest::goal_revision)
      .def_readwrite("robot_revision", &PlanRequest::robot_revision);

  py::enum_<PlannerStatus>(module, "PlannerStatus")
      .value("SUCCESS", PlannerStatus::SUCCESS)
      .value("NO_PATH", PlannerStatus::NO_PATH)
      .value("TIMEOUT", PlannerStatus::TIMEOUT)
      .value("CANCELLED", PlannerStatus::CANCELLED)
      .value("INVALID_REQUEST", PlannerStatus::INVALID_REQUEST)
      .value("START_OUT_OF_BOUNDS", PlannerStatus::START_OUT_OF_BOUNDS)
      .value("GOAL_OUT_OF_BOUNDS", PlannerStatus::GOAL_OUT_OF_BOUNDS)
      .value("START_IN_COLLISION", PlannerStatus::START_IN_COLLISION)
      .value("GOAL_IN_COLLISION", PlannerStatus::GOAL_IN_COLLISION)
      .value("MAX_NODES_EXCEEDED", PlannerStatus::MAX_NODES_EXCEEDED)
      .value("INTERNAL_ERROR", PlannerStatus::INTERNAL_ERROR);

  py::class_<PlannerDiagnostics>(module, "PlannerDiagnostics")
      .def(py::init<>())
      .def_readwrite("first_solution_time_ms", &PlannerDiagnostics::first_solution_time_ms)
      .def_readwrite("shortcut_gpu_time_ms", &PlannerDiagnostics::shortcut_gpu_time_ms)
      .def_readwrite("shortcut_time_ms", &PlannerDiagnostics::shortcut_time_ms)
      .def_readwrite("shortcut_candidates", &PlannerDiagnostics::shortcut_candidates)
      .def_readwrite("shortcut_accepts", &PlannerDiagnostics::shortcut_accepts)
      .def_readwrite("guide_time_ms", &PlannerDiagnostics::guide_time_ms)
      .def_readwrite("first_path_length", &PlannerDiagnostics::first_path_length)
      .def_readwrite("guide_attempts", &PlannerDiagnostics::guide_attempts)
      .def_readwrite("guide_failures", &PlannerDiagnostics::guide_failures)
      .def_readwrite("guide_timeouts", &PlannerDiagnostics::guide_timeouts)
      .def_readwrite("guided_seeds", &PlannerDiagnostics::guided_seeds)
      .def_readwrite("global_seeds", &PlannerDiagnostics::global_seeds)
      .def_readwrite("corridor_seeds", &PlannerDiagnostics::corridor_seeds)
      .def_readwrite("obstacle_heuristic_cache_hit", &PlannerDiagnostics::obstacle_heuristic_cache_hit)
      .def_readwrite("total_time_ms", &PlannerDiagnostics::total_time_ms)
      .def_readwrite("search_time_ms", &PlannerDiagnostics::search_time_ms)
      .def_readwrite("obstacle_heuristic_time_ms", &PlannerDiagnostics::obstacle_heuristic_time_ms)
      .def_readwrite("kinematic_heuristic_time_ms", &PlannerDiagnostics::kinematic_heuristic_time_ms)
      .def_readwrite("collision_check_time_ms", &PlannerDiagnostics::collision_check_time_ms)
      .def_readwrite("analytic_expansion_time_ms", &PlannerDiagnostics::analytic_expansion_time_ms)
      .def_readwrite("smoothing_time_ms", &PlannerDiagnostics::smoothing_time_ms)
      .def_readwrite("expanded_nodes", &PlannerDiagnostics::expanded_nodes)
      .def_readwrite("generated_nodes", &PlannerDiagnostics::generated_nodes)
      .def_readwrite("collision_checks", &PlannerDiagnostics::collision_checks)
      .def_readwrite("path_length", &PlannerDiagnostics::path_length)
      .def_readwrite("reverse_count", &PlannerDiagnostics::reverse_count)
      .def_readwrite("direction_switch_count", &PlannerDiagnostics::direction_switch_count)
      .def_readwrite("in_place_rotation_count", &PlannerDiagnostics::in_place_rotation_count)
      .def_readwrite("continuity_blends", &PlannerDiagnostics::continuity_blends)
      .def_readwrite("continuity_stops", &PlannerDiagnostics::continuity_stops)
      .def_readwrite("continuity_collision_rejections", &PlannerDiagnostics::continuity_collision_rejections)
      .def_readwrite("continuity_geometry_rejections", &PlannerDiagnostics::continuity_geometry_rejections)
      .def_readwrite("continuity_budget_exhausted", &PlannerDiagnostics::continuity_budget_exhausted);

  py::class_<PathSegment>(module, "PathSegment")
      .def(py::init<>())
      .def_readwrite("start", &PathSegment::start)
      .def_readwrite("length", &PathSegment::length)
      .def_readwrite("curvature", &PathSegment::curvature)
      .def_readwrite("rotation", &PathSegment::rotation)
      .def_readwrite("sample_count", &PathSegment::sample_count)
      .def_readwrite("control_points", &PathSegment::control_points)
      .def("position", &samplePathSegment);

  py::class_<PlannerResult>(module, "PlannerResult")
      .def(py::init<>())
      .def_readwrite("status", &PlannerResult::status)
      .def_readwrite("message", &PlannerResult::message)
      .def_readwrite("path", &PlannerResult::path)
      .def_readwrite("directions", &PlannerResult::directions)
      .def_readwrite("segments", &PlannerResult::segments)
      .def_readwrite("goal_index", &PlannerResult::goal_index)
      .def_property_readonly("path_array", [](const PlannerResult& result) {
        py::array_t<double> array({result.path.size(), std::size_t{3}});
        auto values = array.mutable_unchecked<2>();
        for (std::size_t index = 0; index < result.path.size(); ++index) {
          values(index, 0) = result.path[index].x;
          values(index, 1) = result.path[index].y;
          values(index, 2) = result.path[index].yaw;
        }
        return array;
      })
      .def_property_readonly("directions_array", [](const PlannerResult& result) {
        py::array_t<std::int8_t> array(result.directions.size());
        auto values = array.mutable_unchecked<1>();
        for (std::size_t index = 0; index < result.directions.size(); ++index) {
          values(index) = result.directions[index];
        }
        return array;
      })
      .def_readwrite("diagnostics", &PlannerResult::diagnostics)
      .def_readwrite("map_revision", &PlannerResult::map_revision)
      .def_readwrite("goal_revision", &PlannerResult::goal_revision)
      .def_readwrite("robot_revision", &PlannerResult::robot_revision)
      .def("matches_revisions", &PlannerResult::matchesRevisions);

  py::class_<CancellationToken>(module, "CancellationToken")
      .def(py::init<>())
      .def("cancel", &CancellationToken::cancel)
      .def("reset", &CancellationToken::reset)
      .def_property_readonly("cancelled", &CancellationToken::cancelled);

  py::class_<HybridAStar>(module, "HybridAStar")
      .def(py::init<Costmap>(), py::arg("costmap"))
      .def(py::init([](py::array cells, double resolution, double origin_x,
                       double origin_y) {
        return std::make_unique<HybridAStar>(costmapFromArray(
            cells, resolution, origin_x, origin_y));
      }), py::arg("cells"), py::arg("resolution"), py::arg("origin_x"),
          py::arg("origin_y"))
      .def("update_costmap", &HybridAStar::updateCostmap, py::arg("costmap"), py::call_guard<py::gil_scoped_release>())
      .def("plan", &HybridAStar::plan, py::arg("request"), py::arg("config"),
           py::arg("cancellation") = nullptr,
           py::call_guard<py::gil_scoped_release>());

  py::class_<KinematicStateSpace>(module, "KinematicStateSpace")
      .def(py::init<double, bool>(), py::arg("minimum_turning_radius"),
           py::arg("allow_reverse"))
      .def("distance", &KinematicStateSpace::distance)
      .def("interpolate", &KinematicStateSpace::interpolate)
      .def("interpolate_with_directions",
           &KinematicStateSpace::interpolateWithDirections);

  py::class_<KinematicSample>(module, "KinematicSample")
      .def_readonly("pose", &KinematicSample::pose)
      .def_readonly("direction", &KinematicSample::direction);

  py::enum_<Direction>(module, "Direction")
      .value("REVERSE", Direction::REVERSE)
      .value("ROTATION", Direction::ROTATION)
      .value("FORWARD", Direction::FORWARD);

  py::enum_<Steering>(module, "Steering")
      .value("RIGHT", Steering::RIGHT)
      .value("STRAIGHT", Steering::STRAIGHT)
      .value("LEFT", Steering::LEFT);

  py::class_<MotionPrimitive>(module, "MotionPrimitive")
      .def_readonly("direction", &MotionPrimitive::direction)
      .def_readonly("steering", &MotionPrimitive::steering)
      .def_readonly("length", &MotionPrimitive::length)
      .def_readonly("samples", &MotionPrimitive::samples);

  py::class_<MotionPrimitiveTable>(module, "MotionPrimitiveTable")
      .def(py::init<double, const PlannerConfig&>(), py::arg("resolution"),
           py::arg("config"))
      .def("generate", &MotionPrimitiveTable::generate)
      .def_property_readonly("primitive_length",
                             &MotionPrimitiveTable::primitiveLength);

  py::class_<ObstacleHeuristic>(module, "ObstacleHeuristic")
      .def(py::init<const Costmap&, GridIndex, bool, double>(),
           py::arg("costmap"), py::arg("goal"), py::arg("allow_unknown"),
           py::arg("cost_penalty"))
      .def("distance", &ObstacleHeuristic::distance);

  py::class_<PathSmoother>(module, "PathSmoother")
      .def_static("smooth", &PathSmoother::smooth)
      .def_static("resample", &PathSmoother::resample)
      .def_static("respects_turning_radius", &PathSmoother::respectsTurningRadius);

  py::class_<SvgRenderOptions>(module, "SvgRenderOptions")
      .def(py::init<>())
      .def_readwrite("pixels_per_cell", &SvgRenderOptions::pixels_per_cell)
      .def_readwrite("draw_grid", &SvgRenderOptions::draw_grid)
      .def_readwrite("draw_footprints", &SvgRenderOptions::draw_footprints)
      .def_readwrite("footprint_stride", &SvgRenderOptions::footprint_stride)
      .def_readwrite("path_color", &SvgRenderOptions::path_color)
      .def_readwrite("forward_color", &SvgRenderOptions::forward_color)
      .def_readwrite("reverse_color", &SvgRenderOptions::reverse_color)
      .def_readwrite("rotation_color", &SvgRenderOptions::rotation_color);

  module.def("normalize_yaw", &normalizeYaw);
  module.def("validate_footprint", &validateFootprint);
  module.def("inflate_costmap", &inflateCostmap, py::arg("source"),
             py::arg("inflation_radius"), py::arg("inscribed_radius"),
             py::arg("cost_scaling_factor"));
  module.def("load_costmap_csv", &loadCostmapCsv, py::arg("path"),
             py::arg("resolution"), py::arg("origin_x") = 0.0,
             py::arg("origin_y") = 0.0);
  module.def("load_costmap_pgm", &loadCostmapPgm, py::arg("path"),
             py::arg("resolution"), py::arg("origin_x") = 0.0,
             py::arg("origin_y") = 0.0);
  module.def("save_path_csv", &savePathCsv, py::arg("result"), py::arg("path"));
  module.def("save_result_json", &saveResultJson, py::arg("result"), py::arg("path"));
  module.def("planner_status_name", [](PlannerStatus status) {
    return std::string(plannerStatusName(status));
  });
  module.def("render_plan_svg", &renderPlanSvg, py::arg("costmap"),
             py::arg("request"), py::arg("result"),
             py::arg("options") = SvgRenderOptions{});
  module.def("save_plan_svg", &savePlanSvg, py::arg("costmap"),
             py::arg("request"), py::arg("result"), py::arg("path"),
             py::arg("options") = SvgRenderOptions{});
}
