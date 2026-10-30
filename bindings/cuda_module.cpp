#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "fastsim/se2/cuda_seed_planner.hpp"

namespace py=pybind11;
using namespace fastsim::se2;

PYBIND11_MODULE(_se2_cuda,module) {
  module.doc()="Independent CUDA batched-seed SE(2) planning; import the core bindings first";
  py::class_<CudaSeedConfig>(module,"CudaSeedConfig")
      .def(py::init<>())
      .def_readwrite("minimum_turning_radius",&CudaSeedConfig::minimum_turning_radius)
      .def_readwrite("allow_reverse",&CudaSeedConfig::allow_reverse)
      .def_readwrite("allow_in_place_rotation",&CudaSeedConfig::allow_in_place_rotation)
      .def_readwrite("prefer_continuous_motion", &CudaSeedConfig::prefer_continuous_motion)
      .def_readwrite("allow_unknown",&CudaSeedConfig::allow_unknown)
      .def_readwrite("in_place_rotation_penalty",&CudaSeedConfig::in_place_rotation_penalty)
      .def_readwrite("reverse_penalty",&CudaSeedConfig::reverse_penalty)
      .def_readwrite("cost_penalty",&CudaSeedConfig::cost_penalty)
      .def_readwrite("non_straight_penalty",&CudaSeedConfig::non_straight_penalty)
      .def_readwrite("direction_switch_penalty",&CudaSeedConfig::direction_switch_penalty)
      .def_readwrite("steering_change_penalty",&CudaSeedConfig::steering_change_penalty)
      .def_readwrite("max_evaluated_samples",&CudaSeedConfig::max_evaluated_samples)
      .def_readwrite("collision_check_step",&CudaSeedConfig::collision_check_step)
      .def_readwrite("path_output_spacing",&CudaSeedConfig::path_output_spacing)
      .def_readwrite("max_planning_time_seconds",&CudaSeedConfig::max_planning_time_seconds)
      .def_readwrite("seeds_per_batch",&CudaSeedConfig::seeds_per_batch)
      .def_readwrite("max_batches",&CudaSeedConfig::max_batches)
      .def_readwrite("max_samples_per_seed",&CudaSeedConfig::max_samples_per_seed)
      .def_readwrite("random_seed",&CudaSeedConfig::random_seed)
      .def_readwrite("use_cuda_graph",&CudaSeedConfig::use_cuda_graph)
      .def_readwrite("enable_systematic_search",&CudaSeedConfig::enable_systematic_search)
      .def_readwrite("cache_search_heuristic",&CudaSeedConfig::cache_search_heuristic)
      .def_readwrite("search_xy_resolution",&CudaSeedConfig::search_xy_resolution)
      .def_readwrite("search_angle_bins",&CudaSeedConfig::search_angle_bins)
      .def_readwrite("search_batch_size",&CudaSeedConfig::search_batch_size)
      .def_readwrite("search_max_states",&CudaSeedConfig::search_max_states)
      .def_readwrite("enable_guided_sampling", &CudaSeedConfig::enable_guided_sampling)
      .def_readwrite("guide_resolution", &CudaSeedConfig::guide_resolution)
      .def_readwrite("guide_time_budget_seconds", &CudaSeedConfig::guide_time_budget_seconds)
      .def_readwrite("guided_seed_fraction", &CudaSeedConfig::guided_seed_fraction)
      .def_readwrite("global_seed_fraction", &CudaSeedConfig::global_seed_fraction)
      .def_readwrite("guide_corridor_width", &CudaSeedConfig::guide_corridor_width)
      .def_readwrite("quality_time_budget_seconds", &CudaSeedConfig::quality_time_budget_seconds)
      .def("validate",&CudaSeedConfig::validate);
  py::class_<CudaSeedDiagnostics>(module,"CudaSeedDiagnostics")
      .def_readonly("device_id",&CudaSeedDiagnostics::device_id)
      .def_readonly("batches",&CudaSeedDiagnostics::batches)
      .def_readonly("seeds_evaluated",&CudaSeedDiagnostics::seeds_evaluated)
      .def_readonly("feasible_seeds",&CudaSeedDiagnostics::feasible_seeds)
      .def_readonly("oversized_seeds",&CudaSeedDiagnostics::oversized_seeds)
      .def_readonly("graph_replays",&CudaSeedDiagnostics::graph_replays)
      .def_readonly("gpu_time_ms",&CudaSeedDiagnostics::gpu_time_ms)
      .def_readonly("upload_time_ms",&CudaSeedDiagnostics::upload_time_ms)
      .def_readonly("seed_generation_time_ms",&CudaSeedDiagnostics::seed_generation_time_ms)
      .def_readonly("validation_time_ms",&CudaSeedDiagnostics::validation_time_ms)
      .def_readonly("in_place_rotation_radians",&CudaSeedDiagnostics::in_place_rotation_radians)
      .def_readonly("systematic_search_used",&CudaSeedDiagnostics::systematic_search_used)
      .def_readonly("search_heuristic_cache_hit",&CudaSeedDiagnostics::search_heuristic_cache_hit)
      .def_readonly("search_expanded_states",&CudaSeedDiagnostics::search_expanded_states)
      .def_readonly("search_discovered_states",&CudaSeedDiagnostics::search_discovered_states)
      .def_readonly("search_batches",&CudaSeedDiagnostics::search_batches)
      .def_readonly("systematic_search_time_ms",&CudaSeedDiagnostics::systematic_search_time_ms)
      .def_readonly("search_gpu_time_ms",&CudaSeedDiagnostics::search_gpu_time_ms);
  py::class_<CudaSeedResult,PlannerResult>(module,"CudaSeedResult")
      .def_readonly("cuda",&CudaSeedResult::cuda);
  py::class_<CudaSeedPlanner>(module,"CudaSeedPlanner")
      .def(py::init<Costmap,int>(),py::arg("costmap"),py::arg("device_id")=0)
      .def_property_readonly("device_id",&CudaSeedPlanner::deviceId)
      .def_property_readonly("device_name",&CudaSeedPlanner::deviceName)
      .def("update_costmap", &CudaSeedPlanner::updateCostmap, py::arg("costmap"), py::call_guard<py::gil_scoped_release>())
      .def("plan",&CudaSeedPlanner::plan,py::arg("request"),py::arg("config")=CudaSeedConfig{},
           py::arg("cancellation")=nullptr,py::call_guard<py::gil_scoped_release>());
}
