#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fastsim/se2/planner.hpp"

using namespace fastsim::se2;

namespace {

struct Arguments {
  std::string map_path;
  std::string csv_path{"path.csv"};
  std::string json_path{"result.json"};
  std::string svg_path{"plan.svg"};
  double resolution{0.0};
  double origin_x{0.0};
  double origin_y{0.0};
  Pose2D start;
  Pose2D goal;
  double radius{0.25};
  std::vector<std::string> polygon_paths;
  PlannerConfig config;
  bool have_start{false};
  bool have_goal{false};
};

[[noreturn]] void usage(const std::string& error = {}) {
  if (!error.empty()) std::cerr << "error: " << error << "\n\n";
  std::cerr
      << "Usage: fastsim-se2-plan --map MAP.{csv,pgm} --resolution METERS\n"
      << "       --start X Y YAW --goal X Y YAW [options]\n\n"
      << "Map values use 0 for free, 1..253 for soft cost, 254 for occupied, and 255 for unknown.\n"
      << "CSV rows run from y=0 upward; PGM is converted from top-to-bottom image order.\n\n"
      << "Options:\n"
      << "  --origin X Y               Map lower-left origin (default 0 0)\n"
      << "  --radius R                 Circular footprint (default 0.25)\n"
      << "  --polygon FILE             Polygon x,y CSV; repeat for multi-polygon\n"
      << "  --turning-radius R         Minimum turning radius\n"
      << "  --forward-only             Disable reverse motion (default)\n"
      << "  --allow-rotation           Enable in-place rotation (default; penalized)\n"
      << "  --allow-reverse            Enable reverse motion\n"
      << "  --no-rotation              Prohibit in-place rotation\n"
      << "  --allow-unknown            Permit unknown map cells\n"
      << "  --max-time SECONDS         Planning timeout\n"
      << "  --max-nodes COUNT          Dense candidate sample budget\n"
      << "  --angle-bins COUNT         Legacy utility heading discretization\n"
      << "  --no-smoothing             Legacy smoothing utility flag\n"
      << "  --path-csv FILE            Path output (default path.csv)\n"
      << "  --result-json FILE         Full result output (default result.json)\n"
      << "  --svg FILE                 Drawing output (default plan.svg)\n";
  std::exit(error.empty() ? 0 : 2);
}

double number(const char* value, const char* name) {
  std::size_t consumed = 0;
  const double parsed = std::stod(value, &consumed);
  if (consumed != std::string(value).size()) {
    usage(std::string("invalid ") + name + ": " + value);
  }
  return parsed;
}

unsigned long long integer(const char* value, const char* name) {
  std::size_t consumed = 0;
  const auto parsed = std::stoull(value, &consumed);
  if (consumed != std::string(value).size()) {
    usage(std::string("invalid ") + name + ": " + value);
  }
  return parsed;
}

Arguments parse(int argc, char** argv) {
  Arguments args;
  auto require = [&](int index, int count, const std::string& option) {
    if (index + count >= argc) usage("missing value after " + option);
  };
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--help" || option == "-h") usage();
    if (option == "--map") {
      require(index, 1, option); args.map_path = argv[++index];
    } else if (option == "--resolution") {
      require(index, 1, option); args.resolution = number(argv[++index], "resolution");
    } else if (option == "--origin") {
      require(index, 2, option);
      args.origin_x = number(argv[++index], "origin x");
      args.origin_y = number(argv[++index], "origin y");
    } else if (option == "--start" || option == "--goal") {
      require(index, 3, option);
      Pose2D pose{number(argv[++index], "x"), number(argv[++index], "y"),
                  number(argv[++index], "yaw")};
      if (option == "--start") { args.start = pose; args.have_start = true; }
      else { args.goal = pose; args.have_goal = true; }
    } else if (option == "--radius") {
      require(index, 1, option); args.radius = number(argv[++index], "radius");
    } else if (option == "--polygon") {
      require(index, 1, option); args.polygon_paths.emplace_back(argv[++index]);
    } else if (option == "--turning-radius") {
      require(index, 1, option);
      args.config.minimum_turning_radius = number(argv[++index], "turning radius");
    } else if (option == "--max-time") {
      require(index, 1, option);
      args.config.max_planning_time_seconds = number(argv[++index], "max time");
    } else if (option == "--max-nodes") {
      require(index, 1, option);
      args.config.max_expanded_nodes = integer(argv[++index], "max nodes");
    } else if (option == "--angle-bins") {
      require(index, 1, option);
      args.config.angle_bins = static_cast<std::uint32_t>(integer(argv[++index], "angle bins"));
    } else if (option == "--forward-only") {
      args.config.allow_reverse = false;
    } else if (option == "--allow-rotation") {
      args.config.allow_in_place_rotation = true;
    } else if (option == "--allow-reverse") {
      args.config.allow_reverse = true;
    } else if (option == "--no-rotation") {
      args.config.allow_in_place_rotation = false;
    } else if (option == "--allow-unknown") {
      args.config.allow_unknown = true;
    } else if (option == "--no-smoothing") {
      args.config.smooth_path = false;
    } else if (option == "--path-csv") {
      require(index, 1, option); args.csv_path = argv[++index];
    } else if (option == "--result-json") {
      require(index, 1, option); args.json_path = argv[++index];
    } else if (option == "--svg") {
      require(index, 1, option); args.svg_path = argv[++index];
    } else {
      usage("unknown option: " + option);
    }
  }
  if (args.map_path.empty()) usage("--map is required");
  if (!(args.resolution > 0.0)) usage("--resolution must be positive");
  if (!args.have_start) usage("--start is required");
  if (!args.have_goal) usage("--goal is required");
  return args;
}

PolygonFootprint loadPolygon(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("cannot open polygon file: " + path);
  PolygonFootprint polygon;
  std::string line;
  while (std::getline(stream, line)) {
    const auto first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos || line[first] == '#') continue;
    for (char& character : line) if (character == ',') character = ' ';
    std::istringstream values(line);
    Point2D point;
    if (!(values >> point.x >> point.y)) {
      throw std::runtime_error("invalid polygon row: " + line);
    }
    polygon.points.push_back(point);
  }
  return polygon;
}

Costmap loadMap(const Arguments& args) {
  const auto dot = args.map_path.find_last_of('.');
  const std::string extension = dot == std::string::npos
                                    ? "" : args.map_path.substr(dot + 1);
  if (extension == "pgm" || extension == "PGM") {
    return loadCostmapPgm(args.map_path, args.resolution,
                          args.origin_x, args.origin_y);
  }
  return loadCostmapCsv(args.map_path, args.resolution,
                        args.origin_x, args.origin_y);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Arguments args = parse(argc, argv);
    const Costmap map = loadMap(args);
    PlanRequest request;
    request.start = args.start;
    request.goal = args.goal;
    if (args.polygon_paths.empty()) {
      request.footprint = CircleFootprint{args.radius};
    } else if (args.polygon_paths.size() == 1) {
      request.footprint = loadPolygon(args.polygon_paths.front());
    } else {
      MultiPolygonFootprint footprint;
      for (const auto& path : args.polygon_paths) {
        footprint.polygons.push_back(loadPolygon(path));
      }
      request.footprint = std::move(footprint);
    }
    HybridAStar planner(map);
    const PlannerResult result = planner.plan(request, args.config);
    savePathCsv(result, args.csv_path);
    saveResultJson(result, args.json_path);
    savePlanSvg(map, request, result, args.svg_path);
    std::cout << plannerStatusName(result.status) << ": " << result.message
              << "\nposes=" << result.path.size()
              << " path_length=" << result.diagnostics.path_length
              << " time_ms=" << result.diagnostics.total_time_ms << '\n';
    return result.status == PlannerStatus::SUCCESS ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 2;
  }
}
