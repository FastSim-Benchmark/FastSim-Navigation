#include "fastsim/se2/io.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fastsim::se2 {
namespace {

std::ifstream openInput(const std::string& path, std::ios::openmode mode = {}) {
  std::ifstream stream(path, mode);
  if (!stream) {
    throw std::runtime_error("cannot open input file: " + path);
  }
  return stream;
}

std::ofstream openOutput(const std::string& path) {
  std::ofstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open output file: " + path);
  }
  return stream;
}

std::string nextPgmToken(std::istream& stream) {
  while (true) {
    const int value = stream.peek();
    if (value == '#') {
      stream.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    } else if (value != EOF && std::isspace(static_cast<unsigned char>(value))) {
      stream.get();
    } else {
      break;
    }
  }
  std::string token;
  while (true) {
    const int value = stream.peek();
    if (value == EOF || value == '#' ||
        std::isspace(static_cast<unsigned char>(value))) {
      break;
    }
    token.push_back(static_cast<char>(stream.get()));
  }
  if (token.empty()) {
    throw std::runtime_error("unexpected end of PGM header");
  }
  return token;
}

std::size_t parseUnsigned(const std::string& value, const char* field) {
  std::size_t consumed = 0;
  const unsigned long long parsed = std::stoull(value, &consumed);
  if (consumed != value.size() ||
      parsed > std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error(std::string("invalid PGM ") + field);
  }
  return static_cast<std::size_t>(parsed);
}

std::size_t parsePositiveSize(const std::string& value, const char* field) {
  const std::size_t parsed = parseUnsigned(value, field);
  if (parsed == 0) {
    throw std::runtime_error(std::string("invalid PGM ") + field);
  }
  return parsed;
}

std::string jsonEscape(const std::string& value) {
  std::ostringstream out;
  for (const unsigned char character : value) {
    switch (character) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (character < 0x20) {
          out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
              << static_cast<int>(character) << std::dec;
        } else {
          out << character;
        }
    }
  }
  return out.str();
}

}  // namespace

Costmap loadCostmapCsv(const std::string& path, double resolution,
                       double origin_x, double origin_y) {
  auto stream = openInput(path);
  std::vector<std::uint8_t> cells;
  std::size_t width = 0;
  std::size_t height = 0;
  std::string line;
  while (std::getline(stream, line)) {
    const auto first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos || line[first] == '#') {
      continue;
    }
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row_stream(line);
    std::vector<std::uint8_t> row;
    int value = 0;
    while (row_stream >> value) {
      if (value < 0 || value > 255) {
        throw std::runtime_error("CSV cost values must be in [0, 255]");
      }
      row.push_back(static_cast<std::uint8_t>(value));
    }
    if (!row_stream.eof()) {
      throw std::runtime_error("invalid CSV costmap row: " + line);
    }
    if (row.empty()) {
      continue;
    }
    if (width == 0) {
      width = row.size();
    } else if (row.size() != width) {
      throw std::runtime_error("CSV costmap rows have different widths");
    }
    cells.insert(cells.end(), row.begin(), row.end());
    ++height;
  }
  if (width == 0 || height == 0) {
    throw std::runtime_error("CSV costmap is empty: " + path);
  }
  return Costmap(width, height, resolution, origin_x, origin_y,
                 std::move(cells));
}

Costmap loadCostmapPgm(const std::string& path, double resolution,
                       double origin_x, double origin_y) {
  auto stream = openInput(path, std::ios::binary);
  const std::string magic = nextPgmToken(stream);
  if (magic != "P2" && magic != "P5") {
    throw std::runtime_error("only P2 and P5 PGM files are supported");
  }
  const std::size_t width = parsePositiveSize(nextPgmToken(stream), "width");
  const std::size_t height = parsePositiveSize(nextPgmToken(stream), "height");
  const std::size_t maximum =
      parsePositiveSize(nextPgmToken(stream), "maximum value");
  if (maximum > 255) {
    throw std::runtime_error("16-bit PGM files are not supported");
  }
  std::vector<std::uint8_t> file_order(width * height);
  if (magic == "P5") {
    const int separator = stream.get();
    if (separator == EOF || !std::isspace(static_cast<unsigned char>(separator))) {
      throw std::runtime_error("invalid PGM header separator");
    }
    stream.read(reinterpret_cast<char*>(file_order.data()),
                static_cast<std::streamsize>(file_order.size()));
    if (stream.gcount() != static_cast<std::streamsize>(file_order.size())) {
      throw std::runtime_error("PGM pixel data is truncated");
    }
  } else {
    for (auto& cell : file_order) {
      const std::size_t value = parseUnsigned(nextPgmToken(stream), "pixel");
      if (value > maximum) {
        throw std::runtime_error("PGM pixel exceeds maximum value");
      }
      cell = static_cast<std::uint8_t>(value);
    }
  }
  std::vector<std::uint8_t> cells(file_order.size());
  for (std::size_t source_y = 0; source_y < height; ++source_y) {
    const std::size_t target_y = height - 1 - source_y;
    for (std::size_t x = 0; x < width; ++x) {
      const auto raw = file_order[source_y * width + x];
      cells[target_y * width + x] = static_cast<std::uint8_t>(
          std::lround(static_cast<double>(raw) * 255.0 / maximum));
    }
  }
  return Costmap(width, height, resolution, origin_x, origin_y,
                 std::move(cells));
}

void savePathCsv(const PlannerResult& result, const std::string& path) {
  auto stream = openOutput(path);
  stream << "x,y,yaw,direction\n" << std::setprecision(17);
  for (std::size_t index = 0; index < result.path.size(); ++index) {
    const int direction = index < result.directions.size()
                              ? static_cast<int>(result.directions[index])
                              : 0;
    const auto& pose = result.path[index];
    stream << pose.x << ',' << pose.y << ',' << pose.yaw << ',' << direction
           << '\n';
  }
  if (!stream) {
    throw std::runtime_error("failed to write path CSV: " + path);
  }
}

const char* plannerStatusName(PlannerStatus status) noexcept {
  switch (status) {
    case PlannerStatus::SUCCESS: return "SUCCESS";
    case PlannerStatus::NO_PATH: return "NO_PATH";
    case PlannerStatus::TIMEOUT: return "TIMEOUT";
    case PlannerStatus::CANCELLED: return "CANCELLED";
    case PlannerStatus::INVALID_REQUEST: return "INVALID_REQUEST";
    case PlannerStatus::START_OUT_OF_BOUNDS: return "START_OUT_OF_BOUNDS";
    case PlannerStatus::GOAL_OUT_OF_BOUNDS: return "GOAL_OUT_OF_BOUNDS";
    case PlannerStatus::START_IN_COLLISION: return "START_IN_COLLISION";
    case PlannerStatus::GOAL_IN_COLLISION: return "GOAL_IN_COLLISION";
    case PlannerStatus::MAX_NODES_EXCEEDED: return "MAX_NODES_EXCEEDED";
    case PlannerStatus::INTERNAL_ERROR: return "INTERNAL_ERROR";
  }
  return "INTERNAL_ERROR";
}

void saveResultJson(const PlannerResult& result, const std::string& path) {
  auto stream = openOutput(path);
  const auto& d = result.diagnostics;
  stream << std::setprecision(17)
         << "{\n  \"status\": \"" << plannerStatusName(result.status)
         << "\",\n  \"message\": \"" << jsonEscape(result.message)
         << "\",\n  \"revisions\": {\"map\": " << result.map_revision
         << ", \"goal\": " << result.goal_revision << ", \"robot\": "
         << result.robot_revision << "},\n  \"goal_index\": " << result.goal_index
         << ",\n  \"diagnostics\": {"
         << "\"obstacle_heuristic_cache_hit\": "
         << (d.obstacle_heuristic_cache_hit ? "true" : "false")
         << ", \"total_time_ms\": " << d.total_time_ms
         << ", \"first_solution_time_ms\": " << d.first_solution_time_ms
         << ", \"first_path_length\": " << d.first_path_length
         << ", \"guide_time_ms\": " << d.guide_time_ms
         << ", \"guide_attempts\": " << d.guide_attempts
         << ", \"guide_failures\": " << d.guide_failures
         << ", \"guide_timeouts\": " << d.guide_timeouts
         << ", \"guided_seeds\": " << d.guided_seeds
         << ", \"global_seeds\": " << d.global_seeds
         << ", \"corridor_seeds\": " << d.corridor_seeds
         << ", \"shortcut_time_ms\": " << d.shortcut_time_ms
         << ", \"shortcut_gpu_time_ms\": " << d.shortcut_gpu_time_ms
         << ", \"shortcut_candidates\": " << d.shortcut_candidates
         << ", \"shortcut_accepts\": " << d.shortcut_accepts
         << ", \"search_time_ms\": " << d.search_time_ms
         << ", \"obstacle_heuristic_time_ms\": "
         << d.obstacle_heuristic_time_ms
         << ", \"kinematic_heuristic_time_ms\": "
         << d.kinematic_heuristic_time_ms
         << ", \"collision_check_time_ms\": " << d.collision_check_time_ms
         << ", \"analytic_expansion_time_ms\": "
         << d.analytic_expansion_time_ms
         << ", \"smoothing_time_ms\": " << d.smoothing_time_ms
         << ", \"expanded_nodes\": " << d.expanded_nodes
         << ", \"generated_nodes\": " << d.generated_nodes
         << ", \"collision_checks\": " << d.collision_checks
         << ", \"continuity_blends\": " << d.continuity_blends
         << ", \"continuity_stops\": " << d.continuity_stops
         << ", \"continuity_collision_rejections\": " << d.continuity_collision_rejections
         << ", \"continuity_geometry_rejections\": " << d.continuity_geometry_rejections
         << ", \"continuity_budget_exhausted\": " << (d.continuity_budget_exhausted ? "true" : "false")
         << ", \"path_length\": " << d.path_length
         << ", \"reverse_count\": " << d.reverse_count
         << ", \"direction_switch_count\": " << d.direction_switch_count
         << ", \"in_place_rotation_count\": " << d.in_place_rotation_count
         << "},\n  \"path\": [\n";
  for (std::size_t index = 0; index < result.path.size(); ++index) {
    const auto& pose = result.path[index];
    const int direction = index < result.directions.size()
                              ? static_cast<int>(result.directions[index]) : 0;
    stream << "    {\"x\": " << pose.x << ", \"y\": " << pose.y
           << ", \"yaw\": " << pose.yaw << ", \"direction\": "
           << direction << '}' << (index + 1 == result.path.size() ? "\n" : ",\n");
  }
  stream << "  ],\n  \"segments\": [\n";
  for (std::size_t index = 0; index < result.segments.size(); ++index) {
    const auto& segment = result.segments[index];
    stream << "    {\"start\": [" << segment.start.x << ", " << segment.start.y
           << ", " << segment.start.yaw << "], \"length\": " << segment.length
           << ", \"curvature\": " << segment.curvature << ", \"rotation\": " << segment.rotation
           << ", \"sample_count\": " << segment.sample_count << ", \"control_points\": [";
    for (std::size_t j=0;j<segment.control_points.size();++j) {
      if(j) stream << ',';
      stream << '[' << segment.control_points[j].x << ',' << segment.control_points[j].y << ']';
    }
    stream << "]}"
           << (index + 1 == result.segments.size() ? "\n" : ",\n");
  }
  stream << "  ]\n}\n";
  if (!stream) {
    throw std::runtime_error("failed to write result JSON: " + path);
  }
}

}  // namespace fastsim::se2
