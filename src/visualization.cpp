#include "fastsim/se2/visualization.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace fastsim::se2 {
namespace {

struct CanvasTransform {
  const Costmap& map;
  double scale;
  double x(double world_x) const {
    return (world_x - map.originX()) / map.resolution() * scale;
  }
  double y(double world_y) const {
    return static_cast<double>(map.height()) * scale -
           (world_y - map.originY()) / map.resolution() * scale;
  }
};

Point2D transformPoint(const Pose2D& pose, const Point2D& point) {
  const double cosine = std::cos(pose.yaw);
  const double sine = std::sin(pose.yaw);
  return {pose.x + cosine * point.x - sine * point.y,
          pose.y + sine * point.x + cosine * point.y};
}

void appendPolygon(std::ostringstream& svg, const PolygonFootprint& polygon,
                   const Pose2D& pose, const CanvasTransform& transform,
                   const std::string& color, double opacity) {
  svg << "<polygon points=\"";
  for (const auto& point : polygon.points) {
    const Point2D world = transformPoint(pose, point);
    svg << transform.x(world.x) << ',' << transform.y(world.y) << ' ';
  }
  svg << "\" fill=\"" << color << "\" fill-opacity=\"" << opacity
      << "\" stroke=\"" << color << "\" stroke-width=\"1\"/>\n";
}

void appendFootprint(std::ostringstream& svg, const Footprint& footprint,
                     const Pose2D& pose, const CanvasTransform& transform,
                     const std::string& color, double opacity) {
  std::visit(
      [&](const auto& shape) {
        using Shape = std::decay_t<decltype(shape)>;
        if constexpr (std::is_same_v<Shape, CircleFootprint>) {
          svg << "<circle cx=\"" << transform.x(pose.x) << "\" cy=\""
              << transform.y(pose.y) << "\" r=\""
              << shape.radius / transform.map.resolution() * transform.scale
              << "\" fill=\"" << color << "\" fill-opacity=\"" << opacity
              << "\" stroke=\"" << color << "\" stroke-width=\"1\"/>\n";
        } else if constexpr (std::is_same_v<Shape, PolygonFootprint>) {
          appendPolygon(svg, shape, pose, transform, color, opacity);
        } else {
          for (const auto& polygon : shape.polygons) {
            appendPolygon(svg, polygon, pose, transform, color, opacity);
          }
        }
      },
      footprint);
}

std::string directionColor(std::int8_t direction,
                           const SvgRenderOptions& options) {
  if (direction > 0) return options.forward_color;
  if (direction < 0) return options.reverse_color;
  return options.rotation_color;
}

void appendPoseMarker(std::ostringstream& svg, const Pose2D& pose,
                      const CanvasTransform& transform,
                      const std::string& color) {
  const double radius = 5.0;
  const double line_length = 13.0;
  const double cx = transform.x(pose.x);
  const double cy = transform.y(pose.y);
  svg << "<circle cx=\"" << cx << "\" cy=\"" << cy << "\" r=\""
      << radius << "\" fill=\"" << color
      << "\" stroke=\"white\" stroke-width=\"2\"/>\n"
      << "<line x1=\"" << cx << "\" y1=\"" << cy << "\" x2=\""
      << cx + line_length * std::cos(pose.yaw) << "\" y2=\""
      << cy - line_length * std::sin(pose.yaw) << "\" stroke=\"" << color
      << "\" stroke-width=\"3\"/>\n";
}

}  // namespace

std::string renderPlanSvg(const Costmap& costmap, const PlanRequest& request,
                          const PlannerResult& result,
                          const SvgRenderOptions& options) {
  if (options.pixels_per_cell == 0) {
    throw std::invalid_argument("pixels_per_cell must be positive");
  }
  const double scale = static_cast<double>(options.pixels_per_cell);
  const std::size_t canvas_width = costmap.width() * options.pixels_per_cell;
  const std::size_t canvas_height = costmap.height() * options.pixels_per_cell;
  const CanvasTransform transform{costmap, scale};
  std::ostringstream svg;
  svg << std::fixed << std::setprecision(3)
      << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
      << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\""
      << canvas_width << "\" height=\"" << canvas_height
      << "\" viewBox=\"0 0 " << canvas_width << ' ' << canvas_height
      << "\">\n<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n";

  for (std::size_t y = 0; y < costmap.height(); ++y) {
    for (std::size_t x = 0; x < costmap.width(); ++x) {
      const auto cost = costmap.getCost(x, y);
      if (cost == 0) continue;
      const int gray = cost == 255 ? 105 : 255 - static_cast<int>(cost);
      svg << "<rect x=\"" << x * scale << "\" y=\""
          << (costmap.height() - 1 - y) * scale << "\" width=\"" << scale
          << "\" height=\"" << scale << "\" fill=\"rgb(" << gray << ','
          << gray << ',' << gray << ")\"/>\n";
    }
  }
  if (options.draw_grid && options.pixels_per_cell >= 4) {
    svg << "<path d=\"";
    for (std::size_t x = 0; x <= costmap.width(); ++x) {
      svg << 'M' << x * scale << " 0V" << canvas_height;
    }
    for (std::size_t y = 0; y <= costmap.height(); ++y) {
      svg << "M0 " << y * scale << 'H' << canvas_width;
    }
    svg << "\" stroke=\"#d0d0d0\" stroke-width=\"0.5\"/>\n";
  }

  if (options.draw_footprints && !result.path.empty()) {
    const std::size_t stride = options.footprint_stride == 0
                                   ? result.path.size() : options.footprint_stride;
    for (std::size_t index = 0; index < result.path.size(); index += stride) {
      const std::int8_t direction = index < result.directions.size()
                                        ? result.directions[index] : 1;
      appendFootprint(svg, request.footprint, result.path[index], transform,
                      directionColor(direction, options), 0.08);
    }
  }
  for (std::size_t index = 1; index < result.path.size(); ++index) {
    const std::int8_t direction = index < result.directions.size()
                                      ? result.directions[index] : 1;
    svg << "<line x1=\"" << transform.x(result.path[index - 1].x)
        << "\" y1=\"" << transform.y(result.path[index - 1].y)
        << "\" x2=\"" << transform.x(result.path[index].x) << "\" y2=\""
        << transform.y(result.path[index].y) << "\" stroke=\""
        << (result.directions.empty() ? options.path_color
                                      : directionColor(direction, options))
        << "\" stroke-width=\"3\" stroke-linecap=\"round\"/>\n";
  }
  appendPoseMarker(svg, request.start, transform, "#2e7d32");
  appendPoseMarker(svg, request.goal, transform, "#c62828");
  svg << "</svg>\n";
  return svg.str();
}

void savePlanSvg(const Costmap& costmap, const PlanRequest& request,
                 const PlannerResult& result, const std::string& path,
                 const SvgRenderOptions& options) {
  std::ofstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open SVG output file: " + path);
  }
  stream << renderPlanSvg(costmap, request, result, options);
  if (!stream) {
    throw std::runtime_error("failed to write SVG output file: " + path);
  }
}

}  // namespace fastsim::se2
