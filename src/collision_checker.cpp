#include "fastsim/se2/collision_checker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fastsim::se2 {
namespace {
constexpr std::uint8_t kInscribed = 253;
constexpr std::uint8_t kLethal = 254;
constexpr std::uint8_t kUnknown = 255;

Point2D transform(const Point2D& point, const Pose2D& pose) {
  const double c = std::cos(pose.yaw);
  const double s = std::sin(pose.yaw);
  return {pose.x + c * point.x - s * point.y,
          pose.y + s * point.x + c * point.y};
}

double cross(const Point2D& a, const Point2D& b, const Point2D& p) {
  return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

bool pointInPolygon(const Point2D& point, const std::vector<Point2D>& polygon) {
  bool inside = false;
  for (std::size_t i = 0, j = polygon.size() - 1; i < polygon.size(); j = i++) {
    const Point2D& a = polygon[i];
    const Point2D& b = polygon[j];
    if (std::abs(cross(a, b, point)) < 1e-12 &&
        point.x >= std::min(a.x, b.x) && point.x <= std::max(a.x, b.x) &&
        point.y >= std::min(a.y, b.y) && point.y <= std::max(a.y, b.y)) {
      return true;
    }
    const bool crosses = ((a.y > point.y) != (b.y > point.y)) &&
                         (point.x < (b.x - a.x) * (point.y - a.y) /
                                            (b.y - a.y) + a.x);
    if (crosses) inside = !inside;
  }
  return inside;
}

bool segmentIntersects(const Point2D& a, const Point2D& b, const Point2D& c,
                       const Point2D& d) {
  constexpr double kEpsilon = 1e-12;
  const double ab_c = cross(a, b, c);
  const double ab_d = cross(a, b, d);
  const double cd_a = cross(c, d, a);
  const double cd_b = cross(c, d, b);
  const auto on_segment = [=](const Point2D& point, const Point2D& start,
                              const Point2D& end) {
    return point.x >= std::min(start.x, end.x) - kEpsilon &&
           point.x <= std::max(start.x, end.x) + kEpsilon &&
           point.y >= std::min(start.y, end.y) - kEpsilon &&
           point.y <= std::max(start.y, end.y) + kEpsilon;
  };
  const bool proper =
      (((ab_c > kEpsilon && ab_d < -kEpsilon) ||
        (ab_c < -kEpsilon && ab_d > kEpsilon)) &&
       ((cd_a > kEpsilon && cd_b < -kEpsilon) ||
        (cd_a < -kEpsilon && cd_b > kEpsilon)));
  if (proper) return true;
  return (std::abs(ab_c) <= kEpsilon && on_segment(c, a, b)) ||
         (std::abs(ab_d) <= kEpsilon && on_segment(d, a, b)) ||
         (std::abs(cd_a) <= kEpsilon && on_segment(a, c, d)) ||
         (std::abs(cd_b) <= kEpsilon && on_segment(b, c, d));
}

bool polygonIntersectsCell(const std::vector<Point2D>& polygon, double x0,
                           double y0, double x1, double y1) {
  const Point2D corners[] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
  for (const Point2D& corner : corners) {
    if (pointInPolygon(corner, polygon)) return true;
  }
  for (const Point2D& point : polygon) {
    if (point.x >= x0 && point.x <= x1 && point.y >= y0 && point.y <= y1)
      return true;
  }
  for (std::size_t i = 0; i < polygon.size(); ++i) {
    const Point2D& a = polygon[i];
    const Point2D& b = polygon[(i + 1) % polygon.size()];
    for (int edge = 0; edge < 4; ++edge) {
      if (segmentIntersects(a, b, corners[edge], corners[(edge + 1) % 4]))
        return true;
    }
  }
  return false;
}

void merge(CollisionResult& result, std::uint8_t cost, bool blocked) {
  result.max_cost = std::max(result.max_cost, cost);
  result.collision = result.collision || blocked;
}
}  // namespace

CollisionChecker::CollisionChecker(const Costmap& costmap, bool allow_unknown)
    : costmap_(costmap), allow_unknown_(allow_unknown) {
  const std::size_t stride = costmap_.width() + 1;
  nonzero_cost_prefix_.assign(stride * (costmap_.height() + 1), 0);
  const auto& cells = costmap_.cells();
  for (std::size_t y = 0; y < costmap_.height(); ++y) {
    std::size_t row_nonzero = 0;
    for (std::size_t x = 0; x < costmap_.width(); ++x) {
      row_nonzero += cells[y * costmap_.width() + x] != 0 ? 1 : 0;
      nonzero_cost_prefix_[(y + 1) * stride + x + 1] =
          nonzero_cost_prefix_[y * stride + x + 1] + row_nonzero;
    }
  }
}

bool CollisionChecker::blocked(std::uint8_t cost) const noexcept {
  return cost == kUnknown ? !allow_unknown_ : cost >= kLethal;
}

bool CollisionChecker::hasNonzeroCost(std::size_t min_x, std::size_t min_y,
                                      std::size_t max_x,
                                      std::size_t max_y) const noexcept {
  const std::size_t stride = costmap_.width() + 1;
  const std::size_t left = min_x;
  const std::size_t top = min_y;
  const std::size_t right = max_x + 1;
  const std::size_t bottom = max_y + 1;
  const std::size_t count =
      nonzero_cost_prefix_[bottom * stride + right] +
      nonzero_cost_prefix_[top * stride + left] -
      nonzero_cost_prefix_[top * stride + right] -
      nonzero_cost_prefix_[bottom * stride + left];
  return count != 0;
}

CollisionResult CollisionChecker::check(const Pose2D& pose,
                                        const Footprint& footprint) const {
  const auto errors = validateFootprint(footprint);
  if (!errors.empty()) throw std::invalid_argument(errors.front());
  return checkValidated(pose, footprint);
}

CollisionResult CollisionChecker::checkValidated(
    const Pose2D& pose, const Footprint& footprint) const {
  if (!std::isfinite(pose.x) || !std::isfinite(pose.y) ||
      !std::isfinite(pose.yaw)) {
    throw std::invalid_argument("collision pose must be finite");
  }
  if (const auto* circle = std::get_if<CircleFootprint>(&footprint))
    return checkCircle(pose, *circle);
  if (const auto* polygon = std::get_if<PolygonFootprint>(&footprint))
    return checkPolygon(pose, *polygon);
  return checkMultiPolygon(pose, std::get<MultiPolygonFootprint>(footprint));
}

CollisionResult CollisionChecker::checkCircle(
    const Pose2D& pose, const CircleFootprint& circle) const {
  CollisionResult result;
  const double map_min_x = costmap_.originX();
  const double map_min_y = costmap_.originY();
  const double map_max_x = map_min_x + costmap_.width() * costmap_.resolution();
  const double map_max_y = map_min_y + costmap_.height() * costmap_.resolution();
  if (pose.x - circle.radius < map_min_x || pose.y - circle.radius < map_min_y ||
      pose.x + circle.radius > map_max_x || pose.y + circle.radius > map_max_y) {
    result.collision = result.outside_map = true;
    result.max_cost = kLethal;
    return result;
  }
  const std::size_t min_x = static_cast<std::size_t>(
      std::floor((pose.x - circle.radius - map_min_x) / costmap_.resolution()));
  const std::size_t max_x = std::min(
      costmap_.width() - 1, static_cast<std::size_t>(std::floor(
                                (pose.x + circle.radius - map_min_x) /
                                costmap_.resolution())));
  const std::size_t min_y = static_cast<std::size_t>(
      std::floor((pose.y - circle.radius - map_min_y) / costmap_.resolution()));
  const std::size_t max_y = std::min(
      costmap_.height() - 1, static_cast<std::size_t>(std::floor(
                                 (pose.y + circle.radius - map_min_y) /
                                 costmap_.resolution())));
  for (std::size_t y = min_y; y <= max_y; ++y) {
    for (std::size_t x = min_x; x <= max_x; ++x) {
      const double x0 = map_min_x + x * costmap_.resolution();
      const double y0 = map_min_y + y * costmap_.resolution();
      const double closest_x = std::clamp(pose.x, x0, x0 + costmap_.resolution());
      const double closest_y = std::clamp(pose.y, y0, y0 + costmap_.resolution());
      const double dx = pose.x - closest_x;
      const double dy = pose.y - closest_y;
      if (dx * dx + dy * dy <= circle.radius * circle.radius) {
        const auto cost = costmap_.getCost(x, y);
        merge(result, cost, blocked(cost));
      }
    }
  }
  return result;
}

CollisionResult CollisionChecker::checkPolygon(
    const Pose2D& pose, const PolygonFootprint& polygon) const {
  std::vector<Point2D> world;
  world.reserve(polygon.points.size());
  for (const auto& point : polygon.points) world.push_back(transform(point, pose));
  double min_x = world.front().x, max_x = world.front().x;
  double min_y = world.front().y, max_y = world.front().y;
  for (const auto& point : world) {
    min_x = std::min(min_x, point.x); max_x = std::max(max_x, point.x);
    min_y = std::min(min_y, point.y); max_y = std::max(max_y, point.y);
  }
  const double origin_x = costmap_.originX();
  const double origin_y = costmap_.originY();
  const double bound_x = origin_x + costmap_.width() * costmap_.resolution();
  const double bound_y = origin_y + costmap_.height() * costmap_.resolution();
  CollisionResult result;
  if (min_x < origin_x || min_y < origin_y || max_x > bound_x || max_y > bound_y) {
    result.collision = result.outside_map = true; result.max_cost = kLethal;
    return result;
  }
  const std::size_t ix0 = static_cast<std::size_t>(std::floor((min_x-origin_x)/costmap_.resolution()));
  const std::size_t iy0 = static_cast<std::size_t>(std::floor((min_y-origin_y)/costmap_.resolution()));
  const std::size_t ix1 = std::min(costmap_.width()-1, static_cast<std::size_t>(std::floor((max_x-origin_x)/costmap_.resolution())));
  const std::size_t iy1 = std::min(costmap_.height()-1, static_cast<std::size_t>(std::floor((max_y-origin_y)/costmap_.resolution())));
  if (!hasNonzeroCost(ix0, iy0, ix1, iy1)) return result;
  const auto& cells = costmap_.cells();
  const std::size_t width = costmap_.width();
  for (std::size_t y=iy0; y<=iy1; ++y) for (std::size_t x=ix0; x<=ix1; ++x) {
    const auto cost = cells[y * width + x];
    // Free cells cannot affect either collision or maximum traversal cost.
    // Reject them before the substantially more expensive exact polygon-cell
    // intersection test. Non-zero cells still use the original exact test, so
    // this broad phase does not alter collision semantics.
    if (cost == 0) continue;
    const double x0=origin_x+x*costmap_.resolution(), y0=origin_y+y*costmap_.resolution();
    if (polygonIntersectsCell(world, x0, y0, x0+costmap_.resolution(), y0+costmap_.resolution())) {
      merge(result,cost,blocked(cost));
    }
  }
  return result;
}

CollisionResult CollisionChecker::checkMultiPolygon(
    const Pose2D& pose, const MultiPolygonFootprint& multi_polygon) const {
  CollisionResult combined;
  for (const auto& polygon : multi_polygon.polygons) {
    const auto current = checkPolygon(pose, polygon);
    combined.max_cost = std::max(combined.max_cost, current.max_cost);
    combined.collision = combined.collision || current.collision;
    combined.outside_map = combined.outside_map || current.outside_map;
    if (combined.collision) return combined;
  }
  return combined;
}

CollisionResult CollisionChecker::validatePath(
    const std::vector<Pose2D>& path, const Footprint& footprint,
    double interpolation_step) const {
  if (!std::isfinite(interpolation_step) || interpolation_step <= 0.0)
    throw std::invalid_argument("interpolation_step must be finite and positive");
  const auto errors = validateFootprint(footprint);
  if (!errors.empty()) throw std::invalid_argument(errors.front());
  CollisionResult combined;
  if (path.empty()) return combined;
  for (std::size_t i=0; i<path.size(); ++i) {
    const Pose2D& from=path[i];
    const Pose2D& to=path[std::min(i+1,path.size()-1)];
    const double dx=to.x-from.x, dy=to.y-from.y;
    const double dyaw=normalizeYaw(to.yaw-from.yaw);
    constexpr double kAngularInterpolationStep = 0.08726646259971647;
    const std::size_t steps=std::max<std::size_t>({
        1,
        static_cast<std::size_t>(std::ceil(std::hypot(dx,dy)/interpolation_step)),
        static_cast<std::size_t>(std::ceil(std::abs(dyaw)/kAngularInterpolationStep))});
    for (std::size_t n=0; n<steps; ++n) {
      const double t=static_cast<double>(n)/steps;
      const auto current=checkValidated(
          {from.x+t*dx,from.y+t*dy,from.yaw+t*dyaw},footprint);
      combined.max_cost=std::max(combined.max_cost,current.max_cost);
      combined.collision=combined.collision||current.collision;
      combined.outside_map=combined.outside_map||current.outside_map;
      if (combined.collision) return combined;
    }
  }
  return combined;
}

Costmap inflateCostmap(const Costmap& source, double radius, double inscribed,
                       double scale) {
  if (!std::isfinite(radius)||radius<0||!std::isfinite(inscribed)||inscribed<0||
      inscribed>radius||!std::isfinite(scale)||scale<=0)
    throw std::invalid_argument("invalid inflation parameters");
  std::vector<GridIndex> obstacles;
  for(std::size_t y=0;y<source.height();++y) for(std::size_t x=0;x<source.width();++x)
    if(source.getCost(x,y)==kLethal) obstacles.push_back({x,y});
  auto cells=source.cells();
  for(std::size_t y=0;y<source.height();++y) for(std::size_t x=0;x<source.width();++x) {
    auto& cost=cells[y*source.width()+x];
    if(cost==kLethal||cost==kUnknown) continue;
    double nearest=std::numeric_limits<double>::infinity();
    for(const auto& obstacle:obstacles) nearest=std::min(nearest,std::hypot(static_cast<double>(x)-obstacle.x,static_cast<double>(y)-obstacle.y)*source.resolution());
    if(nearest>radius) continue;
    const std::uint8_t inflated=nearest<=inscribed?kInscribed:static_cast<std::uint8_t>(std::clamp(std::lround(252.0*std::exp(-scale*(nearest-inscribed))),1L,252L));
    cost=std::max(cost,inflated);
  }
  return Costmap(source.width(),source.height(),source.resolution(),source.originX(),source.originY(),std::move(cells));
}

}  // namespace fastsim::se2
