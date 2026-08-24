#include "fastsim/se2/costmap.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace fastsim::se2 {

Costmap::Costmap(std::size_t width, std::size_t height, double resolution,
                 double origin_x, double origin_y,
                 std::vector<std::uint8_t> cells)
    : width_(width),
      height_(height),
      resolution_(resolution),
      origin_x_(origin_x),
      origin_y_(origin_y),
      cells_(std::move(cells)) {
  if (width_ == 0 || height_ == 0) {
    throw std::invalid_argument("costmap width and height must be positive");
  }
  if (!std::isfinite(resolution_) || resolution_ <= 0.0 ||
      !std::isfinite(origin_x_) || !std::isfinite(origin_y_)) {
    throw std::invalid_argument(
        "costmap resolution/origin must be finite and resolution positive");
  }
  if (width_ > std::numeric_limits<std::size_t>::max() / height_ ||
      cells_.size() != width_ * height_) {
    throw std::invalid_argument("costmap cells size does not match width*height");
  }
}

bool Costmap::worldToMap(double wx, double wy, GridIndex& out) const noexcept {
  if (!std::isfinite(wx) || !std::isfinite(wy) || wx < origin_x_ ||
      wy < origin_y_) {
    return false;
  }
  const double map_x = std::floor((wx - origin_x_) / resolution_);
  const double map_y = std::floor((wy - origin_y_) / resolution_);
  if (map_x < 0.0 || map_y < 0.0 || map_x >= static_cast<double>(width_) ||
      map_y >= static_cast<double>(height_)) {
    return false;
  }
  out = GridIndex{static_cast<std::size_t>(map_x),
                  static_cast<std::size_t>(map_y)};
  return true;
}

Pose2D Costmap::mapToWorld(std::size_t mx, std::size_t my) const {
  if (!isInside(mx, my)) {
    throw std::out_of_range("costmap index is outside the grid");
  }
  return Pose2D{origin_x_ + (static_cast<double>(mx) + 0.5) * resolution_,
                origin_y_ + (static_cast<double>(my) + 0.5) * resolution_, 0.0};
}

std::uint8_t Costmap::getCost(std::size_t mx, std::size_t my) const {
  return cells_.at(offset(mx, my));
}

bool Costmap::isInside(std::size_t mx, std::size_t my) const noexcept {
  return mx < width_ && my < height_;
}

std::size_t Costmap::offset(std::size_t mx, std::size_t my) const {
  if (!isInside(mx, my)) {
    throw std::out_of_range("costmap index is outside the grid");
  }
  return my * width_ + mx;
}

}  // namespace fastsim::se2
