#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "fastsim/se2/grid_index.hpp"
#include "fastsim/se2/pose2d.hpp"

namespace fastsim::se2 {

class Costmap {
 public:
  Costmap(std::size_t width, std::size_t height, double resolution,
          double origin_x, double origin_y, std::vector<std::uint8_t> cells);

  bool worldToMap(double wx, double wy, GridIndex& out) const noexcept;
  Pose2D mapToWorld(std::size_t mx, std::size_t my) const;
  std::uint8_t getCost(std::size_t mx, std::size_t my) const;
  bool isInside(std::size_t mx, std::size_t my) const noexcept;
  // Inclusive cell rectangle; true only when every cell has zero cost.
  bool emptyRectangle(std::size_t x0,std::size_t y0,
                      std::size_t x1,std::size_t y1) const noexcept;

  std::size_t width() const noexcept { return width_; }
  std::size_t height() const noexcept { return height_; }
  double resolution() const noexcept { return resolution_; }
  double originX() const noexcept { return origin_x_; }
  double originY() const noexcept { return origin_y_; }
  const std::vector<std::uint8_t>& cells() const noexcept { return cells_; }

 private:
  std::size_t offset(std::size_t mx, std::size_t my) const;

  std::size_t width_;
  std::size_t height_;
  double resolution_;
  double origin_x_;
  double origin_y_;
  std::vector<std::uint8_t> cells_;
  std::shared_ptr<const std::vector<std::size_t>> nonzero_prefix_;
};

}  // namespace fastsim::se2
