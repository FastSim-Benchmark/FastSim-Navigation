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
  const auto maximum=std::numeric_limits<std::size_t>::max();
  if(width_==maximum || height_==maximum || width_+1>maximum/(height_+1)) return;
  const auto stride=width_+1;
  auto prefix=std::make_shared<std::vector<std::size_t>>(stride*(height_+1),0);
  for(std::size_t y=0;y<height_;++y) {
    std::size_t row=0;
    for(std::size_t x=0;x<width_;++x) {
      row+=cells_[y*width_+x]!=0;
      (*prefix)[(y+1)*stride+x+1]=(*prefix)[y*stride+x+1]+row;
    }
  }
  // Costmap has no in-place cell mutation. Copies share this immutable index;
  // assignment/update replaces cells and index together, avoiding stale checks.
  nonzero_prefix_=std::move(prefix);
}

bool Costmap::emptyRectangle(std::size_t x0,std::size_t y0,
                            std::size_t x1,std::size_t y1) const noexcept {
  if(!nonzero_prefix_ || x0>x1 || y0>y1 || !isInside(x1,y1)) return false;
  const auto stride=width_+1;
  const auto& prefix=*nonzero_prefix_;
  return prefix[(y1+1)*stride+x1+1]-prefix[y0*stride+x1+1]
      -prefix[(y1+1)*stride+x0]+prefix[y0*stride+x0]==0;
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
