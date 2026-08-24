#pragma once

#include <string>
#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

#include "fastsim/se2/pose2d.hpp"

namespace fastsim::se2 {

struct CircleFootprint {
  double radius{0.0};
};

struct PolygonFootprint {
  std::vector<Point2D> points;
};

struct MultiPolygonFootprint {
  std::vector<PolygonFootprint> polygons;
};

using Footprint =
    std::variant<CircleFootprint, PolygonFootprint, MultiPolygonFootprint>;

std::vector<std::string> validateFootprint(const Footprint& footprint);

class YawBinFootprintTemplates {
 public:
  YawBinFootprintTemplates(Footprint footprint, std::uint32_t angle_bins);

  std::uint32_t yawToBin(double yaw) const;
  const Footprint& at(std::uint32_t yaw_bin) const;
  std::uint32_t angleBins() const noexcept { return angle_bins_; }

 private:
  std::uint32_t angle_bins_;
  std::vector<Footprint> templates_;
};

}  // namespace fastsim::se2
