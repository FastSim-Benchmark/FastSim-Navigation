#include "fastsim/se2/footprint.hpp"

#include <cmath>
#include <algorithm>
#include <string>
#include <stdexcept>

#include "fastsim/se2/pose2d.hpp"

namespace fastsim::se2 {
namespace {
double cross(const Point2D& a,const Point2D& b,const Point2D& c) {
  return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
}
bool samePoint(const Point2D& a,const Point2D& b) {
  return std::abs(a.x-b.x)<=1e-12&&std::abs(a.y-b.y)<=1e-12;
}

std::vector<std::string> validatePolygon(const PolygonFootprint& polygon) {
  std::vector<std::string> errors;
  if (polygon.points.size() < 3) {
    errors.emplace_back("polygon footprint requires at least three points");
  }
  for (const Point2D& point : polygon.points) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
      errors.emplace_back("polygon footprint points must be finite");
      break;
    }
  }
  if (!errors.empty() || polygon.points.size() < 3) return errors;
  for(std::size_t i=0;i<polygon.points.size();++i) {
    for(std::size_t j=i+1;j<polygon.points.size();++j) {
      if(samePoint(polygon.points[i],polygon.points[j])) {
        errors.emplace_back("polygon footprint must not contain duplicate points");
        return errors;
      }
    }
  }
  const std::size_t count=polygon.points.size();
  for(std::size_t first=0;first<count;++first) {
    const auto& a=polygon.points[first];
    const auto& b=polygon.points[(first+1)%count];
    for(std::size_t second=first+1;second<count;++second) {
      if(second==first||second==(first+1)%count||
         (first==0&&second==count-1)) continue;
      const auto& c=polygon.points[second];
      const auto& d=polygon.points[(second+1)%count];
      if(cross(a,b,c)*cross(a,b,d)<-1e-12&&
         cross(c,d,a)*cross(c,d,b)<-1e-12) {
        errors.emplace_back("polygon footprint must not self-intersect");
        return errors;
      }
    }
  }
  double twice_area=0.0;
  for(std::size_t i=0;i<polygon.points.size();++i) {
    const auto& a=polygon.points[i];
    const auto& b=polygon.points[(i+1)%polygon.points.size()];
    twice_area+=a.x*b.y-b.x*a.y;
  }
  if(std::abs(twice_area)<=1e-12) {
    errors.emplace_back("polygon footprint must have non-zero area");
  }
  return errors;
}

PolygonFootprint rotatePolygon(const PolygonFootprint& polygon, double yaw) {
  const double cosine = std::cos(yaw), sine = std::sin(yaw);
  PolygonFootprint rotated;
  rotated.points.reserve(polygon.points.size());
  for (const auto& point : polygon.points) {
    rotated.points.push_back(
        {cosine * point.x - sine * point.y,
         sine * point.x + cosine * point.y});
  }
  return rotated;
}
}

std::vector<std::string> validateFootprint(const Footprint& footprint) {
  std::vector<std::string> errors;
  if (const auto* circle = std::get_if<CircleFootprint>(&footprint)) {
    if (!std::isfinite(circle->radius) || circle->radius <= 0.0) {
      errors.emplace_back("circle radius must be finite and positive");
    }
    return errors;
  }
  if (const auto* polygon = std::get_if<PolygonFootprint>(&footprint)) {
    return validatePolygon(*polygon);
  }
  const auto& multi = std::get<MultiPolygonFootprint>(footprint);
  if (multi.polygons.empty()) {
    errors.emplace_back("multi-polygon footprint requires at least one polygon");
    return errors;
  }
  for (std::size_t index = 0; index < multi.polygons.size(); ++index) {
    auto polygon_errors = validatePolygon(multi.polygons[index]);
    for (auto& error : polygon_errors) {
      errors.emplace_back(
          "multi-polygon component " + std::to_string(index) + ": " + error);
    }
  }
  return errors;
}

YawBinFootprintTemplates::YawBinFootprintTemplates(
    Footprint footprint, std::uint32_t angle_bins)
    : angle_bins_(angle_bins) {
  const auto errors = validateFootprint(footprint);
  if (!errors.empty()) throw std::invalid_argument(errors.front());
  if (angle_bins_ < 8) throw std::invalid_argument("angle_bins must be at least 8");
  templates_.reserve(angle_bins_);
  if (const auto* circle = std::get_if<CircleFootprint>(&footprint)) {
    templates_.assign(angle_bins_, *circle);
    return;
  }
  constexpr double kTwoPi = 6.28318530717958647692;
  if (const auto* polygon = std::get_if<PolygonFootprint>(&footprint)) {
    for (std::uint32_t bin = 0; bin < angle_bins_; ++bin) {
      const double yaw = kTwoPi * static_cast<double>(bin) / angle_bins_;
      templates_.emplace_back(rotatePolygon(*polygon, yaw));
    }
    return;
  }
  const auto& multi = std::get<MultiPolygonFootprint>(footprint);
  for (std::uint32_t bin = 0; bin < angle_bins_; ++bin) {
    const double yaw = kTwoPi * static_cast<double>(bin) / angle_bins_;
    MultiPolygonFootprint rotated;
    rotated.polygons.reserve(multi.polygons.size());
    for (const auto& polygon : multi.polygons) {
      rotated.polygons.push_back(rotatePolygon(polygon, yaw));
    }
    templates_.emplace_back(std::move(rotated));
  }
}

std::uint32_t YawBinFootprintTemplates::yawToBin(double yaw) const {
  if (!std::isfinite(yaw)) throw std::invalid_argument("yaw must be finite");
  constexpr double kTwoPi = 6.28318530717958647692;
  double positive = std::fmod(yaw, kTwoPi);
  if (positive < 0.0) positive += kTwoPi;
  const auto bin = static_cast<std::uint32_t>(
      std::floor(positive / kTwoPi * angle_bins_)) % angle_bins_;
  return bin;
}

const Footprint& YawBinFootprintTemplates::at(std::uint32_t yaw_bin) const {
  if (yaw_bin >= angle_bins_) throw std::out_of_range("yaw bin is out of range");
  return templates_[yaw_bin];
}

}  // namespace fastsim::se2
