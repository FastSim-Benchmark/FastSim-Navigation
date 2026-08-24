#pragma once

#include <memory>
#include <vector>

#include "fastsim/se2/pose2d.hpp"

namespace fastsim::se2 {

struct KinematicSample {
  Pose2D pose;
  int direction{1};
};

class KinematicStateSpace {
 public:
  KinematicStateSpace(double minimum_turning_radius, bool allow_reverse);
  ~KinematicStateSpace();
  KinematicStateSpace(KinematicStateSpace&&) noexcept;
  KinematicStateSpace& operator=(KinematicStateSpace&&) noexcept;
  KinematicStateSpace(const KinematicStateSpace&) = delete;
  KinematicStateSpace& operator=(const KinematicStateSpace&) = delete;

  double distance(const Pose2D& from, const Pose2D& to) const;
  std::vector<Pose2D> interpolate(const Pose2D& from, const Pose2D& to,
                                  double maximum_spacing) const;
  std::vector<KinematicSample> interpolateWithDirections(
      const Pose2D& from, const Pose2D& to, double maximum_spacing) const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fastsim::se2
