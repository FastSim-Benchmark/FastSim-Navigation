#pragma once

#include <cmath>
#include <stdexcept>

namespace fastsim::se2 {

inline double normalizeYaw(double yaw) {
  if (!std::isfinite(yaw)) {
    throw std::invalid_argument("yaw must be finite");
  }
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kTwoPi = 2.0 * kPi;
  double value = std::fmod(yaw + kPi, kTwoPi);
  if (value < 0.0) {
    value += kTwoPi;
  }
  value -= kPi;
  return value == 0.0 ? 0.0 : value;
}

struct Pose2D {
  double x{0.0};
  double y{0.0};
  double yaw{0.0};
};

struct Point2D {
  double x{0.0};
  double y{0.0};
};

}  // namespace fastsim::se2
