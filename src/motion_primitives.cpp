#include "fastsim/se2/motion_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fastsim::se2 {

MotionPrimitiveTable::MotionPrimitiveTable(double resolution,
                                           const PlannerConfig& config)
    : turning_radius_(config.minimum_turning_radius),
      collision_step_(config.collision_check_step),
      allow_reverse_(config.allow_reverse),
      allow_in_place_rotation_(config.allow_in_place_rotation),
      rotation_angle_(6.28318530717958647692 / config.angle_bins) {
  if (!config.validate().empty()) {
    throw std::invalid_argument(config.validate().front());
  }
  constexpr double kTwoPi = 6.28318530717958647692;
  const double yaw_bin_arc = allow_in_place_rotation_
      ? resolution : turning_radius_ * kTwoPi / config.angle_bins;
  primitive_length_ = std::max(resolution, yaw_bin_arc);
}

std::vector<MotionPrimitive> MotionPrimitiveTable::generate(
    const Pose2D& start) const {
  std::vector<MotionPrimitive> result;
  result.reserve(allow_in_place_rotation_ ? (allow_reverse_ ? 4 : 3)
                                          : (allow_reverse_ ? 6 : 3));
  const std::vector<Steering> translation_steering = allow_in_place_rotation_
      ? std::vector<Steering>{Steering::STRAIGHT}
      : std::vector<Steering>{
            Steering::STRAIGHT, Steering::LEFT, Steering::RIGHT};
  for (Steering steering : translation_steering) {
    result.push_back(make(start, Direction::FORWARD, steering));
  }
  if (allow_reverse_) {
    for (Steering steering : translation_steering) {
      result.push_back(make(start, Direction::REVERSE, steering));
    }
  }
  if (allow_in_place_rotation_) {
    result.push_back(make(start, Direction::ROTATION, Steering::LEFT));
    result.push_back(make(start, Direction::ROTATION, Steering::RIGHT));
  }
  return result;
}

MotionPrimitive MotionPrimitiveTable::make(const Pose2D& start,
                                           Direction direction,
                                           Steering steering) const {
  MotionPrimitive primitive{direction, steering, primitive_length_, {}};
  if (direction == Direction::ROTATION) {
    const double sign = static_cast<double>(static_cast<std::int8_t>(steering));
    primitive.samples.push_back(
        {start.x, start.y, normalizeYaw(start.yaw + sign * rotation_angle_)});
    return primitive;
  }
  const double signed_length =
      primitive_length_ * static_cast<double>(static_cast<std::int8_t>(direction));
  const std::size_t steps = std::max<std::size_t>(
      1, static_cast<std::size_t>(std::ceil(primitive_length_ / collision_step_)));
  primitive.samples.reserve(steps);
  for (std::size_t index = 1; index <= steps; ++index) {
    const double distance = signed_length * static_cast<double>(index) / steps;
    if (steering == Steering::STRAIGHT) {
      primitive.samples.push_back(
          {start.x + distance * std::cos(start.yaw),
           start.y + distance * std::sin(start.yaw), start.yaw});
      continue;
    }
    const double curvature =
        static_cast<double>(static_cast<std::int8_t>(steering)) / turning_radius_;
    const double end_yaw = start.yaw + distance * curvature;
    primitive.samples.push_back(
        {start.x + (std::sin(end_yaw) - std::sin(start.yaw)) / curvature,
         start.y - (std::cos(end_yaw) - std::cos(start.yaw)) / curvature,
         normalizeYaw(end_yaw)});
  }
  return primitive;
}

}  // namespace fastsim::se2
