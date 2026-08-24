#pragma once

#include <cstdint>
#include <vector>

#include "fastsim/se2/planner_config.hpp"
#include "fastsim/se2/pose2d.hpp"

namespace fastsim::se2 {

enum class Direction : std::int8_t { REVERSE = -1, ROTATION = 0, FORWARD = 1 };
enum class Steering : std::int8_t { RIGHT = -1, STRAIGHT = 0, LEFT = 1 };

struct MotionPrimitive {
  Direction direction{Direction::FORWARD};
  Steering steering{Steering::STRAIGHT};
  double length{0.0};
  std::vector<Pose2D> samples;
};

class MotionPrimitiveTable {
 public:
  MotionPrimitiveTable(double resolution, const PlannerConfig& config);
  std::vector<MotionPrimitive> generate(const Pose2D& start) const;
  double primitiveLength() const noexcept { return primitive_length_; }

 private:
  MotionPrimitive make(const Pose2D& start, Direction direction,
                       Steering steering) const;

  double turning_radius_;
  double primitive_length_;
  double collision_step_;
  bool allow_reverse_;
  bool allow_in_place_rotation_;
  double rotation_angle_;
};

}  // namespace fastsim::se2
