#pragma once

#include <memory>
#include <string>
#include <vector>

#include "fastsim/se2/costmap.hpp"
#include "fastsim/se2/footprint.hpp"

namespace fastsim::se2::cuda_detail {

constexpr int kMaxSegments = 96;

struct Segment {
  Pose2D start;
  double length{0.0};
  double curvature{0.0};
  double rotation{0.0};
  int end_sample{0};
};

struct Seed {
  Pose2D start;
  Pose2D goal;
  int segment_count{0};
  int sample_count{0};
  double length{0.0};
  double rotation{0.0};
  double score{0.0};
};

// max_cost is a scoring summary only for non-colliding candidates.
struct Check {
  unsigned int collision{0};
  unsigned int max_cost{0};
};

// Private seam also exercised by GPU/CPU collision parity tests.
class DeviceBatch {
 public:
  DeviceBatch(const Costmap& map, int device);
  ~DeviceBatch();
  void updateCostmap(const Costmap& previous, const Costmap& next);
  DeviceBatch(const DeviceBatch&) = delete;
  DeviceBatch& operator=(const DeviceBatch&) = delete;
  void prepare(const Footprint& footprint, int seeds, int samples,
               bool allow_unknown, bool graph, double sweep_margin = 0.0,
               int segments_per_seed = kMaxSegments);
  std::vector<Check> evaluate(const std::vector<Seed>& seeds,
                              const std::vector<Segment>& segments);
  std::vector<Pose2D> path(int seed, int count) const;
  std::string name() const;
  int device() const noexcept;
  double kernelMilliseconds() const noexcept;
  bool graphReplayed() const noexcept;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fastsim::se2::cuda_detail
