#include "fastsim/se2/kinematic_heuristic.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <ompl/base/StateSpace.h>
#include <ompl/base/spaces/DubinsStateSpace.h>
#include <ompl/base/spaces/ReedsSheppStateSpace.h>

namespace fastsim::se2 {
namespace ob = ompl::base;

class KinematicStateSpace::Impl {
 public:
  Impl(double radius, bool reverse) {
    if (!std::isfinite(radius) || radius <= 0.0)
      throw std::invalid_argument("minimum turning radius must be positive");
    if (reverse) space = std::make_shared<ob::ReedsSheppStateSpace>(radius);
    else space = std::make_shared<ob::DubinsStateSpace>(radius, false);
    radius_ = radius;
  }
  ob::State* state(const Pose2D& pose) const {
    ob::State* raw=space->allocState();
    auto* se2=raw->as<ob::SE2StateSpace::StateType>();
    se2->setXY(pose.x,pose.y); se2->setYaw(pose.yaw); return raw;
  }
  ob::StateSpacePtr space;
  double radius_{1.0};
};

KinematicStateSpace::KinematicStateSpace(double radius,bool reverse)
    : impl_(std::make_unique<Impl>(radius,reverse)) {}
KinematicStateSpace::~KinematicStateSpace()=default;
KinematicStateSpace::KinematicStateSpace(KinematicStateSpace&&) noexcept=default;
KinematicStateSpace& KinematicStateSpace::operator=(KinematicStateSpace&&) noexcept=default;

double KinematicStateSpace::distance(const Pose2D& from,const Pose2D& to) const {
  ob::State* a=impl_->state(from); ob::State* b=impl_->state(to);
  const double value=impl_->space->distance(a,b);
  impl_->space->freeState(a); impl_->space->freeState(b); return value;
}

std::vector<Pose2D> KinematicStateSpace::interpolate(
    const Pose2D& from,const Pose2D& to,double spacing) const {
  const auto directed=interpolateWithDirections(from,to,spacing);
  std::vector<Pose2D> result; result.reserve(directed.size());
  for(const auto& sample:directed) result.push_back(sample.pose);
  return result;
}

std::vector<KinematicSample> KinematicStateSpace::interpolateWithDirections(
    const Pose2D& from,const Pose2D& to,double spacing) const {
  if(!std::isfinite(spacing)||spacing<=0) throw std::invalid_argument("spacing must be positive");
  ob::State* a=impl_->state(from); ob::State* b=impl_->state(to); ob::State* sample=impl_->space->allocState();
  std::vector<std::pair<double,int>> sample_parameters;
  auto append_segment=[&](double cumulative,double segment_length,
                          double total_length,int direction) {
    if(segment_length<=1e-12||total_length<=1e-12) return;
    const auto count=std::max<std::size_t>(
        1,static_cast<std::size_t>(
              std::ceil(segment_length*impl_->radius_/spacing)));
    for(std::size_t index=1;index<=count;++index) {
      const double within=segment_length*static_cast<double>(index)/count;
      sample_parameters.emplace_back(
          std::min(1.0,(cumulative+within)/total_length),direction);
    }
  };
  const auto* reeds=dynamic_cast<const ob::ReedsSheppStateSpace*>(impl_->space.get());
  const auto* dubins=dynamic_cast<const ob::DubinsStateSpace*>(impl_->space.get());
  if(reeds) {
    const auto path=reeds->reedsShepp(a,b);
    double cumulative=0.0;
    for(int segment=0;segment<5;++segment) {
      const double segment_length=std::abs(path.length_[segment]);
      append_segment(cumulative,segment_length,path.totalLength_,
                     path.length_[segment]<0.0?-1:1);
      cumulative+=segment_length;
    }
  } else if(dubins) {
    const auto path=dubins->dubins(a,b);
    double cumulative=0.0;
    for(int segment=0;segment<3;++segment) {
      append_segment(cumulative,path.length_[segment],path.length(),
                     path.reverse_?-1:1);
      cumulative+=path.length_[segment];
    }
  }
  if(sample_parameters.empty()) sample_parameters.emplace_back(1.0,1);
  std::vector<KinematicSample> result; result.reserve(sample_parameters.size());
  for(const auto& [fraction,direction]:sample_parameters) {
    impl_->space->interpolate(a,b,fraction,sample);
    const auto* se2=sample->as<ob::SE2StateSpace::StateType>();
    result.push_back({{se2->getX(),se2->getY(),normalizeYaw(se2->getYaw())},direction});
  }
  impl_->space->freeState(sample); impl_->space->freeState(a); impl_->space->freeState(b);
  return result;
}

}  // namespace fastsim::se2
