#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include <ompl/base/ScopedState.h>
#include <ompl/base/spaces/DubinsStateSpace.h>

#include "fastsim/se2/cuda_seed_planner.hpp"
#include "cuda_seed_device.hpp"

namespace fastsim::se2::cuda_detail {
namespace trajectory {
constexpr double kPi=3.14159265358979323846;
inline double distance(Pose2D a,Pose2D b) { return std::hypot(a.x-b.x,a.y-b.y); }

inline Pose2D sampleSegment(const Segment& segment,double t) {
  Pose2D pose=segment.start;
  const double length=t*segment.length;
  if(segment.rotation!=0.0) pose.yaw=normalizeYaw(pose.yaw+t*segment.rotation);
  else if(segment.curvature==0.0) {
    pose.x+=length*std::cos(pose.yaw); pose.y+=length*std::sin(pose.yaw);
  } else {
    const double end=pose.yaw+length*segment.curvature;
    pose.x+=(std::sin(end)-std::sin(pose.yaw))/segment.curvature;
    pose.y-=(std::cos(end)-std::cos(pose.yaw))/segment.curvature;
    pose.yaw=normalizeYaw(end);
  }
  return pose;
}

inline void appendSegments(const Seed& seed,const Segment* segments,
                           std::vector<PathSegment>& output) {
  int previous=0;
  for(int i=0;i<seed.segment_count;++i) {
    const auto& segment=segments[i];
    output.push_back({segment.start,segment.length,segment.curvature,segment.rotation,
                      static_cast<std::uint32_t>(segment.end_sample-previous)});
    previous=segment.end_sample;
  }
}

// Backtracking runs once for a winning route. GPU admission uses the same
// segment subdivision, with an independent CPU path check before SUCCESS.
inline void appendPath(const Seed& seed,const Segment* segments,std::vector<Pose2D>& path) {
  if(path.empty()) path.push_back(seed.start);
  int previous=0;
  for(int i=0;i<seed.segment_count;++i) {
    const auto& segment=segments[i];
    const int count=segment.end_sample-previous;
    for(int j=1;j<=count;++j) path.push_back(sampleSegment(segment,static_cast<double>(j)/count));
    previous=segment.end_sample;
  }
  path.back()=seed.goal;
}

class SeedBuilder {
 public:
  SeedBuilder(const CudaSeedConfig& config,double radius,double step)
      : config_(config),radius_(radius),step_(step),
        space_(std::make_shared<ompl::base::DubinsStateSpace>(config.minimum_turning_radius)),
        from_(space_),to_(space_) {}

  bool build(const std::vector<Pose2D>& points,bool rotation,bool reverse,
             Seed& seed,Segment* output) {
    seed={}; seed.start=points.front(); seed.goal=points.back(); seed.sample_count=1;
    if(points.size()>25) return false;
    for(std::size_t i=1;i<points.size();++i) {
      if(rotation) {
        const auto a=points[i-1],b=points[i];
        if(distance(a,b)>1e-12) {
          const double heading=normalizeYaw(std::atan2(b.y-a.y,b.x-a.x)+(reverse?kPi:0.0));
          if(!append(seed,output,{a,0.0,0.0,normalizeYaw(heading-a.yaw),0})) return false;
          if(!append(seed,output,{{a.x,a.y,heading},distance(a,b)*(reverse?-1.0:1.0),0.0,0.0,0})) return false;
          if(!append(seed,output,{{b.x,b.y,heading},0.0,0.0,normalizeYaw(b.yaw-heading),0})) return false;
        } else if(!append(seed,output,{a,0.0,0.0,normalizeYaw(b.yaw-a.yaw),0})) return false;
      } else {
        const auto a=points[i-1],b=points[i];
        if(distance(a,b)<1e-12&&std::abs(normalizeYaw(a.yaw-b.yaw))<1e-12) continue;
        from_->setXY(a.x,a.y); from_->setYaw(normalizeYaw(a.yaw+(reverse?kPi:0.0)));
        to_->setXY(b.x,b.y); to_->setYaw(normalizeYaw(b.yaw+(reverse?kPi:0.0)));
        const auto path=space_->dubins(from_.get(),to_.get());
        Pose2D current=a;
        for(int part=0;part<3;++part) {
          const auto type=(*path.type_)[part];
          const double turn=type==ompl::base::DubinsStateSpace::DUBINS_LEFT?1.0:
              (type==ompl::base::DubinsStateSpace::DUBINS_RIGHT?-1.0:0.0);
          const double direction=reverse?-1.0:1.0;
          const double length=path.length_[part]*config_.minimum_turning_radius*direction;
          const double curvature=turn*direction/config_.minimum_turning_radius;
          if(!append(seed,output,{current,length,curvature,0.0,0})) return false;
          if(curvature==0.0) {
            current.x+=length*std::cos(current.yaw); current.y+=length*std::sin(current.yaw);
          } else {
            const double end=current.yaw+length*curvature;
            current.x+=(std::sin(end)-std::sin(current.yaw))/curvature;
            current.y-=(std::cos(end)-std::cos(current.yaw))/curvature;
            current.yaw=normalizeYaw(end);
          }
        }
      }
    }
    return true;
  }
  bool primitive(Pose2D start,double length,double curvature,double rotation,
                 Seed& seed,Segment* output) const {
    seed={}; seed.start=start; seed.sample_count=1;
    const Segment segment{start,length,curvature,rotation,0};
    seed.goal=sampleSegment(segment,1.0);
    return append(seed,output,segment);
  }
  bool fromSegments(const std::vector<PathSegment>& parts,Pose2D goal,
                    Seed& seed,Segment* output) const {
    if(parts.empty()) return false;
    seed={}; seed.start=parts.front().start; seed.goal=goal; seed.sample_count=1;
    for(const auto& part:parts) {
      if(!part.control_points.empty() ||
         !append(seed,output,{part.start,part.length,part.curvature,part.rotation,0})) return false;
    }
    return true;
  }
 private:
  bool append(Seed& seed,Segment* output,Segment segment) const {
    const double angle=segment.rotation!=0.0?std::abs(segment.rotation):std::abs(segment.length*segment.curvature);
    const double travel=std::abs(segment.length);
    if(travel<1e-12&&angle<1e-12) return true;
    // Account for translation AND the most distant footprint point's rotation.
    const double required=std::ceil(std::max((travel+radius_*angle)/step_,angle/(kPi/36.0)));
    if(!std::isfinite(required) || required>config_.max_samples_per_seed-seed.sample_count ||
       seed.segment_count>=cuda_detail::kMaxSegments) return false;
    const int samples=std::max(1,static_cast<int>(required));
    seed.sample_count+=samples;
    segment.end_sample=seed.sample_count-1;
    const auto direction=[](const Segment& part) {
      return part.rotation!=0.0?0:(part.length<0.0?-1:1);
    };
    const auto steering=[](const Segment& part) {
      const double value=part.rotation!=0.0?part.rotation:part.curvature;
      return value==0.0?0:(value<0.0?-1:1);
    };
    if(seed.segment_count) {
      const auto& previous=output[seed.segment_count-1];
      if(direction(previous)!=direction(segment)) seed.score+=config_.direction_switch_penalty;
      if(steering(previous)!=steering(segment)) seed.score+=config_.steering_change_penalty;
    }
    output[seed.segment_count++]=segment;
    seed.length+=travel; seed.rotation+=std::abs(segment.rotation);
    seed.score+=travel+std::abs(segment.rotation)*config_.in_place_rotation_penalty;
    if(segment.length<0.0) seed.score+=travel*config_.reverse_penalty;
    if(segment.curvature!=0.0) seed.score+=travel*config_.non_straight_penalty;
    return true;
  }
  const CudaSeedConfig& config_;
  double radius_,step_;
  std::shared_ptr<ompl::base::DubinsStateSpace> space_;
  ompl::base::ScopedState<ompl::base::SE2StateSpace> from_,to_;
};

}  // namespace trajectory
}  // namespace fastsim::se2::cuda_detail
