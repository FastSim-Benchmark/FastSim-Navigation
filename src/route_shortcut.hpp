#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

#include "cuda_trajectory.hpp"
#include "continuous_path.hpp"
#include "fastsim/se2/collision_checker.hpp"
#include "yaw_bounds.hpp"

namespace fastsim::se2::cuda_detail {

// Reconnect analytic segment boundaries without changing either endpoint pose.
// All candidates retain their original prefix/suffix and pass full-footprint
// GPU admission plus CPU validation. No interpolation or yaw certificate is lost.
inline bool shortcutRoute(DeviceBatch& device,const PlanRequest& request,
    const CudaSeedConfig& config,double radius,double step,
    const CollisionChecker& checker,std::vector<PathSegment>& curves,
    std::vector<Pose2D>& path,const std::function<bool()>& stopped,
    PlannerDiagnostics& diagnostics) {
  if(curves.size()<4 || stopped()) return false;
  constexpr std::size_t capacity=128;
  // Allow connections from the interior of long straights and arcs. Restricting
  // endpoints to old corners cannot shorten an unnecessarily wide detour.
  std::vector<PathSegment> source;
  for(const auto& curve:curves) {
    if(!curve.control_points.empty()) return false;
    const auto pieces=static_cast<std::size_t>(std::max(1.0,std::ceil(std::abs(curve.length))));
    for(std::size_t i=0;i<pieces;++i) {
      auto part=curve;
      part.start=samplePathSegment(curve,static_cast<double>(i)/pieces);
      part.length/=pieces; part.rotation/=pieces;
      source.push_back(part);
    }
  }
  trajectory::SeedBuilder builder(config,radius,step);
  std::vector<Seed> seeds(capacity);
  std::vector<Segment> segments(capacity*kMaxSegments);
  Seed original;
  std::vector<Segment> original_segments(kMaxSegments);
  if(!builder.fromSegments(curves,path.back(),original,original_segments.data())) return false;
  std::size_t count=0;
  for(std::size_t span=source.size();span>=2 && count<capacity;) {
    const std::size_t stride=std::max<std::size_t>(1,span/4);
    for(std::size_t begin=0;begin+span<=source.size() && count<capacity;begin+=stride) {
      if(stopped()) return false;
      const auto end=begin+span;
      const auto from=source[begin].start,to=end<source.size()?source[end].start:path.back();
      for(bool reverse:{false,true}) {
        if(reverse&&!config.allow_reverse) continue;
        Seed connection;
        std::vector<Segment> local(kMaxSegments);
        if(!builder.build({from,to},false,reverse,connection,local.data())) continue;
        std::vector<PathSegment> candidate(source.begin(),source.begin()+begin);
        trajectory::appendSegments(connection,local.data(),candidate);
        candidate.insert(candidate.end(),source.begin()+end,source.end());
        auto& seed=seeds[count];
        if(!builder.fromSegments(candidate,path.back(),seed,segments.data()+count*kMaxSegments) ||
           seed.length>=original.length-0.02 || seed.score>=original.score-0.01) { seed={}; continue; }
        double end_yaw;
        if(request.yaw_bounds && !boundedYawSegments(request,request.start.yaw,
            segments.data()+count*kMaxSegments,seed.segment_count,end_yaw)) { seed={}; continue; }
        ++count;
        if(count==capacity) break;
      }
    }
    if(span==2) break;
    span=std::max<std::size_t>(2,span*2/3);
  }
  if(!count || stopped()) return false;
  device.prepare(request.footprint,capacity,config.max_samples_per_seed,
                 config.allow_unknown,config.use_cuda_graph,step);
  if(stopped()) return false;
  std::uint64_t submitted=0;
  for(auto& seed:seeds) {
    const auto samples=static_cast<std::uint64_t>(seed.sample_count);
    diagnostics.generated_nodes+=samples;
    const auto used=diagnostics.expanded_nodes+submitted;
    if(used>=config.max_evaluated_samples || samples>config.max_evaluated_samples-used) seed={};
    else submitted+=samples;
  }
  if(!submitted) return false;
  const auto checks=device.evaluate(seeds,segments);
  diagnostics.expanded_nodes+=submitted;
  diagnostics.collision_checks+=submitted;
  diagnostics.shortcut_gpu_time_ms+=device.kernelMilliseconds();
  diagnostics.shortcut_candidates+=static_cast<std::uint32_t>(count);
  std::vector<std::pair<double,std::size_t>> ranked;
  for(std::size_t i=0;i<count;++i)
    if(seeds[i].sample_count && !checks[i].collision && seeds[i].score+config.cost_penalty*seeds[i].length*checks[i].max_cost/252.0<original.score)
      ranked.emplace_back(seeds[i].score,i);
  std::sort(ranked.begin(),ranked.end());
  for(const auto& entry:ranked) {
    if(stopped()) return false;
    const auto i=entry.second;
    auto candidate_path=device.path(static_cast<int>(i),seeds[i].sample_count);
    if(checker.validatePathUntil(candidate_path,request.footprint,step,stopped).collision || stopped()) continue;
    std::vector<PathSegment> candidate;
    trajectory::appendSegments(seeds[i],segments.data()+i*kMaxSegments,candidate);
    curves=std::move(candidate); path=std::move(candidate_path);
    ++diagnostics.shortcut_accepts;
    return true;
  }
  return false;
}
}  // namespace fastsim::se2::cuda_detail
