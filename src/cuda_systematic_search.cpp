#include "cuda_systematic_search.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "fastsim/se2/obstacle_heuristic.hpp"
#include "cuda_trajectory.hpp"
#include "yaw_bounds.hpp"

namespace fastsim::se2::cuda_detail {
namespace {
using Clock=std::chrono::steady_clock;
constexpr double kPi=3.14159265358979323846;
constexpr auto absent=std::numeric_limits<std::uint32_t>::max();
struct SearchKey {
  std::uint64_t cell;
  std::int64_t winding;
  bool operator==(const SearchKey& other) const { return cell==other.cell && winding==other.winding; }
  bool operator!=(const SearchKey& other) const { return !(*this==other); }
};
struct KeyHash {
  std::size_t operator()(SearchKey key) const {
    return std::hash<std::uint64_t>{}(key.cell) ^ (std::hash<std::int64_t>{}(key.winding)*0x9e3779b97f4a7c15ULL);
  }
};
constexpr SearchKey no_key{std::numeric_limits<std::uint64_t>::max(),0};
constexpr int stride=3;

double distance(Pose2D a,Pose2D b) { return std::hypot(a.x-b.x,a.y-b.y); }
int direction(const Segment& s) { return s.rotation!=0.0?0:(s.length<0.0?-1:1); }
int steering(const Segment& s) {
  const double value=s.rotation!=0.0?s.rotation:s.curvature;
  return value==0.0?0:(value<0.0?-1:1);
}

bool containsOrigin(const PolygonFootprint& polygon) {
  bool inside=false;
  auto b=polygon.points.back();
  for(const auto a:polygon.points) {
    const double cross=a.x*b.y-a.y*b.x;
    if(std::abs(cross)<=1e-12 && std::min(a.x,b.x)<=0.0 && std::max(a.x,b.x)>=0.0 &&
       std::min(a.y,b.y)<=0.0 && std::max(a.y,b.y)>=0.0) return true;
    if((a.y>0.0)!=(b.y>0.0) && 0.0<(b.x-a.x)*(-a.y)/(b.y-a.y)+a.x) inside=!inside;
    b=a;
  }
  return inside;
}
bool containsOrigin(const Footprint& footprint) {
  if(std::holds_alternative<CircleFootprint>(footprint)) return true;
  if(const auto* polygon=std::get_if<PolygonFootprint>(&footprint)) return containsOrigin(*polygon);
  for(const auto& part:std::get<MultiPolygonFootprint>(footprint).polygons)
    if(containsOrigin(part)) return true;
  return false;
}

// A long or offset body can fit much closer to a wall than its bounding
// radius suggests. Use an origin-centred disk contained in an actual part;
// this is a conservative scale preference, never a collision substitute.
double innerRadius(const PolygonFootprint& polygon) {
  if(!containsOrigin(polygon)) return 0.0;
  double radius=std::numeric_limits<double>::infinity();
  auto a=polygon.points.back();
  for(const auto b:polygon.points) {
    const double dx=b.x-a.x,dy=b.y-a.y,length=dx*dx+dy*dy;
    const double t=length>0.0?std::clamp(-(a.x*dx+a.y*dy)/length,0.0,1.0):0.0;
    radius=std::min(radius,std::hypot(a.x+t*dx,a.y+t*dy));
    a=b;
  }
  return radius;
}
double innerRadius(const Footprint& footprint) {
  if(const auto* circle=std::get_if<CircleFootprint>(&footprint)) return circle->radius;
  if(const auto* polygon=std::get_if<PolygonFootprint>(&footprint)) return innerRadius(*polygon);
  double radius=0.0;
  for(const auto& part:std::get<MultiPolygonFootprint>(footprint).polygons)
    radius=std::max(radius,innerRadius(part));
  return radius;
}

struct Node {
  Pose2D pose;
  double cost{0.0};
  double rotation{0.0};
  double yaw_delta{0.0};
  SearchKey key{no_key};
  std::uint32_t parent{absent};
  std::uint32_t samples{1};
  Segment incoming{};
  bool expanded{false};
};
struct Pending { std::uint32_t parent{absent}; SearchKey key{no_key}; bool goal{false}; double yaw_delta{0.0}; };
}  // namespace

class SystematicSearch::Impl {
 public:
  explicit Impl(const Costmap& source): map(source) {}
  const Costmap& map;
  std::unique_ptr<ObstacleHeuristic> heuristic;
  std::vector<GridIndex> goals;
  bool unknown{false};
  double penalty{0.0};
  double clearance{0.0};
};
SystematicSearch::SystematicSearch(const Costmap& map): impl_(std::make_unique<Impl>(map)) {}
SystematicSearch::~SystematicSearch()=default;

SearchOutcome SystematicSearch::run(DeviceBatch& device,const PlanRequest& request,
    const CudaSeedConfig& config,double radius,double step,CudaSeedResult& result,
    const std::function<bool()>& stopped,
    const std::function<bool(std::vector<Pose2D>,double,std::vector<PathSegment>)>& accept,bool lattice) {
  const auto started=Clock::now();
  result.cuda.systematic_search_used=true;
  auto finish=[&](PlannerStatus status,const char* message) {
    result.cuda.systematic_search_time_ms+=std::chrono::duration<double,std::milli>(Clock::now()-started).count();
    return SearchOutcome{status,message};
  };
  auto interrupted=[&] { return finish(PlannerStatus::TIMEOUT,"systematic CUDA search interrupted"); };
  if(stopped()) return interrupted();
  const auto& map=impl_->map;
  const auto targets=request.goals.empty()?std::vector<Pose2D>{request.goal}:request.goals;
  std::vector<GridIndex> cells;
  for(const auto target:targets) {
    GridIndex cell;
    map.worldToMap(target.x,target.y,cell); cells.push_back(cell);
  }
  const double clearance=config.enable_guided_sampling?std::min(radius*0.6,innerRadius(request.footprint)):0.0;
  const bool hit=config.cache_search_heuristic && impl_->heuristic &&
      impl_->goals.size()==cells.size() && std::equal(cells.begin(),cells.end(),impl_->goals.begin(),
        [](GridIndex a,GridIndex b){return a.x==b.x && a.y==b.y;}) &&
      impl_->unknown==config.allow_unknown && impl_->penalty==config.cost_penalty &&
      impl_->clearance==clearance;
  result.cuda.search_heuristic_cache_hit=hit;
  const auto heuristic_started=Clock::now();
  if(!hit) {
    auto field=std::make_unique<ObstacleHeuristic>(map,cells,config.allow_unknown,config.cost_penalty,stopped,clearance);
    if(!field->complete()) {
      result.diagnostics.obstacle_heuristic_time_ms+=std::chrono::duration<double,std::milli>(Clock::now()-heuristic_started).count();
      return interrupted();
    }
    impl_->heuristic=std::move(field);
    impl_->goals=cells; impl_->unknown=config.allow_unknown; impl_->penalty=config.cost_penalty;
    impl_->clearance=clearance;
  }
  result.diagnostics.obstacle_heuristic_time_ms+=std::chrono::duration<double,std::milli>(Clock::now()-heuristic_started).count();
  result.diagnostics.obstacle_heuristic_cache_hit=hit;
  if(stopped()) return interrupted();
  GridIndex source;
  map.worldToMap(request.start.x,request.start.y,source);
  if(containsOrigin(request.footprint) && !std::isfinite(impl_->heuristic->distance(source.x,source.y)))
    return finish(PlannerStatus::NO_PATH,"robot reference point is disconnected in the costmap");

  const double xy=config.search_xy_resolution;
  const double width=std::ceil(map.width()*map.resolution()/xy);
  const double height=std::ceil(map.height()*map.resolution()/xy);
  if(!std::isfinite(width*height) || width<1.0 || height<1.0 ||
     width*height*config.search_angle_bins>=static_cast<double>(no_key.cell))
    return finish(PlannerStatus::INVALID_REQUEST,"systematic search discretization exceeds index capacity");
  const auto nx=static_cast<std::uint64_t>(width),ny=static_cast<std::uint64_t>(height);
  auto key=[&](Pose2D pose,double yaw_delta) {
    GridIndex cell;
    if(!map.worldToMap(pose.x,pose.y,cell)) return no_key;
    const auto x=std::min(nx-1,static_cast<std::uint64_t>(std::floor((pose.x-map.originX())/xy)));
    const auto y=std::min(ny-1,static_cast<std::uint64_t>(std::floor((pose.y-map.originY())/xy)));
    const double angle=(normalizeYaw(pose.yaw)+kPi)*config.search_angle_bins/(2*kPi);
    // Lattice headings lie on bin boundaries with floor quantization. Tiny
    // roundoff must not merge adjacent 45-degree lattice orientations.
    const auto yaw=static_cast<std::uint64_t>(lattice?std::round(angle):std::floor(angle))%config.search_angle_bins;
    // A bounded joint cannot merge states separated by a full physical turn.
    const auto winding=request.yaw_bounds?static_cast<std::int64_t>(
        std::floor((normalizeYaw(request.start.yaw)+yaw_delta+kPi)/(2*kPi))):0;
    return SearchKey{(y*nx+x)*config.search_angle_bins+yaw,winding};
  };
  auto heuristic=[&](Pose2D pose) {
    GridIndex cell;
    if(!map.worldToMap(pose.x,pose.y,cell)) return std::numeric_limits<double>::infinity();
    const double field=impl_->heuristic->distance(cell.x,cell.y);
    // A point field only orders the frontier. Offset footprints need not contain
    // their reference point, so an infinite field must not prune those states.
    double geometric=std::numeric_limits<double>::infinity();
    double heading=std::numeric_limits<double>::infinity();
    for(const auto target:targets) {
      geometric=std::min(geometric,distance(pose,target));
      heading=std::min(heading,std::abs(normalizeYaw(pose.yaw-target.yaw)));
    }
    return (std::isfinite(field)?field:geometric)+0.05*heading;
  };
  std::vector<Node> nodes;
  // The configured ceiling must not force a large allocation on easy tasks.
  nodes.reserve(std::min(config.search_max_states,4096U));
  std::unordered_map<SearchKey,std::uint32_t,KeyHash> best;
  best.reserve(std::min(config.search_max_states,4096U));
  using Entry=std::pair<double,std::uint32_t>;
  std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> open;
  Node first; first.pose=request.start; first.key=key(first.pose,0.0);
  nodes.push_back(first); best.emplace(first.key,0); open.emplace(2.5*heuristic(first.pose),0);
  result.cuda.search_discovered_states=1;

  CudaSeedConfig edge_config=config;
  edge_config.max_samples_per_seed=std::min<std::uint32_t>(256,config.max_samples_per_seed);
  trajectory::SeedBuilder builder(edge_config,radius,step);
  const std::uint32_t edges_per_parent=(config.allow_reverse?8:4)+
      (config.allow_in_place_rotation?2:0)+static_cast<std::uint32_t>(targets.size())*
      (config.allow_reverse?2:1)*(config.allow_in_place_rotation?2:1);
  const auto batch_size=std::max(config.search_batch_size,edges_per_parent);
  std::vector<Seed> seeds(batch_size);
  std::vector<Segment> segments(batch_size*stride);
  std::vector<Pending> pending(batch_size);
  const auto upload=Clock::now();
  device.prepare(request.footprint,static_cast<int>(batch_size),static_cast<int>(edge_config.max_samples_per_seed),
                 config.allow_unknown,config.use_cuda_graph,step,stride);
  result.cuda.upload_time_ms+=std::chrono::duration<double,std::milli>(Clock::now()-upload).count();
  const double length=std::max(map.resolution(),xy*2.0);
  const double arc_length=std::min(length,config.minimum_turning_radius*kPi/4.0);
  const double rotation_step=2*kPi/config.search_angle_bins;
  const double connector_range=std::max(0.5,2*std::min(config.minimum_turning_radius,1.0));
  bool work_limited=false,state_limited=false;
  while(!open.empty()) {
    if(stopped()) return interrupted();
    std::fill(seeds.begin(),seeds.end(),Seed{});
    std::uint32_t count=0,parents=0;
    std::uint64_t submitted=0;
    while(!open.empty() && parents<std::max(1U,batch_size/edges_per_parent)) {
      if(stopped()) return interrupted();
      const auto index=open.top().second; open.pop();
      if(nodes[index].expanded || best.at(nodes[index].key)!=index) continue;
      nodes[index].expanded=true;
      const Node parent=nodes[index];
      ++parents; ++result.cuda.search_expanded_states;
      auto stage=[&](bool built,bool goal) {
        auto& seed=seeds[count];
        if(!built) { seed={}; ++result.cuda.oversized_seeds; return; }
        double child_delta=parent.yaw_delta;
        for(int i=0;i<seed.segment_count;++i) {
          const auto& segment=segments[count*stride+i];
          child_delta+=segment.rotation!=0.0?segment.rotation:segment.length*segment.curvature;
          if(request.yaw_bounds && !withinYawBounds(request,request.start.yaw+child_delta)) {
            seed={}; return;
          }
        }
        const auto child_key=key(seed.goal,child_delta);
        if(!goal && (child_key==no_key || child_key==parent.key)) { seed={}; return; }
        const auto samples=static_cast<std::uint64_t>(seed.sample_count);
        result.diagnostics.generated_nodes+=samples;
        if(samples>config.max_evaluated_samples-result.diagnostics.expanded_nodes-submitted) {
          seed={}; work_limited=true; return;
        }
        // Reject before GPU submission only when this bin already has no-higher
        // cost. Full footprint collision always remains a GPU admission step.
        double cost=seed.score;
        if(parent.parent!=absent && seed.segment_count) {
          if(direction(parent.incoming)!=direction(segments[count*stride])) cost+=config.direction_switch_penalty;
          if(steering(parent.incoming)!=steering(segments[count*stride])) cost+=config.steering_change_penalty;
        }
        seed.score=cost;
        const auto found=best.find(child_key);
        if(!goal && found!=best.end() && nodes[found->second].cost<=parent.cost+cost) { seed={}; return; }
        pending[count]={index,child_key,goal,child_delta}; submitted+=samples; ++count;
      };
      for(int reverse=0;reverse<=(config.allow_reverse?1:0);++reverse) {
        const double sign=reverse?-1.0:1.0;
        const double straight_length=lattice?length/std::max(std::abs(std::cos(parent.pose.yaw)),
            std::abs(std::sin(parent.pose.yaw))):length;
        for(double curvature:{0.0,1.0/config.minimum_turning_radius,-1.0/config.minimum_turning_radius}) {
          if(lattice && curvature!=0.0) continue;
          const double travel=curvature==0.0?straight_length:arc_length;
          stage(builder.primitive(parent.pose,sign*travel,curvature,0.0,seeds[count],segments.data()+count*stride),false);
        }
        stage(builder.primitive(parent.pose,sign*straight_length*0.5,0.0,0.0,seeds[count],segments.data()+count*stride),false);
      }
      if(config.allow_in_place_rotation) for(double angle:{rotation_step,-rotation_step})
        stage(builder.primitive(parent.pose,0.0,0.0,angle,seeds[count],segments.data()+count*stride),false);
      for(const auto target:targets) if(distance(parent.pose,target)<=connector_range) {
        for(int reverse=0;reverse<=(config.allow_reverse?1:0);++reverse)
          for(int rotate=0;rotate<=(config.allow_in_place_rotation?1:0);++rotate)
            stage(builder.build({parent.pose,target},rotate,reverse,seeds[count],segments.data()+count*stride),true);
      }
    }
    if(!count) continue;
    const auto checks=device.evaluate(seeds,segments);
    result.diagnostics.expanded_nodes+=submitted; result.diagnostics.collision_checks+=submitted;
    result.cuda.gpu_time_ms+=device.kernelMilliseconds();
    result.cuda.search_gpu_time_ms+=device.kernelMilliseconds();
    ++result.cuda.batches; ++result.cuda.search_batches;
    if(device.graphReplayed()) ++result.cuda.graph_replays;
    if(stopped()) return interrupted();
    // Goal candidates are already checked by this batch. Validate and return
    // before storing unrelated children or expanding any further frontier.
    std::vector<std::pair<double,std::uint32_t>> goals;
    for(std::uint32_t i=0;i<count;++i) {
      if(checks[i].collision || !pending[i].goal) continue;
      const auto parent=pending[i].parent;
      const double cost=nodes[parent].cost+seeds[i].score+
          config.cost_penalty*seeds[i].length*checks[i].max_cost/252.0;
      goals.emplace_back(cost,i);
    }
    if(targets.size()==1) std::sort(goals.begin(),goals.end());
    for(const auto& candidate:goals) {
      if(stopped()) return interrupted();
      const auto i=candidate.second,parent=pending[i].parent;
      if(nodes[parent].samples+seeds[i].sample_count-1>config.max_samples_per_seed) {
        ++result.cuda.oversized_seeds; continue;
      }
      std::vector<std::uint32_t> chain;
      for(auto cursor=parent;nodes[cursor].parent!=absent;cursor=nodes[cursor].parent) chain.push_back(cursor);
      std::reverse(chain.begin(),chain.end());
      std::vector<Pose2D> path{request.start};
      std::vector<PathSegment> curves;
      path.reserve(nodes[parent].samples+seeds[i].sample_count-1);
      for(const auto index:chain) {
        const auto& node=nodes[index];
        Seed edge; edge.start=nodes[node.parent].pose; edge.goal=node.pose;
        edge.segment_count=1; edge.sample_count=node.incoming.end_sample+1;
        trajectory::appendPath(edge,&node.incoming,path);
        trajectory::appendSegments(edge,&node.incoming,curves);
      }
      trajectory::appendPath(seeds[i],segments.data()+i*stride,path);
      trajectory::appendSegments(seeds[i],segments.data()+i*stride,curves);
      if(lattice) {
        // Preserve the admitted polyline and interval count while exposing its
        // actual corners to the bounded analytic shortcut pass. Otherwise a
        // long line made of short edges exceeds the 96-segment builder limit.
        std::size_t written=0;
        for(const auto part:curves) {
          if(written) {
            auto& previous=curves[written-1];
            const Pose2D end{previous.start.x+previous.length*std::cos(previous.start.yaw),
                             previous.start.y+previous.length*std::sin(previous.start.yaw),
                             previous.start.yaw};
            if(previous.rotation==0.0 && part.rotation==0.0 &&
               previous.curvature==0.0 && part.curvature==0.0 &&
               previous.length*part.length>0.0 && distance(end,part.start)<1e-10 &&
               std::abs(normalizeYaw(end.yaw-part.start.yaw))<1e-12) {
              previous.length+=part.length;
              previous.sample_count+=part.sample_count;
              continue;
            }
          }
          curves[written++]=part;
        }
        curves.resize(written);
      }
      if(accept(std::move(path),nodes[parent].rotation+seeds[i].rotation,std::move(curves)))
        return finish(PlannerStatus::SUCCESS,lattice?"validated path found by footprint lattice":
            "validated path found by systematic CUDA search");
    }
    for(std::uint32_t i=0;i<count;++i) {
      if(checks[i].collision || pending[i].goal) continue;
      const auto parent=pending[i].parent;
      const double cost=nodes[parent].cost+seeds[i].score+
          config.cost_penalty*seeds[i].length*checks[i].max_cost/252.0;
      const auto found=best.find(pending[i].key);
      if(found!=best.end() && nodes[found->second].cost<=cost) continue;
      if(nodes.size()>=config.search_max_states) { state_limited=true; continue; }
      Node child;
      child.pose=seeds[i].goal; child.cost=cost; child.key=pending[i].key;
      child.yaw_delta=pending[i].yaw_delta;
      child.parent=parent; child.incoming=segments[i*stride];
      child.rotation=nodes[parent].rotation+seeds[i].rotation;
      child.samples=nodes[parent].samples+seeds[i].sample_count-1;
      if(child.samples>config.max_samples_per_seed) { ++result.cuda.oversized_seeds; continue; }
      const auto index=static_cast<std::uint32_t>(nodes.size());
      if(nodes.size()==nodes.capacity())
        nodes.reserve(std::min<std::size_t>(config.search_max_states,nodes.capacity()*2));
      nodes.push_back(child); best[child.key]=index;
      open.emplace(cost+2.5*heuristic(child.pose),index);
    }
    result.cuda.search_discovered_states=static_cast<std::uint32_t>(nodes.size());
    if(result.diagnostics.expanded_nodes==config.max_evaluated_samples)
      return finish(PlannerStatus::MAX_NODES_EXCEEDED,"CUDA pose work budget exhausted during systematic search");
  }
  if(state_limited) return finish(PlannerStatus::MAX_NODES_EXCEEDED,"systematic search state capacity reached");
  if(work_limited) return finish(PlannerStatus::MAX_NODES_EXCEEDED,"CUDA pose work budget could not admit remaining edges");
  return finish(PlannerStatus::NO_PATH,"systematic SE(2) search exhausted at configured resolution; not a proof of continuous infeasibility");
}

}  // namespace fastsim::se2::cuda_detail
