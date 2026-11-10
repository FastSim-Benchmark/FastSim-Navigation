#include "continuous_path.hpp"
#include "fastsim/se2/cuda_seed_planner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>


#include "cuda_seed_device.hpp"
#include "cuda_trajectory.hpp"
#include "route_shortcut.hpp"
#include "yaw_bounds.hpp"
#include "cuda_systematic_search.hpp"
#include "path_consistency.hpp"

namespace fastsim::se2 {
namespace {
using Clock=std::chrono::steady_clock;
using cuda_detail::Seed;
using cuda_detail::Segment;
using cuda_detail::trajectory::SeedBuilder;
constexpr double kPi=3.14159265358979323846;

double milliseconds(Clock::time_point start) {
  return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
bool finite(Pose2D p) { return std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.yaw); }
double distance(Pose2D a,Pose2D b) { return std::hypot(a.x-b.x,a.y-b.y); }

bool footprintFits(const Footprint& footprint) {
  if(std::holds_alternative<CircleFootprint>(footprint)) return true;
  if(const auto* polygon=std::get_if<PolygonFootprint>(&footprint)) return polygon->points.size()<=100000;
  const auto& polygons=std::get<MultiPolygonFootprint>(footprint).polygons;
  if(polygons.size()>1024) return false;
  std::size_t vertices=0;
  for(const auto& polygon:polygons) {
    if(polygon.points.size()>100000-vertices) return false;
    vertices+=polygon.points.size();
  }
  return true;
}

double footprintRadius(const Footprint& footprint) {
  if(const auto* circle=std::get_if<CircleFootprint>(&footprint)) return circle->radius;
  double radius=0.0;
  auto add=[&](const PolygonFootprint& polygon) {
    for(const auto& p:polygon.points) radius=std::max(radius,std::hypot(p.x,p.y));
  };
  if(const auto* polygon=std::get_if<PolygonFootprint>(&footprint)) add(*polygon);
  else for(const auto& part:std::get<MultiPolygonFootprint>(footprint).polygons) add(part);
  return radius;
}

// Stable across standard libraries, unlike uniform_real_distribution.
class Random {
 public:
  explicit Random(std::uint64_t seed): state_(seed) {}
  double unit() {
    std::uint64_t z=(state_+=0x9e3779b97f4a7c15ULL);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    z^=z>>31;
    return static_cast<double>(z>>11)*0x1.0p-53;
  }
 private:
  std::uint64_t state_;
};

// A cheap point-robot route is only a seed proposal. It never admits a path.
// Clearance biases the guide away from walls; the GPU checks the full footprint.
std::vector<Pose2D> guidePath(const Costmap& map,Pose2D start,Pose2D goal,
                              bool unknown,const std::function<bool()>& stopped,double preferred_clearance=0.0) {
  const auto width=map.width(),height=map.height(),count=map.cells().size();
  auto blocked=[&](std::size_t i) { const auto c=map.cells()[i]; return c==254||(c==255&&!unknown); };
  std::vector<float> clearance(count,static_cast<float>(width+height));
  for(std::size_t y=0;y<height;++y) {
    if(stopped()) return {};
    for(std::size_t x=0;x<width;++x) {
      const auto i=y*width+x;
      if(blocked(i)) clearance[i]=0.0F;
      else {
        if(x) clearance[i]=std::min(clearance[i],clearance[i-1]+1.0F);
        if(y) clearance[i]=std::min(clearance[i],clearance[i-width]+1.0F);
        if(x&&y) clearance[i]=std::min(clearance[i],clearance[i-width-1]+1.414214F);
      }
    }
  }
  for(std::size_t y=height;y-->0;) {
    if(stopped()) return {};
    for(std::size_t x=width;x-->0;) {
      const auto i=y*width+x;
      if(x+1<width) clearance[i]=std::min(clearance[i],clearance[i+1]+1.0F);
      if(y+1<height) clearance[i]=std::min(clearance[i],clearance[i+width]+1.0F);
      if(x+1<width&&y+1<height) clearance[i]=std::min(clearance[i],clearance[i+width+1]+1.414214F);
    }
  }
  GridIndex a,b;
  if(!map.worldToMap(start.x,start.y,a)||!map.worldToMap(goal.x,goal.y,b)) return {};
  const auto source=a.y*width+a.x,target=b.y*width+b.x;
  if(blocked(source)||blocked(target)) return {};
  const double shortcut_clearance=preferred_clearance>0.0 ?
      std::min({preferred_clearance/map.resolution(), static_cast<double>(clearance[source]),
                static_cast<double>(clearance[target])}) : 2.0;
  const auto absent=std::numeric_limits<std::size_t>::max();
  std::vector<double> costs(count,std::numeric_limits<double>::infinity());
  std::vector<std::size_t> parent(count,absent);
  using Entry=std::tuple<double,double,std::size_t>;
  std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> open;
  costs[source]=0.0; open.emplace(0.0,0.0,source);
  constexpr int offsets[8][2]={{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
  std::size_t expanded=0;
  while(!open.empty()) {
    if((expanded++%256)==0 && stopped()) return {};
    const auto [f,g,i]=open.top(); open.pop(); (void)f;
    if(g!=costs[i]) continue;
    if(i==target) break;
    const int x=static_cast<int>(i%width),y=static_cast<int>(i/width);
    for(const auto& offset:offsets) {
      const int nx=x+offset[0],ny=y+offset[1];
      if(nx<0||ny<0||nx>=static_cast<int>(width)||ny>=static_cast<int>(height)) continue;
      const auto next=static_cast<std::size_t>(ny)*width+nx;
      if(blocked(next)) continue;
      if(offset[0]&&offset[1] && (blocked(static_cast<std::size_t>(y)*width+nx)||
                                blocked(static_cast<std::size_t>(ny)*width+x))) continue;
      const double step=offset[0]&&offset[1]?std::sqrt(2.0):1.0;
      const double bias=preferred_clearance>0.0 ?
          2.0*std::pow(preferred_clearance/((0.5+clearance[next])*map.resolution()),2) :
          8.0/(1.0+clearance[next]);
      const double candidate=g+step*(1.0+bias);
      if(candidate>=costs[next]) continue;
      costs[next]=candidate; parent[next]=i;
      open.emplace(candidate+std::hypot(nx-static_cast<double>(b.x),ny-static_cast<double>(b.y)),candidate,next);
    }
  }
  if(!std::isfinite(costs[target])) return {};
  std::vector<Pose2D> raw;
  for(auto cursor=target;cursor!=source;cursor=parent[cursor]) {
    if(cursor==absent) return {};
    raw.push_back(map.mapToWorld(cursor%width,cursor/width));
  }
  raw.push_back(start); std::reverse(raw.begin(),raw.end()); raw.back()=goal;
  auto visible=[&](Pose2D from,Pose2D to) {
    const auto steps=std::max(1,static_cast<int>(std::ceil(distance(from,to)/(map.resolution()*0.5))));
    for(int i=0;i<=steps;++i) {
      if((i%256)==0 && stopped()) return false;
      const double t=static_cast<double>(i)/steps;
      GridIndex cell;
      if(!map.worldToMap(from.x+t*(to.x-from.x),from.y+t*(to.y-from.y),cell)) return false;
      const auto index=cell.y*width+cell.x;
      // Preserve some of the guide's clearance during shortcutting. This is a
      // proposal preference, not a footprint approximation for collision checks.
      if(blocked(index)||clearance[index]+1e-6<shortcut_clearance) return false;
    }
    return true;
  };
  // Retain entrance, throat and exit anchors in narrow passages. A single
  // shortcut corner inside a door gives a valid point route but forces the
  // full robot to turn inside the jamb. Anchors retain the local travel yaw.
  std::vector<std::size_t> anchors{0};
  if(preferred_clearance>0.0) {
    const double threshold=preferred_clearance/map.resolution()+1.0;
    auto narrow=[&](std::size_t i) {
      GridIndex cell;
      return map.worldToMap(raw[i].x,raw[i].y,cell) && clearance[cell.y*width+cell.x]<=threshold;
    };
    for(std::size_t i=1;i+1<raw.size();) {
      if(!narrow(i)) { ++i; continue; }
      const auto begin=i;
      while(i+1<raw.size() && narrow(i)) ++i;
      const auto end=i-1;
      for(auto index:{begin,(begin+end)/2,end})
        if(index>anchors.back()) anchors.push_back(index);
    }
  }
  if(anchors.back()!=raw.size()-1) anchors.push_back(raw.size()-1);
  std::vector<Pose2D> guide{start};
  for(std::size_t anchor=1;anchor<anchors.size();++anchor) {
    const auto limit=anchors[anchor];
    for(std::size_t i=anchors[anchor-1];i<limit;) {
      if(stopped()) return {};
      std::size_t next=i+1;
      for(std::size_t j=limit;j>i+1;--j)
        if(visible(raw[i],raw[j])) { next=j; break; }
      auto point=raw[next];
      if(next>0 && next+1<raw.size())
        point.yaw=std::atan2(raw[next+1].y-raw[next-1].y,raw[next+1].x-raw[next-1].x);
      guide.push_back(point); i=next;
    }
  }
  return guide;
}

// Conservative coarse occupancy is deliberately a proposal, never a no-path
// certificate. A collapsed doorway triggers successively finer grids. The
// independent deadline leaves the original-resolution SE(2) fallback its time.
std::vector<Pose2D> hierarchicalGuide(const Costmap& map,Pose2D from,Pose2D to,
    const CudaSeedConfig& config,double radius,const std::function<bool()>& stopped,
    PlannerDiagnostics& diagnostics) {
  const double ratio=std::min(config.guide_resolution/map.resolution(),
                             static_cast<double>(std::max(map.width(),map.height())));
  std::size_t scale=static_cast<std::size_t>(std::max(1.0,std::ceil(ratio)));
  while(!stopped()) {
    ++diagnostics.guide_attempts;
    std::vector<Pose2D> route;
    if(scale==1) {
      route=guidePath(map,from,to,config.allow_unknown,stopped,radius*0.85);
    } else {
      const auto width=(map.width()+scale-1)/scale,height=(map.height()+scale-1)/scale;
      std::vector<std::uint8_t> cells(width*height,0);
      for(std::size_t y=0;y<map.height();++y) {
        if(stopped()) { ++diagnostics.guide_timeouts; return {}; }
        for(std::size_t x=0;x<map.width();++x) {
          const auto cost=map.cells()[y*map.width()+x];
          if(cost==254 || (cost==255&&!config.allow_unknown)) cells[(y/scale)*width+x/scale]=254;
        }
      }
      Costmap coarse(width,height,map.resolution()*scale,map.originX(),map.originY(),std::move(cells));
      route=guidePath(coarse,from,to,config.allow_unknown,stopped,radius*0.85);
    }
    if(stopped()) { ++diagnostics.guide_timeouts; return {}; }
    if(!route.empty() && route.size()<=25) return route;
    ++diagnostics.guide_failures;
    if(scale==1) break;
    scale=std::max<std::size_t>(1,scale/2);
  }
  return {};
}


bool motionValid(const std::vector<Pose2D>& path,const CudaSeedConfig& config) {
  for(std::size_t i=1;i<path.size();++i) {
    const auto a=path[i-1],b=path[i];
    if(!finite(a)||!finite(b)) return false;
    const double chord=distance(a,b),angle=std::abs(normalizeYaw(b.yaw-a.yaw));
    if(chord<1e-10) { if(angle>1e-9&&!config.allow_in_place_rotation) return false; continue; }
    if(!config.allow_reverse && (b.x-a.x)*std::cos(a.yaw)+(b.y-a.y)*std::sin(a.yaw)<-1e-10) return false;
    if(angle>1e-10 && chord/(2.0*std::sin(angle*0.5))+1e-7<config.minimum_turning_radius) return false;
  }
  return true;
}
}  // namespace

std::vector<std::string> CudaSeedConfig::validate() const {
  std::vector<std::string> errors;
  for(const auto& [name,value]:std::vector<std::pair<const char*,double>>{
      {"minimum_turning_radius",minimum_turning_radius},{"collision_check_step",collision_check_step},
      {"path_output_spacing",path_output_spacing},{"max_planning_time_seconds",max_planning_time_seconds},
      {"search_xy_resolution",search_xy_resolution}})
    if(!std::isfinite(value)||value<=0.0) errors.emplace_back(std::string(name)+" must be finite and positive");
  for(const auto& [name,value]:std::vector<std::pair<const char*,double>>{
      {"in_place_rotation_penalty",in_place_rotation_penalty},{"reverse_penalty",reverse_penalty},
      {"cost_penalty",cost_penalty},{"non_straight_penalty",non_straight_penalty},
      {"direction_switch_penalty",direction_switch_penalty},{"steering_change_penalty",steering_change_penalty}})
    if(!std::isfinite(value)||value<0.0) errors.emplace_back(std::string(name)+" must be finite and non-negative");
  if(seeds_per_batch<4||seeds_per_batch>1024) errors.emplace_back("seeds_per_batch must be in [4, 1024]");
  if(max_batches<1||max_batches>64) errors.emplace_back("max_batches must be in [1, 64]");
  if(max_samples_per_seed<16||max_samples_per_seed>16384) errors.emplace_back("max_samples_per_seed must be in [16, 16384]");
  if(search_angle_bins<8||search_angle_bins>720) errors.emplace_back("search_angle_bins must be in [8, 720]");
  if(search_batch_size<32||search_batch_size>1024) errors.emplace_back("search_batch_size must be in [32, 1024]");
  if(search_max_states<16||search_max_states>1000000) errors.emplace_back("search_max_states must be in [16, 1000000]");
  if(!max_evaluated_samples) errors.emplace_back("max_evaluated_samples must be positive");
  if(max_planning_time_seconds>86400.0) errors.emplace_back("planning budget must not exceed one day");
  if (!std::isfinite(guide_resolution) || guide_resolution <= 0.0)
    errors.emplace_back("guide_resolution must be finite and positive");
  for (const auto value : {guide_time_budget_seconds, guide_corridor_width, quality_time_budget_seconds})
    if (!std::isfinite(value) || value < 0.0) errors.emplace_back("guidance budgets and width must be finite and non-negative");
  if (guide_time_budget_seconds>86400.0 || quality_time_budget_seconds>86400.0)
    errors.emplace_back("guidance budgets must not exceed one day");
  if (!std::isfinite(guided_seed_fraction) || !std::isfinite(global_seed_fraction) ||
      guided_seed_fraction < 0.0 || global_seed_fraction < 0.0 || guided_seed_fraction + global_seed_fraction > 1.0)
    errors.emplace_back("sampling fractions must be non-negative with sum at most one");
  return errors;
}

class CudaSeedPlanner::Impl {
 public:
  Impl(Costmap source,int device): map(std::move(source)),batch(map,device) {}
  Costmap map;
  bool poisoned{false};
  mutable cuda_detail::DeviceBatch batch;
  mutable std::timed_mutex mutex;
  mutable std::unique_ptr<cuda_detail::SystematicSearch> search;
  mutable std::unique_ptr<cuda_detail::DeviceBatch> shortcut;
};

CudaSeedPlanner::CudaSeedPlanner(Costmap map,int device): impl_(std::make_unique<Impl>(std::move(map),device)) {}
CudaSeedPlanner::~CudaSeedPlanner()=default;
std::string CudaSeedPlanner::deviceName() const { return impl_->batch.name(); }
int CudaSeedPlanner::deviceId() const noexcept { return impl_->batch.device(); }

void CudaSeedPlanner::updateCostmap(Costmap map) {
  std::lock_guard<std::timed_mutex> lock(impl_->mutex);
  const auto& old=impl_->map;
  if(old.width()==map.width() && old.height()==map.height() && old.resolution()==map.resolution()
      && old.originX()==map.originX() && old.originY()==map.originY() && old.cells()==map.cells()) return;
  if(map.width()>4096 || map.height()>4096 || map.cells().size()>4'194'304)
    throw std::invalid_argument("CUDA costmap exceeds supported bounds");
  if(impl_->poisoned) throw std::runtime_error("navigation workspace failed during a prior update");
  try { impl_->batch.updateCostmap(old,map); }
  catch(...) { impl_->poisoned=true; throw; }
  impl_->map=std::move(map);
  // A changed obstacle can invalidate route guides even with the same goal revision.
  impl_->search.reset();
  impl_->shortcut.reset();
}

CudaSeedResult CudaSeedPlanner::plan(const PlanRequest& request,const CudaSeedConfig& config,
                                    const CancellationToken* cancellation) const {
  const auto started=Clock::now();
  CudaSeedResult result;
  result.map_revision=request.map_revision; result.goal_revision=request.goal_revision;
  result.robot_revision=request.robot_revision; result.cuda.device_id=deviceId();
  auto finish=[&](PlannerStatus status,const std::string& message) {
    result.status=status; result.message=message; result.diagnostics.total_time_ms=milliseconds(started);
    if(status!=PlannerStatus::SUCCESS) {
      result.path.clear(); result.directions.clear(); result.segments.clear(); result.goal_index=-1;
    }
    result.diagnostics.search_time_ms=result.cuda.seed_generation_time_ms+result.cuda.gpu_time_ms+
        result.cuda.systematic_search_time_ms-result.cuda.search_gpu_time_ms;
    // GPU event timing includes trajectory rollout and footprint collision kernels.
    result.diagnostics.collision_check_time_ms=result.cuda.gpu_time_ms+result.cuda.validation_time_ms+result.diagnostics.shortcut_gpu_time_ms;
    return result;
  };
  const auto config_errors=config.validate();
  if(!config_errors.empty()) return finish(PlannerStatus::INVALID_REQUEST,config_errors.front());
  if(!footprintFits(request.footprint))
    return finish(PlannerStatus::INVALID_REQUEST,"CUDA footprint exceeds 1024 components or 100000 vertices");
  const auto footprint_errors=validateFootprint(request.footprint);
  if(!footprint_errors.empty()) return finish(PlannerStatus::INVALID_REQUEST,footprint_errors.front());
  if(request.goals.size()>256) return finish(PlannerStatus::INVALID_REQUEST,"goalset exceeds 256 candidates");
  const auto authored_goals=request.goals.empty()?std::vector<Pose2D>{request.goal}:request.goals;
  if(!finite(request.start) ||
     std::any_of(authored_goals.begin(),authored_goals.end(),[](Pose2D goal){return !finite(goal);}))
    return finish(PlannerStatus::INVALID_REQUEST,"start and 1..256 goals must be finite");
  if(request.yaw_bounds) {
    const auto bounds=*request.yaw_bounds;
    if(std::isnan(bounds[0]) || std::isnan(bounds[1]) || bounds[0]>bounds[1] ||
       !cuda_detail::withinYawBounds(request,request.start.yaw))
      return finish(PlannerStatus::INVALID_REQUEST,"invalid yaw bounds or start yaw outside bounds");
  }
  const double radius=footprintRadius(request.footprint);
  if(!std::isfinite(radius)) return finish(PlannerStatus::INVALID_REQUEST,"footprint radius must be finite");
  const auto deadline=started+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(config.max_planning_time_seconds));
  auto stopped=[&] { return (cancellation&&cancellation->cancelled())||Clock::now()>=deadline; };
  bool have_incumbent=false;
  auto terminal=[&] {
    return cancellation&&cancellation->cancelled()?finish(PlannerStatus::CANCELLED,"CUDA seed planning cancelled"):
        (have_incumbent?finish(PlannerStatus::SUCCESS,"validated path retained at refinement deadline"):
        finish(PlannerStatus::TIMEOUT,"CUDA seed planning timed out"));
  };
  if(stopped()) return terminal();
  std::unique_lock<std::timed_mutex> lock(impl_->mutex,std::defer_lock);
  if(!lock.try_lock_until(deadline)||stopped()) return terminal();
  if(impl_->poisoned) throw std::runtime_error("navigation workspace failed during a prior update");
  const auto& map=impl_->map;
  GridIndex cell;
  if(!map.worldToMap(request.start.x,request.start.y,cell)) return finish(PlannerStatus::START_OUT_OF_BOUNDS,"start is outside costmap");
  CollisionChecker checker(map,config.allow_unknown);
  if(checker.checkValidated(request.start,request.footprint).collision) return finish(PlannerStatus::START_IN_COLLISION,"start footprint is in collision");
  PlanRequest effective=request;
  effective.goals.clear();
  std::vector<std::int32_t> goal_indices;
  bool any_inside=false;
  for(std::size_t index=0;index<authored_goals.size();++index) {
    if(stopped()) return terminal();
    const auto goal=authored_goals[index];
    if(!map.worldToMap(goal.x,goal.y,cell)) continue;
    any_inside=true;
    if(checker.checkValidated(goal,request.footprint).collision) continue;
    effective.goals.push_back(goal); goal_indices.push_back(static_cast<std::int32_t>(index));
  }
  if(effective.goals.empty())
    return finish(any_inside?PlannerStatus::GOAL_IN_COLLISION:PlannerStatus::GOAL_OUT_OF_BOUNDS,
                  "no goal has a collision-free footprint inside the costmap");
  effective.goal=effective.goals.front();
  const double step=std::min({config.collision_check_step,config.path_output_spacing,map.resolution()*0.5});
  const auto accept=[&](std::vector<Pose2D> path,double rotation,std::vector<PathSegment> curves) {
      if(path.empty()) return false;
      if(!detail::samplesMatchSegments(path,curves)) return false;
      double end_yaw;
      if(request.yaw_bounds && !cuda_detail::boundedYawSegments(request,request.start.yaw,
          curves.data(),static_cast<int>(curves.size()),end_yaw)) return false;
      const auto selected=std::find_if(effective.goals.begin(),effective.goals.end(),[&](Pose2D goal) {
        return distance(path.back(),goal)<=1e-6 && std::abs(normalizeYaw(path.back().yaw-goal.yaw))<=1e-6;
      });
      if(selected==effective.goals.end()) return false;
      const auto validation=Clock::now();
      const bool valid=motionValid(path,config)&&!checker.validatePathUntil(path,request.footprint,step,stopped).collision;
      result.cuda.validation_time_ms+=milliseconds(validation);
      if(stopped()||!valid) return false;
      if(result.diagnostics.first_solution_time_ms==0.0) {
        result.diagnostics.first_solution_time_ms=milliseconds(started);
        for(std::size_t j=1;j<path.size();++j)
          result.diagnostics.first_path_length+=distance(path[j-1],path[j]);
      }
      // GPU launches cannot be preempted. Avoid optional full-route work when
      // even the recent average seed cost consumes half the quality budget.
      const double average_seed_ms=result.cuda.gpu_time_ms/std::max<std::uint32_t>(1,result.cuda.seeds_evaluated);
      if(config.enable_guided_sampling && config.quality_time_budget_seconds>0.0 && curves.size()>=4 &&
         average_seed_ms<=config.quality_time_budget_seconds*500.0) {
        const auto begin=Clock::now();
        const auto end=std::min(deadline,begin+std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(config.quality_time_budget_seconds)));
        if(!impl_->shortcut) impl_->shortcut=std::make_unique<cuda_detail::DeviceBatch>(map,deviceId());
        cuda_detail::shortcutRoute(*impl_->shortcut,request,config,radius,step,checker,curves,path,
            [&]{return stopped()||Clock::now()>=end;},result.diagnostics);
        result.diagnostics.shortcut_time_ms+=milliseconds(begin);
        rotation=0.0;
        for(const auto& curve:curves) rotation+=std::abs(curve.rotation);
      }
      const auto smoothing_start=Clock::now();
      // Optional work gets at most 50 ms and 10% of the remaining deadline.
      const auto smoothing_end=smoothing_start+std::min(
          std::chrono::duration_cast<Clock::duration>(std::chrono::milliseconds(50)),
          (deadline-smoothing_start)/10);
      const auto continuity=preferContinuousPath(curves,path,checker,request.footprint,radius,step,
          config.minimum_turning_radius,config.max_samples_per_seed,
          [&]{return stopped()||Clock::now()>=smoothing_end;},
          config.prefer_continuous_motion && !request.yaw_bounds);
      // Bounded requests retain the certified analytic route: Bezier heading
      // extrema are not certified by the optional continuity refiner.
      path.back()=*selected;  // Preserve the exact accepted goal coordinates.
      if(!detail::samplesMatchSegments(path,curves)) return false;
      result.diagnostics.smoothing_time_ms=milliseconds(smoothing_start);
      result.diagnostics.continuity_blends=continuity.blends;
      result.diagnostics.continuity_stops=continuity.stops;
      result.diagnostics.continuity_collision_rejections=continuity.collision_rejections;
      result.diagnostics.continuity_geometry_rejections=continuity.geometry_rejections;
      result.diagnostics.continuity_budget_exhausted=continuity.budget_exhausted;
      result.goal_index=goal_indices[static_cast<std::size_t>(selected-effective.goals.begin())];
      result.path=std::move(path);
      result.segments=std::move(curves);
      result.diagnostics.path_length=0.0;
      result.diagnostics.in_place_rotation_count=0;
      result.diagnostics.reverse_count=0;
      result.diagnostics.direction_switch_count=0;
      result.directions.assign(result.path.size(),1);
      for(std::size_t j=1;j<result.path.size();++j) {
        const auto a=result.path[j-1],b=result.path[j];
        const double length=distance(a,b);
        const int direction=length<1e-10?0:
            ((b.x-a.x)*std::cos(a.yaw)+(b.y-a.y)*std::sin(a.yaw)<0.0?-1:1);
        result.directions[j-1]=static_cast<std::int8_t>(direction);
        result.diagnostics.path_length+=length;
        if(direction==0) ++result.diagnostics.in_place_rotation_count;
        if(direction<0) ++result.diagnostics.reverse_count;
        if(j>1&&result.directions[j-2]!=direction) ++result.diagnostics.direction_switch_count;
      }
      if(result.directions.size()>1) result.directions.back()=result.directions[result.directions.size()-2];
      result.cuda.in_place_rotation_radians=rotation;
      // A route admitted before the deadline remains usable when optional
      // refinement exhausts its budget. Explicit cancellation still wins.
      return !(cancellation && cancellation->cancelled());
  };
  const auto upload=Clock::now();
  // Half a step covers an arbitrary point on the analytic curve relative to
  // a validated sample. The other half covers position-linear playback whose
  // frame progress does not exceed one validated interval (PathSegment).
  impl_->batch.prepare(request.footprint,static_cast<int>(config.seeds_per_batch),
                       static_cast<int>(config.max_samples_per_seed),config.allow_unknown,config.use_cuda_graph,step);
  result.cuda.upload_time_ms=milliseconds(upload);
  if(stopped()) return terminal();
  SeedBuilder builder(config,radius,step);
  Random random(config.random_seed);
  std::vector<std::vector<Pose2D>> guides(effective.goals.size());
  std::vector<bool> guide_ready(effective.goals.size(),false);
  std::vector<Seed> seeds(config.seeds_per_batch);
  std::vector<Segment> segments(config.seeds_per_batch*cuda_detail::kMaxSegments);
  const auto from=request.start;
  // A larger overall budget should extend frontier exploration, not keep
  // resampling complete routes for a proportional fraction of twenty seconds.
  const auto seed_deadline=started+std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<double>(std::min(1.0,config.max_planning_time_seconds*0.4)));
  const auto seed_budget=config.enable_systematic_search?
      std::min<std::uint64_t>(1000000,config.max_evaluated_samples/2):config.max_evaluated_samples;
  bool sample_budget_limited=false;
  auto improvement_deadline=deadline;
  double incumbent_score=std::numeric_limits<double>::infinity();
  const auto guide_stopped=[&] {
    return stopped() || Clock::now()>=seed_deadline ||
        (have_incumbent && Clock::now()>=improvement_deadline);
  };
  for(std::uint32_t batch=0;batch<config.max_batches;++batch) {
    if(stopped()) return terminal();
    if(have_incumbent && Clock::now()>=improvement_deadline) break;
    if(config.enable_systematic_search && batch>0 &&
       (Clock::now()>=seed_deadline || sample_budget_limited)) break;
    const auto generation=Clock::now();
    for(std::uint32_t i=0;i<config.seeds_per_batch;++i) {
      if(stopped()) return terminal();
      seeds[i]={};
      if(config.enable_guided_sampling && batch==0 && i>=4*effective.goals.size()) continue;
      if(have_incumbent && Clock::now()>=improvement_deadline) continue;
      const auto sequence=static_cast<std::uint64_t>(batch)*config.seeds_per_batch+i;
      const auto goal_index=sequence%effective.goals.size();
      const auto to=effective.goals[goal_index];
      const double heading=std::atan2(to.y-from.y,to.x-from.x);
      const double span=std::max(1.0,distance(from,to));
      auto& guide=guides[goal_index];
      if(batch>0 && !guide_ready[goal_index]) {
        const auto begin=Clock::now();
        if(config.enable_guided_sampling) {
          const double remaining=std::max(0.0,config.guide_time_budget_seconds-result.diagnostics.guide_time_ms/1000.0);
          const auto end=begin+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(remaining));
          guide=hierarchicalGuide(map,from,to,config,radius,
              [&]{return guide_stopped()||Clock::now()>=end;},result.diagnostics);
        } else guide=guidePath(map,from,to,config.allow_unknown,stopped);
        result.diagnostics.guide_time_ms+=milliseconds(begin);
        guide_ready[goal_index]=true;
      }
      const auto curved=config.allow_in_place_rotation?config.seeds_per_batch*3/4:config.seeds_per_batch;
      const bool multi=authored_goals.size()>1;
      const auto variant=sequence/effective.goals.size();
      const bool rotation=config.allow_in_place_rotation &&
          ((multi||config.enable_guided_sampling)?variant%4>=2:i>=curved);
      const auto local=(multi||config.enable_guided_sampling)?(variant/4*2+variant%2):(rotation?i-curved:i);
      const bool reverse=config.allow_reverse&&(config.enable_guided_sampling?variant%2==1:local%4==1);
      const double quantile=(i+0.5)/config.seeds_per_batch;
      const bool guided=config.enable_guided_sampling ? quantile<config.guided_seed_fraction : local<config.seeds_per_batch/2;
      const bool global=config.enable_guided_sampling ? quantile<config.guided_seed_fraction+config.global_seed_fraction : local%3==0;
      std::vector<Pose2D> points{from};
      if(batch>0 && guide.size()>=2 && guided) {
        ++result.diagnostics.guided_seeds;
        if(guide.size()<=25) {
          for(std::size_t j=1;j+1<guide.size();++j) {
            auto point=guide[j];
            if(config.enable_guided_sampling?i>=4*effective.goals.size():local>1) {
              const double jitter=(random.unit()-0.5)*(config.enable_guided_sampling?
                  config.guide_corridor_width:map.resolution()*(2.0+batch*2.0));
              const double tangent=std::atan2(guide[j+1].y-guide[j-1].y,guide[j+1].x-guide[j-1].x);
              point.x-=std::sin(tangent)*jitter; point.y+=std::cos(tangent)*jitter;
            }
            points.push_back(point);
          }
        } else {
          // A route with too many corners needs a larger sampling budget or a
          // different seed. Never truncate its tail and report success.
          seeds[i]={}; ++result.cuda.oversized_seeds; continue;
        }
      } else if(config.enable_guided_sampling?batch>0:(local>1 || (local==1&&!reverse))) {
        if(global) ++result.diagnostics.global_seeds; else ++result.diagnostics.corridor_seeds;
        // Stagger waypoint counts between curved/rotation variants without
        // reusing the legacy curved-batch offset (which can underflow here).
        const auto pattern=(config.enable_guided_sampling&&!multi)?i+(rotation?1U:0U):local;
        const int waypoints=1+static_cast<int>((pattern+batch)%3);
        for(int j=0;j<waypoints;++j) {
          Pose2D point{};
          if(global) {
            point.x=map.originX()+random.unit()*map.width()*map.resolution();
            point.y=map.originY()+random.unit()*map.height()*map.resolution();
          } else {
            const double t=(j+1.0)/(waypoints+1.0);
            const double offset=(random.unit()-0.5)*std::min(span,2.0+batch);
            point.x=from.x+t*(to.x-from.x)-std::sin(heading)*offset;
            point.y=from.y+t*(to.y-from.y)+std::cos(heading)*offset;
          }
          points.push_back(point);
        }
      }
      points.push_back(to);
      for(std::size_t j=1;j+1<points.size();++j) {
        const bool local_guide_yaw=config.enable_guided_sampling && batch>0 && guided &&
            guide.size()>=2 && (i%8<4);
        points[j].yaw=normalizeYaw((local_guide_yaw?points[j].yaw:
            std::atan2(points[j+1].y-points[j-1].y,points[j+1].x-points[j-1].x))+(reverse?kPi:0.0));
      }
      if(!builder.build(points,rotation,reverse,seeds[i],segments.data()+i*cuda_detail::kMaxSegments)) {
        seeds[i]={}; ++result.cuda.oversized_seeds;
      }
      double end_yaw;
      if(request.yaw_bounds && !cuda_detail::boundedYawSegments(request,request.start.yaw,
          segments.data()+i*cuda_detail::kMaxSegments,seeds[i].segment_count,end_yaw)) seeds[i]={};
    }
    result.cuda.seed_generation_time_ms+=milliseconds(generation);
    if(stopped()) return terminal();
    std::uint64_t submitted=0;
    for(auto& seed:seeds) {
      const auto count=static_cast<std::uint64_t>(seed.sample_count);
      result.diagnostics.generated_nodes+=count;
      const auto used=result.diagnostics.expanded_nodes+submitted;
      if(used>=seed_budget || count>seed_budget-used) {
        seed={}; sample_budget_limited=true;
      } else submitted+=count;
    }
    if(!submitted && sample_budget_limited) {
      if(config.enable_systematic_search) break;
      return finish(PlannerStatus::MAX_NODES_EXCEEDED,"CUDA sample budget cannot admit another complete seed");
    }
    const auto checks=impl_->batch.evaluate(seeds,segments);
    result.diagnostics.expanded_nodes+=submitted;
    ++result.cuda.batches;
    result.cuda.gpu_time_ms+=impl_->batch.kernelMilliseconds();
    if(impl_->batch.graphReplayed()) ++result.cuda.graph_replays;
    std::vector<std::pair<double,std::size_t>> candidates;
    for(std::size_t i=0;i<seeds.size();++i) {
      if(!seeds[i].sample_count) continue;
      ++result.cuda.seeds_evaluated;
      result.diagnostics.collision_checks+=seeds[i].sample_count;
      if(!checks[i].collision) {
        ++result.cuda.feasible_seeds;
        const double score=seeds[i].score+config.cost_penalty*seeds[i].length*checks[i].max_cost/252.0;
        candidates.emplace_back(score,i);
      }
    }
    if(stopped()) return terminal();
    if(authored_goals.size()==1) std::sort(candidates.begin(),candidates.end());
    for(const auto& [score,index]:candidates) {
      if(have_incumbent && score>=incumbent_score) continue;
      if(stopped()) return terminal();
      auto path=impl_->batch.path(static_cast<int>(index),seeds[index].sample_count);
      std::vector<PathSegment> curves;
      cuda_detail::trajectory::appendSegments(seeds[index],segments.data()+index*cuda_detail::kMaxSegments,curves);
      if(accept(std::move(path),seeds[index].rotation,std::move(curves))) {
        const bool first=!have_incumbent;
        have_incumbent=true; incumbent_score=score;
        Seed refined; std::vector<Segment> refined_segments(cuda_detail::kMaxSegments);
        if(builder.fromSegments(result.segments,result.path.back(),refined,refined_segments.data()))
          incumbent_score=std::min(incumbent_score,refined.score);
        if(!config.enable_guided_sampling || batch>0 || authored_goals.size()>1 ||
           config.quality_time_budget_seconds==0.0 ||
           result.diagnostics.path_length<=1.05*distance(from,effective.goal))
          return finish(PlannerStatus::SUCCESS,"validated CUDA seed path found");
        if(first) improvement_deadline=std::min(deadline,Clock::now()+
            std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(config.quality_time_budget_seconds)));
      }
      if(stopped()) return terminal();
    }
  }
  if(have_incumbent) return finish(PlannerStatus::SUCCESS,"best validated seed retained");
  if(config.enable_systematic_search) {
    if(stopped()) return terminal();
    if(!impl_->search) impl_->search=std::make_unique<cuda_detail::SystematicSearch>(map);
    // A small straight/rotation lattice avoids letting curved continuous
    // representatives erase simple feasible doorway manoeuvres in a coarse
    // bin. Every lattice edge uses the same swept full-footprint admission.
    if(config.enable_guided_sampling && config.allow_in_place_rotation &&
       config.in_place_rotation_penalty<=2.0*config.minimum_turning_radius) {
      auto coarse=config;
      coarse.search_xy_resolution=std::max(0.1,config.search_xy_resolution);
      coarse.search_angle_bins=8;
      coarse.search_max_states=std::min(100000U,config.search_max_states);
      const auto used=result.diagnostics.expanded_nodes;
      const auto remaining=config.max_evaluated_samples-used;
      // An unsuccessful coarse graph must leave work for finer primitives.
      coarse.max_evaluated_samples=used+remaining-remaining/5;
      const auto coarse_deadline=Clock::now()+std::chrono::duration_cast<Clock::duration>(
          std::chrono::duration<double>(std::min(4.0,config.max_planning_time_seconds*0.8)));
      auto coarse_stopped=[&] {return stopped() || Clock::now()>=coarse_deadline;};
      const auto candidate=impl_->search->run(impl_->batch,effective,coarse,radius,step,result,
                                             coarse_stopped,accept,true);
      if(candidate.status==PlannerStatus::SUCCESS) return finish(candidate.status,candidate.message);
      if(stopped()) return terminal();
    }
    // Coarse failure is not infeasibility. Preserve the original continuous
    // primitive search under the remaining overall time and sample ceilings.
    auto fallback=config; fallback.enable_guided_sampling=false;
    const auto outcome=impl_->search->run(impl_->batch,effective,fallback,radius,step,result,stopped,accept);
    if((cancellation && cancellation->cancelled()) ||
       (outcome.status!=PlannerStatus::SUCCESS && stopped())) return terminal();
    return finish(outcome.status,outcome.message);
  }
  if(sample_budget_limited)
    return finish(PlannerStatus::MAX_NODES_EXCEEDED,"CUDA sample budget exhausted without a validated path");
  return finish(PlannerStatus::NO_PATH,"CUDA seed budget exhausted; this is not a proof of infeasibility");
}

}  // namespace fastsim::se2
