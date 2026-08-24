#include "fastsim/se2/hybrid_astar.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#include "fastsim/se2/motion_primitives.hpp"
#include "fastsim/se2/kinematic_heuristic.hpp"
#include "fastsim/se2/path_smoother.hpp"

namespace fastsim::se2 {
namespace {
constexpr std::uint32_t kNoParent = std::numeric_limits<std::uint32_t>::max();
struct Node {
  Pose2D pose;
  double g{std::numeric_limits<double>::infinity()};
  std::uint32_t parent{kNoParent};
  Direction direction{Direction::FORWARD};
  Steering steering{Steering::STRAIGHT};
  bool closed{false};
};
struct QueueEntry { double f; double h; std::uint32_t node; std::uint64_t sequence; };
struct QueueGreater {
  bool operator()(const QueueEntry& a, const QueueEntry& b) const noexcept {
    if (a.f != b.f) return a.f > b.f;
    if (a.h != b.h) return a.h > b.h;
    return a.sequence > b.sequence;
  }
};
double heuristic(const Pose2D& pose, const Pose2D& goal) {
  return std::hypot(goal.x-pose.x, goal.y-pose.y);
}
std::uint32_t yawBin(double yaw, std::uint32_t bins) {
  constexpr double kTwoPi=6.28318530717958647692;
  double positive=std::fmod(yaw,kTwoPi); if(positive<0) positive+=kTwoPi;
  return static_cast<std::uint32_t>(
      std::floor(positive/kTwoPi*bins + 1e-9))%bins;
}
bool goalReached(const Pose2D& pose,const Pose2D& goal,const PlannerConfig& config) {
  return heuristic(pose,goal)<=config.position_tolerance &&
         std::abs(normalizeYaw(goal.yaw-pose.yaw))<=config.yaw_tolerance;
}
}

class HybridAStar::Workspace {
 public:
  void reset(std::size_t key_count) {
    if(slots.size()!=key_count) {
      slots.assign(key_count,kNoParent);
    } else {
      for(std::uint32_t key:touched_keys) slots[key]=kNoParent;
    }
    touched_keys.clear(); nodes.clear();
  }
  std::uint32_t getOrCreate(std::uint32_t key) {
    if(slots[key]!=kNoParent) return slots[key];
    const auto slot=static_cast<std::uint32_t>(nodes.size());
    slots[key]=slot; touched_keys.push_back(key); nodes.emplace_back(); return slot;
  }
  std::uint32_t find(std::uint32_t key) const { return slots[key]; }
  std::vector<Node> nodes;
  std::vector<std::uint32_t> slots;
  std::vector<std::uint32_t> touched_keys;
};

HybridAStar::HybridAStar(Costmap costmap)
    : costmap_(std::move(costmap)),workspace_(std::make_unique<Workspace>()) {}
HybridAStar::~HybridAStar()=default;

PlannerResult HybridAStar::plan(const PlanRequest& request,
                                const PlannerConfig& config,
                                const CancellationToken* cancellation) const {
  const auto started=std::chrono::steady_clock::now();
  PlannerResult result; result.map_revision=request.map_revision;
  result.goal_revision=request.goal_revision; result.robot_revision=request.robot_revision;
  const auto errors=config.validate();
  const auto footprint_errors=validateFootprint(request.footprint);
  if(!errors.empty()||!footprint_errors.empty()) {
    result.status=PlannerStatus::INVALID_REQUEST;
    result.message=!errors.empty()?errors.front():footprint_errors.front(); return result;
  }
  if(!std::isfinite(request.start.x)||!std::isfinite(request.start.y)||
     !std::isfinite(request.start.yaw)||!std::isfinite(request.goal.x)||
     !std::isfinite(request.goal.y)||!std::isfinite(request.goal.yaw)) {
    result.status=PlannerStatus::INVALID_REQUEST;
    result.message="start and goal poses must be finite"; return result;
  }
  if(cancellation&&cancellation->cancelled()) {
    result.status=PlannerStatus::CANCELLED; result.message="planning cancelled"; return result;
  }
  // One reusable sparse node workspace avoids O(width*height*angle_bins)
  // initialization on every plan. The lock also makes cache/workspace reuse
  // race-free; independent planner instances still run concurrently.
  std::lock_guard<std::mutex> planning_lock(planning_mutex_);
  CollisionChecker checker(costmap_,config.allow_unknown);
  auto checkedPose=[&](const Pose2D& pose) {
    const auto collision_started=std::chrono::steady_clock::now();
    const auto collision=checker.checkValidated(pose,request.footprint);
    result.diagnostics.collision_check_time_ms+=
        std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-collision_started).count();
    return collision;
  };
  GridIndex start_cell,goal_cell;
  if(!costmap_.worldToMap(request.start.x,request.start.y,start_cell)) { result.status=PlannerStatus::START_OUT_OF_BOUNDS; result.message="start is outside costmap"; return result; }
  if(!costmap_.worldToMap(request.goal.x,request.goal.y,goal_cell)) { result.status=PlannerStatus::GOAL_OUT_OF_BOUNDS; result.message="goal is outside costmap"; return result; }
  if(checkedPose(request.start).collision) { result.status=PlannerStatus::START_IN_COLLISION; result.message="start footprint is in collision"; return result; }
  if(checkedPose(request.goal).collision) { result.status=PlannerStatus::GOAL_IN_COLLISION; result.message="goal footprint is in collision"; return result; }
  const auto heuristic_started=std::chrono::steady_clock::now();
  std::shared_ptr<const ObstacleHeuristic> obstacle_heuristic;
  const HeuristicCacheKey heuristic_key{request.map_revision,goal_cell.x,goal_cell.y,
                                        config.allow_unknown,config.cost_penalty};
  if(config.cache_obstacle_heuristic) {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    if(cache_key_&&(*cache_key_==heuristic_key)) {
      result.diagnostics.obstacle_heuristic_cache_hit=true;
    } else {
      cached_obstacle_heuristic_=std::make_shared<ObstacleHeuristic>(
          costmap_,goal_cell,config.allow_unknown,config.cost_penalty);
      cache_key_=std::make_unique<HeuristicCacheKey>(heuristic_key);
    }
    obstacle_heuristic=cached_obstacle_heuristic_;
  } else {
    obstacle_heuristic=std::make_shared<ObstacleHeuristic>(
        costmap_,goal_cell,config.allow_unknown,config.cost_penalty);
  }
  result.diagnostics.obstacle_heuristic_time_ms=
      std::chrono::duration<double,std::milli>(
          std::chrono::steady_clock::now()-heuristic_started).count();
  const auto kinematic_started=std::chrono::steady_clock::now();
  std::unique_ptr<KinematicStateSpace> kinematic;
  if(!config.allow_in_place_rotation) {
    kinematic=std::make_unique<KinematicStateSpace>(
        config.minimum_turning_radius,config.allow_reverse);
  }
  result.diagnostics.kinematic_heuristic_time_ms=
      std::chrono::duration<double,std::milli>(
          std::chrono::steady_clock::now()-kinematic_started).count();
  auto combined_heuristic=[&](const Pose2D& pose) {
    GridIndex cell;
    if(!costmap_.worldToMap(pose.x,pose.y,cell))
      return std::numeric_limits<double>::infinity();
    const double obstacle_distance=obstacle_heuristic->distance(cell.x,cell.y);
    if(config.allow_in_place_rotation) return obstacle_distance;
    return std::max(obstacle_distance,kinematic->distance(pose,request.goal));
  };
  if(costmap_.width()>std::numeric_limits<std::size_t>::max()/costmap_.height() ||
     costmap_.width()*costmap_.height()>std::numeric_limits<std::uint32_t>::max()/config.angle_bins) {
    result.status=PlannerStatus::INVALID_REQUEST; result.message="costmap/yaw node pool exceeds 32-bit index capacity"; return result;
  }
  const std::size_t node_count=costmap_.width()*costmap_.height()*config.angle_bins;
  workspace_->reset(node_count);
  auto& nodes=workspace_->nodes;
  auto key=[&](const Pose2D& pose)->std::uint32_t { GridIndex cell; if(!costmap_.worldToMap(pose.x,pose.y,cell)) return kNoParent; return static_cast<std::uint32_t>((cell.y*costmap_.width()+cell.x)*config.angle_bins+yawBin(pose.yaw,config.angle_bins)); };
  const auto start_key=key(request.start); const auto start_slot=workspace_->getOrCreate(start_key);
  nodes[start_slot].pose=request.start; nodes[start_slot].g=0.0;
  std::priority_queue<QueueEntry,std::vector<QueueEntry>,QueueGreater> open;
  std::uint64_t sequence=0; const double start_h=combined_heuristic(request.start);
  if(!std::isfinite(start_h)) { result.status=PlannerStatus::NO_PATH; result.message="goal is disconnected in obstacle heuristic"; return result; }
  open.push({start_h,start_h,start_slot,sequence++});
  MotionPrimitiveTable primitives(costmap_.resolution(),config);
  std::uint32_t final_key=kNoParent;
  std::vector<Pose2D> analytic_tail;
  std::vector<int> analytic_directions;
  const std::uint64_t analytic_interval=std::max<std::uint64_t>(
      1,static_cast<std::uint64_t>(std::ceil(config.analytic_expansion_ratio)));
  const auto search_started=std::chrono::steady_clock::now();
  while(!open.empty()) {
    const auto entry=open.top(); open.pop();
    if(nodes[entry.node].closed) continue;
    nodes[entry.node].closed=true;
    const Node current=nodes[entry.node]; ++result.diagnostics.expanded_nodes;
    if(goalReached(current.pose,request.goal,config)) { final_key=entry.node; break; }
    if(!config.allow_in_place_rotation &&
       result.diagnostics.expanded_nodes%analytic_interval==0 &&
       kinematic->distance(current.pose,request.goal)<=config.analytic_expansion_max_length) {
      const auto analytic_started=std::chrono::steady_clock::now();
      auto directed_tail=kinematic->interpolateWithDirections(
          current.pose,request.goal,config.collision_check_step);
      std::vector<Pose2D> candidate_tail; candidate_tail.reserve(directed_tail.size());
      std::vector<int> candidate_directions; candidate_directions.reserve(directed_tail.size());
      for(const auto& sample:directed_tail) { candidate_tail.push_back(sample.pose); candidate_directions.push_back(sample.direction); }
      bool valid=true;
      for(const auto& pose:candidate_tail) {
        const auto check=checkedPose(pose);
        ++result.diagnostics.collision_checks;
        if(check.collision||check.max_cost>config.analytic_expansion_max_cost) {
          valid=false; break;
        }
      }
      result.diagnostics.analytic_expansion_time_ms+=
          std::chrono::duration<double,std::milli>(
              std::chrono::steady_clock::now()-analytic_started).count();
      if(valid) { final_key=entry.node; analytic_tail=std::move(candidate_tail); analytic_directions=std::move(candidate_directions); break; }
    }
    if(result.diagnostics.expanded_nodes%config.terminal_check_interval==0) {
      if(cancellation&&cancellation->cancelled()) { result.status=PlannerStatus::CANCELLED; result.message="planning cancelled"; return result; }
      const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
      if(elapsed>config.max_planning_time_seconds) { result.status=PlannerStatus::TIMEOUT; result.message="planning timed out"; return result; }
    }
    if(result.diagnostics.expanded_nodes>=config.max_expanded_nodes) { result.status=PlannerStatus::MAX_NODES_EXCEEDED; result.message="maximum expanded nodes exceeded"; return result; }
    for(const auto& primitive:primitives.generate(current.pose)) {
      ++result.diagnostics.generated_nodes; bool collision=false; std::uint8_t max_cost=0;
      for(const auto& sample:primitive.samples) { const auto check=checkedPose(sample); ++result.diagnostics.collision_checks; max_cost=std::max(max_cost,check.max_cost); if(check.collision){collision=true;break;} }
      if(collision) continue;
      const Pose2D& next_pose=primitive.samples.back();
      const auto next_key=key(next_pose);
      if(next_key==kNoParent) continue;
      const auto existing_slot=workspace_->find(next_key);
      if(existing_slot==entry.node) continue;
      const auto next_slot=existing_slot==kNoParent?workspace_->getOrCreate(next_key):existing_slot;
      Node& next=nodes[next_slot]; if(next.closed) continue;
      double step=primitive.length + config.cost_penalty*(static_cast<double>(max_cost)/252.0)*primitive.length;
      if(primitive.direction!=Direction::ROTATION &&
         primitive.steering!=Steering::STRAIGHT)
        step+=config.non_straight_penalty;
      if(primitive.direction==Direction::REVERSE) step+=config.reverse_penalty;
      if(current.parent!=kNoParent&&primitive.direction!=current.direction) step+=config.direction_switch_penalty;
      if(primitive.direction!=Direction::ROTATION && current.parent!=kNoParent&&
         primitive.steering!=current.steering)
        step+=config.steering_change_penalty;
      step+=config.retrospective_penalty*current.g;
      const double candidate=current.g+step; if(candidate>=next.g) continue;
      next.pose=next_pose; next.g=candidate; next.parent=entry.node; next.direction=primitive.direction; next.steering=primitive.steering;
      const double h=combined_heuristic(next_pose); if(!std::isfinite(h)) continue;
      open.push({candidate+h,h,next_slot,sequence++});
    }
  }
  result.diagnostics.search_time_ms=std::chrono::duration<double,std::milli>(
      std::chrono::steady_clock::now()-search_started).count();
  if(final_key==kNoParent) { result.status=PlannerStatus::NO_PATH; result.message="open set exhausted"; return result; }
  std::vector<Direction> directions;
  for(std::uint32_t cursor=final_key;cursor!=kNoParent;cursor=nodes[cursor].parent) {
    result.path.push_back(nodes[cursor].pose); directions.push_back(nodes[cursor].direction);
  }
  std::reverse(result.path.begin(),result.path.end()); result.status=PlannerStatus::SUCCESS; result.message="path found";
  result.path.insert(result.path.end(),analytic_tail.begin(),analytic_tail.end());
  std::reverse(directions.begin(),directions.end());
  for(std::size_t i=1;i<directions.size();++i) {
    if(directions[i]==Direction::REVERSE) ++result.diagnostics.reverse_count;
    if(directions[i]==Direction::ROTATION)
      ++result.diagnostics.in_place_rotation_count;
    if(i>1&&directions[i]!=directions[i-1]) ++result.diagnostics.direction_switch_count;
  }
  int previous_direction=directions.empty()?1:static_cast<int>(directions.back());
  for(int direction:analytic_directions) {
    if(direction<0) ++result.diagnostics.reverse_count;
    if(direction!=previous_direction) ++result.diagnostics.direction_switch_count;
    previous_direction=direction;
  }
  const auto smoothing_started=std::chrono::steady_clock::now();
  const auto unsmoothed_path=result.path;
  if(config.smooth_path && result.diagnostics.reverse_count==0 &&
     result.diagnostics.in_place_rotation_count==0 &&
     result.diagnostics.direction_switch_count==0) {
    result.path=PathSmoother::smooth(result.path,checker,request.footprint,config);
  }
  auto spaced_path=PathSmoother::resample(result.path,config.path_output_spacing);
  const auto final_collision_started=std::chrono::steady_clock::now();
  const bool spaced_valid=!checker.validatePath(
      spaced_path,request.footprint,config.collision_check_step).collision;
  result.diagnostics.collision_check_time_ms+=
      std::chrono::duration<double,std::milli>(
          std::chrono::steady_clock::now()-final_collision_started).count();
  const bool turning_valid=config.allow_in_place_rotation ||
      PathSmoother::respectsTurningRadius(
          spaced_path,config.minimum_turning_radius);
  if(spaced_valid&&turning_valid) {
    result.path=std::move(spaced_path);
  } else {
    // Preserve all raw search vertices while enforcing the public spacing
    // contract.  Never report SUCCESS with an unvalidated fallback path.
    auto fallback_path=PathSmoother::resample(
        unsmoothed_path,config.path_output_spacing);
    const auto fallback_started=std::chrono::steady_clock::now();
    const bool fallback_collision=!checker.validatePath(
        fallback_path,request.footprint,config.collision_check_step).collision;
    result.diagnostics.collision_check_time_ms+=
        std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-fallback_started).count();
    const bool fallback_turning=config.allow_in_place_rotation ||
        PathSmoother::respectsTurningRadius(
            fallback_path,config.minimum_turning_radius);
    if(!fallback_collision||!fallback_turning) {
      result.status=PlannerStatus::INTERNAL_ERROR;
      result.message=std::string("postprocessed path failed validation: collision=")+
          (fallback_collision?"false":"true")+", curvature="+
          (fallback_turning?"valid":"invalid");
      result.path.clear();
      result.directions.clear();
      result.diagnostics.smoothing_time_ms=
          std::chrono::duration<double,std::milli>(
              std::chrono::steady_clock::now()-smoothing_started).count();
      result.diagnostics.total_time_ms=
          std::chrono::duration<double,std::milli>(
              std::chrono::steady_clock::now()-started).count();
      return result;
    }
    result.path=std::move(fallback_path);
  }
  result.directions.assign(result.path.size(),static_cast<std::int8_t>(1));
  // Derive directions from the final, validated/resampled geometry so the
  // public metadata stays aligned with every returned pose.  At cusps the
  // sign changes according to the segment leaving the cusp.
  for(std::size_t i=0;i+1<result.path.size();++i) {
    const auto& pose=result.path[i]; const auto& next=result.path[i+1];
    const double dx=next.x-pose.x; const double dy=next.y-pose.y;
    const double longitudinal=dx*std::cos(pose.yaw)+dy*std::sin(pose.yaw);
    if(std::hypot(dx,dy)>1e-9) {
      result.directions[i]=longitudinal>=0.0?static_cast<std::int8_t>(1):static_cast<std::int8_t>(-1);
    } else if(std::abs(normalizeYaw(next.yaw-pose.yaw))>1e-9) {
      result.directions[i]=static_cast<std::int8_t>(0);
    } else if(i>0) {
      result.directions[i]=result.directions[i-1];
    }
  }
  if(result.directions.size()>1) result.directions.back()=result.directions[result.directions.size()-2];
  result.diagnostics.in_place_rotation_count=static_cast<std::uint32_t>(
      result.directions.empty() ? 0 :
      std::count(result.directions.begin(),result.directions.end()-1,
                 static_cast<std::int8_t>(0)));
  result.diagnostics.smoothing_time_ms=
      std::chrono::duration<double,std::milli>(
          std::chrono::steady_clock::now()-smoothing_started).count();
  for(std::size_t i=1;i<result.path.size();++i) result.diagnostics.path_length+=heuristic(result.path[i-1],result.path[i]);
  result.diagnostics.total_time_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
  return result;
}

}  // namespace fastsim::se2
