#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "fastsim/se2/cuda_seed_planner.hpp"

using namespace fastsim::se2;
#define CHECK(condition) do { if(!(condition)) { \
  std::cerr<<"CHECK failed at "<<__FILE__<<':'<<__LINE__<<": "<<#condition<<'\n'; std::abort(); } } while(false)

namespace {
constexpr double pi=3.14159265358979323846;
Costmap corner() {
  std::vector<std::uint8_t> cells(160*200,254);
  for(int y=20;y<40;++y) for(int x=20;x<100;++x) cells[y*200+x]=0;
  for(int y=20;y<130;++y) for(int x=80;x<100;++x) cells[y*200+x]=0;
  return Costmap(200,160,0.05,0.0,0.0,std::move(cells));
}
void valid(const Costmap& map,const PlanRequest& request,const CudaSeedResult& result) {
  if(result.status!=PlannerStatus::SUCCESS) std::cerr<<result.message<<"; start="<<request.start.x<<','
      <<request.start.y<<" goal="<<request.goal.x<<','<<request.goal.y<<" footprint="
      <<request.footprint.index()<<'\n';
  CHECK(result.status==PlannerStatus::SUCCESS);
  CHECK(result.matchesRevisions(1,2,3));
  CHECK(result.path.size()==result.directions.size());
  CHECK(!result.path.empty());
  CHECK(result.path.front().x==request.start.x);
  std::size_t intervals=0;
  for(const auto& segment:result.segments) {
    CHECK(segment.sample_count>0);
    intervals+=segment.sample_count;
  }
  CHECK(intervals+1==result.path.size());
  CHECK(result.path.back().x==request.goal.x && result.path.back().y==request.goal.y);
  CHECK(std::abs(normalizeYaw(result.path.back().yaw-request.goal.yaw))<1e-10);
  CHECK(std::find(result.directions.begin(),result.directions.end(),-1)==result.directions.end());
  CHECK(!CollisionChecker(map,false).validatePath(result.path,request.footprint,0.005).collision);
  CHECK(result.cuda.systematic_search_used);
  CHECK(result.cuda.search_expanded_states>0 && result.cuda.search_batches>0);
  CHECK(result.cuda.search_gpu_time_ms>0.0);
}
}  // namespace

int main() {
  const auto map=corner();
  CudaSeedPlanner planner(map);
  PlanRequest request;
  request.start={1.5,1.5,0.0}; request.goal={4.5,6.0,pi/2}; request.footprint=CircleFootprint{0.15};
  request.map_revision=1; request.goal_revision=2; request.robot_revision=3;
  // A hand-constructed route establishes feasibility independently of seeds.
  CHECK(!CollisionChecker(map,false).validatePath(
      {request.start,{4.5,1.5,0.0},{4.5,1.5,pi/2},request.goal},request.footprint,0.005).collision);
  CudaSeedConfig config;
  config.max_planning_time_seconds=5.0; config.max_batches=1; config.seeds_per_batch=4;
  config.enable_systematic_search=false;
  CHECK(planner.plan(request,config).status==PlannerStatus::NO_PATH);
  config.enable_systematic_search=true;
  const auto recovered=planner.plan(request,config);
  valid(map,request,recovered);
  CHECK(!recovered.cuda.search_heuristic_cache_hit);
  // Bigger ceilings must not trigger extra exploration after the first solution.
  auto bounded=config; bounded.max_evaluated_samples=1000000; bounded.search_max_states=50000;
  const auto smaller=planner.plan(request,bounded);
  valid(map,request,smaller);
  CHECK(smaller.cuda.search_batches==recovered.cuda.search_batches);
  CHECK(smaller.cuda.search_expanded_states==recovered.cuda.search_expanded_states);
  CHECK(smaller.path.size()==recovered.path.size());
  const auto repeated=planner.plan(request,config);
  valid(map,request,repeated);
  CHECK(repeated.cuda.search_heuristic_cache_hit);
  CHECK(repeated.path.size()==recovered.path.size());
  for(std::size_t i=0;i<repeated.path.size();++i) {
    CHECK(repeated.path[i].x==recovered.path[i].x);
    CHECK(repeated.path[i].y==recovered.path[i].y);
    CHECK(repeated.path[i].yaw==recovered.path[i].yaw);
  }
  // The preferred-clearance field depends on footprint scale as well as goal.
  auto footprint_config=config;
  footprint_config.in_place_rotation_penalty=0.6;
  CudaSeedPlanner footprint_planner(map);
  valid(map,request,footprint_planner.plan(request,footprint_config));
  auto larger_robot=request;
  larger_robot.footprint=CircleFootprint{0.16};
  const auto larger=footprint_planner.plan(larger_robot,footprint_config);
  valid(map,larger_robot,larger);
  CHECK(!larger.cuda.search_heuristic_cache_hit);
  const auto restored_robot=footprint_planner.plan(request,footprint_config);
  valid(map,request,restored_robot);
  CHECK(!restored_robot.cuda.search_heuristic_cache_hit);
  // All goals share one multi-source field and frontier. The first candidate
  // is in a disconnected free island; reaching the other must remain possible.
  auto cells=map.cells();
  for(int y=110;y<150;++y) for(int x=130;x<180;++x) cells[y*200+x]=0;
  Costmap islands(200,160,0.05,0.0,0.0,std::move(cells));
  CudaSeedPlanner goalset_planner(islands);
  auto alternatives=request;
  alternatives.goals={{7.5,6.5,0.0},request.goal};
  const auto selected=goalset_planner.plan(alternatives,config);
  valid(islands,request,selected);
  CHECK(selected.goal_index==1);
  CHECK(!selected.cuda.search_heuristic_cache_hit);
  CHECK(goalset_planner.plan(alternatives,config).cuda.search_heuristic_cache_hit);
  // Maximum GoalSet cardinality exercises bounded connector staging, including
  // reverse/rotation variants exceeding a public 1024-seed batch.
  alternatives.goals.assign(256,request.goal);
  auto many_config=config; many_config.allow_reverse=true;
  const auto many=goalset_planner.plan(alternatives,many_config);
  CHECK(many.status==PlannerStatus::SUCCESS && many.goal_index==0);
  CHECK(many.cuda.systematic_search_used);
  CHECK(!CollisionChecker(islands,false).validatePath(many.path,request.footprint,0.005).collision);
  config.use_cuda_graph=false;
  const auto eager=planner.plan(request,config);
  valid(map,request,eager); CHECK(eager.cuda.graph_replays==0);
  CHECK(eager.path.size()==recovered.path.size());
  config.use_cuda_graph=true; config.cache_search_heuristic=false;
  const auto uncached=planner.plan(request,config);
  valid(map,request,uncached); CHECK(!uncached.cuda.search_heuristic_cache_hit);
  config.cache_search_heuristic=true;

  config.search_max_states=16;
  const auto limited=planner.plan(request,config);
  CHECK(limited.status==PlannerStatus::MAX_NODES_EXCEEDED && limited.path.empty());
  config.search_max_states=50000; config.max_evaluated_samples=100;
  const auto work=planner.plan(request,config);
  CHECK(work.status==PlannerStatus::MAX_NODES_EXCEEDED && work.path.empty());
  config.max_evaluated_samples=1000000;
  CHECK(planner.plan(request,config).diagnostics.expanded_nodes<=1000000);
  config.search_xy_resolution=0.0;
  CHECK(planner.plan(request,config).status==PlannerStatus::INVALID_REQUEST);
  config.search_xy_resolution=0.1;
  config.search_max_states=1000001;
  CHECK(planner.plan(request,config).status==PlannerStatus::INVALID_REQUEST);
  config.search_max_states=1000000;
  CancellationToken token; token.cancel();
  CHECK(planner.plan(request,config,&token).status==PlannerStatus::CANCELLED);

  request.goal={4.35,5.5,pi/2};
  MultiPolygonFootprint payload{{
      PolygonFootprint{{{-0.35,-0.27},{0.35,-0.27},{0.35,0.27},{-0.35,0.27}}},
      PolygonFootprint{{{0.3,-0.08},{0.8,-0.08},{0.8,0.08},{0.3,0.08}}}}};
  request.footprint=payload;
  std::vector<Pose2D> reference{request.start,{3.95,1.5,0.0}};
  for(int i=1;i<=100;++i) {
    const double angle=pi*i/200.0;
    reference.push_back({3.95+0.4*std::sin(angle),1.5+0.4*(1-std::cos(angle)),angle});
  }
  reference.push_back(request.goal);
  CHECK(!CollisionChecker(map,false).validatePath(reference,request.footprint,0.005).collision);
  config.enable_systematic_search=false;
  CHECK(planner.plan(request,config).status==PlannerStatus::NO_PATH);
  config.enable_systematic_search=true;
  const auto carried=planner.plan(request,config);
  valid(map,request,carried); CHECK(!carried.cuda.search_heuristic_cache_hit);
  config.allow_in_place_rotation=false;
  const auto moving=planner.plan(request,config);
  valid(map,request,moving);
  CHECK(std::find(moving.directions.begin(),moving.directions.end(),0)==moving.directions.end());
  config.allow_in_place_rotation=true;

  cells.assign(160*200,0);
  const int walls[]{40,70,100,130,160};
  for(int i=0;i<5;++i) for(int y=(i%2?0:30);y<(i%2?130:160);++y)
    for(int x=walls[i];x<walls[i]+2;++x) cells[y*200+x]=254;
  Costmap maze(200,160,0.05,0.0,0.0,std::move(cells));
  CudaSeedPlanner maze_planner(maze);
  request.start={1.0,4.0,0.0}; request.goal={9.0,4.0,0.0}; request.footprint=CircleFootprint{0.15};
  config.enable_systematic_search=false;
  CHECK(maze_planner.plan(request,config).status==PlannerStatus::NO_PATH);
  config.enable_systematic_search=true;
  valid(maze,request,maze_planner.plan(request,config));
  std::cout<<"Systematic CUDA search recovered feasible seed failures and respected budgets\n";
}
