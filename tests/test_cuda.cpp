#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "fastsim/se2/cuda_seed_planner.hpp"
#include "cuda_seed_device.hpp"

using namespace fastsim::se2;

#define CHECK(condition) do { if(!(condition)) { \
  std::cerr<<"CHECK failed at "<<__FILE__<<':'<<__LINE__<<": "<<#condition<<'\n'; \
  std::abort(); } } while(false)

namespace {
constexpr double pi=3.14159265358979323846;
void valid(const Costmap& map,const PlanRequest& request,const CudaSeedResult& result) {
  if(result.status!=PlannerStatus::SUCCESS) std::cerr<<result.message<<'\n';
  CHECK(result.status==PlannerStatus::SUCCESS);
  CHECK(result.matchesRevisions(request.map_revision,request.goal_revision,request.robot_revision));
  CHECK(!result.path.empty()); CHECK(result.path.size()==result.directions.size());
  CHECK(std::hypot(result.path.back().x-request.goal.x,result.path.back().y-request.goal.y)<1e-10);
  CHECK(std::abs(normalizeYaw(result.path.back().yaw-request.goal.yaw))<1e-10);
  CHECK(!CollisionChecker(map,false).validatePath(result.path,request.footprint,0.005).collision);
  CHECK(result.cuda.gpu_time_ms>0.0); CHECK(result.cuda.seeds_evaluated>0);
  CHECK(result.diagnostics.total_time_ms>0.0);
}

void adaptiveSweep() {
  using namespace cuda_detail;
  std::vector<std::uint8_t> cells(200*100,0);
  for(int x=0;x<200;++x) cells[x]=254;
  Costmap map(200,100,0.01,0.0,0.0,std::move(cells));
  DeviceBatch device(map,0);
  const PolygonFootprint square{{{-0.1,-0.1},{0.1,-0.1},{0.1,0.1},{-0.1,0.1}}};
  const std::vector<Footprint> footprints{CircleFootprint{0.1},square,
      MultiPolygonFootprint{{square,PolygonFootprint{{{0.1,-0.02},{0.2,-0.02},{0.2,0.02},{0.1,0.02}}}}}};
  std::vector<Seed> seeds(1);
  seeds[0].start={0.4,0.112,0.0}; seeds[0].goal={1.4,0.112,0.0};
  seeds[0].sample_count=101; seeds[0].segment_count=1;
  std::vector<Segment> segments(kMaxSegments);
  segments[0]={seeds[0].start,1.0,0.0,0.0,100};
  for(const auto& footprint:footprints) for(bool graph:{false,true}) {
    CHECK(!CollisionChecker(map,false).validatePath(
        {seeds[0].start,seeds[0].goal},footprint,0.0005).collision);
    device.prepare(footprint,1,128,false,graph,0.01);
    // A 2 mm clearance is feasible despite the 10 mm broad sweep margin.
    CHECK(!device.evaluate(seeds,segments)[0].collision);
    CHECK(!device.evaluate(seeds,segments)[0].collision);
    // Moving 3 mm into the wall must still be rejected.
    auto blocked=seeds; auto blocked_segments=segments;
    blocked[0].start.y-=0.003; blocked[0].goal.y-=0.003;
    blocked_segments[0].start=blocked[0].start;
    CHECK(device.evaluate(blocked,blocked_segments)[0].collision);
  }
  // Free endpoint samples cannot hide a collision inside a rotation/arc.
  // Separately exercise analytic motion and position-linear playback.
  for(bool playback:{false,true}) {
    std::vector<std::uint8_t> obstacle(200*200,0);
    obstacle[(playback?75:64)*200+(playback?75:85)]=254;
    Costmap sweep(200,200,0.01,0.0,0.0,std::move(obstacle));
    DeviceBatch check(sweep,0);
    seeds[0].start={0.5,0.5,0.0}; seeds[0].goal={1.0,1.0,pi/2};
    seeds[0].sample_count=2;
    segments[0]={seeds[0].start,pi/4,2.0,0.0,1};
    Footprint tiny=CircleFootprint{0.001};
    CHECK(!CollisionChecker(sweep,false).check(seeds[0].start,tiny).collision);
    CHECK(!CollisionChecker(sweep,false).check(seeds[0].goal,tiny).collision);
    check.prepare(tiny,1,2,false,true,0.8);
    CHECK(check.evaluate(seeds,segments)[0].collision);
  }
}

void parity(bool uniform_tiles=false) {
  std::vector<std::uint8_t> cells(40*40,0);
  for(int y=0;y<40;++y) for(int x=0;x<40;++x) {
    const auto hash=(x*73+y*137)%29;
    if(hash==0) cells[y*40+x]=254;
    if(hash==1) cells[y*40+x]=255;
    if(hash==2) cells[y*40+x]=253;
    if(hash==3) cells[y*40+x]=100;
    if(uniform_tiles) cells[y*40+x]=std::vector<std::uint8_t>{0,42,253,254,255}[(x/8+y/8)%5];
  }
  Costmap map(40,40,0.1,-2.0,-2.0,std::move(cells));
  cuda_detail::DeviceBatch device(map,0);
  const PolygonFootprint rectangle{{{-0.2,-0.1},{0.2,-0.1},{0.2,0.1},{-0.2,0.1}}};
  const PolygonFootprint concave{{{-0.3,-0.2},{0.3,-0.2},{0.3,0.0},{0.0,0.0},{0.0,0.3},{-0.3,0.3}}};
  const MultiPolygonFootprint multi{{rectangle,PolygonFootprint{{{0.3,-0.05},{0.5,-0.05},{0.5,0.05},{0.3,0.05}}}}};
  PolygonFootprint clockwise=rectangle;
  std::reverse(clockwise.points.begin(),clockwise.points.end());
  PolygonFootprint many_vertices;
  for(int i=0;i<96;++i) {
    const double angle=2*pi*i/96;
    many_vertices.points.push_back({0.15+0.32*std::cos(angle),-0.08+0.07*std::sin(angle)});
  }
  const PolygonFootprint triangle{{{-0.31,-0.02},{0.43,0.01},{-0.17,0.09}}};
  const PolygonFootprint collinear{{{-0.2,-0.1},{0.0,-0.1},{0.2,-0.1},{0.2,0.1},{-0.2,0.1}}};
  const std::vector<Footprint> footprints{CircleFootprint{0.13},rectangle,clockwise,
      concave,multi,many_vertices,triangle,collinear};
  std::vector<cuda_detail::Seed> seeds(512);
  std::vector<cuda_detail::Segment> segments(seeds.size()*cuda_detail::kMaxSegments);
  for(std::size_t i=0;i<seeds.size();++i) {
    seeds[i].start={-2.1+(i%31)*0.137,-2.1+((i*17)%31)*0.137,static_cast<double>(i)*0.117};
    seeds[i].goal=seeds[i].start; seeds[i].sample_count=1;
  }
  for(bool unknown:{false,true}) for(const auto& footprint:footprints) for(bool graph:{false,true}) {
    device.prepare(footprint,512,16,unknown,graph);
    const auto checks=device.evaluate(seeds,segments);
    CollisionChecker cpu(map,unknown);
    for(std::size_t i=0;i<seeds.size();++i) {
      const auto expected=cpu.check(seeds[i].start,footprint);
      CHECK(static_cast<bool>(checks[i].collision)==expected.collision);
      // Native multipolygon checking stops after the first colliding part.
      if(!expected.collision) CHECK(checks[i].max_cost==expected.max_cost);
    }
    CHECK(device.graphReplayed()==graph);
  }
}

void convexContacts() {
  // SAT must retain contacts at an edge or vertex, including clockwise input.
  std::vector<std::uint8_t> cells(40*40,0); cells[20*40+20]=254;
  Costmap map(40,40,0.05,0.0,0.0,std::move(cells));
  cuda_detail::DeviceBatch device(map,0);
  const PolygonFootprint box{{{-.2,-.1},{.2,-.1},{.2,.1},{-.2,.1}}};
  const PolygonFootprint tip{{{-.2,-.1},{.2,0.0},{-.2,.1}}};
  for(auto footprint:{box,tip}) for(bool clockwise:{false,true}) {
    if(clockwise) std::reverse(footprint.points.begin(),footprint.points.end());
    std::vector<cuda_detail::Seed> seeds(3);
    std::vector<cuda_detail::Segment> segments(3*cuda_detail::kMaxSegments);
    for(int i=0;i<3;++i) {
      seeds[i].start={.8+(i-1)*1e-7,1.025,0.0};
      seeds[i].goal=seeds[i].start; seeds[i].sample_count=1;
    }
    for(bool graph:{false,true}) {
      device.prepare(footprint,3,2,false,graph);
      const auto checks=device.evaluate(seeds,segments);
      CHECK(!checks[0].collision); CHECK(checks[1].collision); CHECK(checks[2].collision);
      for(int i=0;i<3;++i)
        CHECK(bool(checks[i].collision)==CollisionChecker(map,false).check(seeds[i].start,footprint).collision);
    }
  }
}

void goalsets() {
  std::vector<std::uint8_t> cells(100*100,0);
  for(int y=45;y<55;++y) for(int x=45;x<55;++x) cells[y*100+x]=254;
  Costmap map(100,100,0.1,0.0,0.0,std::move(cells));
  CudaSeedPlanner planner(map);
  PlanRequest request;
  request.start={1.0,1.0,0.0}; request.footprint=CircleFootprint{0.1};
  request.goals={{-1.0,0.0,0.0},{5.0,5.0,0.0},{3.0,1.0,0.0}};
  CudaSeedConfig config; config.max_planning_time_seconds=5.0;
  auto result=planner.plan(request,config);
  CHECK(result.status==PlannerStatus::SUCCESS && result.goal_index==2);
  CHECK(result.path.back().x==3.0 && result.path.back().y==1.0);
  CHECK(result.cuda.batches==1);
  CHECK(!CollisionChecker(map,false).validatePath(result.path,request.footprint,0.005).collision);
  // Both straight routes are feasible. GoalSet returns the first validated
  // candidate, even when another candidate has a shorter path.
  request.goals={{4.0,1.0,0.0},{2.0,1.0,0.0}};
  result=planner.plan(request,config);
  CHECK(result.status==PlannerStatus::SUCCESS && result.goal_index==0);
  CHECK(result.path.back().x==4.0 && result.cuda.batches==1);
  config.max_evaluated_samples=1;
  result=planner.plan(request,config);
  CHECK(result.status==PlannerStatus::MAX_NODES_EXCEEDED && result.goal_index==-1 && result.path.empty());
  CHECK(result.diagnostics.expanded_nodes<=1);
  config.max_evaluated_samples=20000000;
  CancellationToken token; token.cancel();
  result=planner.plan(request,config,&token);
  CHECK(result.status==PlannerStatus::CANCELLED && result.goal_index==-1);
  request.goals={{5,5,0},{-1,0,0}};
  result=planner.plan(request,config);
  CHECK(result.status==PlannerStatus::GOAL_IN_COLLISION && result.path.empty() && result.goal_index==-1);
  request.goals.assign(257,Pose2D{2,1,0});
  CHECK(planner.plan(request,config).status==PlannerStatus::INVALID_REQUEST);
  request.goals={{2,1,std::numeric_limits<double>::quiet_NaN()}};
  CHECK(planner.plan(request,config).status==PlannerStatus::INVALID_REQUEST);
}
}  // namespace

int main() {
  adaptiveSweep(); parity(); parity(true); convexContacts();
  goalsets();
  Costmap map(160,160,0.05,0.0,0.0,std::vector<std::uint8_t>(160*160,0));
  CudaSeedPlanner planner(map);
  std::cout<<"GPU: "<<planner.deviceName()<<'\n';
  PlanRequest request;
  request.start={1.0,1.0,0.0}; request.goal={5.0,4.0,pi/2};
  request.footprint=CircleFootprint{0.15};
  request.map_revision=2; request.goal_revision=3; request.robot_revision=4;
  CudaSeedConfig config;
  CHECK(config.max_planning_time_seconds==20.0);
  CHECK(config.max_evaluated_samples==20000000);
  CHECK(config.search_max_states==1000000);
  // Even with all 64 batches allowed, the first valid batch must return.
  config.max_batches=64;
  const auto curved=planner.plan(request,config);
  valid(map,request,curved);
  CHECK(curved.diagnostics.in_place_rotation_count==0);
  CHECK(curved.cuda.graph_replays>0);
  CHECK(!curved.cuda.systematic_search_used);
  CHECK(curved.cuda.batches==1);
  config.max_batches=8;
  config.in_place_rotation_penalty=0.0;
  const auto cheap_rotation=planner.plan(request,config);
  valid(map,request,cheap_rotation);
  CHECK(cheap_rotation.diagnostics.in_place_rotation_count>0);
  config.in_place_rotation_penalty=4.0;
  config.use_cuda_graph=false;
  const auto eager=planner.plan(request,config);
  valid(map,request,eager);
  CHECK(eager.path.size()==curved.path.size());
  for(std::size_t i=0;i<eager.path.size();++i) {
    CHECK(eager.path[i].x==curved.path[i].x);
    CHECK(eager.path[i].y==curved.path[i].y);
    CHECK(eager.path[i].yaw==curved.path[i].yaw);
  }
  CHECK(eager.cuda.graph_replays==0);
  // Reuse the same CUDA graph layout after changing footprint bytes and goals.
  request.footprint=CircleFootprint{0.28}; request.goal={5.5,3.0,0.3};
  config.use_cuda_graph=true;
  valid(map,request,planner.plan(request,config));
  config.allow_in_place_rotation=false;
  valid(map,request,planner.plan(request,config));

  CancellationToken cancelled; cancelled.cancel();
  CHECK(planner.plan(request,config,&cancelled).status==PlannerStatus::CANCELLED);
  config.max_planning_time_seconds=1e-12;
  const auto timeout=planner.plan(request,config);
  CHECK(timeout.status==PlannerStatus::TIMEOUT); CHECK(timeout.diagnostics.total_time_ms>0.0);
  config.max_planning_time_seconds=10.0;
  config.minimum_turning_radius=std::numeric_limits<double>::quiet_NaN();
  CHECK(planner.plan(request,config).status==PlannerStatus::INVALID_REQUEST);
  config.minimum_turning_radius=0.4;
  auto invalid=request; invalid.goal.x=100;
  CHECK(planner.plan(invalid,config).status==PlannerStatus::GOAL_OUT_OF_BOUNDS);
  invalid=request; invalid.start.x=0.01;
  CHECK(planner.plan(invalid,config).status==PlannerStatus::START_IN_COLLISION);
  invalid=request; invalid.goal.yaw=std::numeric_limits<double>::infinity();
  CHECK(planner.plan(invalid,config).status==PlannerStatus::INVALID_REQUEST);
  invalid=request;
  invalid.footprint=MultiPolygonFootprint{std::vector<PolygonFootprint>(1025,
      PolygonFootprint{{{-0.1,-0.1},{0.1,-0.1},{0.1,0.1},{-0.1,0.1}}})};
  CHECK(planner.plan(invalid,config).status==PlannerStatus::INVALID_REQUEST);
  bool rejected=false;
  try { CudaSeedPlanner absent(map,-1); } catch(const std::invalid_argument&) { rejected=true; }
  CHECK(rejected);

  // A circle can rotate in this chamber, but a radius-0.4 translating turn cannot.
  Costmap chamber(12,12,0.05,0.0,0.0,std::vector<std::uint8_t>(144,0));
  CudaSeedPlanner turn_planner(chamber);
  request.start={0.3,0.3,0.0}; request.goal={0.3,0.3,pi/2}; request.footprint=CircleFootprint{0.12};
  config.allow_in_place_rotation=true;
  const auto turn=turn_planner.plan(request,config);
  valid(chamber,request,turn); CHECK(turn.diagnostics.in_place_rotation_count>0);
  config.allow_in_place_rotation=false; config.max_batches=2;
  const auto forbidden=turn_planner.plan(request,config);
  CHECK(forbidden.status==PlannerStatus::NO_PATH); CHECK(forbidden.path.empty());

  // Sweep collision: the elongated body fits at both endpoints, not at 45 deg.
  std::vector<std::uint8_t> sweep_cells(20*20,0);
  sweep_cells[14*20+14]=254;
  Costmap sweep_map(20,20,0.05,0.0,0.0,std::move(sweep_cells));
  CudaSeedPlanner sweep_planner(sweep_map);
  request.start={0.5,0.5,0.0}; request.goal={0.5,0.5,pi/2};
  request.footprint=PolygonFootprint{{{-0.32,-0.035},{0.32,-0.035},{0.32,0.035},{-0.32,0.035}}};
  CHECK(!CollisionChecker(sweep_map,false).check(request.start,request.footprint).collision);
  CHECK(!CollisionChecker(sweep_map,false).check(request.goal,request.footprint).collision);
  cuda_detail::DeviceBatch sweep_device(sweep_map,0);
  sweep_device.prepare(request.footprint,1,256,false,true);
  std::vector<cuda_detail::Seed> sweep_seeds(1);
  sweep_seeds[0].start=request.start; sweep_seeds[0].goal=request.goal;
  sweep_seeds[0].sample_count=129; sweep_seeds[0].segment_count=1;
  std::vector<cuda_detail::Segment> sweep_segments(cuda_detail::kMaxSegments);
  sweep_segments[0]={request.start,0.0,0.0,pi/2,128};
  CHECK(sweep_device.evaluate(sweep_seeds,sweep_segments)[0].collision==1);
  config.allow_in_place_rotation=true;
  const auto swept=sweep_planner.plan(request,config);
  CHECK(swept.status==PlannerStatus::NO_PATH || swept.status==PlannerStatus::SUCCESS);
  if(swept.status==PlannerStatus::SUCCESS) valid(sweep_map,request,swept);

  // Forward-only cannot back out of a corridor at the start heading; reverse can.
  Costmap corridor(80,10,0.05,0.0,0.0,std::vector<std::uint8_t>(800,0));
  CudaSeedPlanner reverse_planner(corridor);
  request.start={2.5,0.25,0.0}; request.goal={1.0,0.25,0.0}; request.footprint=CircleFootprint{0.12};
  config.allow_in_place_rotation=false; config.allow_reverse=true;
  const auto reverse=reverse_planner.plan(request,config);
  valid(corridor,request,reverse); CHECK(reverse.diagnostics.reverse_count>0);
  config.allow_reverse=false;
  CHECK(reverse_planner.plan(request,config).status==PlannerStatus::NO_PATH);

  // The established public API shares these movement policies and error enums.
  HybridAStar public_planner(corridor);
  PlannerConfig public_config;
  CHECK(public_config.allow_in_place_rotation); CHECK(!public_config.allow_reverse);
  public_config.allow_in_place_rotation=false;
  CHECK(public_planner.plan(request,public_config).status==PlannerStatus::NO_PATH);
  public_config.allow_reverse=true;
  const auto public_reverse=public_planner.plan(request,public_config);
  CHECK(public_reverse.status==PlannerStatus::SUCCESS);
  CHECK(public_reverse.diagnostics.reverse_count>0);
  CHECK(!CollisionChecker(corridor,false).validatePath(public_reverse.path,request.footprint,0.005).collision);
  public_config.max_expanded_nodes=1;
  CHECK(public_planner.plan(request,public_config).status==PlannerStatus::MAX_NODES_EXCEEDED);

  // A fully separating wall must never produce a partial or colliding success.
  std::vector<std::uint8_t> blocked_cells(80*80,0);
  for(int y=0;y<80;++y) blocked_cells[y*80+40]=254;
  Costmap blocked(80,80,0.05,0.0,0.0,std::move(blocked_cells));
  CudaSeedPlanner blocked_planner(blocked);
  request.start={1.0,1.0,0.0}; request.goal={3.0,1.0,0.0};
  config.allow_in_place_rotation=true;
  const auto no_path=blocked_planner.plan(request,config);
  CHECK(no_path.status==PlannerStatus::NO_PATH); CHECK(no_path.path.empty());
  config.max_samples_per_seed=16;
  const auto oversized=blocked_planner.plan(request,config);
  CHECK(oversized.status==PlannerStatus::NO_PATH); CHECK(oversized.cuda.oversized_seeds>0);

  // The two-wall route requires going down and then back up. The carried part
  // reaches 0.8 m from the base, so a centre-point or chassis-only check is wrong.
  std::vector<std::uint8_t> maze_cells(160*240,0);
  for(int y=78;y<160;++y) for(int x=145;x<148;++x) maze_cells[y*240+x]=254;
  for(int y=0;y<100;++y) for(int x=85;x<88;++x) maze_cells[y*240+x]=254;
  Costmap maze(240,160,0.05,-2.0,0.0,std::move(maze_cells));
  CudaSeedPlanner maze_planner(maze);
  request.start={6.55486,5.55,-pi}; request.goal={0.656,4.54,-pi/2};
  request.footprint=MultiPolygonFootprint{{
      PolygonFootprint{{{-0.35,-0.27},{0.35,-0.27},{0.35,0.27},{-0.35,0.27}}},
      PolygonFootprint{{{0.30,-0.08},{0.80,-0.08},{0.80,0.08},{0.30,0.08}}}}};
  config.max_samples_per_seed=4096; config.max_batches=8;
  valid(maze,request,maze_planner.plan(request,config));

  std::vector<std::uint8_t> unknown_cells(80*80,0);
  for(int y=0;y<80;++y) unknown_cells[y*80+40]=255;
  Costmap unknown_map(80,80,0.05,0.0,0.0,std::move(unknown_cells));
  CudaSeedPlanner unknown_planner(unknown_map);
  request.start={1.0,1.0,0.0}; request.goal={3.0,1.0,0.0}; request.footprint=CircleFootprint{0.12};
  config.max_batches=2;
  CHECK(unknown_planner.plan(request,config).status==PlannerStatus::NO_PATH);
  config.allow_unknown=true;
  const auto allowed=unknown_planner.plan(request,config);
  CHECK(allowed.status==PlannerStatus::SUCCESS);
  CHECK(!CollisionChecker(unknown_map,true).validatePath(allowed.path,request.footprint,0.005).collision);
  std::cout<<"CUDA collision parity and planning contracts passed\n";
}
