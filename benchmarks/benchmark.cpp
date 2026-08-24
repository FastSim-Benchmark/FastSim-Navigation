#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <sys/resource.h>
#include <vector>

#include "fastsim/se2/hybrid_astar.hpp"

using namespace fastsim::se2;

struct Stats { double median; double p95; double minimum; double maximum; };

Stats stats(std::vector<double> values) {
  std::sort(values.begin(),values.end());
  return {values[values.size()/2],
          values[static_cast<std::size_t>(std::ceil(values.size()*0.95))-1],
          values.front(),values.back()};
}

struct Samples {
  std::vector<double> total;
  std::vector<double> obstacle;
  std::vector<double> search;
  std::vector<double> kinematic;
  std::vector<double> collision;
  std::vector<double> analytic;
  std::vector<double> smoothing;
  std::vector<double> expanded;
  std::vector<double> generated;
  std::vector<double> checks;
  std::vector<double> path_length;
  std::vector<double> reverse_count;
  std::vector<double> direction_switch_count;
};

void add(Samples& samples,const PlannerResult& result) {
  samples.total.push_back(result.diagnostics.total_time_ms);
  samples.obstacle.push_back(result.diagnostics.obstacle_heuristic_time_ms);
  samples.search.push_back(result.diagnostics.search_time_ms);
  samples.kinematic.push_back(result.diagnostics.kinematic_heuristic_time_ms);
  samples.collision.push_back(result.diagnostics.collision_check_time_ms);
  samples.analytic.push_back(result.diagnostics.analytic_expansion_time_ms);
  samples.smoothing.push_back(result.diagnostics.smoothing_time_ms);
  samples.expanded.push_back(static_cast<double>(result.diagnostics.expanded_nodes));
  samples.generated.push_back(static_cast<double>(result.diagnostics.generated_nodes));
  samples.checks.push_back(static_cast<double>(result.diagnostics.collision_checks));
  samples.path_length.push_back(result.diagnostics.path_length);
  samples.reverse_count.push_back(static_cast<double>(result.diagnostics.reverse_count));
  samples.direction_switch_count.push_back(
      static_cast<double>(result.diagnostics.direction_switch_count));
}

void emitStats(const char* name,const std::vector<double>& values) {
  const auto result=stats(values);
  std::cout<<'"'<<name<<"\":{\"median\":"<<result.median
           <<",\"p95\":"<<result.p95<<",\"min\":"<<result.minimum
           <<",\"max\":"<<result.maximum<<'}';
}

void emitSamples(const Samples& samples) {
  std::cout<<'{';
  emitStats("total_ms",samples.total); std::cout<<',';
  emitStats("obstacle_heuristic_ms",samples.obstacle); std::cout<<',';
  emitStats("search_ms",samples.search); std::cout<<',';
  emitStats("kinematic_heuristic_ms",samples.kinematic); std::cout<<',';
  emitStats("collision_ms",samples.collision); std::cout<<',';
  emitStats("analytic_ms",samples.analytic); std::cout<<',';
  emitStats("smoothing_ms",samples.smoothing); std::cout<<',';
  emitStats("expanded_nodes",samples.expanded); std::cout<<',';
  emitStats("generated_nodes",samples.generated); std::cout<<',';
  emitStats("collision_checks",samples.checks); std::cout<<',';
  emitStats("path_length_m",samples.path_length); std::cout<<',';
  emitStats("reverse_count",samples.reverse_count); std::cout<<',';
  emitStats("direction_switch_count",samples.direction_switch_count);
  std::cout<<'}';
}

std::vector<std::uint8_t> makeCells(std::size_t size,bool sparse) {
  std::vector<std::uint8_t> cells(size*size,0);
  if(!sparse) return cells;
  for(std::size_t y=4;y+4<size;++y) {
    for(std::size_t x=4;x+4<size;++x) {
      const auto diagonal_distance=std::abs(static_cast<long>(x)-static_cast<long>(y));
      const auto hash=(x*73856093ULL)^(y*19349663ULL);
      if(diagonal_distance>12 && hash%100<7) cells[y*size+x]=254;
    }
  }
  return cells;
}

int main(int argc,char** argv) {
  const int runs=argc>1?std::stoi(argv[1]):30;
  const int warmups=argc>2?std::stoi(argv[2]):5;
  if(runs<=0||warmups<0) return 1;
  std::cout<<"{\"runs\":"<<runs<<",\"warmups\":"<<warmups
           <<",\"seed\":0,\"yaw_bins\":72,\"cases\":[";
  bool first_case=true;
  for(std::size_t size:{200U,400U,800U}) {
    for(bool sparse:{false,true}) {
      for(bool polygon:{false,true}) {
        for(bool reverse:{false,true}) {
          Costmap map(size,size,0.05,0.0,0.0,makeCells(size,sparse));
          HybridAStar planner(map); PlannerConfig config;
          config.angle_bins=72;
          config.allow_reverse=reverse;
          config.position_tolerance=0.1; config.yaw_tolerance=0.1;
          config.analytic_expansion_ratio=1.0;
          config.analytic_expansion_max_length=100.0;
          config.collision_check_step=0.025;
          config.path_output_spacing=0.05;
          config.smooth_path=false;
          config.max_planning_time_seconds=10.0;
          PlanRequest request; request.start={0.5,0.5,0.7853981633974483};
          request.goal={size*0.05-0.5,size*0.05-0.5,0.7853981633974483};
          if(polygon) {
            request.footprint=PolygonFootprint{{
                {-0.15,-0.10},{0.15,-0.10},{0.15,0.10},{-0.15,0.10}}};
          } else {
            request.footprint=CircleFootprint{0.15};
          }
          for(int i=0;i<warmups;++i) {
            request.map_revision=1;
            const auto result=planner.plan(request,config);
            if(result.status!=PlannerStatus::SUCCESS) return 2;
          }
          Samples warm,cold;
          for(int i=0;i<runs;++i) {
            request.map_revision=1; const auto result=planner.plan(request,config);
            if(result.status!=PlannerStatus::SUCCESS) {
              return 3;
            }
            add(warm,result);
          }
          for(int i=0;i<runs;++i) {
            request.map_revision=static_cast<std::uint64_t>(i+2);
            const auto result=planner.plan(request,config);
            if(result.status!=PlannerStatus::SUCCESS) {
              return 4;
            }
            add(cold,result);
          }
          if(!first_case) {
            std::cout<<',';
          }
          first_case=false;
          std::cout<<"{\"size\":"<<size<<",\"density\":\""
                   <<(sparse?"sparse_7pct":"empty")<<"\",\"footprint\":\""
                   <<(polygon?"polygon":"circle")<<"\",\"motion_model\":\""
                   <<(reverse?"reeds_shepp":"dubins")<<"\",\"warm\":";
          emitSamples(warm); std::cout<<",\"cold\":"; emitSamples(cold);
          std::cout<<'}';
        }
      }
    }
  }
  struct rusage usage {};
  const auto peak_rss_kib = getrusage(RUSAGE_SELF, &usage) == 0 ? usage.ru_maxrss : -1;
  std::cout<<"],\"peak_rss_kib\":"<<peak_rss_kib<<"}\n"; return 0;
}
