#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include "continuous_path.hpp"

using namespace fastsim::se2;
#define CHECK(x) do { if(!(x)) { std::cerr << __LINE__ << ": " << #x << '\n'; std::abort(); } } while(false)

std::vector<Pose2D> samples(const std::vector<PathSegment>& segments) {
  std::vector<Pose2D> out{segments.front().start};
  for(const auto& s:segments) for(std::uint32_t i=1;i<=s.sample_count;++i)
    out.push_back(samplePathSegment(s,static_cast<double>(i)/s.sample_count));
  return out;
}
std::vector<PathSegment> route(double curvature,int direction=1) {
  PathSegment first{{2,2,direction>0?0:3.141592653589793},static_cast<double>(direction),0,0,100,{}};
  PathSegment second{samplePathSegment(first,1),direction*0.7,curvature,0,200,{}};
  return {first,second};
}
int main() {
  Costmap map(600,600,0.01,0,0,std::vector<std::uint8_t>(360000,0));
  CollisionChecker checker(map);
  const CircleFootprint footprint{0.01};
  for(int direction:{1,-1}) {
    auto segments=route(1.4,direction);auto path=samples(segments);
    const auto start=path.front(),goal=path.back();
    auto report=preferContinuousPath(segments,path,checker,footprint,0.01,0.005,0.4,4096,[]{return false;});
    CHECK(report.blends==1);CHECK(report.stops==0);CHECK(segments.size()==3);
    CHECK(std::hypot(path.front().x-start.x,path.front().y-start.y)<1e-12);
    CHECK(std::hypot(path.back().x-goal.x,path.back().y-goal.y)<1e-12);
    CHECK(!checker.validatePath(path,footprint,0.001).collision);
    const auto& blend=segments[1];CHECK(blend.control_points.size()==8);
    // Independent chord/heading estimate must respect the requested radius.
    auto previous=samplePathSegment(blend,0);
    for(int i=1;i<=2000;++i) {
      const auto current=samplePathSegment(blend,i/2000.0);
      const double distance=std::hypot(current.x-previous.x,current.y-previous.y);
      CHECK(std::abs(normalizeYaw(current.yaw-previous.yaw))/distance<=2.5+1e-4);
      previous=current;
    }
  }
  auto original=route(2.5);const auto original_path=samples(original);
  auto segments=original;auto path=original_path;
  auto report=preferContinuousPath(segments,path,checker,footprint,.01,.005,.4,4096,[]{return true;});
  CHECK(report.budget_exhausted);CHECK(report.blends==0);CHECK(report.stops==1);
  CHECK(path.size()==original_path.size());CHECK(segments.size()==original.size());
  for(std::size_t i=0;i<path.size();++i) CHECK(path[i].x==original_path[i].x && path[i].y==original_path[i].y);

  // A narrow admitted corridor follows the original straight/arc. The larger
  // radius candidate cannot cut across blocked space to avoid its stop.
  std::vector<std::uint8_t> cells(360000,254);
  for(auto p:original_path) {
    const int x=static_cast<int>(p.x/.01),y=static_cast<int>(p.y/.01);
    for(int dy=-3;dy<=3;++dy) for(int dx=-3;dx<=3;++dx) cells[(y+dy)*600+x+dx]=0;
  }
  Costmap narrow(600,600,.01,0,0,std::move(cells));CollisionChecker narrow_checker(narrow);
  CHECK(!narrow_checker.validatePath(original_path,footprint,.001).collision);
  segments=original;path=original_path;
  report=preferContinuousPath(segments,path,narrow_checker,footprint,.01,.005,.4,4096,[]{return false;});
  CHECK(report.stops==1);CHECK(report.blends==0);CHECK(report.collision_rejections>0);
  CHECK(!narrow_checker.validatePath(path,footprint,.001).collision);
  CHECK(path.size()==original_path.size());

  segments=route(1.4);path=samples(segments);
  report=preferContinuousPath(segments,path,checker,footprint,.01,.005,.4,2,[]{return false;});
  CHECK(report.budget_exhausted);CHECK(report.blends==0);CHECK(segments.size()==2);

  PathSegment straight{{2,2,0},1,0,0,100,{}};
  PathSegment rotation{samplePathSegment(straight,1),0,0,.5,100,{}};
  segments={straight,rotation};path=samples(segments);
  report=preferContinuousPath(segments,path,checker,footprint,.01,.005,.4,4096,[]{return false;});
  CHECK(report.stops==1);CHECK(report.blends==0);CHECK(segments.size()==2);
  std::cout << "continuity geometry, collision, reverse and budget checks passed\n";
}
