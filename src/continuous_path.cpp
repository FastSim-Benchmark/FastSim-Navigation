#include "continuous_path.hpp"
#include "cuda_trajectory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fastsim::se2 {
namespace {
constexpr double pi=3.14159265358979323846;
using Points=std::vector<Point2D>;
Point2D add(Point2D a,Point2D b) { return {a.x+b.x,a.y+b.y}; }
Point2D mul(Point2D a,double s) { return {a.x*s,a.y*s}; }
Point2D sub(Point2D a,Point2D b) { return add(a,mul(b,-1)); }
double norm(Point2D a) { return std::hypot(a.x,a.y); }
double dot(Point2D a,Point2D b) { return a.x*b.x+a.y*b.y; }
Points derivative(const Points& p) {
  Points out;
  for(std::size_t i=1;i<p.size();++i) out.push_back(mul(sub(p[i],p[i-1]),p.size()-1));
  return out;
}
Point2D evaluate(Points p,double t) {
  for(std::size_t n=p.size();n>1;--n)
    for(std::size_t i=0;i+1<n;++i) p[i]=add(mul(p[i],1-t),mul(p[i+1],t));
  return p.front();
}
std::pair<Points,Points> split(Points p) {
  Points a{p.front()},b{p.back()};
  for(std::size_t n=p.size();n>1;--n) {
    for(std::size_t i=0;i+1<n;++i) p[i]=mul(add(p[i],p[i+1]),0.5);
    a.push_back(p.front()); b.push_back(p[n-2]);
  }
  std::reverse(b.begin(),b.end()); return {a,b};
}
struct Bounds { double speed=0,angular=0,curvature=0; bool regular=true; };
void boundDerivatives(const Points& v,const Points& a,int depth,Bounds& out) {
  if(depth) {
    const auto vv=split(v),aa=split(a);
    boundDerivatives(vv.first,aa.first,depth-1,out);
    boundDerivatives(vv.second,aa.second,depth-1,out); return;
  }
  auto axis=evaluate(v,0.5); const double n=norm(axis);
  if(n<1e-12) { out.regular=false; return; }
  axis=mul(axis,1/n);
  double lo=std::numeric_limits<double>::infinity(),hi=0,cross=0;
  for(auto x:v) { lo=std::min(lo,dot(x,axis)); hi=std::max(hi,norm(x)); }
  // A Bernstein product is in the hull of pairwise control-point products.
  for(auto x:v) for(auto y:a) cross=std::max(cross,std::abs(x.x*y.y-x.y*y.x));
  if(lo<=1e-12) { out.regular=false; return; }
  out.speed=std::max(out.speed,hi);
  out.angular=std::max(out.angular,cross/(lo*lo));
  out.curvature=std::max(out.curvature,cross/(lo*lo*lo));
}
PathSegment trim(const PathSegment& s,double begin,double end,double radius,double step) {
  auto out=s; out.start=samplePathSegment(s,begin); out.length=s.length*(end-begin);
  out.rotation=s.rotation*(end-begin);
  const double angle=out.rotation?out.rotation:out.length*out.curvature;
  out.sample_count=static_cast<std::uint32_t>(std::max(1.0,std::ceil(std::max(
      (std::abs(out.length)+radius*std::abs(angle))/step,std::abs(angle)/(pi/36)))));
  return out;
}
PathSegment bridge(const PathSegment& left,const PathSegment& right,double cut) {
  const auto a=samplePathSegment(left,1-cut/std::abs(left.length));
  const auto b=samplePathSegment(right,cut/std::abs(right.length));
  const double length=std::copysign(2*cut,left.length);
  auto derivatives=[&](Pose2D p,double k) {
    Point2D tangent{std::cos(p.yaw),std::sin(p.yaw)},normal{-std::sin(p.yaw),std::cos(p.yaw)};
    return std::array<Point2D,3>{mul(tangent,length),mul(normal,length*length*k),
                                mul(tangent,-length*length*length*k*k)};
  };
  const auto da=derivatives(a,left.curvature),db=derivatives(b,right.curvature);
  Points p(8); p[0]={a.x,a.y}; p[7]={b.x,b.y};
  p[1]=add(p[0],mul(da[0],1.0/7));
  p[2]=add(sub(mul(p[1],2),p[0]),mul(da[1],1.0/42));
  p[3]=add(add(sub(mul(p[2],3),mul(p[1],3)),p[0]),mul(da[2],1.0/210));
  p[6]=sub(p[7],mul(db[0],1.0/7));
  p[5]=add(sub(mul(p[6],2),p[7]),mul(db[1],1.0/42));
  p[4]=sub(add(sub(p[7],mul(p[6],3)),mul(p[5],3)),mul(db[2],1.0/210));
  PathSegment out{a,length,0,0,1,{}}; out.control_points=std::move(p); return out;
}
Footprint padded(const Footprint& footprint,double margin) {
  if(const auto* circle=std::get_if<CircleFootprint>(&footprint)) return CircleFootprint{circle->radius+margin};
  // Local boxes conservatively contain each polygon plus the swept margin.
  // Keeping separate components avoids filling gaps between payload components.
  auto box=[&](const PolygonFootprint& polygon) {
    double x0=INFINITY,y0=INFINITY,x1=-INFINITY,y1=-INFINITY;
    for(auto p:polygon.points) { x0=std::min(x0,p.x);x1=std::max(x1,p.x);y0=std::min(y0,p.y);y1=std::max(y1,p.y); }
    return PolygonFootprint{{{x0-margin,y0-margin},{x1+margin,y0-margin},
                              {x1+margin,y1+margin},{x0-margin,y1+margin}}};
  };
  if(const auto* poly=std::get_if<PolygonFootprint>(&footprint)) return box(*poly);
  MultiPolygonFootprint out;
  for(const auto& poly:std::get<MultiPolygonFootprint>(footprint).polygons) out.polygons.push_back(box(poly));
  return out;
}
bool sample(const std::vector<PathSegment>& segments,std::vector<Pose2D>& path,std::size_t maximum) {
  std::size_t count=1;
  for(const auto& s:segments) { if(count>maximum || s.sample_count>maximum-count) return false; count+=s.sample_count; }
  std::vector<Pose2D> out; out.reserve(count); out.push_back(segments.front().start);
  for(const auto& s:segments) for(std::uint32_t j=1;j<=s.sample_count;++j)
    out.push_back(samplePathSegment(s,static_cast<double>(j)/s.sample_count));
  path=std::move(out); return true;
}
std::uint32_t stops(const std::vector<PathSegment>& segments) {
  std::uint32_t count=0;
  for(std::size_t i=1;i<segments.size();++i) {
    const auto& a=segments[i-1];const auto& b=segments[i];
    if(!a.control_points.empty()||!b.control_points.empty()) continue;
    if(a.length*b.length>0 && a.curvature==b.curvature) continue;
    if(a.rotation*b.rotation>0) continue;
    ++count;
  }
  return count;
}
bool blend(std::vector<PathSegment>& segments,std::vector<Pose2D>& path,
           const CollisionChecker& checker,const Footprint& expanded,double radius,double step,
           double minimum_radius,std::size_t maximum,const std::function<bool()>& stopped,
           ContinuityResult& report) {
  std::vector<PathSegment> output;
  auto current=segments.front();
  std::uint32_t accepted=0;
  for(std::size_t i=1;i<segments.size();++i) {
    if(stopped()) { report.budget_exhausted=true; return false; }
    const auto& next=segments[i];
    bool joined=false;
    if(current.length*next.length>0 && current.curvature!=next.curvature) {
      const double initial=std::min({std::abs(current.length)*0.45,std::abs(next.length)*0.45,minimum_radius});
      for(int attempt=0;attempt<3 && !joined;++attempt) {
        if(stopped()) { report.budget_exhausted=true; return false; }
        const double cut=initial/std::pow(2.0,attempt);
        if(cut<1e-4) { ++report.geometry_rejections; break; }
        auto candidate=bridge(current,next,cut);
        const auto v=derivative(candidate.control_points);
        const Point2D axis{std::cos(candidate.start.yaw),std::sin(candidate.start.yaw)};
        const double direction=candidate.length>0?1:-1;
        if(std::any_of(v.begin(),v.end(),[&](Point2D p){return direction*dot(p,axis)<=1e-12;})) {
          ++report.geometry_rejections; continue;
        }
        Bounds bounds; boundDerivatives(v,derivative(v),6,bounds);
        if(!bounds.regular || bounds.curvature>1/minimum_radius) { ++report.geometry_rejections; continue; }
        const double count=std::ceil(std::max((bounds.speed+radius*bounds.angular)/step,bounds.angular/(pi/36)));
        if(!std::isfinite(count)||count>maximum) { report.budget_exhausted=true; continue; }
        candidate.sample_count=static_cast<std::uint32_t>(std::max(1.0,count));
        bool collision=false;
        for(std::uint32_t j=0;j<=candidate.sample_count;++j) {
          if(stopped()) { report.budget_exhausted=true; return false; }
          if(checker.checkValidated(samplePathSegment(candidate,static_cast<double>(j)/candidate.sample_count),expanded).collision) {
            collision=true; break;
          }
        }
        if(collision) { ++report.collision_rejections; continue; }
        output.push_back(trim(current,0,1-cut/std::abs(current.length),radius,step));
        output.push_back(std::move(candidate));
        current=trim(next,cut/std::abs(next.length),1,radius,step);
        joined=true; ++accepted;
      }
    }
    if(!joined) { output.push_back(current); current=next; }
  }
  output.push_back(current);
  if(!sample(output,path,maximum)) { report.budget_exhausted=true; return false; }
  segments=std::move(output);report.blends=accepted;report.stops=stops(segments);return true;
}
}

Pose2D samplePathSegment(const PathSegment& s,double t) {
  if(!std::isfinite(t)||t<0||t>1) throw std::invalid_argument("segment progress must be in [0,1]");
  if(!s.control_points.empty()) {
    if(s.control_points.size()!=8) throw std::invalid_argument("Bezier segment requires eight control points");
    const auto p=evaluate(s.control_points,t),v=evaluate(derivative(s.control_points),t);
    const double yaw=std::atan2(v.y,v.x)+(s.length<0?pi:0);
    return {p.x,p.y,s.start.yaw+normalizeYaw(yaw-s.start.yaw)};
  }
  const double angle=s.rotation?s.rotation:s.length*s.curvature,half=angle*t/2;
  const double travel=s.length*t*(half?std::sin(half)/half:1);
  return {s.start.x+travel*std::cos(s.start.yaw+half),s.start.y+travel*std::sin(s.start.yaw+half),s.start.yaw+angle*t};
}

ContinuityResult preferContinuousPath(std::vector<PathSegment>& segments,std::vector<Pose2D>& path,
    const CollisionChecker& checker,const Footprint& footprint,double radius,double step,double minimum_radius,
    std::size_t maximum,const std::function<bool()>& stopped,bool enabled) {
  ContinuityResult report; report.stops=stops(segments);
  if(!enabled || segments.size()<2 || !report.stops) return report;
  if(stopped()) { report.budget_exhausted=true;return report; }
  const auto expanded=padded(footprint,step);
  auto refined=segments;auto samples=path;
  if(blend(refined,samples,checker,expanded,radius,step,minimum_radius,maximum,stopped,report)) {
    segments=std::move(refined);path=std::move(samples);
  }
  // Keep the admitted route. Try a wider-radius connection only for a single
  // translating run; never remove reversals or authored rotation transitions.
  const int direction=segments.front().length>0?1:-1;
  if(!report.stops || stopped() || std::any_of(segments.begin(),segments.end(),[&](const PathSegment& s){
       return s.rotation!=0 || s.length*direction<=0;
     })) { report.budget_exhausted=report.budget_exhausted||stopped();return report; }
  double original_length=0;
  for(const auto& s:segments) original_length+=std::abs(s.length);
  for(double factor:{1.4,1.8}) {
    if(stopped()) { report.budget_exhausted=true;break; }
    CudaSeedConfig config;config.minimum_turning_radius=minimum_radius*factor;
    config.max_samples_per_seed=static_cast<std::uint32_t>(maximum);
    cuda_detail::trajectory::SeedBuilder builder(config,radius,step);
    cuda_detail::Seed seed;std::vector<cuda_detail::Segment> native(cuda_detail::kMaxSegments);
    if(!builder.build({path.front(),path.back()},false,direction<0,seed,native.data()) ||
       seed.length>original_length*1.25) continue;
    std::vector<PathSegment> candidate;
    cuda_detail::trajectory::appendSegments(seed,native.data(),candidate);
    if(candidate.empty()) continue;
    std::vector<Pose2D> candidate_path;
    ContinuityResult attempt;
    if(!blend(candidate,candidate_path,checker,expanded,radius,step,minimum_radius,maximum,stopped,attempt)) {
      report.budget_exhausted=report.budget_exhausted||attempt.budget_exhausted;break;
    }
    report.collision_rejections+=attempt.collision_rejections;
    report.geometry_rejections+=attempt.geometry_rejections;
    if(attempt.stops>=report.stops) continue;
    bool collision=false;
    for(auto pose:candidate_path) {
      if(stopped()) { report.budget_exhausted=true;collision=true;break; }
      if(checker.checkValidated(pose,expanded).collision) { ++report.collision_rejections;collision=true;break; }
    }
    if(!collision) {
      segments=std::move(candidate);path=std::move(candidate_path);
      report.blends=attempt.blends;report.stops=attempt.stops;
      if(!report.stops) break;
    }
  }
  return report;
}
}
