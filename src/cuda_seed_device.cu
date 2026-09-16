#include "cuda_seed_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace fastsim::se2::cuda_detail {
namespace {
void checked(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class DeviceScope {
 public:
  explicit DeviceScope(int device) {
    checked(cudaGetDevice(&previous_), "cudaGetDevice");
    checked(cudaSetDevice(device), "cudaSetDevice");
  }
  ~DeviceScope() { (void)cudaSetDevice(previous_); }
 private:
  int previous_{0};
};

template <class T> class Buffer {
 public:
  ~Buffer() { if (data) (void)cudaFree(data); }
  void resize(std::size_t count) {
    if (count == size) return;
    T* replacement = nullptr;
    if (count) checked(cudaMalloc(reinterpret_cast<void**>(&replacement), count * sizeof(T)), "cudaMalloc");
    if (data) (void)cudaFree(data);
    data = replacement;
    size = count;
  }
  void upload(const T* source, std::size_t count, cudaStream_t stream) {
    if (count > size) throw std::logic_error("CUDA buffer capacity exceeded");
    if (count) checked(cudaMemcpyAsync(data, source, count * sizeof(T), cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync upload");
  }
  T* data{nullptr};
  std::size_t size{0};
};

struct Polygon { int first; int count; double radius; };
struct Map {
  const std::uint8_t* cells;
  int width;
  int height;
  double resolution;
  double x;
  double y;
  bool unknown;
  double margin;
};

__device__ double yaw(double value) {
  constexpr double pi = 3.14159265358979323846;
  value = fmod(value + pi, 2.0 * pi);
  if (value < 0.0) value += 2.0 * pi;
  return value - pi;
}

__global__ void rollout(const Seed* seeds, const Segment* segments,
                        Pose2D* poses, int seed_count, int samples, int segment_stride) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= seed_count * samples) return;
  const int seed_index = index / samples, sample = index % samples;
  const auto seed = seeds[seed_index];
  if (sample >= seed.sample_count) return;
  if (sample == 0) { poses[index] = seed.start; return; }
  if (sample == seed.sample_count - 1) { poses[index] = seed.goal; return; }
  int begin = 0;
  for (int i = 0; i < seed.segment_count; ++i) {
    const auto segment = segments[seed_index * segment_stride + i];
    if (sample > segment.end_sample) { begin = segment.end_sample; continue; }
    const double t = static_cast<double>(sample - begin) / (segment.end_sample - begin);
    Pose2D pose = segment.start;
    const double distance = t * segment.length;
    if (segment.rotation != 0.0) {
      pose.yaw = yaw(pose.yaw + t * segment.rotation);
    } else if (segment.curvature == 0.0) {
      pose.x += distance * cos(pose.yaw);
      pose.y += distance * sin(pose.yaw);
    } else {
      const double end_yaw = pose.yaw + distance * segment.curvature;
      pose.x += (sin(end_yaw) - sin(pose.yaw)) / segment.curvature;
      pose.y -= (cos(end_yaw) - cos(pose.yaw)) / segment.curvature;
      pose.yaw = yaw(end_yaw);
    }
    poses[index] = pose;
    return;
  }
}

__device__ Point2D transformed(Point2D p, Pose2D pose, double c, double s) {
  return {pose.x + c * p.x - s * p.y, pose.y + s * p.x + c * p.y};
}
__device__ double cross(Point2D a, Point2D b, Point2D p) {
  return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);
}
__device__ bool onSegment(Point2D p, Point2D a, Point2D b, double eps) {
  return p.x >= fmin(a.x,b.x)-eps && p.x <= fmax(a.x,b.x)+eps &&
         p.y >= fmin(a.y,b.y)-eps && p.y <= fmax(a.y,b.y)+eps;
}
__device__ bool intersects(Point2D a, Point2D b, Point2D c, Point2D d) {
  constexpr double eps = 1e-12;
  const double ab_c=cross(a,b,c), ab_d=cross(a,b,d), cd_a=cross(c,d,a), cd_b=cross(c,d,b);
  if (((ab_c>eps && ab_d<-eps)||(ab_c<-eps && ab_d>eps)) &&
      ((cd_a>eps && cd_b<-eps)||(cd_a<-eps && cd_b>eps))) return true;
  return (fabs(ab_c)<=eps && onSegment(c,a,b,eps)) ||
         (fabs(ab_d)<=eps && onSegment(d,a,b,eps)) ||
         (fabs(cd_a)<=eps && onSegment(a,c,d,eps)) ||
         (fabs(cd_b)<=eps && onSegment(b,c,d,eps));
}
__device__ bool inside(Point2D p, const Point2D* vertices, int count,
                       Pose2D pose, double c, double s) {
  bool result=false;
  Point2D b=transformed(vertices[count-1],pose,c,s);
  for(int i=0;i<count;++i) {
    const Point2D a=transformed(vertices[i],pose,c,s);
    if(fabs(cross(a,b,p))<1e-12 && onSegment(p,a,b,0.0)) return true;
    if(((a.y>p.y)!=(b.y>p.y)) && p.x<(b.x-a.x)*(p.y-a.y)/(b.y-a.y)+a.x) result=!result;
    b=a;
  }
  return result;
}
__device__ bool overlapsCell(const Point2D* vertices, int count, Pose2D pose,
                             double c, double s, double x, double y, double r) {
  const Point2D corners[4]={{x,y},{x+r,y},{x+r,y+r},{x,y+r}};
  for (int i=0;i<4;++i) if(inside(corners[i],vertices,count,pose,c,s)) return true;
  Point2D a=transformed(vertices[count-1],pose,c,s);
  for(int i=0;i<count;++i) {
    const Point2D b=transformed(vertices[i],pose,c,s);
    if(b.x>=x && b.x<=x+r && b.y>=y && b.y<=y+r) return true;
    for(int edge=0;edge<4;++edge)
      if(intersects(a,b,corners[edge],corners[(edge+1)%4])) return true;
    a=b;
  }
  return false;
}

__device__ Check checkPose(Map map, Pose2D pose, Polygon polygon, const Point2D* points) {
  Check result{};
  const double c=cos(pose.yaw),s=sin(pose.yaw);
  double min_x=pose.x-polygon.radius, max_x=pose.x+polygon.radius;
  double min_y=pose.y-polygon.radius, max_y=pose.y+polygon.radius;
  const Point2D* vertices=points+polygon.first;
  if(polygon.count) {
    const Point2D first=transformed(vertices[0],pose,c,s);
    min_x=max_x=first.x; min_y=max_y=first.y;
    for(int i=1;i<polygon.count;++i) {
      const auto p=transformed(vertices[i],pose,c,s);
      min_x=fmin(min_x,p.x); max_x=fmax(max_x,p.x);
      min_y=fmin(min_y,p.y); max_y=fmax(max_y,p.y);
    }
  }
  min_x-=map.margin; min_y-=map.margin; max_x+=map.margin; max_y+=map.margin;
  if(min_x<map.x || min_y<map.y || max_x>map.x+map.width*map.resolution ||
     max_y>map.y+map.height*map.resolution) return {1,254};
  const int x0=static_cast<int>(floor((min_x-map.x)/map.resolution));
  const int y0=static_cast<int>(floor((min_y-map.y)/map.resolution));
  const int x1=min(map.width-1,static_cast<int>(floor((max_x-map.x)/map.resolution)));
  const int y1=min(map.height-1,static_cast<int>(floor((max_y-map.y)/map.resolution)));
  for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) {
    const unsigned int cost=map.cells[y*map.width+x];
    if(!cost) continue;  // Free cells cannot collide or raise the cost.
    const double wx=map.x+x*map.resolution, wy=map.y+y*map.resolution;
    bool overlap;
    if(polygon.count) {
      overlap=overlapsCell(vertices,polygon.count,pose,c,s,wx-map.margin,wy-map.margin,map.resolution+2.0*map.margin);
    } else {
      const double dx=pose.x-fmin(fmax(pose.x,wx),wx+map.resolution);
      const double dy=pose.y-fmin(fmax(pose.y,wy),wy+map.resolution);
      overlap=dx*dx+dy*dy<=(polygon.radius+map.margin)*(polygon.radius+map.margin);
    }
    if(overlap) {
      result.max_cost=max(result.max_cost,cost);
      // Match the native checker: 253 is a soft inscribed cost; 254 is lethal.
      // A colliding candidate will be rejected regardless of its soft score.
      // Stop this pose/component query at the first lethal overlap.
      if(cost==254 || (cost==255 && !map.unknown)) { result.collision=1; return result; }
    }
  }
  return result;
}

__global__ void collisions(Map map, const Seed* seeds, const Pose2D* poses,
                           const Polygon* polygons, const Point2D* points,
                           Check* checks, int seed_count, int samples, int parts) {
  const auto index=static_cast<unsigned long long>(blockIdx.x)*blockDim.x+threadIdx.x;
  const auto pose_count=static_cast<unsigned long long>(seed_count)*samples;
  if(index>=pose_count*parts) return;
  const int pose_index=static_cast<int>(index/parts);
  const int seed=pose_index/samples;
  if(pose_index%samples>=seeds[seed].sample_count) return;
  const auto result=checkPose(map,poses[pose_index],polygons[index%parts],points);
  if(result.collision) atomicOr(&checks[seed].collision,1U);
  if(result.max_cost) atomicMax(&checks[seed].max_cost,result.max_cost);
}
}  // namespace

class DeviceBatch::Impl {
 public:
  Impl(const Costmap& source,int selected): device(selected) {
    int count=0;
    checked(cudaGetDeviceCount(&count),"cudaGetDeviceCount");
    if(selected<0 || selected>=count) throw std::invalid_argument("CUDA device ordinal is unavailable");
    DeviceScope scope(device);
    cudaDeviceProp properties{};
    checked(cudaGetDeviceProperties(&properties,device),"cudaGetDeviceProperties");
    if(properties.major*10+properties.minor<75)
      throw std::runtime_error("CUDA navigation requires compute capability 7.5 or newer");
    device_name=properties.name;
    checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"cudaStreamCreateWithFlags");
    try {
      checked(cudaEventCreate(&begin),"cudaEventCreate");
      checked(cudaEventCreate(&end),"cudaEventCreate");
      cells.resize(4'194'304);
      cells.upload(source.cells().data(),source.cells().size(),stream);
      checked(cudaStreamSynchronize(stream),"costmap upload");
      map={cells.data,static_cast<int>(source.width()),static_cast<int>(source.height()),
           source.resolution(),source.originX(),source.originY(),false,0.0};
    } catch(...) { release(); cells.resize(0); throw; }
  }
  ~Impl() {
    // Buffers are released explicitly while the owning device is current.
    int previous=0;
    (void)cudaGetDevice(&previous); (void)cudaSetDevice(device);
    release();
    cells.resize(0); seeds.resize(0); segments.resize(0); poses.resize(0);
    polygons.resize(0); points.resize(0); checks.resize(0);
    (void)cudaSetDevice(previous);
  }
  void clearGraph() noexcept {
    if(executable) (void)cudaGraphExecDestroy(executable);
    if(graph) (void)cudaGraphDestroy(graph);
    executable=nullptr; graph=nullptr;
  }
  void release() noexcept {
    if(stream) (void)cudaStreamSynchronize(stream);
    clearGraph();
    if(begin) (void)cudaEventDestroy(begin);
    if(end) (void)cudaEventDestroy(end);
    if(stream) (void)cudaStreamDestroy(stream);
    begin=nullptr; end=nullptr; stream=nullptr;
  }
  void launch() {
    checked(cudaMemsetAsync(checks.data,0,checks.size*sizeof(Check),stream),"clear candidate checks");
    const int total=seed_count*sample_count;
    rollout<<<(total+127)/128,128,0,stream>>>(seeds.data,segments.data,poses.data,seed_count,sample_count,segment_stride);
    checked(cudaGetLastError(),"seed rollout launch");
    const auto work=static_cast<unsigned long long>(total)*polygons.size;
    collisions<<<static_cast<unsigned int>((work+127)/128),128,0,stream>>>(
        map,seeds.data,poses.data,polygons.data,points.data,checks.data,seed_count,sample_count,
        static_cast<int>(polygons.size));
    checked(cudaGetLastError(),"footprint collision launch");
  }
  int device;
  std::string device_name;
  cudaStream_t stream{nullptr};
  cudaEvent_t begin{nullptr},end{nullptr};
  cudaGraph_t graph{nullptr};
  cudaGraphExec_t executable{nullptr};
  Buffer<std::uint8_t> cells;
  Buffer<Seed> seeds;
  Buffer<Segment> segments;
  Buffer<Pose2D> poses;
  Buffer<Polygon> polygons;
  Buffer<Point2D> points;
  Buffer<Check> checks;
  Map map{};
  int seed_count{0},sample_count{0},segment_stride{kMaxSegments};
  bool use_graph{false},replayed{false};
  double milliseconds{0.0};
};

DeviceBatch::DeviceBatch(const Costmap& map,int device) {
  if(map.width()>4096 || map.height()>4096 || map.cells().size()>4'194'304)
    throw std::invalid_argument("CUDA costmap exceeds 4096 per dimension or 4194304 cells");
  impl_=std::make_unique<Impl>(map,device);
}
DeviceBatch::~DeviceBatch()=default;

void DeviceBatch::updateCostmap(const Costmap& previous, const Costmap& next) {
  if(next.width()>4096 || next.height()>4096 || next.cells().size()>4'194'304)
    throw std::invalid_argument("CUDA costmap exceeds supported bounds");
  DeviceScope scope(impl_->device);
  const bool same_grid=previous.width()==next.width() && previous.height()==next.height()
      && previous.resolution()==next.resolution() && previous.originX()==next.originX()
      && previous.originY()==next.originY();
  if(same_grid) {
    const auto& old=previous.cells(); const auto& cells=next.cells();
    for(std::size_t i=0;i<cells.size();) {
      if(old[i]==cells[i]) { ++i; continue; }
      const auto first=i++;
      while(i<cells.size() && old[i]!=cells[i]) ++i;
      checked(cudaMemcpyAsync(impl_->cells.data+first,cells.data()+first,i-first,
                              cudaMemcpyHostToDevice,impl_->stream),"costmap patch upload");
    }
  } else {
    impl_->clearGraph();
    impl_->cells.upload(next.cells().data(),next.cells().size(),impl_->stream);
    impl_->map={impl_->cells.data,static_cast<int>(next.width()),static_cast<int>(next.height()),
                next.resolution(),next.originX(),next.originY(),false,0.0};
  }
  checked(cudaStreamSynchronize(impl_->stream),"costmap patch completion");
}

void DeviceBatch::prepare(const Footprint& footprint,int seeds,int samples,bool unknown,bool graph,double margin,int segment_stride) {
  const auto errors=validateFootprint(footprint);
  if(!errors.empty()) throw std::invalid_argument(errors.front());
  if(segment_stride<1 || segment_stride>kMaxSegments)
    throw std::invalid_argument("invalid CUDA segment stride");
  // Systematic search can stage 256 goal connectors (four variants each)
  // plus ten local primitives for one parent. Public seed batches stay <=1024.
  if(seeds<1 || seeds>2048 || samples<2 || samples>16384)
    throw std::invalid_argument("CUDA batch shape exceeds supported bounds");
  if(!std::isfinite(margin)||margin<0.0) throw std::invalid_argument("invalid CUDA sweep margin");
  DeviceScope scope(impl_->device);
  std::vector<Polygon> polygons;
  std::vector<Point2D> points;
  auto add=[&](const PolygonFootprint& polygon) {
    polygons.push_back({static_cast<int>(points.size()),static_cast<int>(polygon.points.size()),0.0});
    points.insert(points.end(),polygon.points.begin(),polygon.points.end());
  };
  if(const auto* circle=std::get_if<CircleFootprint>(&footprint)) polygons.push_back({0,0,circle->radius});
  else if(const auto* polygon=std::get_if<PolygonFootprint>(&footprint)) add(*polygon);
  else for(const auto& part:std::get<MultiPolygonFootprint>(footprint).polygons) add(part);
  if(polygons.size()>1024 || points.size()>100000)
    throw std::invalid_argument("CUDA footprint exceeds 1024 components or 100000 vertices");
  // Keep a valid point address for circle-only batches as well.
  if(points.empty()) points.push_back({0.0,0.0});
  if(impl_->seed_count!=seeds || impl_->sample_count!=samples || impl_->segment_stride!=segment_stride ||
     impl_->polygons.size!=polygons.size() || impl_->points.size!=points.size() ||
     impl_->map.unknown!=unknown || impl_->map.margin!=margin) impl_->clearGraph();
  impl_->seed_count=seeds; impl_->sample_count=samples; impl_->segment_stride=segment_stride;
  impl_->map.unknown=unknown; impl_->map.margin=margin; impl_->use_graph=graph;
  impl_->seeds.resize(seeds); impl_->segments.resize(static_cast<std::size_t>(seeds)*segment_stride);
  impl_->poses.resize(static_cast<std::size_t>(seeds)*samples); impl_->checks.resize(seeds);
  impl_->polygons.resize(polygons.size()); impl_->points.resize(points.size());
  impl_->polygons.upload(polygons.data(),polygons.size(),impl_->stream);
  impl_->points.upload(points.data(),points.size(),impl_->stream);
  checked(cudaStreamSynchronize(impl_->stream),"footprint upload");
}

std::vector<Check> DeviceBatch::evaluate(const std::vector<Seed>& seeds,
                                        const std::vector<Segment>& segments) {
  if(seeds.size()!=static_cast<std::size_t>(impl_->seed_count) ||
     segments.size()!=seeds.size()*impl_->segment_stride)
    throw std::invalid_argument("CUDA candidate buffers must match prepared shape");
  for(const auto& seed:seeds)
    if(seed.sample_count<0 || seed.sample_count>impl_->sample_count ||
       seed.segment_count<0 || seed.segment_count>impl_->segment_stride)
      throw std::invalid_argument("invalid CUDA seed bounds");
  DeviceScope scope(impl_->device);
  impl_->seeds.upload(seeds.data(),seeds.size(),impl_->stream);
  impl_->segments.upload(segments.data(),segments.size(),impl_->stream);
  if(impl_->use_graph && !impl_->executable) {
    checked(cudaStreamSynchronize(impl_->stream),"prepare graph capture");
    checked(cudaStreamBeginCapture(impl_->stream,cudaStreamCaptureModeThreadLocal),"cudaStreamBeginCapture");
    try { impl_->launch(); }
    catch(...) {
      (void)cudaStreamEndCapture(impl_->stream,&impl_->graph);
      impl_->clearGraph(); throw;
    }
    checked(cudaStreamEndCapture(impl_->stream,&impl_->graph),"cudaStreamEndCapture");
    checked(cudaGraphInstantiate(&impl_->executable,impl_->graph,nullptr,nullptr,0),"cudaGraphInstantiate");
  }
  checked(cudaEventRecord(impl_->begin,impl_->stream),"record GPU begin");
  impl_->replayed=impl_->use_graph;
  if(impl_->use_graph) checked(cudaGraphLaunch(impl_->executable,impl_->stream),"cudaGraphLaunch");
  else impl_->launch();
  checked(cudaEventRecord(impl_->end,impl_->stream),"record GPU end");
  std::vector<Check> result(seeds.size());
  checked(cudaMemcpyAsync(result.data(),impl_->checks.data,result.size()*sizeof(Check),
                          cudaMemcpyDeviceToHost,impl_->stream),"candidate result download");
  checked(cudaStreamSynchronize(impl_->stream),"CUDA batch completion");
  float milliseconds=0.0F;
  checked(cudaEventElapsedTime(&milliseconds,impl_->begin,impl_->end),"cudaEventElapsedTime");
  impl_->milliseconds=milliseconds;
  return result;
}

std::vector<Pose2D> DeviceBatch::path(int seed,int count) const {
  if(seed<0 || seed>=impl_->seed_count || count<1 || count>impl_->sample_count)
    throw std::invalid_argument("invalid CUDA path download bounds");
  DeviceScope scope(impl_->device);
  std::vector<Pose2D> result(count);
  checked(cudaMemcpyAsync(result.data(),impl_->poses.data+static_cast<std::size_t>(seed)*impl_->sample_count,
                          result.size()*sizeof(Pose2D),cudaMemcpyDeviceToHost,impl_->stream),"winning path download");
  checked(cudaStreamSynchronize(impl_->stream),"winning path completion");
  return result;
}
std::string DeviceBatch::name() const { return impl_->device_name; }
int DeviceBatch::device() const noexcept { return impl_->device; }
double DeviceBatch::kernelMilliseconds() const noexcept { return impl_->milliseconds; }
bool DeviceBatch::graphReplayed() const noexcept { return impl_->replayed; }

}  // namespace fastsim::se2::cuda_detail
