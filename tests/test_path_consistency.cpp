#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include "path_consistency.hpp"

using namespace fastsim::se2;

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " << #x << '\n'; std::abort(); } } while (false)

std::vector<Pose2D> samples(const std::vector<PathSegment>& segments) {
  std::vector<Pose2D> path{segments.front().start};
  for (const auto& segment : segments)
    for (std::uint32_t i = 1; i <= segment.sample_count; ++i)
      path.push_back(samplePathSegment(segment, static_cast<double>(i) / segment.sample_count));
  return path;
}

int main() {
  // Original failing map replay: an OMPL micro-arc ends near the goal, but
  // overwriting its last sample violates the analytic playback contract.
  std::vector<PathSegment> segments{
      {{3.0239229795399076, 2.8103657091830545, 2.414109540500661},
       0.2000001239159664, 0.0, 0.0, 21, {}},
      {{2.874552791834379, 2.943364192600036, 2.414109540500661},
       2.398622566346376e-7, -2.5, 0.0, 1, {}}};
  auto path = samples(segments);
  CHECK(detail::samplesMatchSegments(path, segments));
  path.back() = {2.8745525541210384, 2.943364286324128, 2.4141093812425183};
  CHECK(!detail::samplesMatchSegments(path, segments));

  for (double length : {1.0, -1.0}) {
    PathSegment arc{{1.0, 2.0, 3.12}, length, 0.5, 0.0, 20, {}};
    PathSegment turn{samplePathSegment(arc, 1.0), 0.0, 0.0, -0.4, 5, {}};
    segments = {arc, turn}; path = samples(segments);
    CHECK(detail::samplesMatchSegments(path, segments));
    // Wrapped yaw must remain equivalent across the -pi/pi seam.
    path.front().yaw += 2 * 3.14159265358979323846;
    CHECK(detail::samplesMatchSegments(path, segments));
    path[2].x += 2e-7;
    CHECK(!detail::samplesMatchSegments(path, segments));
  }
  CHECK(detail::samplesMatchSegments({{1, 2, 3}}, {}));
  CHECK(!detail::samplesMatchSegments({}, {}));
  CHECK(!detail::samplesMatchSegments({{1, 2, 3}, {1, 2, 3}}, {}));
  segments = {{{0, 0, 0}, 1, 0, 0, 2, {}}}; path = samples(segments);
  path.back().x = std::numeric_limits<double>::quiet_NaN();
  CHECK(!detail::samplesMatchSegments(path, segments));
  path = samples(segments); path.pop_back();
  CHECK(!detail::samplesMatchSegments(path, segments));
  segments.front().sample_count = 0;
  CHECK(!detail::samplesMatchSegments(path, segments));
  std::cout << "analytic sample consistency checks passed\n";
}
