#include <cstdint>
#include <vector>

#include <fastsim/se2/planner.hpp>

int main() {
  std::vector<std::uint8_t> cells(100, 0);
  fastsim::se2::Costmap map(10, 10, 0.1, 0.0, 0.0, std::move(cells));
  return map.width() == 10 ? 0 : 1;
}
