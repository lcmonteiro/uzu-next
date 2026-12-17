/// What tracking costs: one step of the lane problem (measure, five passes), online and tracked.

#include <array>
#include <chrono>
#include <cstdio>

#include "tests/fixtures/lane_problem.hpp"
#include "uzu.h"

namespace {

using namespace fixture;

constexpr int steps = 200000;

template <class F>
auto time_per_step(F&& f) -> double {
  const auto start = std::chrono::steady_clock::now();
  double sink = 0.0;
  for (int k = 0; k < steps; ++k) {
    sink += f(k);
  }
  const auto stop = std::chrono::steady_clock::now();
  if (sink == 42.0) {
    std::printf("%g\n", sink);
  }
  return std::chrono::duration<double, std::nano>(stop - start).count() / steps;
}

auto message(int k) -> msg {
  const double w = 0.01 * (k % 7);
  return {{-1.0 + w, -1.0 - w}, {1.0, 0.0}};
}

}  // namespace

auto main() -> int {
  const std::array<double, 1> s{0.3};
  const std::array<double, 1> b{0.2};
  problem online{s, b};
  auto g = online.graph();
  const double plain = time_per_step([&](int k) {
    online.measure(message(k));
    g.fit(iterations = 5);
    return online.p1.estimation()[1];
  });

  auto noise = uzu::slot<0>(deviation(init = {0.3}));
  auto bias = uzu::slot<1>(scale(init = {0.2}));
  auto tuner = uzu::tuner{uzu::gradient{lr = 1e-2}, noise, bias};
  problem offline{noise, bias};
  auto run = tuner.track(offline.graph());
  const double tracked = time_per_step([&](int k) {
    offline.measure(message(k));
    run.fit(iterations = 5);
    return run.loss([&](const auto& at) { return at(offline.p1)[1] * 1.0; });
  });

  std::printf(
      "one step (5 passes, 2 poses, 3 edges): online %.0f ns, tracked (2 parameters) %.0f ns, "
      "x%.1f\n",
      plain,
      tracked,
      tracked / plain);
  return 0;
}
