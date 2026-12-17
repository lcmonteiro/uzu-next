/// Learning end to end, at run time: recordings made with a known width bias, a tuner started
/// away from it, and the bias it ends on. The one test here that runs rather than compiles.

#include <array>
#include <cstdio>
#include <vector>

#include "tests/fixtures/lane_problem.hpp"
#include "uzu.h"

namespace {

using namespace fixture;

struct sample {
  msg m;
  double truth;  // the lateral position of p1
};

/// @brief A recording driven along a slowly weaving lateral position. The lane line is seen at
/// `y - (3 + true_bias) / 2`, with a deterministic wobble standing in for noise.
auto record(double true_bias, double phase) -> std::vector<sample> {
  std::vector<sample> out;
  double y0 = 0.0;
  for (int k = 0; k < 12; ++k) {
    const double t = phase + 0.4 * k;
    const double y1 = 0.3 * (t - static_cast<int>(t)) - 0.1;
    const double wobble = 0.02 * ((k * 7 + 3) % 5 - 2);
    const double offset =
        0.5 * (lane<std::array<double, 1>, std::array<double, 1>>::assumed_width + true_bias);
    out.push_back({{{y0 - offset + wobble, y1 - offset - wobble}, {1.0, y1 - y0}}, y1});
    y0 = y1;
  }
  return out;
}

/// @brief The online loss over @p recordings with the given values: what the tuner optimises.
auto online_loss(double s, double b, int passes, const std::vector<std::vector<sample>>& recordings)
    -> double {
  const std::array<double, 1> lane_sigma{s};
  const std::array<double, 1> width_bias{b};
  double loss = 0.0;
  for (const auto& rec : recordings) {
    problem p{lane_sigma, width_bias};
    auto g = p.graph();
    for (const auto& [m, truth] : rec) {
      p.measure(m);
      g.fit(iterations = passes);
      const double d = p.p1.estimation()[1] - truth;
      loss += d * d;
    }
  }
  return loss;
}

/// @brief Tunes the lane sigma and the width bias from a wrong start, fitting @p passes per step.
auto learn(int passes, const std::vector<std::vector<sample>>& recordings)
    -> std::array<double, 2> {
  auto noise = uzu::slot<0>(deviation(init = {0.3}, sigma = {0.1}));
  auto bias = uzu::slot<1>(scale(init = {0.0}, sigma = {0.1}));
  auto tuner = uzu::tuner{uzu::momentum{lr = 0.02, beta = 0.5}, noise, bias};

  for (int epoch = 0; epoch < 40; ++epoch) {
    for (const auto& rec : recordings) {
      problem p{noise, bias};
      auto run = tuner.track(p.graph());
      for (const auto& [m, truth] : rec) {
        p.measure(m);
        run.fit(iterations = passes);
        run.loss([&](const auto& at) {
          const auto d = at(p.p1)[1] - truth;
          return d * d;
        });
      }
      tuner.update();
    }
  }
  return {noise.value()[0], bias.value()[0]};
}

}  // namespace

auto main() -> int {
  constexpr double true_bias = 0.4;
  const std::vector<std::vector<sample>> recordings{
      record(true_bias, 0.0), record(true_bias, 0.35), record(true_bias, 0.7)};

  // Given the passes to converge, the best bias for the fit is the one the data was made with.
  const auto converged = learn(30, recordings);
  const double miss = converged[1] - true_bias;

  // On the online budget the fit lags, and the best bias for it is not the true one: the tuner
  // differentiates the fit as it runs, so it finds the value that serves that fit best.
  const auto budget = learn(5, recordings);
  const double tuned = online_loss(budget[0], budget[1], 5, recordings);
  const double with_truth = online_loss(budget[0], true_bias, 5, recordings);
  const double untuned = online_loss(0.3, 0.0, 5, recordings);

  std::printf(
      "30 passes: bias %.4f (true %.1f), sigma %.4f\n", converged[1], true_bias, converged[0]);
  std::printf(
      " 5 passes: bias %.4f, sigma %.4f, loss %.5f (untuned %.5f, true bias %.5f)\n",
      budget[1],
      budget[0],
      tuned,
      untuned,
      with_truth);

  const bool ok = miss * miss < 0.02 * 0.02 && tuned < with_truth && tuned < 0.1 * untuned;
  return ok ? 0 : 1;
}
