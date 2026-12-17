/// The lane problem from the README, end to end: tune a lane sigma and a width bias offline on
/// recordings with ground truth, then run the same problem online with the tuned values.

#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include "uzu.h"

using namespace uzu;

// ------------------------------------------------------------------------------------------------
// The model: two learnable parameters, a pose, and the two kinds of measurement.
// ------------------------------------------------------------------------------------------------

struct deviation : uzu::parameter<deviation, std::array<double, 1>, 1> {
  using base::base;
  template <class X, class D>
  constexpr auto plus(const X& x, const D& d) const {
    return std::array{max(x[0] + d[0], 1e-3)};
  }
};

struct scale : uzu::parameter<scale, std::array<double, 1>, 1> {
  using base::base;
  template <class X, class D>
  constexpr auto plus(const X& x, const D& d) const {
    return std::array{x[0] + d[0]};
  }
};

struct pose : uzu::node<pose, std::array<double, 2>, 2> {
  using base::base;
  template <class X, class D>
  constexpr auto plus(const X& x, const D& d) const {
    return std::array{x[0] + d[0], x[1] + d[1]};
  }
};

template <class Sigma, class Bias>
struct lane : uzu::edge<lane<Sigma, Bias>, std::array<double, 1>, 1, Sigma> {
  using base = uzu::edge<lane, std::array<double, 1>, 1, Sigma>;

  constexpr lane(const Sigma& s, const Bias& b) : base(sigma = s), bias{b} {
  }

  template <class P>
  constexpr auto error(const P& p) const {
    constexpr double assumed_width = 3.0;
    return std::array{p[1] - (this->measurement()[0] + 0.5 * (assumed_width + value(bias)[0]))};
  }

  const Bias& bias;
};

struct odometry : uzu::edge<odometry, std::array<double, 2>, 2> {
  using base::base;
  template <class A, class B>
  constexpr auto error(const A& a, const B& b) const {
    return (b - a) - measurement();
  }
};

struct msg {
  std::array<double, 2> lane;
  std::array<double, 2> odometry;
};

// ------------------------------------------------------------------------------------------------
// The problem, written once. S and B are plain values online, learnable parameters offline.
// ------------------------------------------------------------------------------------------------

template <class S, class B>
struct problem {
  problem(const S& s, const B& b) : lane_sigma{s}, width_bias{b} {
  }
  problem(const problem&) = delete;

  const S& lane_sigma;  // first: the edges below are built from them
  const B& width_bias;

  pose p0{init = {0.0, 0.0}, sigma = {1.0}};
  pose p1{init = {0.0, 0.0}, sigma = {1.0}};
  lane<S, B> left0{lane_sigma, width_bias};
  lane<S, B> left1{lane_sigma, width_bias};
  odometry step{sigma = {0.2}};

  auto graph() {
    return uzu::graph{
        momentum{lr = 0.1, beta = 0.5},
        nodes{key<0>(p0), key<1>(p1)},
        edges{link<0>(left0), link<1>(left1), link<0, 1>(step)}};
  }

  void measure(const msg& m) {
    left0.measurement({m.lane[0]});
    left1.measurement({m.lane[1]});
    step.measurement(m.odometry);
  }
};

// ------------------------------------------------------------------------------------------------
// Data: recordings made with a width bias of 0.4, and their ground truth.
// ------------------------------------------------------------------------------------------------

struct sample {
  msg m;
  std::array<double, 2> pose;
};

using recording = std::vector<sample>;

auto simulate(double phase) -> recording {
  constexpr double true_offset = 0.5 * (3.0 + 0.4);
  recording out;
  double x = 0.0;
  double y0 = 0.0;
  for (int k = 0; k < 20; ++k) {
    const double y1 = 0.3 * std::sin(phase + 0.3 * k);
    const double noise = 0.02 * std::sin(7.1 * k + phase);
    out.push_back(
        {{{y0 - true_offset + noise, y1 - true_offset - noise}, {1.0, y1 - y0}}, {x + 1.0, y1}});
    x += 1.0;
    y0 = y1;
  }
  return out;
}

struct tuned_values {
  std::array<double, 1> lane_sigma;
  std::array<double, 1> width_bias;
};

// ------------------------------------------------------------------------------------------------
// Offline: the same problem with learnable parameters, replayed over recordings with GT.
// ------------------------------------------------------------------------------------------------

auto offline(const std::vector<recording>& recordings) -> tuned_values {
  auto lane_sigma = slot<0>(deviation(init = {0.5}, sigma = {0.1}));  // learnable, at slot 0
  auto width_bias = slot<1>(scale(init = {0.0}, sigma = {0.1}));      // learnable, at slot 1

  auto tuner = uzu::tuner{gradient{lr = 1e-2}, lane_sigma, width_bias};  // keeps references

  for (int epoch = 0; epoch < 20; ++epoch) {
    double loss = 0.0;
    for (const auto& rec : recordings) {
      auto p = problem{lane_sigma, width_bias};  // fresh per recording
      auto run = tuner.track(p.graph());

      for (const auto& [m, gt] : rec) {
        p.measure(m);
        run.fit(iterations = 5);  // the online budget
        loss += run.loss([&](const auto& at) {
          const auto d = at(p.p1)[1] - gt[1];  // at(node): the estimate, with its tangent
          return d * d;
        });
      }
      tuner.update();  // steps lane_sigma and width_bias, once per recording
    }
    std::printf(
        "epoch %2d  loss %.5f  lane_sigma %.4f  width_bias %.4f\n",
        epoch,
        loss,
        lane_sigma.value()[0],
        width_bias.value()[0]);
  }

  return {lane_sigma.value(), width_bias.value()};
}

// ------------------------------------------------------------------------------------------------
// Online: plain values, no tuner, no extra derivatives.
// ------------------------------------------------------------------------------------------------

auto online(const tuned_values& tuned, const recording& rec) -> double {
  auto lane_sigma = tuned.lane_sigma;
  auto width_bias = tuned.width_bias;
  auto p = problem{lane_sigma, width_bias};
  auto g = p.graph();

  double loss = 0.0;
  for (const auto& [m, gt] : rec) {
    p.measure(m);
    g.fit(iterations = 5);
    const double d = p.p1.estimation()[1] - gt[1];
    loss += d * d;
  }
  return loss;
}

auto main() -> int {
  const std::vector<recording> recordings{simulate(0.0), simulate(1.0), simulate(2.0)};
  const recording unseen = simulate(3.5);

  const auto before = online({{0.5}, {0.0}}, unseen);
  const auto tuned = offline(recordings);
  const auto after = online(tuned, unseen);

  std::printf("online loss on an unseen recording: %.5f untuned, %.5f tuned\n", before, after);
  return after < before ? 0 : 1;
}
