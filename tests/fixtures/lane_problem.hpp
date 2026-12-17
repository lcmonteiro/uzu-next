/// ===============================================================================================
/// @file
///
/// @brief The lane problem from the README, shared by the tests and the example: two poses,
/// a lane edge on each (its sigma and a width bias learnable), and odometry between them.
/// ===============================================================================================
#ifndef UZU_TESTS_FIXTURES_LANE_PROBLEM_HPP
#define UZU_TESTS_FIXTURES_LANE_PROBLEM_HPP

#include <array>

#include "uzu.h"

namespace fixture {

using uzu::beta, uzu::edges, uzu::init, uzu::iterations, uzu::lr, uzu::momentum;
using uzu::key, uzu::link, uzu::nodes, uzu::sigma;

/// @brief A learnable standard deviation, kept positive.
struct deviation : uzu::parameter<deviation, std::array<double, 1>, 1> {
  using base::base;

  template <class X, class D>
  constexpr auto plus(const X& x, const D& d) const {
    return std::array{uzu::max(x[0] + d[0], 1e-3)};
  }
};

/// @brief A learnable offset, free in sign.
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

/// @brief The lateral offset to a lane line: `y = measured + (width + bias) / 2`.
template <class S, class B>
struct lane : uzu::edge<lane<S, B>, std::array<double, 1>, 1, S> {
  using base = uzu::edge<lane<S, B>, std::array<double, 1>, 1, S>;

  static constexpr double assumed_width = 3.0;

  constexpr lane(const S& s, const B& b) : base(sigma = s), bias{b} {
  }

  template <class P>
  constexpr auto error(const P& p) const {
    return std::array{
        p[1] - (this->measurement()[0] + 0.5 * (assumed_width + uzu::value(bias)[0]))};
  }

  const B& bias;
};

/// @brief The step between two poses.
struct odometry : uzu::edge<odometry, std::array<double, 2>, 2> {
  using base::base;

  template <class A, class B>
  constexpr auto error(const A& a, const B& b) const {
    return std::array{(b[0] - a[0]) - measurement()[0], (b[1] - a[1]) - measurement()[1]};
  }
};

/// @brief One measurement step.
struct msg {
  std::array<double, 2> lane;
  std::array<double, 2> odometry;
};

/// @brief The problem, written once. @p S and @p B are plain arrays online, parameters offline.
template <class S, class B>
struct problem {
  constexpr problem(const S& s, const B& b) : lane_sigma{s}, width_bias{b} {
  }
  problem(const problem&) = delete;

  // Declared first: the edges below are built from them.
  const S& lane_sigma;
  const B& width_bias;

  pose p0{init = {0.0, 0.0}, sigma = {1.0}};
  pose p1{init = {0.0, 0.0}, sigma = {1.0}};

  lane<S, B> left0{lane_sigma, width_bias};
  lane<S, B> left1{lane_sigma, width_bias};
  odometry step{sigma = {0.2}};

  constexpr auto graph() {
    return uzu::graph{
        momentum{lr = 0.1, beta = 0.5},
        nodes{key<0>(p0), key<1>(p1)},
        edges{link<0>(left0), link<1>(left1), link<0, 1>(step)}};
  }

  constexpr void measure(const msg& m) {
    left0.measurement({m.lane[0]});
    left1.measurement({m.lane[1]});
    step.measurement(m.odometry);
  }
};

}  // namespace fixture

#endif  // UZU_TESTS_FIXTURES_LANE_PROBLEM_HPP
