/// ===============================================================================================
/// @file
///
/// @brief Learning a sensor's bias from fits whose right answer is known.
///
/// A robot moves along a corridor with two sensors that say where it is. The lidar is right, give
/// or take some noise. The sonar reads too far by a fixed amount nobody measured. The graph fuses
/// the two, so every position it gives is off by a share of that amount.
///
/// There are a few recorded runs where the true position is known. That is enough to find the
/// bias:
///
///     1. fit every run with the current guess, and compare each answer with the truth;
///     2. ask which way the guess has to move for the answers to get closer;
///     3. move it, and repeat.
///
/// The second step is what dual numbers are for. The guess is a `dual::variable`, the graph works
/// in that same scalar, and each fitted position comes out holding its derivative by the guess -
/// through every pass of the fit, with nothing derived by hand.
///
/// The bias it finds is then a plain number, used in a plain graph over `double`.
/// ===============================================================================================

#include <array>
#include <cmath>
#include <cstdio>

#include "uzu.h"

using uzu::beta;
using uzu::edges;
using uzu::init;
using uzu::iterations;
using uzu::key;
using uzu::link;
using uzu::lr;
using uzu::momentum;
using uzu::nodes;
using uzu::sigma;

namespace {

/// @brief Where the robot is along the corridor. Over any scalar: `double` to use the graph, a
/// dual number to learn from it.
template <class T>
struct position : uzu::node<position<T>, std::array<T, 1>, 1> {
  using base = uzu::node<position<T>, std::array<T, 1>, 1>;
  using base::base;

  constexpr auto plus(const typename base::point &delta) const -> std::array<T, 1> {
    return {this->estimation()[0] + delta[0]};
  }
};

/// @brief A sensor saying where the robot is.
template <class T>
struct reading : uzu::edge<reading<T>, std::array<T, 1>, 1> {
  using base = uzu::edge<reading<T>, std::array<T, 1>, 1>;
  using base::base;

  template <class A>
  constexpr auto error(const A &at) const {
    return at - this->measurement();
  }
};

/// @brief One recorded run: what the two sensors said, and where the robot really was.
struct record {
  double lidar;
  double sonar;
  double truth;
};

/// @brief What the sonar adds to every reading. Only the recorded data knows it: nothing below
/// reads it except to print how close the answer came.
constexpr double true_bias = 0.4;

/// @brief The recorded runs. The small numbers are the sensors' noise.
constexpr std::array<record, 4> records{{
    {.lidar = 1.0 + 0.02, .sonar = 1.0 + true_bias - 0.01, .truth = 1.0},
    {.lidar = 2.5 - 0.01, .sonar = 2.5 + true_bias + 0.03, .truth = 2.5},
    {.lidar = 3.2 - 0.03, .sonar = 3.2 + true_bias + 0.01, .truth = 3.2},
    {.lidar = 4.1 + 0.02, .sonar = 4.1 + true_bias - 0.03, .truth = 4.1},
}};

/// @brief Fits one run: the position that best agrees with both sensors, the sonar corrected by
/// @p bias. The same function learns and is used; only @p T differs.
template <class T>
constexpr auto locate(double lidar, double sonar, const T &bias) -> T {
  auto at = position<T>(init = {lidar}, sigma = {0.01});

  auto by_lidar = reading<T>(init = {lidar}, sigma = {1.0});
  auto by_sonar = reading<T>(init = {sonar - bias}, sigma = {1.0});

  auto graph = uzu::graph{
      momentum{lr = 0.01, beta = 0.8},
      nodes{key<0>(at)},
      edges{link<0>(by_lidar), link<0>(by_sonar)}};
  graph.fit(iterations = 200);

  return at.estimation()[0];
}

/// @brief The mean squared distance between the fitted positions and the true ones.
template <class T>
constexpr auto loss(const T &bias) -> T {
  auto total = dual::lift<T>(0);
  for (const auto &run : records) {
    const auto off = locate(run.lidar, run.sonar, bias) - run.truth;
    total = total + off * off;
  }
  return total / static_cast<double>(records.size());
}

/// @brief A scalar that knows its derivative by the one thing being learnt, index 0.
using tracked = dual::number<double, 0>;

}  // namespace

auto main() -> int {
  constexpr int steps = 20;
  constexpr double rate = 0.5;

  double bias = 0.0;  // the wrong guess to start from: a sonar with nothing wrong with it

  std::printf("step    bias      loss        d(loss)/d(bias)\n");
  for (int step = 0; step <= steps; ++step) {
    const auto now = loss(dual::variable<tracked, 0>(bias));
    if (step % 5 == 0) {
      std::printf("%4d  %.5f  %.3e  %+.3e\n", step, bias, now.value(), now.dvalue<0>());
    }
    bias -= rate * now.dvalue<0>();
  }

  // From here on nothing is a dual number: the bias is a constant like any other.
  const double lidar = 5.0;
  const double sonar = 5.0 + true_bias;
  std::printf("\nlearnt bias %.3f, true bias %.3f\n", bias, true_bias);
  std::printf(
      "a new run at 5.000: %.3f without it, %.3f with it\n",
      locate(lidar, sonar, 0.0),
      locate(lidar, sonar, bias));

  // As near as the noise in the records lets it come.
  return std::abs(bias - true_bias) < 0.02 ? 0 : 1;
}
