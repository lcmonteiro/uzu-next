/// ===============================================================================================
/// @file
///
/// @brief Learning what is wrong with a sensor, by fitting a graph whose edges fit a graph.
///
/// A robot moves along a corridor with two sensors that say where it is. The lidar is right, give
/// or take some noise. The sonar reads too far by a fixed amount, and is noisier, and nobody
/// measured by how much. An inner graph fuses the two into a position, and to do it well it has to
/// be told both: the bias to take off the sonar, and the sigma to weigh it with.
///
/// There are a few recorded runs where the true position is known. That is enough to find both,
/// and it is one more thing to fit, so an outer graph does it:
///
///     node  what is unknown about the sonar: its bias and its sigma
///     edge  one recorded run: how far the inner graph's position is from the true one
///
/// The outer graph evaluates an edge on dual numbers, as it does with any other. The edge builds
/// the inner graph over them, so the position it fits comes out holding its derivatives by the
/// bias and by the sigma - through every pass, with nothing derived by hand.
///
/// What is learnt is then two plain numbers, used in the same inner graph over `double`.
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
using uzu::rprop;
using uzu::sigma;

namespace {

// ---------------------------------------------------------------------------------------------
// The inner graph: where the robot is. Over any scalar - `double` to use it, dual numbers to
// learn from it.
// ---------------------------------------------------------------------------------------------

/// @brief Where the robot is along the corridor.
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

/// @brief The position that best agrees with both sensors, given the sonar's bias and its sigma.
/// The lidar's sigma is one: only how the two compare changes the answer.
template <class T>
constexpr auto locate(double lidar, double sonar, const T &bias, const T &spread) -> T {
  auto at = position<T>(init = {lidar}, sigma = {0.01});

  auto by_lidar = reading<T>(init = {lidar}, sigma = {1.0});
  auto by_sonar = reading<T>(init = {sonar - bias}, sigma = {spread});

  auto graph = uzu::graph{
      momentum{lr = 0.01, beta = 0.8},
      nodes{key<0>(at)},
      edges{link<0>(by_lidar), link<0>(by_sonar)}};
  graph.fit(iterations = 200);

  return at.estimation()[0];
}

// ---------------------------------------------------------------------------------------------
// The outer graph: what is wrong with the sonar.
// ---------------------------------------------------------------------------------------------

/// @brief What is unknown about the sonar: its bias, then its sigma.
struct sonar_model : uzu::node<sonar_model, std::array<double, 2>, 2> {
  using base = uzu::node<sonar_model, std::array<double, 2>, 2>;
  using base::base;

  constexpr auto plus(const base::point &delta) const -> std::array<double, 2> {
    return {estimation()[0] + delta[0], estimation()[1] + delta[1]};
  }
};

/// @brief One recorded run: what the lidar said, what the sonar said, and the true position.
struct recorded_run : uzu::edge<recorded_run, std::array<double, 3>, 1> {
  using base = uzu::edge<recorded_run, std::array<double, 3>, 1>;
  using base::base;

  template <class A>
  constexpr auto error(const A &sonar) const {
    const auto &[lidar_said, sonar_said, truth] = measurement();

    // The bias carries one index and the sigma another. The inner graph needs one scalar that
    // carries both, which is what adding them gives.
    using scalar = decltype(get<0>(sonar) + get<1>(sonar));

    return dual::array{
        locate<scalar>(lidar_said, sonar_said, get<0>(sonar), get<1>(sonar)) - truth};
  }
};

}  // namespace

auto main() -> int {
  // The sonar adds 0.4 to every reading, and its noise is twice the lidar's: 0.2 against 0.1. The
  // noise is written out, and balanced, so that the right answer is known: a bias of 0.4, and a
  // sigma of twice the lidar's.
  constexpr double true_bias = 0.4;
  constexpr double true_spread = 2.0;

  auto r0 = recorded_run(init = {1.0 + 0.1, 1.0 + true_bias + 0.2, 1.0});
  auto r1 = recorded_run(init = {2.5 - 0.1, 2.5 + true_bias + 0.2, 2.5});
  auto r2 = recorded_run(init = {3.2 + 0.1, 3.2 + true_bias - 0.2, 3.2});
  auto r3 = recorded_run(init = {4.1 - 0.1, 4.1 + true_bias - 0.2, 4.1});

  // The wrong guess to start from: a sonar with no bias, as good as the lidar.
  auto sonar = sonar_model(init = {0.0, 1.0});

  auto tuner = uzu::graph{
      rprop{lr = 0.1},
      nodes{key<0>(sonar)},
      edges{link<0>(r0), link<0>(r1), link<0>(r2), link<0>(r3)}};

  std::printf("pass    bias    sigma   error\n");
  for (int pass = 0; pass <= 40; pass += 10) {
    std::printf(
        "%4d  %.4f  %.4f  %.3e\n",
        pass,
        sonar.estimation()[0],
        sonar.estimation()[1],
        tuner.error());
    tuner.fit(iterations = 10);
  }

  // From here on nothing is a dual number: what was learnt is two constants like any other.
  const auto [bias, spread] = sonar.estimation();

  std::printf(
      "\nlearnt bias %.3f (true %.3f), sigma %.3f (true %.3f)\n",
      bias,
      true_bias,
      spread,
      true_spread);
  std::printf(
      "a new run at 5.000, both sensors exact but for the bias: %.3f before, %.3f after\n",
      locate(5.0, 5.0 + true_bias, 0.0, 1.0),
      locate(5.0, 5.0 + true_bias, bias, spread));

  return std::abs(bias - true_bias) < 0.01 && std::abs(spread - true_spread) < 0.05 ? 0 : 1;
}
