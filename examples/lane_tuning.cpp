/// ===============================================================================================
/// @file
///
/// @brief Learning how far to trust two sensors, when one of them is sometimes plainly wrong.
///
/// A car estimates where it is across its lane from a camera, which sees the lane line, and from
/// odometry, which says how far it moved. Now and then the camera locks on to another line for a
/// few steps. With too large a lane sigma the fit follows it there; with too small a one it doubts
/// the good readings as well. The sensors' own noise does not say where between to be, because
/// what matters is what the fit does with it, in the few passes it gets per step.
///
/// So a graph learns both sigmas, from drives whose true path is known:
///
///     node  what is unknown: the two sigmas, each read through `uzu::bounded`
///     edge  one drive: how far from the true path the online fit was at every step
///
/// This is not a bowl to slide down. A lane sigma just above the best one is worse than one far
/// above it, so from most starts the way downhill leads away. The search therefore begins in
/// several places, keeps what did best on the drives it learnt from, and is judged on drives it
/// never saw. With only two unknowns a plain grid would serve too, and is worth trying first.
/// ===============================================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <utility>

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
// The drives, simulated.
// ---------------------------------------------------------------------------------------------

/// @brief How far the lane line is from the middle of the lane.
constexpr double line = 1.7;

/// @brief What is measured at one step, and the truth: positions across the lane, 0 its middle.
struct sample {
  double line_before;  ///< the line as seen from the previous position
  double line_now;     ///< and from this one
  double moved;        ///< what odometry says lies between the two
  double truth;        ///< where the car really is
};

constexpr std::size_t steps = 40;
using recording = std::array<sample, steps>;

/// @brief A weaving drive. About one step in five the camera is on a line 1.0 to one side, for
/// four steps at a time.
auto simulate(unsigned seed) -> recording {
  std::mt19937 random(seed);
  const auto uniform = [&] { return (static_cast<double>(random()) + 0.5) / 4294967296.0; };
  // By hand, as the standard's own distribution differs between libraries.
  const auto noise = [&](double spread) {
    const double radius = std::sqrt(-2.0 * std::log(uniform()));
    return spread * radius * std::cos(6.283185307179586 * uniform());
  };

  int wrong_for = 0;
  double side = 1.0;
  const auto look = [&](double at) {
    if (wrong_for > 0) {
      --wrong_for;
    } else if (uniform() < 0.0625) {
      wrong_for = 4;
      side = uniform() < 0.5 ? -1.0 : 1.0;
    }
    return at - line + (wrong_for > 0 ? side : 0.0) + noise(0.05);
  };

  recording out{};
  const double phase = 6.283185307179586 * uniform();
  double before = 0.3 * std::sin(phase);
  double seen_before = before - line + noise(0.05);
  for (std::size_t k = 0; k < steps; ++k) {
    const double now = 0.3 * std::sin(phase + 0.3 * static_cast<double>(k + 1));
    const double seen_now = look(now);
    out[k] = {seen_before, seen_now, now - before + noise(0.02), now};
    before = now;
    seen_before = seen_now;
  }
  return out;
}

/// @brief @p N drives, seeded from @p first on.
template <std::size_t N>
auto simulate_all(unsigned first) -> std::array<recording, N> {
  std::array<recording, N> out{};
  for (auto &drive : out) {
    drive = simulate(first++);
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// The online graph: the previous position and this one, a lane reading on each, odometry between.
// ---------------------------------------------------------------------------------------------

template <class T>
struct position : uzu::node<position<T>, std::array<T, 1>, 1> {
  using base = uzu::node<position<T>, std::array<T, 1>, 1>;
  using base::base;

  constexpr auto plus(const typename base::point &delta) const -> std::array<T, 1> {
    return {this->estimation()[0] + delta[0]};
  }
};

template <class T>
struct lane : uzu::edge<lane<T>, std::array<T, 1>, 1> {
  using base = uzu::edge<lane<T>, std::array<T, 1>, 1>;
  using base::base;

  template <class A>
  constexpr auto error(const A &at) const {
    return dual::array{get<0>(at) - (this->measurement()[0] + line)};
  }
};

template <class T>
struct odometry : uzu::edge<odometry<T>, std::array<T, 1>, 1> {
  using base = uzu::edge<odometry<T>, std::array<T, 1>, 1>;
  using base::base;

  template <class A, class B>
  constexpr auto error(const A &from, const B &to) const {
    return (to - from) - this->measurement();
  }
};

/// @brief Replays a drive as the car would run it, five passes per step, each step starting from
/// where the last one ended. Returns how far from the truth it was at each. @p T is `double`, or a
/// dual number that carries what the sigmas do.
template <class T>
auto replay(const recording &drive, const T &lane_sigma, const T &odometry_sigma)
    -> std::array<T, steps> {
  auto before = position<T>(sigma = {1.0});
  auto now = position<T>(sigma = {1.0});
  auto seen_before = lane<T>(sigma = {lane_sigma});
  auto seen_now = lane<T>(sigma = {lane_sigma});
  auto moved = odometry<T>(sigma = {odometry_sigma});

  auto graph = uzu::graph{
      momentum{lr = 0.1, beta = 0.5},
      nodes{key<0>(before), key<1>(now)},
      edges{link<0>(seen_before), link<1>(seen_now), link<0, 1>(moved)}};

  std::array<T, steps> off{};
  for (std::size_t k = 0; k < steps; ++k) {
    seen_before.measurement({T{drive[k].line_before}});
    seen_now.measurement({T{drive[k].line_now}});
    moved.measurement({T{drive[k].moved}});
    graph.fit(iterations = 5);
    off[k] = now.estimation()[0] - drive[k].truth;
  }
  return off;
}

/// @brief The root mean square distance from the truth over every step of @p drives.
template <std::size_t N>
auto typical_error(const std::array<recording, N> &drives, double lane_sigma, double odometry_sigma)
    -> double {
  double total = 0.0;
  for (const auto &drive : drives) {
    for (const double off : replay(drive, lane_sigma, odometry_sigma)) {
      total += off * off;
    }
  }
  return std::sqrt(total / static_cast<double>(N * steps));
}

// ---------------------------------------------------------------------------------------------
// The outer graph: how far to trust each sensor.
// ---------------------------------------------------------------------------------------------

/// @brief Where both sigmas are kept. Much lower and the online fit is unstable: it amplifies any
/// difference from step to step, and its derivatives say nothing useful.
constexpr auto range = uzu::bounded{0.1, 3.0};

/// @brief The free numbers behind the lane sigma and the odometry sigma, in that order.
struct sigmas : uzu::node<sigmas, std::array<double, 2>, 2> {
  using base = uzu::node<sigmas, std::array<double, 2>, 2>;
  using base::base;

  auto plus(const base::point &delta) const -> std::array<double, 2> {
    return {estimation()[0] + delta[0], estimation()[1] + delta[1]};
  }
};

/// @brief One drive whose true path is known. It is not a row of numbers to measure against, so
/// the edge declares no measurement and holds the drive itself.
struct known_drive : uzu::edge<known_drive, std::array<double, 0>, steps> {
  explicit known_drive(const recording &given) : drive{given} {
  }

  template <class A>
  auto error(const A &by) const {
    // Each sigma carries its own index, and the online graph works in what carries both.
    using scalar = decltype(get<0>(by) + get<1>(by));

    const auto off = replay(drive, scalar{range(get<0>(by))}, scalar{range(get<1>(by))});
    return dual::apply([](const auto &...each) { return dual::array{each...}; }, off);
  }

  recording drive;
};

/// @brief A lane sigma, then an odometry sigma.
using pair_of_sigmas = std::array<double, 2>;

/// @brief Where the search started at @p from ends, having learnt from @p drives.
template <std::size_t N>
auto learn(const std::array<recording, N> &drives, const pair_of_sigmas &from) -> pair_of_sigmas {
  auto by = sigmas(init = {range.inverse(from[0]), range.inverse(from[1])});

  [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    const auto known = std::array{known_drive(drives[Is])...};
    auto tuner = uzu::graph{rprop{lr = 0.05}, nodes{key<0>(by)}, edges{link<0>(known[Is])...}};
    tuner.fit(iterations = 60);
  }(std::make_index_sequence<N>{});

  return {range(by.estimation()[0]), range(by.estimation()[1])};
}

}  // namespace

auto main() -> int {
  const auto drives = simulate_all<8>(1);
  const auto unseen = simulate_all<40>(1000);

  std::printf("start (lane, odometry)   learnt           error on the drives learnt from\n");
  pair_of_sigmas best{};
  double best_error = 1e9;
  for (const double lane_from : {0.15, 0.25, 0.5, 1.5}) {
    for (const double odometry_from : {0.15, 0.3, 0.6, 1.5}) {
      const auto learnt = learn(drives, {lane_from, odometry_from});
      const double error = typical_error(drives, learnt[0], learnt[1]);
      std::printf(
          "      (%.2f, %.2f)      (%.3f, %.3f)   %.3f\n",
          lane_from,
          odometry_from,
          learnt[0],
          learnt[1],
          error);
      if (error < best_error) {
        best = learnt;
        best_error = error;
      }
    }
  }

  const double guessed = typical_error(unseen, 0.5, 0.2);
  const double from_noise = typical_error(unseen, 0.05, 0.02);
  const double after = typical_error(unseen, best[0], best[1]);
  std::printf(
      "\ndrives not learnt from: %.3f off with a guess (0.5, 0.2), %.3f with the sensors' own "
      "noise (0.05, 0.02), %.3f with the best learnt (%.3f, %.3f)\n",
      guessed,
      from_noise,
      after,
      best[0],
      best[1]);

  return after < 0.5 * guessed ? 0 : 1;
}
