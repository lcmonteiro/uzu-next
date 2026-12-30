/// ===============================================================================================
/// @file
///
/// @brief Tuning a system whose every step is a graph optimization.
///
/// A robot drives along a corridor. Its wheels say how far it moved, but read too much; a beacon
/// says where it is, but is noisy and reads from the wrong origin. At each step a graph finds the
/// position that agrees best with both:
///
///     nodes  before, now          the last position and this one
///     edges  kept   (before)      where the last step left the robot
///            moved  (before, now) the wheels, times their scale
///            seen   (now)         the beacon, less its offset
///
/// The scale, the offset and how far to trust the beacon are unknown. `uzu::tuner` learns them from
/// drives whose true path was recorded. It needs nothing for the graph inside: the graph works over
/// whatever scalar the system is given, and over dual numbers its fit carries the derivatives.
/// ===============================================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

#include "uzu.h"

using dual::operator+;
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

// ---------------------------------------------------------------------------------------------
// The graph.
// ---------------------------------------------------------------------------------------------

template <class T>
struct position : uzu::node<position<T>, std::array<T, 1>, 1> {
  using base = uzu::node<position<T>, std::array<T, 1>, 1>;
  using base::base;

  auto plus(const typename base::point &delta) const -> std::array<T, 1> {
    return this->estimation() + delta;
  }
};

/// @brief Something that says where the robot is.
template <class T>
struct place : uzu::edge<place<T>, std::array<T, 1>, 1> {
  using base = uzu::edge<place<T>, std::array<T, 1>, 1>;
  using base::base;

  template <class A>
  auto error(const A &at) const {
    return at - this->measurement();
  }
};

/// @brief Something that says how far it moved.
template <class T>
struct movement : uzu::edge<movement<T>, std::array<T, 1>, 1> {
  using base = uzu::edge<movement<T>, std::array<T, 1>, 1>;
  using base::base;

  template <class A, class B>
  auto error(const A &from, const B &to) const {
    return (to - from) - this->measurement();
  }
};

// ---------------------------------------------------------------------------------------------
// The system: given what the sensors read, stepped, and asked where the robot is.
// ---------------------------------------------------------------------------------------------

struct readings {
  double wheels;
  double beacon;
};

/// @brief The beacon's sigma, against one for the wheels, stays in here.
constexpr auto trust = uzu::bounded{0.5, 20.0};

/// @brief Its parameters are the wheels' scale, the beacon's offset, and the free number behind
/// the beacon's sigma.
template <class T>
class locator {
 public:
  static constexpr std::size_t parameters = 3;

  explicit locator(const std::array<T, parameters> &params)
      : scale_{params[0]}, offset_{params[1]}, seen_{sigma = {trust(params[2])}} {
  }

  void input(const readings &now) {
    readings_ = now;
  }

  void step() {
    const auto last = now_.estimation();
    const auto moved_by = std::array{scale_ * readings_.wheels};

    before_.estimation(last);
    now_.estimation(last + moved_by);
    kept_.measurement(last);
    moved_.measurement(moved_by);
    seen_.measurement({readings_.beacon - offset_});

    auto graph = uzu::graph{
        momentum{lr = 0.1, beta = 0.5},
        nodes{key<0>(before_), key<1>(now_)},
        edges{link<0>(kept_), link<0, 1>(moved_), link<1>(seen_)}};
    graph.fit(iterations = 10);
  }

  auto output() const -> T {
    return now_.estimation()[0];
  }

 private:
  T scale_;
  T offset_;
  readings readings_{};

  position<T> before_{sigma = {0.1}};
  position<T> now_{sigma = {0.1}};
  place<T> kept_{sigma = {1.0}};
  movement<T> moved_{sigma = {1.0}};
  place<T> seen_;
};

// ---------------------------------------------------------------------------------------------
// The drives, simulated.
// ---------------------------------------------------------------------------------------------

constexpr double true_scale = 0.9;
constexpr double true_offset = 0.4;

struct sample {
  readings sensors;
  double truth;
};

auto drive(unsigned seed, std::size_t steps) -> std::vector<sample> {
  std::mt19937 bits(seed);
  const auto between = [&bits](double low, double high) {
    return low + (high - low) * static_cast<double>(bits()) / 4294967296.0;
  };

  auto out = std::vector<sample>(steps);
  double at = 0.0;
  double speed = 0.0;
  for (std::size_t i = 0; i < steps; ++i) {
    if (i % 20 == 0) {
      speed = between(-0.2, 0.3);
    }
    at += speed;
    out[i].sensors.wheels = speed / true_scale + between(-0.05, 0.05);
    out[i].sensors.beacon = at + true_offset + between(-0.3, 0.3);
    out[i].truth = at;
  }
  return out;
}

/// @brief Has the tuner step through a whole recording, from the start.
void replay(auto &tuner, const std::vector<sample> &recording) {
  tuner.restart();
  for (const auto &[sensors, truth] : recording) {
    tuner.input(sensors, truth);
    tuner.step();
  }
}

/// @brief How far off these parameters are, typically, on a recording. Nothing is learnt from it.
auto typical_error(const std::array<double, 3> &params, const std::vector<sample> &recording)
    -> double {
  auto tuner = uzu::tuner<locator>{params};
  replay(tuner, recording);
  tuner.update();
  return std::sqrt(tuner.best().error);
}

}  // namespace

auto main() -> int {
  const auto drives = std::vector{drive(1, 150), drive(2, 250), drive(3, 200)};
  const auto unseen = drive(4, 500);

  // Trust the wheels as they are, the beacon as it is, and both alike.
  const auto guess = std::array{1.0, 0.0, trust.inverse(1.0)};

  auto tuner = uzu::tuner<locator>{guess};
  for (int pass = 0; pass < 100; ++pass) {
    for (const auto &recording : drives) {
      replay(tuner, recording);
    }
    tuner.update();
  }
  const auto best = tuner.best();

  std::printf("wheel scale    %.3f (true %.3f)\n", best.params[0], true_scale);
  std::printf("beacon offset  %.3f (true %.3f)\n", best.params[1], true_offset);
  std::printf("beacon sigma   %.2f times the wheels'\n", trust(best.params[2]));

  const double before = typical_error(guess, unseen);
  const double after = typical_error(best.params, unseen);
  std::printf("a drive not learnt from: %.3f off before, %.3f after\n", before, after);

  const bool found = std::fabs(best.params[0] - true_scale) < 0.03 &&
                     std::fabs(best.params[1] - true_offset) < 0.03;
  return found && after < 0.5 * before ? 0 : 1;
}
