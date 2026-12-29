/// `uzu::tune` and `uzu::tuner`: they recover the parameters a system was recorded with, from
/// recordings of different lengths; it never returns worse than the guess; and what cannot be
/// stepped is told.

#include <array>
#include <cstddef>
#include <span>

#include "uzu.h"

namespace {

using uzu::iterations;
using uzu::lr;

/// @brief A first-order lag: a gain, and how much of the way it goes each step.
template <class T>
struct lag {
  std::array<T, 2> params;
  T state{};
  double given{};

  constexpr void input(double value) {
    given = value;
  }
  constexpr void step() {
    state = state + params[1] * (params[0] * given - state);
  }
  constexpr auto output() const -> T {
    return state;
  }
};

struct sample {
  double input;
  double expected;
};

constexpr auto truth = std::array{2.0, 0.3};

template <std::size_t N>
constexpr auto record(double first, double then) -> std::array<sample, N> {
  std::array<sample, N> out{};
  auto real = lag<double>{truth};
  for (std::size_t i = 0; i < N; ++i) {
    out[i].input = i < N / 2 ? first : then;
    real.input(out[i].input);
    real.step();
    out[i].expected = real.output();
  }
  return out;
}

constexpr auto short_run = record<8>(1.0, -0.5);
constexpr auto long_run = record<14>(-1.0, 2.0);
constexpr auto both = std::array<std::span<const sample>, 2>{short_run, long_run};

constexpr auto near(double a, double b) -> bool {
  return a - b < 1e-6 && b - a < 1e-6;
}

// ---- what it finds ----------------------------------------------------------------------------

static_assert(uzu::replay_error<lag>(truth, both) == 0.0, "the truth reproduces its recordings");

constexpr auto found = uzu::tune<lag>(std::array{1.0, 0.1}, both);
static_assert(near(found.params[0], truth[0]) && near(found.params[1], truth[1]), "recovered");
static_assert(found.error == uzu::replay_error<lag>(found.params, both), "the error is theirs");

constexpr auto from_above = uzu::tune<lag>(std::array{4.0, 0.6}, both);
static_assert(near(from_above.params[0], truth[0]), "from the other side too");

constexpr auto from_one = uzu::tune<lag>(std::array{1.0, 0.1}, long_run);
static_assert(near(from_one.params[1], truth[1]), "one recording, given as it is");

// ---- the derivative it steps along ------------------------------------------------------------

constexpr bool derivatives_agree = [] {
  using scalar = dual::number<double, 0, 1>;
  const auto at = uzu::replay_error<lag>(
      std::array{dual::variable<scalar, 0>(1.0), dual::variable<scalar, 1>(0.1)}, both);
  constexpr double h = 1e-6;
  const auto slope = [](std::array<double, 2> up, std::array<double, 2> down) {
    return (uzu::replay_error<lag>(up, both) - uzu::replay_error<lag>(down, both)) / (2 * h);
  };
  return near(at.dvalue<0>(), slope({1.0 + h, 0.1}, {1.0 - h, 0.1})) &&
         near(at.dvalue<1>(), slope({1.0, 0.1 + h}, {1.0, 0.1 - h}));
}();
static_assert(derivatives_agree, "against a central difference");

// ---- never worse than the guess ---------------------------------------------------------------

// A first step this long overshoots, and one pass is not enough to come back from it.
constexpr auto thrown = uzu::tune<lag>(std::array{1.9, 0.3}, both, iterations = 2, lr = 5.0);
static_assert(thrown.params[0] == 1.9 && thrown.params[1] == 0.3, "the guess, if nothing beat it");
static_assert(uzu::tune<lag>(truth, both, iterations = 0).params == truth, "no passes, no change");

// ---- what counts as a system ------------------------------------------------------------------

template <class T>
struct no_step {
  std::array<T, 2> params;
  void input(double);
  auto output() const -> T;
};

using scalar = dual::number<double, 0, 1>;

/// @brief Takes the tuner's scalar, but reads out a bare value.
template <class T>
struct drops {
  std::array<T, 2> params;
  void input(double);
  void step();
  auto output() const -> double;
};

/// @brief Written over `double` alone, so it cannot carry a derivative.
struct plain_only {
  std::array<double, 2> params;
  void input(double);
  void step();
  auto output() const -> double;
};

static_assert(uzu::steppable<lag<double>, double, 2, double>);
static_assert(uzu::steppable<lag<scalar>, scalar, 2, double>);
static_assert(!uzu::steppable<no_step<double>, double, 2, double>, "it has no step");
static_assert(!uzu::steppable<lag<double>, double, 3, double>, "three parameters for two");
static_assert(!uzu::steppable<lag<double>, double, 2, const char *>, "an input it does not take");
static_assert(!uzu::steppable<plain_only, scalar, 2, double>, "its scalar is not the tuner's");

// ---- and is turned away at the call -----------------------------------------------------------

template <template <class> class System, std::size_t P, class Recordings>
concept tunes = requires(const std::array<double, P> &guess, const Recordings &recordings) {
  uzu::tune<System>(guess, recordings);
};

template <template <class> class System, std::size_t P, class Recordings>
concept scored = requires(const std::array<double, P> &params, const Recordings &recordings) {
  uzu::replay_error<System>(params, recordings);
};

struct labelled {
  const char *input;
  double expected;
};

using one = std::array<sample, 8>;
using several = std::array<std::span<const sample>, 2>;
static_assert(tunes<lag, 2, one> && tunes<lag, 2, several>);
static_assert(!tunes<no_step, 2, one> && !tunes<no_step, 2, several>, "it has no step");
static_assert(!tunes<lag, 3, one>, "three parameters for two");
static_assert(!tunes<lag, 2, std::array<labelled, 8>>, "an input it does not take");
static_assert(!tunes<drops, 2, one> && scored<drops, 2, one>, "it can be replayed, not tuned");
static_assert(!scored<no_step, 2, one>, "replay_error asks the same");

// ---- a tuner, stepped by hand -----------------------------------------------------------------

/// @brief The lag, and how fast it moves: two outputs.
template <class T>
struct lag_and_speed : lag<T> {
  explicit constexpr lag_and_speed(const std::array<T, 2> &by) : lag<T>{by} {
  }
  constexpr void step() {
    const T before = this->state;
    lag<T>::step();
    speed = this->state - before;
  }
  constexpr auto output() const -> std::array<T, 2> {
    return {this->state, speed};
  }
  T speed{};
};

constexpr auto by_hand = [] {
  auto tuner = uzu::tuner<lag, 2>(std::array{1.0, 0.1});
  for (int pass = 0; pass < 200; ++pass) {
    for (const auto &[input, expected] : long_run) {
      tuner.input(input, expected);
      tuner.step();
    }
    tuner.update();
  }
  return tuner.best();
}();
static_assert(by_hand.params == from_one.params, "tune is this loop");

constexpr auto both_squared = [](const auto &output, const auto &expected) {
  constexpr auto square = uzu::squared_error{};
  return square(output[0], expected[0]) + square(output[1], expected[1]);
};

constexpr auto from_two_outputs = [] {
  auto tuner = uzu::tuner<lag_and_speed, 2, decltype(both_squared), std::array<double, 2>>(
      std::array{1.0, 0.1});
  for (int pass = 0; pass < 200; ++pass) {
    double before = 0;
    for (const auto &[input, expected] : short_run) {
      tuner.input(input, {expected, expected - before});
      before = expected;
      tuner.step();
    }
    tuner.update();
  }
  return tuner.best().params;
}();
static_assert(near(from_two_outputs[0], truth[0]) && near(from_two_outputs[1], truth[1]));

constexpr bool update_moves_and_restarts = [] {
  auto tuner = uzu::tuner<lag, 2>(std::array{1.0, 0.1});
  tuner.update();
  const bool untouched = tuner.params() == std::array{1.0, 0.1};
  tuner.input(1.0, 0.0);
  tuner.step();
  const bool stepped = tuner.output().value() == 0.1;
  tuner.update();
  const bool moved = tuner.params()[0] < 1.0 && tuner.params()[1] < 0.1;
  const bool scored = near(tuner.best().error, 0.01) && tuner.best().params[0] == 1.0;
  return untouched && stepped && moved && scored && tuner.output().value() == 0.0;
}();
static_assert(update_moves_and_restarts);

constexpr auto to_plain = [](const auto &, double) { return 0.0; };
using to_square = uzu::squared_error;
static_assert(uzu::scores_output<to_square, lag<scalar>, double, scalar>);
static_assert(!uzu::scores_output<decltype(to_plain), lag<scalar>, double, scalar>, "no slope");
static_assert(!uzu::scores_output<to_square, drops<scalar>, double, scalar>, "nor here");
static_assert(!uzu::scores_output<to_square, lag_and_speed<scalar>, double, scalar>, "two outputs");

// It is a class, so another can hold one. Its error may carry something, and is then handed over.
struct weighted {
  double weight;
  constexpr auto operator()(const auto &output, double expected) const {
    return weight * uzu::squared_error{}(output, expected);
  }
};

struct holder {
  uzu::tuner<lag, 2, weighted> tuner{std::array{1.0, 0.1}, weighted{3.0}, lr = 0.01};
};

constexpr bool held = [] {
  auto by = holder{};
  by.tuner.input(1.0, 0.0);
  by.tuner.step();
  by.tuner.update();
  return near(by.tuner.best().error, 0.03) && near(by.tuner.params()[0], 0.99);
}();
static_assert(held, "with its own error and first step");

template <template <class> class System, class Error>
concept tuner_for = requires { typename uzu::tuner<System, 2, Error>; };
static_assert(tuner_for<lag, uzu::squared_error>);
static_assert(!tuner_for<drops, uzu::squared_error>, "its output has no derivatives");
static_assert(!tuner_for<lag, decltype(to_plain)>, "nor has this error");

}  // namespace

auto main() -> int {
  return 0;
}
