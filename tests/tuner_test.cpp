/// `uzu::tuner`: it recovers the parameters a system was recorded with, from recordings of
/// different lengths; its best is never worse than the guess; and what cannot be stepped, or learnt
/// from, is rejected.

#include <array>
#include <cstddef>
#include <span>
#include <type_traits>

#include "uzu.h"

namespace {

using uzu::lr;

/// @brief A first-order lag: a gain, and how much of the way it goes each step.
template <class T>
struct lag {
  static constexpr std::size_t parameters = 2;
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

constexpr auto near(double a, double b) -> bool {
  return a - b < 1e-6 && b - a < 1e-6;
}

// ---- what it finds ----------------------------------------------------------------------------

using runs = std::span<const std::span<const sample>>;
constexpr auto both = std::array<std::span<const sample>, 2>{short_run, long_run};
constexpr auto one = std::array<std::span<const sample>, 1>{long_run};

constexpr void learn(auto &tuner, runs recordings, int passes) {
  for (int pass = 0; pass < passes; ++pass) {
    for (const auto &recording : recordings) {
      tuner.restart();
      for (const auto &[input, expected] : recording) {
        tuner.input(input, expected);
        tuner.step();
      }
    }
    tuner.update();
  }
}

constexpr auto tuned(std::array<double, 2> guess, runs recordings, int passes, double first) {
  auto tuner = uzu::tuner<lag>(guess, lr = first);
  learn(tuner, recordings, passes);
  return tuner.best();
}

constexpr auto found = tuned({1.0, 0.1}, both, 200, 0.1);
static_assert(near(found.params[0], truth[0]) && near(found.params[1], truth[1]), "recovered");
static_assert(tuned(truth, both, 1, 0.1).error == 0.0, "the truth reproduces its recordings");
static_assert(tuned(found.params, both, 1, 0.1).error == found.error, "the error is theirs");
static_assert(near(tuned({4.0, 0.6}, both, 200, 0.1).params[0], truth[0]), "from the other side");
static_assert(near(tuned({1.0, 0.1}, one, 200, 0.1).params[1], truth[1]), "from one recording");

// ---- the way it steps -------------------------------------------------------------------------

/// @brief The sign of what the first update does to parameter @p I: against the slope.
template <std::size_t I>
constexpr auto steps_down(std::array<double, 2> from) -> bool {
  auto tuner = uzu::tuner<lag>(from);
  learn(tuner, both, 1);
  auto up = from;
  auto down = from;
  up[I] += 1e-6;
  down[I] -= 1e-6;
  const bool rises = tuned(up, both, 1, 0.1).error > tuned(down, both, 1, 0.1).error;
  return rises == (tuner.params()[I] < from[I]);
}
static_assert(steps_down<0>({1.0, 0.1}) && steps_down<1>({1.0, 0.1}));
static_assert(steps_down<0>({4.0, 0.6}) && steps_down<1>({4.0, 0.6}));

// ---- never worse than the guess ---------------------------------------------------------------

// A first step this long overshoots, and one pass is not enough to come back from it.
static_assert(tuned({1.9, 0.3}, both, 2, 5.0).params == std::array{1.9, 0.3}, "nothing beat it");
static_assert(tuned(truth, both, 0, 0.1).params == truth, "no passes, no change");

// ---- what counts as a system ------------------------------------------------------------------

template <class T>
struct no_step {
  static constexpr std::size_t parameters = 2;
  std::array<T, 2> params;
  void input(double);
  auto output() const -> T;
};

using scalar = dual::number<double, 0, 1>;

/// @brief Takes the tuner's scalar, but reads out a bare value.
template <class T>
struct drops {
  static constexpr std::size_t parameters = 2;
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

// ---- several outputs, and its state -------------------------------------------------------------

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

constexpr auto both_squared = [](const auto &output, const auto &expected) {
  constexpr auto square = uzu::squared_error{};
  return square(output[0], expected[0]) + square(output[1], expected[1]);
};

constexpr auto from_two_outputs = [] {
  auto tuner = uzu::tuner<lag_and_speed, decltype(both_squared), std::array<double, 2>>(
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
  auto tuner = uzu::tuner<lag>(std::array{1.0, 0.1});
  tuner.update();
  const auto none = tuner.best();
  const bool untouched = tuner.params() == std::array{1.0, 0.1} && none.params == tuner.params() &&
                         none.error != none.error;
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
  uzu::tuner<lag, weighted> tuner{std::array{1.0, 0.1}, weighted{3.0}, lr = 0.01};
};

constexpr bool held = [] {
  auto by = holder{};
  by.tuner.input(1.0, 0.0);
  by.tuner.step();
  by.tuner.update();
  return near(by.tuner.best().error, 0.03) && near(by.tuner.params()[0], 0.99);
}();
static_assert(held, "with its own error and first step");

constexpr bool unscored_before_input = [] {
  auto tuner = uzu::tuner<lag>(std::array{1.0, 0.1});
  tuner.step();
  tuner.update();
  const bool untouched = tuner.params() == std::array{1.0, 0.1};

  // Nor is a second recording scored by what the first ended on.
  tuner.input(1.0, 0.0);
  tuner.step();
  tuner.restart();
  tuner.step();
  tuner.update();
  return untouched && near(tuner.best().error, 0.01);
}();
static_assert(unscored_before_input, "nothing is expected yet");

/// @brief In `float` throughout: the parameters, what is found and what is expected.
constexpr auto in_float = [] {
  auto tuner = uzu::tuner<lag, uzu::squared_error, float, float>(std::array{1.0F, 0.1F});
  for (int pass = 0; pass < 100; ++pass) {
    for (const auto &[input, expected] : long_run) {
      tuner.input(input, static_cast<float>(expected));
      tuner.step();
    }
    tuner.update();
  }
  return tuner.best();
}();
static_assert(std::is_same_v<decltype(in_float), const uzu::tuned<float, 2>>);
static_assert(in_float.error < 1e-6F, "it reproduces the recording");
static_assert(in_float.params[0] > 1.99F && in_float.params[0] < 2.01F);

template <template <class> class System, class Error>
concept tuner_for = requires { typename uzu::tuner<System, Error>; };
static_assert(tuner_for<lag, uzu::squared_error>);
static_assert(!tuner_for<drops, uzu::squared_error>, "its output has no derivatives");
static_assert(!tuner_for<lag, decltype(to_plain)>, "nor has this error");

/// @brief Says how many parameters it has, and is built from one fewer.
template <class T>
struct miscounts {
  static constexpr std::size_t parameters = 3;
  std::array<T, 2> params;
  void input(double);
  void step();
  auto output() const -> T;
};

/// @brief Does not say.
template <class T>
struct uncounted {
  std::array<T, 2> params;
  void input(double);
  void step();
  auto output() const -> T;
};
static_assert(uzu::has_parameters<lag<double>> && !uzu::has_parameters<uncounted<double>>);
static_assert(!tuner_for<uncounted, uzu::squared_error>, "how many is not said");
static_assert(!tuner_for<miscounts, uzu::squared_error>, "it is built from fewer than it says");

template <class Tuner, class Input>
concept takes = requires(Tuner &tuner, const Input &input) { tuner.input(input, 0.0); };
static_assert(takes<uzu::tuner<lag>, double>);
static_assert(!takes<uzu::tuner<lag>, const char *>, "not an input of the system's");
static_assert(!takes<uzu::tuner<no_step>, double>, "it has no step");

static_assert(!std::is_copy_constructible_v<uzu::tuner<lag>>, "its system may point at itself");
static_assert(!std::is_move_constructible_v<uzu::tuner<lag>>);
static_assert(!std::is_copy_assignable_v<uzu::tuner<lag>>);

}  // namespace

auto main() -> int {
  return 0;
}
