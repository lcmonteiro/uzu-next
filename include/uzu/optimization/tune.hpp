/// ===============================================================================================
/// @file
///
/// @brief Finds the parameters that make a system reproduce what was recorded of it.
///
///     template <class T>                       // the scalar: written T, not double
///     struct plant {
///       std::array<T, 2> params;
///       void input(double);
///       void step();
///       auto output() const -> T;
///     };
///
///     const auto best = uzu::tune<plant>(std::array{1.0, 0.1}, recordings);
///
/// A recording is any range of `{input, expected output}` pairs, one per step, and may be of any
/// length. `recordings` is one of those, or any range of them.
///
/// To write the loop yourself, or to say what an error is, there is `uzu::tuner`: it is used as the
/// system is, and `update` moves the parameters.
///
///     auto tuner = uzu::tuner<plant>(guess, uzu::squared_error{});
///
///     for (int pass = 0; pass < 200; ++pass) {
///       for (const auto &[in, out] : recording) {
///         tuner.input(in, out);
///         tuner.step();
///       }
///       tuner.update();
///     }
///     tuner.best().params;
/// ===============================================================================================
#ifndef UZU_OPTIMIZATION_TUNE_HPP
#define UZU_OPTIMIZATION_TUNE_HPP

#include <array>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "uzu/foundation/dual/derivatives.hpp"
#include "uzu/foundation/dual/number.hpp"
#include "uzu/foundation/dual/operations/minus.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"
#include "uzu/foundation/dual/operations/plus.hpp"
#include "uzu/helpers/keywords.hpp"
#include "uzu/optimization/algorithm/rprop.hpp"

namespace uzu {

/// @brief A system over the scalar @p T: built from its @p P parameters, then given an input,
/// stepped and read, once per sample.
template <class System, class T, std::size_t P, class Input>
concept steppable = requires(System system, const std::array<T, P> &params, const Input &input) {
  System(params);
  system.input(input);
  system.step();
  system.output();
};

/// @brief Whether @p Error gives the cost of what @p System puts out where @p Expected was
/// expected, as a @p T.
///
/// It must be a @p T, not merely something that converts to one: a `double` worked out from a
/// system over dual numbers would convert, with every derivative gone, and nothing would be tuned.
template <class Error, class System, class Expected, class T>
concept scores_output =
    requires(const Error &error, const System &system, const Expected &expected) {
      requires std::same_as<std::remove_cvref_t<decltype(error(system.output(), expected))>, T>;
    };

/// @brief The square of how far an output is from the expected one: what `tune` minimises.
struct squared_error {
  template <class Output, class Expected>
    requires dual::is_number_like_v<Output>
  constexpr auto operator()(const Output &output, const Expected &expected) const {
    const auto off = output - expected;
    return off * off;
  }
};

/// @brief Whether @p R is a range of recordings, rather than one: whether its elements are ranges.
template <class R>
concept several_recordings = requires(const R &recordings) { std::begin(*std::begin(recordings)); };

namespace impl {
/// @brief The input of the first sample of @p recordings. Never called: only its type is read.
template <class Recordings>
constexpr auto first_input(const Recordings &recordings) {
  if constexpr (several_recordings<Recordings>) {
    return first_input(*std::begin(recordings));
  } else {
    const auto &[input, expected] = *std::begin(recordings);
    return input;
  }
}
}  // namespace impl

/// @brief Whether @p System, over the scalar @p T, can be stepped through @p Recordings.
template <template <class> class System, class T, std::size_t P, class Recordings>
concept replays =
    steppable<System<T>, T, P, decltype(impl::first_input(std::declval<const Recordings &>()))> &&
    scores_output<squared_error, System<T>, double, T>;

/// @brief The scalar `tune` works in: it carries a derivative by each of @p P parameters.
template <std::size_t P>
using tuning_scalar = decltype(dual::zero<double, P>());

/// @brief What `tune` found.
template <std::size_t P>
struct tuned {
  std::array<double, P> params;  ///< the best parameters tried
  double error;                  ///< what they cost, per step
};

namespace impl {
/// @brief What `uzu::tuner` makes. It is used as the system is, and adds up what each step costs
/// until `update` learns from it.
template <template <class> class System, class Expected, std::size_t P, class Error>
class system_tuner {
 public:
  using scalar = tuning_scalar<P>;

  constexpr system_tuner(const std::array<double, P> &guess, const Error &error, double first_step)
      : error_{error},
        algorithm_{rprop{lr = first_step}.template build<P, double>()},
        params_{guess},
        best_{guess, std::numeric_limits<double>::quiet_NaN()} {
    restart();
  }

  /// @brief Gives the system its input, and says what it should put out once stepped.
  template <class Input>
    requires steppable<System<scalar>, scalar, P, Input>
  constexpr auto input(const Input &given, const Expected &expected) -> void {
    system_->input(given);
    expected_ = expected;
  }

  /// @brief Steps the system, and adds what its output costs.
  constexpr auto step() -> void {
    system_->step();
    total_ += error_(system_->output(), expected_);
    ++steps_;
  }

  /// @brief What the system puts out, over dual numbers: the plain one is its `value()`.
  constexpr auto output() const -> decltype(auto) {
    return system_->output();
  }

  /// @brief Moves the parameters by what the steps since the last `update` cost, and restarts the
  /// system with them. Without a step since, it does nothing.
  ///
  /// Call it after the same recordings every time. It compares each pass with the one before, and
  /// on others it would take the change of recording for a change of its own.
  constexpr auto update() -> void {
    if (steps_ == 0) {
      return;
    }

    const auto cost = total_ * (1.0 / static_cast<double>(steps_));
    if (!tried_ || cost.value() < best_.error) {
      best_ = {params_, cost.value()};
      tried_ = true;
    }

    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
      ((params_[Is] += algorithm_.template step<Is>(cost.template dvalue<Is>())), ...);
    }(std::make_index_sequence<P>{});

    total_ = scalar{};
    steps_ = 0;
    restart();
  }

  /// @brief Starts the system afresh with the same parameters, keeping what was added up: for a
  /// second recording in the same pass.
  constexpr auto restart() -> void {
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
      system_.emplace(std::array<scalar, P>{dual::variable<scalar, Is>(params_[Is])...});
    }(std::make_index_sequence<P>{});
  }

  /// @brief The parameters the system runs with now.
  constexpr auto params() const -> const std::array<double, P> & {
    return params_;
  }

  /// @brief The best parameters that were tried, and what they cost per step: `nan` before the
  /// first `update`.
  constexpr auto best() const -> const tuned<P> & {
    return best_;
  }

 private:
  Error error_;
  rprop::instance<P, double> algorithm_;
  std::array<double, P> params_;
  tuned<P> best_;
  bool tried_ = false;

  /// Built in place each time: a system may hold a graph, which points at the system's own nodes.
  std::optional<System<scalar>> system_{};
  Expected expected_{};
  scalar total_{};
  std::size_t steps_ = 0;
};
}  // namespace impl

/// @brief A tuner for @p System, starting from @p guess: `input`, `step` and `output` as the system
/// has them, and `update` to move the parameters once a pass over the recordings is done.
/// @tparam Expected What is said to be expected of a step: a `double`, unless given.
/// @param error What an output costs, zero or more: called at every step with the output and what
/// was expected. `squared_error`, or one's own; the output may be anything it can score.
/// @param args `lr`, the first step of every parameter in its own units, 0.1 unless given.
template <
    template <class> class System, class Expected = double, std::size_t P, class Error,
    impl::keyword_argument... Args>
  requires scores_output<Error, System<tuning_scalar<P>>, Expected, tuning_scalar<P>>
constexpr auto tuner(const std::array<double, P> &guess, const Error &error, const Args &...args) {
  impl::keyword_set<impl::lr_tag>::check<Args...>();
  return impl::system_tuner<System, Expected, P, Error>{
      guess, error, impl::find_one<impl::lr_tag>(0.1, args...)};
}

/// @brief How far a system with these parameters is from what was recorded: the mean, over every
/// sample, of the squared difference. Each recording is replayed by a new system.
///
/// `tune` minimises this. Call it with the tuned parameters and recordings they were not tuned
/// on to see whether they hold there.
/// @param params The parameters, plain or dual.
/// @param recordings One, or a range of them, with at least one sample in all.
template <template <class> class System, class T, std::size_t P, class Recordings>
  requires replays<System, T, P, Recordings>
constexpr auto replay_error(const std::array<T, P> &params, const Recordings &recordings) -> T {
  auto total = T{};
  std::size_t count = 0;

  const auto replay = [&](const auto &recording) {
    auto system = System<T>(params);
    for (const auto &[input, expected] : recording) {
      system.input(input);
      system.step();
      total += squared_error{}(system.output(), expected);
      ++count;
    }
  };

  if constexpr (several_recordings<Recordings>) {
    for (const auto &recording : recordings) {
      replay(recording);
    }
  } else {
    replay(recordings);
  }

  return total * (1.0 / static_cast<double>(count));
}

/// @brief The parameters that bring @p System closest to @p recordings, searching from @p guess.
///
/// Every pass replays every recording, over dual numbers, so one pass gives the error's derivative
/// by each parameter; `rprop` takes the step. What is returned is the best that was tried, not the
/// last, so it is never worse than the guess.
///
/// It walks downhill from the guess, and can stop in the wrong valley: if the error stays large,
/// start from elsewhere. A guess that makes the system blow up gives a `nan` error, and is returned
/// as it was. A parameter that must stay in a range is read through `uzu::bounded`
/// inside the system.
/// @param args `iterations`, how many passes, 200 unless given; and `lr`, the first step of every
/// parameter in its own units, 0.1 unless given.
template <
    template <class> class System, std::size_t P, class Recordings, impl::keyword_argument... Args>
  requires replays<System, double, P, Recordings> &&
               replays<System, tuning_scalar<P>, P, Recordings>
constexpr auto tune(
    const std::array<double, P> &guess, const Recordings &recordings,
    const Args &...args) -> tuned<P> {
  impl::keyword_set<impl::iterations_tag, impl::lr_tag>::check<Args...>();
  const auto passes = impl::find_one<impl::iterations_tag>(200, args...);
  const auto first_step = impl::find_one<impl::lr_tag>(0.1, args...);

  auto tuner = uzu::tuner<System>(guess, squared_error{}, lr = first_step);

  const auto replay = [&](const auto &recording) {
    tuner.restart();
    for (const auto &[input, expected] : recording) {
      tuner.input(input, expected);
      tuner.step();
    }
  };

  for (auto pass = decltype(passes){0}; pass < passes; ++pass) {
    if constexpr (several_recordings<Recordings>) {
      for (const auto &recording : recordings) {
        replay(recording);
      }
    } else {
      replay(recordings);
    }
    tuner.update();
  }

  const auto &params = tuner.best().params;
  return {params, replay_error<System>(params, recordings)};
}

}  // namespace uzu

#endif  // UZU_OPTIMIZATION_TUNE_HPP
