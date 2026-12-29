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
/// ===============================================================================================
#ifndef UZU_OPTIMIZATION_TUNE_HPP
#define UZU_OPTIMIZATION_TUNE_HPP

#include <array>
#include <concepts>
#include <cstddef>
#include <iterator>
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
///
/// Its output must be a @p T, not merely something that converts to one: a `double` read out of a
/// system over dual numbers would convert, with every derivative gone, and nothing would be tuned.
template <class System, class T, std::size_t P, class Input>
concept steppable = requires(System system, const std::array<T, P> &params, const Input &input) {
  System{params};
  system.input(input);
  system.step();
  requires std::same_as<std::remove_cvref_t<decltype(system.output())>, T>;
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
    steppable<System<T>, T, P, decltype(impl::first_input(std::declval<const Recordings &>()))>;

/// @brief The scalar `tune` works in: it carries a derivative by each of @p P parameters.
template <std::size_t P>
using tuning_scalar = decltype(dual::zero<double, P>());

/// @brief What `tune` found.
template <std::size_t P>
struct tuned {
  std::array<double, P> params;  ///< the best parameters tried
  double error;                  ///< their `replay_error`
};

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
    auto system = System<T>{params};
    for (const auto &[input, expected] : recording) {
      system.input(input);
      system.step();
      const T off = system.output() - expected;
      total += off * off;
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

  return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    using scalar = tuning_scalar<P>;

    auto algorithm = rprop{lr = first_step}.template build<P, double>();
    auto params = guess;
    auto best = tuned<P>{guess, replay_error<System>(guess, recordings)};

    for (auto pass = decltype(passes){0}; pass < passes; ++pass) {
      const auto error = replay_error<System>(
          std::array<scalar, P>{dual::variable<scalar, Is>(params[Is])...}, recordings);
      if (error.value() < best.error) {
        best = {params, error.value()};
      }
      ((params[Is] += algorithm.template step<Is>(error.template dvalue<Is>())), ...);
    }

    return best;
  }(std::make_index_sequence<P>{});
}

}  // namespace uzu

#endif  // UZU_OPTIMIZATION_TUNE_HPP
