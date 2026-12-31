/// ===============================================================================================
/// @file
///
/// @brief Finds the parameters that make a system reproduce what was recorded of it.
///
///     template <class T>                       // the scalar: written T, not double
///     struct plant {
///       static constexpr std::size_t parameters = 2;
///       std::array<T, parameters> params;
///       void input(double);
///       void step();
///       auto output() const -> T;
///     };
///
///     auto tuner = uzu::tuner<plant>{std::array{1.0, 0.1}};
///
///     for (int pass = 0; pass < 200; ++pass) {
///       for (const auto &[in, expected] : recording) {
///         tuner.input(in, expected);
///         tuner.step();
///       }
///       tuner.update();
///     }
///     tuner.best().params;
///
/// It is used as the system is, except that `input` also takes what is expected of the step.
/// ===============================================================================================
#ifndef UZU_OPTIMIZATION_TUNER_HPP
#define UZU_OPTIMIZATION_TUNER_HPP

#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>

#include "uzu/foundation/dual/array.hpp"
#include "uzu/foundation/dual/derivatives.hpp"
#include "uzu/foundation/dual/functional/apply.hpp"
#include "uzu/foundation/dual/number.hpp"
#include "uzu/foundation/dual/operations/divides.hpp"
#include "uzu/foundation/dual/operations/minus.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"
#include "uzu/foundation/dual/operations/plus.hpp"
#include "uzu/helpers/keywords.hpp"
#include "uzu/helpers/ranges.hpp"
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

/// @brief The square of how far an output is from the expected one: what a tuner minimises
/// unless given another.
struct squared_error {
  template <class Output, class Expected>
    requires dual::is_number_like_v<Output>
  constexpr auto operator()(const Output &output, const Expected &expected) const {
    const auto off = output - expected;
    return off * off;
  }
};

/// @brief An @p Algorithm made from its keywords, ready to step @p Width indices of a @p T.
template <class Algorithm, std::size_t Width, class T, impl::keyword_argument... Args>
constexpr auto build(const Args &...args) {
  return Algorithm{args...}.template build<Width, T>();
}

/// @brief What @p algorithm moves index @p I by, for this @p slope.
template <std::size_t I, class Algorithm, class T>
constexpr auto step(Algorithm &algorithm, const T &slope) {
  return algorithm.template step<I>(slope);
}

/// @brief Whether @p System says how many parameters it has, as `static constexpr` `parameters`.
template <class System>
concept has_parameters = requires { requires(System::parameters > 0); };

/// @brief The scalar a tuner works in: a @p T that carries a derivative by each parameter of
/// @p System.
template <template <class> class System, class T>
using tuning_scalar = decltype(dual::zero<T, System<T>::parameters>());

/// @brief Whether a tuner can tune @p System, by this @p Error: it says how many parameters it has,
/// is built from that many, and its output can be scored without losing the derivatives.
template <template <class> class System, class Error, class Expected, class T>
concept tunable =
    has_parameters<System<T>> &&
    std::constructible_from<
        System<tuning_scalar<System, T>>,
        const std::array<tuning_scalar<System, T>, System<T>::parameters> &> &&
    scores_output<Error, System<tuning_scalar<System, T>>, Expected, tuning_scalar<System, T>>;

/// @brief What a tuner found.
template <class T, std::size_t N>
struct tuned {
  std::array<T, N> params;  ///< the best parameters tried
  T error;                  ///< what they cost, per step
};

/// @brief Tunes a @p System stepped by hand: `input`, `step` and `output` as the system has them,
/// and `update` to move the parameters once a pass over the recordings is done.
///
/// It adds up what each step costs over dual numbers, so that one pass gives the cost's derivative
/// by each parameter, and `rprop` takes the step.
///
/// It walks downhill from the guess, and can stop in the wrong valley: if the error stays large,
/// start from elsewhere. A guess that makes the system blow up gives a `nan` error, and stays where
/// it is. A parameter that must stay in a range is read through `uzu::bounded` inside the system.
/// @tparam System The system, over whatever scalar it is given. It says how many `parameters`
/// it has, and is built from an array of that many.
/// @tparam Error What an output costs, zero or more: called at every step with the output and what
/// was expected. The output may be anything it can score.
/// @tparam Expected What is said to be expected of a step.
/// @tparam T The plain type of the parameters and of the error.
template <
    template <class> class System, class Error = squared_error, class Expected = double,
    class T = double>
  requires tunable<System, Error, Expected, T>
class tuner {
 public:
  /// @brief How many parameters the system has.
  static constexpr std::size_t N_PARAMS = System<T>::parameters;

  using scalar = tuning_scalar<System, T>;
  using params_type = std::array<T, N_PARAMS>;
  using system_type = System<scalar>;
  using algorithm_type = rprop::instance<N_PARAMS, T>;
  using tuned_type = tuned<T, N_PARAMS>;

  /// @brief Starts from @p guess.
  /// @param args `lr`, the first step of every parameter in its own units, 0.1 unless given.
  template <impl::keyword_argument... Args>
  explicit constexpr tuner(const params_type &guess, const Args &...args)
      : tuner(guess, Error{}, args...) {
  }

  /// @brief Starts from @p guess, with this @p error_fn.
  template <impl::keyword_argument... Args>
  constexpr tuner(const params_type &guess, const Error &error_fn, const Args &...args)
      : error_fn_{error_fn}, algorithm_{build<rprop, N_PARAMS, T>(args...)}, params_{guess} {
    restart();
  }

  /// @brief Neither copied nor moved: a system may hold a graph, which would go on pointing at the
  /// nodes of the one it was copied from.
  tuner(const tuner &) = delete;
  auto operator=(const tuner &) -> tuner & = delete;

  /// @brief Gives the system its input, and says what it should put out once stepped.
  template <class Input>
    requires steppable<system_type, scalar, N_PARAMS, Input>
  constexpr auto input(const Input &given, const Expected &expected) -> void {
    system_->input(given);
    expected_ = expected;
  }

  /// @brief Steps the system, and adds what its output costs. Before the first `input` nothing is
  /// expected, so nothing is added.
  constexpr auto step() -> void {
    system_->step();
    if (expected_) {
      error_ += error_fn_(system_->output(), *expected_);
      ++steps_;
    }
  }

  /// @brief What the system puts out, over dual numbers: the plain one is its `value()`.
  constexpr auto output() const -> decltype(auto) {
    return system_->output();
  }

  /// @brief Moves the parameters by what the steps since the last `update` cost, and restarts the
  /// system with them. If none was scored since, it does nothing.
  ///
  /// Call it after the same recordings every time. It compares each pass with the one before, and
  /// on others it would take the change of recording for a change of its own.
  constexpr auto update() -> void {
    if (steps_ == 0) {
      return;
    }

    const auto error = error_ / steps_;
    if (!best_ || error.value() < best_->error) {
      best_ = tuned_type{params_, error.value()};
    }

    for_each_index<N_PARAMS>(
        [&](auto i) { params_[i] += uzu::step<i>(algorithm_, dual::dvalue<i>(error)); });

    error_ = scalar{};
    steps_ = 0;
    restart();
  }

  /// @brief Starts the system afresh with the same parameters, keeping what was added up: for a
  /// second recording in the same pass.
  constexpr auto restart() -> void {
    expected_.reset();
    dual::apply(
        [&](const auto &...each) {
          system_.emplace(std::array<scalar, N_PARAMS>{scalar{each}...});
        },
        dual::make_array<0>(params_));
  }

  /// @brief The parameters the system runs with now.
  constexpr auto params() const -> const params_type & {
    return params_;
  }

  /// @brief The best parameters that were tried, and what they cost per step: the guess and
  /// `nan` before the first `update`.
  constexpr auto best() const -> tuned_type {
    return best_.value_or(tuned_type{params_, std::numeric_limits<T>::quiet_NaN()});
  }

 private:
  Error error_fn_;
  scalar error_{};  ///< what the steps since the last `update` cost, added up
  std::size_t steps_ = 0;
  std::optional<Expected> expected_{};

  algorithm_type algorithm_;
  params_type params_;
  std::optional<tuned_type> best_{};

  /// Built in place each time: a system may hold a graph, which points at the system's own nodes.
  std::optional<system_type> system_{};
};

}  // namespace uzu

#endif  // UZU_OPTIMIZATION_TUNER_HPP
