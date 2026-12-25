/// ===============================================================================================
/// @file
///
/// @brief Plain gradient descent.
///
/// See `uzu/optimization/algorithm.hpp` for what an algorithm has to supply and why it is two
/// types.
/// ===============================================================================================
#ifndef UZU_OPTIMIZATION_ALGORITHM_GRADIENT_HPP
#define UZU_OPTIMIZATION_ALGORITHM_GRADIENT_HPP

#include <cstddef>

#include "uzu/foundation/dual/operations/multiplies.hpp"
#include "uzu/foundation/dual/operations/negate.hpp"
#include "uzu/helpers/keywords.hpp"

namespace uzu {

/// @brief Plain gradient descent: the step is the bounded gradient, scaled.
///
/// Keeps nothing, so it is its own instance at every width and the index goes unused.
///
/// @tparam R What `lr` is held in, deduced from what it was given: `double`, or a dual number for
/// a fit differentiated by its own rate. The graph's scalar must then carry its indices too.
template <class R = double>
class gradient {
 public:
  using value_type = R;

  /// @brief What a graph of this width runs. Stateless, so the builder itself.
  template <std::size_t Width, class T>
    requires dual::convertible_to<R, T>
  using instance = gradient;

  /// @brief Builds the algorithm from `lr`, which defaults to 0.1.
  template <impl::keyword_argument... Args>
  explicit constexpr gradient(const Args &...args)
      : rate_{impl::find_one<impl::lr_tag>(R{0.1}, args...)} {
    impl::keyword_set<impl::lr_tag>::check<Args...>();
  }

  /// @brief Nothing to size, so the instance is a copy of the builder.
  template <std::size_t Width, class T>
    requires dual::convertible_to<R, T>
  constexpr auto build() const -> instance<Width, T> {
    return *this;
  }

  /// @brief The delta for one bounded gradient component.
  template <std::size_t Index, class T>
  constexpr auto step(const T &slope) -> T {
    return static_cast<T>(-rate_ * slope);
  }

 private:
  R rate_{};
};

template <impl::keyword_argument... Args>
gradient(const Args &...) -> gradient<impl::scalar_of_arguments<Args...>>;

}  // namespace uzu

#endif  // UZU_OPTIMIZATION_ALGORITHM_GRADIENT_HPP
