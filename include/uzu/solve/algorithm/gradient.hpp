/// ===============================================================================================
/// @file
///
/// @brief Plain gradient descent.
///
/// An algorithm is a builder holding hyper-parameters, and an `instance<Width, T>` the graph (or
/// the tuner) asks it for once the number of indices and the scalar type are known. `T` is
/// `double` when fitting, and a dual carrying the parameter tangents when a tuner is tracking the
/// fit - which is why state, where there is any, is kept in `T`.
///
///     template <std::size_t Index, class G> T step(const G &bounded_gradient);
/// ===============================================================================================
#ifndef UZU_SOLVE_ALGORITHM_GRADIENT_HPP
#define UZU_SOLVE_ALGORITHM_GRADIENT_HPP

#include <cstddef>

#include "uzu/core/keywords.hpp"
#include "uzu/dual/lift.hpp"
#include "uzu/dual/operations.hpp"

namespace uzu {

/// @brief `delta = -lr * g`. Stateless: the instance is the hyper-parameter and nothing else.
class gradient {
 public:
  template <std::size_t Width, class T>
  class instance {
   public:
    constexpr explicit instance(double rate) : rate_{rate} {
    }

    template <std::size_t Index, class G>
    constexpr auto step(const G& g) -> T {
      static_assert(Index < Width, "index outside what this instance was built for");
      using dual::operator*;
      return dual::lift<T>(-rate_ * g);
    }

   private:
    double rate_{};
  };

  /// @brief Builds the algorithm from `lr`, defaulting to 0.1.
  template <impl::keyword_argument... Args>
  explicit constexpr gradient(const Args&... args)
      : rate_{impl::find_one<impl::lr_tag>(0.1, args...)} {
  }

  template <std::size_t Width, class T = double>
  constexpr auto build() const -> instance<Width, T> {
    return instance<Width, T>{rate_};
  }

 private:
  double rate_{};
};

}  // namespace uzu

#endif  // UZU_SOLVE_ALGORITHM_GRADIENT_HPP
