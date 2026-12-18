/// ===============================================================================================
/// @file
///
/// @brief Resilient propagation: a step size per index, adapted by the sign of the gradient.
/// See gradient.hpp for what an algorithm supplies.
/// ===============================================================================================
#ifndef UZU_SOLVE_ALGORITHM_RPROP_HPP
#define UZU_SOLVE_ALGORITHM_RPROP_HPP

#include <array>
#include <cstddef>

#include "uzu/core/keywords.hpp"
#include "uzu/dual/lift.hpp"
#include "uzu/dual/number.hpp"

namespace uzu {

/// @brief Resilient propagation (iRprop-): every index keeps its own step size, and only the sign
/// of the gradient is read.
///
///     same sign as last pass     step <- min(step * 1.2, step_max),  delta = -sign(g) * step
///     sign flipped               step <- max(step * 0.5, step_min),  delta = 0, forget the sign
///     zero                       delta = 0
///
/// It suits the kernel: far from the minimum the bounded gradient is saturated and a fixed `lr`
/// overshoots; near it the gradient shrinks with its square and a fixed `lr` crawls. Rprop reads
/// neither magnitude - a step grows geometrically while the sign holds and halves when it flips.
/// `lr` is the step every index starts with, in the estimate's own units, and rprop is not
/// sensitive to it.
///
/// **It cannot be tuned through.** A step depends on the gradient only through its sign, and the
/// step sizes only through the history of signs, so the step is piecewise constant in anything
/// upstream: its derivative with respect to a parameter is exactly zero. A tracked fit would
/// carry every tangent through unchanged and report a zero gradient, so tracking a graph that
/// uses rprop is a compile error (see `differentiable`). Online, it is the fastest of the three
/// to converge.
class rprop {
 public:
  static constexpr double grow = 1.2;
  static constexpr double shrink = 0.5;
  static_assert(grow > 1 && shrink < 1 && grow * shrink < 1, "an oscillating index must settle");

  static constexpr double step_max = 50.0;
  static constexpr double step_min = 1e-12;

  /// @brief Whether a tuner can differentiate a fit through this algorithm. See above.
  static constexpr bool differentiable = false;

  template <std::size_t Width, class T>
  class instance {
   public:
    constexpr explicit instance(double initial) {
      size_.fill(initial);
    }

    template <std::size_t Index, class G>
    constexpr auto step(const G& g) -> T {
      static_assert(Index < Width, "index outside what this instance was built for");

      auto& size = size_[Index];
      auto& last = last_[Index];

      const double value = dual::scalar(g);
      const double sign = value > 0.0 ? 1.0 : value < 0.0 ? -1.0 : 0.0;
      const double agreement = sign * last;

      if (agreement < 0.0) {
        // Overshot: shrink, skip this pass, and forget the sign so the next pass neither grows
        // nor shrinks again on the strength of the one just undone.
        size = size * shrink < step_min ? step_min : size * shrink;
        last = 0.0;
        return dual::lift<T>(0.0);
      }
      if (agreement > 0.0) {
        size = size * grow > step_max ? step_max : size * grow;
      }
      last = sign;
      return dual::lift<T>(-sign * size);
    }

   private:
    std::array<double, Width> size_{};
    std::array<double, Width> last_{};
  };

  /// @brief Builds the algorithm from `lr`, the step every index starts with: 0.1 by default.
  template <impl::keyword_argument... Args>
  explicit constexpr rprop(const Args&... args)
      : initial_{impl::find_one<impl::lr_tag>(0.1, args...)} {
  }

  template <std::size_t Width, class T = double>
  constexpr auto build() const -> instance<Width, T> {
    return instance<Width, T>{initial_};
  }

 private:
  double initial_{};
};

}  // namespace uzu

#endif  // UZU_SOLVE_ALGORITHM_RPROP_HPP
