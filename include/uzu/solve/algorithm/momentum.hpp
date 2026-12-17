/// ===============================================================================================
/// @file
///
/// @brief Gradient descent with momentum. See gradient.hpp for what an algorithm supplies.
/// ===============================================================================================
#ifndef UZU_SOLVE_ALGORITHM_MOMENTUM_HPP
#define UZU_SOLVE_ALGORITHM_MOMENTUM_HPP

#include <array>
#include <cstddef>

#include "uzu/core/keywords.hpp"
#include "uzu/dual/lift.hpp"
#include "uzu/dual/operations.hpp"

namespace uzu {

/// @brief The heavy ball: one velocity per index, accelerated by the bounded gradient and bled
/// by `beta`.
///
///     v <- beta * v + g
///     delta = -lr * v
///
/// The velocity is state that depends on everything before it, so a tracking run keeps it as a
/// dual too: the step's derivative with respect to the parameters includes the history.
/// `beta = 0` is plain descent exactly.
class momentum {
 public:
  template <std::size_t Width, class T>
  class instance {
   public:
    constexpr instance(double rate, double decay) : rate_{rate}, decay_{decay} {
    }

    template <std::size_t Index, class G>
    constexpr auto step(const G& g) -> T {
      static_assert(Index < Width, "index outside what this instance was built for");
      using dual::operator*, dual::operator+;

      auto& v = velocity_[Index];
      v = dual::lift<T>(decay_ * v + g);
      return dual::lift<T>(-rate_ * v);
    }

   private:
    double rate_{};
    double decay_{};
    std::array<T, Width> velocity_{};
  };

  /// @brief Builds the algorithm from `lr` and `beta`, defaulting to 0.1 and 0.9.
  template <impl::keyword_argument... Args>
  explicit constexpr momentum(const Args&... args)
      : rate_{impl::find_one<impl::lr_tag>(0.1, args...)},
        decay_{impl::find_one<impl::beta_tag>(0.9, args...)} {
  }

  template <std::size_t Width, class T = double>
  constexpr auto build() const -> instance<Width, T> {
    return instance<Width, T>{rate_, decay_};
  }

 private:
  double rate_{};
  double decay_{};
};

}  // namespace uzu

#endif  // UZU_SOLVE_ALGORITHM_MOMENTUM_HPP
