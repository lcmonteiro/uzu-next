/// ===============================================================================================
/// @file
///
/// @brief A value kept between two limits, smoothly: what a node holds is free, and what an edge
/// reads from it is not.
///
///     constexpr auto spread = uzu::bounded{0.3, 3.0};
///
///     auto u = unknowns(init = {spread.inverse(0.5)});  // the node starts where spread is 0.5
///     const auto s = spread(get<0>(u));                 // in the edge's error: 0.3 < s < 3.0
///
/// Clamping in `plus` keeps a value in range too, but what moves it is a gradient that knows
/// nothing of the limit. Here the limit is part of what is differentiated.
/// ===============================================================================================
#ifndef UZU_HELPERS_BOUNDED_HPP
#define UZU_HELPERS_BOUNDED_HPP

#include <cmath>

#include "uzu/foundation/dual/number.hpp"
#include "uzu/foundation/dual/operations.hpp"

namespace uzu {

/// @brief The range `(low, high)`, as a sigmoid over the whole real line.
///
/// The slope is steepest halfway and fades towards either limit, so a value far out is slow to
/// come back, and past about 37 it has rounded to the limit and no longer moves. Built on `exp`,
/// so it is for run time only.
struct bounded {
  double low;
  double high;

  /// @brief The value in range that the free number @p x stands for: a plain one, or a dual.
  template <class T>
    requires dual::is_number_like_v<T>
  auto operator()(const T &x) const {
    using std::exp;
    // Either form is the sigmoid; each keeps its `exp` at most 1, which cannot overflow.
    if (x < 0.0) {
      const auto e = exp(x);
      return low + (high - low) * (e / (1.0 + e));
    }
    return low + (high - low) * (1.0 / (1.0 + exp(-x)));
  }

  /// @brief The free number that stands for @p value, which must be strictly between the limits.
  auto inverse(double value) const -> double {
    return std::log((value - low) / (high - value));
  }
};

}  // namespace uzu

#endif  // UZU_HELPERS_BOUNDED_HPP
