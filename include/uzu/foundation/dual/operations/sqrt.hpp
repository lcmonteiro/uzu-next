/// ===============================================================================================
/// @file
///
/// @brief Defines square root operations for dual numbers, including derivative
/// computations and element-wise array transforms.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_OPERATIONS_SQRT_HPP
#define UZU_FOUNDATION_DUAL_OPERATIONS_SQRT_HPP

#include <cmath>
#include <functional>

#include "uzu/foundation/dual/operations/base.hpp"
#include "uzu/foundation/dual/operations/divides.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"

namespace dual {
/// @brief Functor for computing square root and its derivative for dual
/// numbers.
struct sqrt_operation : unary_operation_cached<sqrt_operation> {
  /// @brief Computes the square root of a value.
  template <class T>
  auto value(const T &v) const {
    using std::sqrt;
    return sqrt(v);
  }

  /// @brief The derivative of the square root, `n.d / (2 * value)`.
  ///
  /// Zero at zero for what does not vary there, where the formula would divide zero by zero: a
  /// constant, or `x * x`. What does vary has an infinite slope.
  template <class T>
  auto dvalue(const duo<T> &n, const T &value) const -> T {
    if (value == 0 && vanishes(n.d)) {
      return T{0};
    }
    return n.d / (T{2} * value);
  }
};

/// @brief `sqrt` for dual numbers. Found by ADL: call it unqualified.
template <number_operand T>
inline auto sqrt(const T &n) {
  return std::invoke(sqrt_operation{}, n);
}

/// @brief Functor for element-wise square root transformation on arrays.
struct sqrt_transform : transform_unary_operation<sqrt_transform> {
  /// @brief Applies square root to an array element.
  template <class T>
  auto transform(const T &n) const {
    return sqrt(n);
  }
};

/// @brief `sqrt` for arrays of dual numbers. Found by ADL: call it unqualified.
/// element.
template <array_operand T>
inline auto sqrt(const T &n) {
  return std::invoke(sqrt_transform{}, n);
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_OPERATIONS_SQRT_HPP
