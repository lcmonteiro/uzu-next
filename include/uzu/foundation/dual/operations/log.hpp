/// ===============================================================================================
/// @file
///
/// @brief Defines logarithm operations for dual numbers, including derivative
/// computations and element-wise array transforms.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_OPERATIONS_LOG_HPP
#define UZU_FOUNDATION_DUAL_OPERATIONS_LOG_HPP

#include <cmath>
#include <functional>

#include "uzu/foundation/dual/operations/base.hpp"
#include "uzu/foundation/dual/operations/divides.hpp"

namespace dual {
/// @brief Functor for computing the natural logarithm and its derivative for
/// dual numbers.
struct log_operation : unary_operation_cached<log_operation> {
  /// @brief Computes the natural logarithm of a value.
  template <class T>
  auto value(const T &v) const {
    using std::log;
    return log(v);
  }

  /// @brief The derivative of the logarithm, `n.d / n.v`.
  ///
  /// NaN for a negative value, where the logarithm has no real derivative; an infinity at zero,
  /// which is the limit there - or zero, for what does not vary.
  template <class T>
  auto dvalue(const duo<T> &n, const T &value) const -> T {
    if (n.v < 0) {
      return value;  // NaN, at every level
    }
    if (n.v == 0 && vanishes(n.d)) {
      return T{0};
    }
    return n.d / n.v;
  }
};

/// @brief `log` for dual numbers. Found by ADL: call it unqualified.
template <number_operand T>
inline auto log(const T &n) {
  return std::invoke(log_operation{}, n);
}

/// @brief Functor for element-wise logarithm transformation on dual arrays.
struct log_transform : transform_unary_operation<log_transform> {
  /// @brief Applies the logarithm transformation to an array element.
  template <class T>
  auto transform(const T &n) const {
    return log(n);
  }
};

/// @brief `log` for arrays of dual numbers. Found by ADL: call it unqualified.
template <array_operand T>
inline auto log(const T &n) {
  return std::invoke(log_transform{}, n);
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_OPERATIONS_LOG_HPP
