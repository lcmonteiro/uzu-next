/// ===============================================================================================
/// @file
///
/// @brief Defines sine operations for dual numbers, including derivative
/// computations and element-wise array transforms.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_OPERATIONS_SIN_HPP
#define UZU_FOUNDATION_DUAL_OPERATIONS_SIN_HPP

#include <cmath>
#include <functional>

#include "uzu/foundation/dual/operations/base.hpp"
#include "uzu/foundation/dual/operations/cos.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"

namespace dual {
/// @brief Functor for computing sine and its derivative for dual numbers.
struct sin_operation : unary_operation<sin_operation> {
  /// @brief Computes the sine of a value.
  template <class T>
  auto value(const T &v) const {
    using std::sin;
    return sin(v);
  }

  /// @brief Computes the derivative of the sine operation.
  template <class T>
  auto dvalue(const duo<T> &n) const {
    using std::cos;
    return cos(n.v) * n.d;
  }
};

/// @brief `sin` for dual numbers. Found by ADL: call it unqualified.
template <number_operand T>
inline auto sin(const T &n) {
  return std::invoke(sin_operation{}, n);
}

/// @brief Functor for element-wise sine transformation on arrays.
struct sin_transform : transform_unary_operation<sin_transform> {
  /// @brief Applies sine to an array element.
  template <class T>
  auto transform(const T &n) const {
    return sin(n);
  }
};

/// @brief `sin` for arrays of dual numbers. Found by ADL: call it unqualified.
template <array_operand T>
inline auto sin(const T &n) {
  return std::invoke(sin_transform{}, n);
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_OPERATIONS_SIN_HPP
