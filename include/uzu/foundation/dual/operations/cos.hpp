/// ===============================================================================================
/// @file
///
/// @brief Defines cosine operations for dual numbers, including derivative
/// computations and array transforms.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_OPERATIONS_COS_HPP
#define UZU_FOUNDATION_DUAL_OPERATIONS_COS_HPP

#include <cmath>
#include <functional>

#include "uzu/foundation/dual/operations/base.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"
#include "uzu/foundation/dual/operations/negate.hpp"
#include "uzu/foundation/dual/operations/sin.hpp"

namespace dual {
/// @brief Functor for computing the cosine and its derivative for dual numbers.
struct cos_operation : unary_operation<cos_operation> {
  /// @brief Computes the cosine of a value.
  template <class T>
  auto value(const T &v) const {
    using std::cos;
    return cos(v);
  }

  /// @brief The derivative of the cosine is minus the sine.
  template <class T>
  auto derivative(const T &v, const T &) const {
    using std::sin;
    return -sin(v);
  }
};

/// @brief `cos` for dual numbers. Found by ADL: call it unqualified.
template <number_operand T>
inline auto cos(const T &n) {
  return std::invoke(cos_operation{}, n);
}

/// @brief Functor for element-wise cosine transformation on dual arrays.
struct cos_transform : transform_unary_operation<cos_transform> {
  /// @brief Applies the cosine transformation to an array element.
  template <class T>
  auto transform(const T &n) const {
    return cos(n);
  }
};

/// @brief `cos` for arrays of dual numbers. Found by ADL: call it unqualified.
template <array_operand T>
inline auto cos(const T &n) {
  return std::invoke(cos_transform{}, n);
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_OPERATIONS_COS_HPP
