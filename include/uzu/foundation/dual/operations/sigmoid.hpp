/// ===============================================================================================
/// @file
///
/// @brief Defines the sigmoid, `1 / (1 + exp(-x))`, for dual numbers, including derivative
/// computations and element-wise array transforms.
///
/// `<cmath>` has no sigmoid for a plain number to fall back on, so there is one here for that too.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_OPERATIONS_SIGMOID_HPP
#define UZU_FOUNDATION_DUAL_OPERATIONS_SIGMOID_HPP

#include <cmath>
#include <functional>

#include "uzu/foundation/dual/operations/base.hpp"
#include "uzu/foundation/dual/operations/minus.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"

namespace dual {
/// @brief `sigmoid` for a plain number, in the type `std::exp` gives for it.
template <scalar T>
inline auto sigmoid(const T &n) {
  const decltype(std::exp(n)) x = n;
  return 1 / (1 + std::exp(-x));
}

/// @brief Functor for computing the sigmoid and its derivative for dual numbers.
struct sigmoid_operation : unary_operation_cached<sigmoid_operation> {
  /// @brief Computes the sigmoid of a value.
  template <class T>
  auto value(const T &v) const {
    return sigmoid(v);
  }

  /// @brief Computes the derivative of the sigmoid, `value * (1 - value) * n.d`.
  ///
  /// It is zero from about 37 on, where @p value has rounded to one.
  template <class T>
  auto dvalue(const duo<T> &n, const T &value) const {
    return value * (T{1} - value) * n.d;
  }
};

/// @brief `sigmoid` for dual numbers. Found by ADL: call it unqualified.
template <number_operand T>
inline auto sigmoid(const T &n) {
  return std::invoke(sigmoid_operation{}, n);
}

/// @brief Functor for element-wise sigmoid transformation on arrays.
struct sigmoid_transform : transform_unary_operation<sigmoid_transform> {
  /// @brief Applies the sigmoid to an array element.
  template <class T>
  auto transform(const T &n) const {
    return sigmoid(n);
  }
};

/// @brief `sigmoid` for arrays of dual numbers. Found by ADL: call it unqualified.
template <array_operand T>
inline auto sigmoid(const T &n) {
  return std::invoke(sigmoid_transform{}, n);
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_OPERATIONS_SIGMOID_HPP
