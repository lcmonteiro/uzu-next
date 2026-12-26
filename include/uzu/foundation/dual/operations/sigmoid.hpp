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
#include "uzu/foundation/dual/operations/divides.hpp"
#include "uzu/foundation/dual/operations/exp.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"
#include "uzu/foundation/dual/operations/negate.hpp"
#include "uzu/foundation/dual/operations/plus.hpp"

namespace dual {
/// @brief Functor for computing the sigmoid and its derivative for dual numbers.
///
/// Both keep their `exp` at most one, which cannot overflow.
struct sigmoid_operation : unary_operation<sigmoid_operation> {
  /// @brief Computes the sigmoid of a value.
  template <class T>
  auto value(const T &v) const -> T {
    using std::exp;
    if (v < 0.0) {
      const T e = exp(v);
      return e / (T{1} + e);
    }
    return T{1} / (T{1} + exp(-v));
  }

  /// @brief Computes the derivative of the sigmoid, which is the same on both sides of zero.
  template <class T>
  auto dvalue(const duo<T> &n) const -> T {
    using std::exp;
    const T e = n.v < 0.0 ? exp(n.v) : exp(-n.v);
    return e / ((T{1} + e) * (T{1} + e)) * n.d;
  }
};

/// @brief `sigmoid` for dual numbers. Found by ADL: call it unqualified.
template <number_operand T>
inline auto sigmoid(const T &n) {
  return std::invoke(sigmoid_operation{}, n);
}

/// @brief `sigmoid` for a plain number, in the type `std::exp` gives for it.
template <scalar T>
inline auto sigmoid(const T &n) {
  return sigmoid_operation{}.value(static_cast<decltype(std::exp(n))>(n));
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
