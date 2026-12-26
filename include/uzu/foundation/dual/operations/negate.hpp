/// ===============================================================================================
/// @file
///
/// @brief Defines negation operations for dual numbers, including derivative
/// computations and element-wise array transforms.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_OPERATIONS_NEGATE_HPP
#define UZU_FOUNDATION_DUAL_OPERATIONS_NEGATE_HPP

#include <functional>

#include "uzu/foundation/dual/operations/base.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"

namespace dual {
/// @brief Functor for computing the negation and its derivative for dual
/// numbers.
struct negate : unary_operation<negate> {
  /// @brief Computes the negation of a value.
  template <class T>
  constexpr auto value(const T &v) const {
    return -v;
  }

  /// @brief The derivative of the negation is minus one.
  template <class T>
  constexpr auto derivative(const T &, const T &) const {
    return -1;
  }
};

/// @brief Overloads the unary minus operator for dual numbers.
template <number_operand T>
inline constexpr auto operator-(const T &n) {
  return std::invoke(negate{}, n);
}

/// @brief Functor for element-wise negation transformation on arrays.
struct negate_transform : transform_unary_operation<negate_transform> {
  /// @brief Applies negation to an array element.
  template <class T>
  constexpr auto transform(const T &n) const {
    return -n;
  }
};

/// @brief Overloads the unary minus operator for arrays of dual numbers.
template <array_operand T>
inline constexpr auto operator-(const T &n) {
  return std::invoke(negate_transform{}, n);
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_OPERATIONS_NEGATE_HPP
