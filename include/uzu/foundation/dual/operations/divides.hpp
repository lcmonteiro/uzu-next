/// ===============================================================================================
/// @file
///
/// @brief Defines division operations for dual numbers, including derivative
/// computations, element-wise array division, and broadcasting.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_OPERATIONS_DIVIDES_HPP
#define UZU_FOUNDATION_DUAL_OPERATIONS_DIVIDES_HPP

#include <functional>

#include "uzu/foundation/dual/operations/base.hpp"
#include "uzu/foundation/dual/operations/minus.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"
#include "uzu/foundation/dual/operations/negate.hpp"

namespace dual {
/// @brief Binary functor for division and its derivatives for dual numbers.
///
/// The derivatives are taken from the quotient, `(n1.d - value * n2.d) / n2.v`, rather than over
/// `n2.v` squared, which overflows or vanishes long before the derivative itself does.
struct divides : binary_operation_cached<divides> {
  /// @brief Computes the division of two values.
  template <class T>
  constexpr auto value(const T &v1, const T &v2) const -> T {
    return v1 / v2;
  }

  /// @brief Computes the derivative of the division for two dual numbers.
  template <class T>
  constexpr auto dvalue(const duo<T> &n1, const duo<T> &n2, const T &value) const -> T {
    return (n1.d - value * n2.d) / n2.v;
  }

  /// @brief Computes the derivative of the division for a scalar numerator and
  /// dual denominator.
  template <class T>
  constexpr auto dvalue(const T &, const duo<T> &n2, const T &value) const -> T {
    return -value * n2.d / n2.v;
  }

  /// @brief Computes the derivative of the division for a dual numerator and
  /// scalar denominator.
  template <class T>
  constexpr auto dvalue(const duo<T> &n1, const T &v2, const T &) const -> T {
    return n1.d / v2;
  }
};

/// @brief Overloads the division operator for dual numbers and scalars.
template <class T1, class T2>
  requires number_operands<T1, T2>
inline constexpr auto operator/(const T1 &n1, const T2 &n2) {
  return std::invoke(divides{}, n1, n2);
}

/// @brief Functor for element-wise division transformation on arrays.
struct divides_transform : transform_binary_operation<divides_transform> {
  /// @brief Applies division to each corresponding pair of elements.
  template <class T1, class T2>
  constexpr auto transform(const T1 &n1, const T2 &n2) const {
    return n1 / n2;
  }
};

/// @brief Overloads the division operator for element-wise array division.
template <class T1, class T2>
  requires array_operands<T1, T2>
inline constexpr auto operator/(const T1 &c1, const T2 &c2) {
  return std::invoke(divides_transform{}, c1, c2);
}

/// @brief Functor for broadcasting division operation between arrays and
/// scalars.
struct divides_broadcast : broadcast_operation<divides_broadcast> {
  /// @brief Applies division to each array element and scalar.
  template <class T1, class T2>
  constexpr auto transform(const T1 &n1, const T2 &n2) const {
    return n1 / n2;
  }
};

/// @brief Overloads the division operator for broadcasting division between
/// arrays and scalars.
template <class T1, class T2>
  requires broadcast_operands<T1, T2>
inline constexpr auto operator/(const T1 &c1, const T2 &c2) {
  return std::invoke(divides_broadcast{}, c1, c2);
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_OPERATIONS_DIVIDES_HPP
