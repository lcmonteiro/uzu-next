/// ===============================================================================================
/// @file
///
/// @brief Defines multiplication operations for dual numbers, including
/// derivative computations, element-wise array multiplication, and
/// broadcasting.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_OPERATIONS_MULTIPLIES_HPP
#define UZU_FOUNDATION_DUAL_OPERATIONS_MULTIPLIES_HPP

#include <functional>

#include "uzu/foundation/dual/operations/base.hpp"
#include "uzu/foundation/dual/operations/plus.hpp"

namespace dual {
/// @brief Binary functor for multiplication and its derivatives for dual
/// numbers.
struct multiplies : binary_operation<multiplies> {
  /// @brief Computes the multiplication of two values.
  template <class T>
  constexpr auto value(const T &v1, const T &v2) const {
    return v1 * v2;
  }

  /// @brief Computes the derivative of the multiplication for two dual numbers.
  template <class T>
  constexpr auto dvalue(const duo<T> &n1, const duo<T> &n2) const {
    return n1.v * n2.d + n2.v * n1.d;
  }

  /// @brief Computes the derivative of the multiplication for a scalar and a
  /// dual number.
  template <class T>
  constexpr auto dvalue(const T &v1, const duo<T> &n2) const {
    return v1 * n2.d;
  }

  /// @brief Computes the derivative of the multiplication for a dual number and
  /// a scalar.
  template <class T>
  constexpr auto dvalue(const duo<T> &n1, const T &v2) const {
    return v2 * n1.d;
  }
};

/// @brief Overloads the multiplication operator for dual numbers and scalars.
template <class T1, class T2>
  requires number_operands<T1, T2>
inline constexpr auto operator*(const T1 &n1, const T2 &n2) {
  return std::invoke(multiplies{}, n1, n2);
}

/// @brief Functor for element-wise multiplication transformation on arrays.
struct multiplies_transform : transform_binary_operation<multiplies_transform> {
  /// @brief Applies multiplication to each corresponding pair of elements.
  template <class T1, class T2>
  constexpr auto transform(const T1 &n1, const T2 &n2) const {
    return n1 * n2;
  }
};

/// @brief Overloads the multiplication operator for element-wise array
/// multiplication.
template <class T1, class T2>
  requires array_operands<T1, T2>
inline constexpr auto operator*(const T1 &c1, const T2 &c2) {
  return std::invoke(multiplies_transform{}, c1, c2);
}

/// @brief Functor for broadcasting multiplication operation between arrays and
/// scalars.
struct multiplies_broadcast : broadcast_operation<multiplies_broadcast> {
  /// @brief Applies multiplication to each array element and scalar.
  template <class T1, class T2>
  constexpr auto transform(const T1 &n1, const T2 &n2) const {
    return n1 * n2;
  }
};

/// @brief Overloads the multiplication operator for broadcasting multiplication
/// between arrays and scalars.
template <class T1, class T2>
  requires broadcast_operands<T1, T2>
inline constexpr auto operator*(const T1 &c1, const T2 &c2) {
  return std::invoke(multiplies_broadcast{}, c1, c2);
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_OPERATIONS_MULTIPLIES_HPP
