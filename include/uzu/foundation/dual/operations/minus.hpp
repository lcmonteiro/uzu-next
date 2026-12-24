/// ===============================================================================================
/// @file
///
/// @brief Defines subtraction operations for dual numbers, including derivative
/// computations, element-wise array subtraction, and broadcasting.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_OPERATIONS_MINUS_HPP
#define UZU_FOUNDATION_DUAL_OPERATIONS_MINUS_HPP

#include <functional>

#include "uzu/foundation/dual/operations/base.hpp"
#include "uzu/foundation/dual/operations/negate.hpp"

namespace dual {
/// @brief Binary functor for subtraction and its derivatives for dual numbers.
struct minus : binary_operation<minus> {
  /// @brief Computes the subtraction of two values.
  template <class T>
  constexpr auto value(const T &v1, const T &v2) const {
    return v1 - v2;
  }

  /// @brief Computes the derivative for subtraction of two dual numbers.
  template <class T>
  constexpr auto dvalue(const duo<T> &n1, const duo<T> &n2) const {
    return n1.d - n2.d;
  }

  /// @brief Computes the derivative for subtraction where only the subtrahend
  /// is dual.
  template <class T>
  constexpr auto dvalue(const T &, const duo<T> &n2) const {
    return -n2.d;
  }

  /// @brief Computes the derivative for subtraction where only the minuend is
  /// dual.
  template <class T>
  constexpr auto dvalue(const duo<T> &n1, const T &) const {
    return n1.d;
  }
};

/// @brief Overloads the subtraction operator for dual numbers and scalars.
template <class T1, class T2>
  requires number_operands<T1, T2>
inline constexpr auto operator-(const T1 &n1, const T2 &n2) {
  return std::invoke(minus{}, n1, n2);
}

/// @brief Functor for element-wise subtraction transformation on arrays.
struct minus_transform : transform_binary_operation<minus_transform> {
  /// @brief Applies subtraction to each corresponding pair of elements.
  template <class T1, class T2>
  constexpr auto transform(const T1 &n1, const T2 &n2) const {
    return n1 - n2;
  }
};

/// @brief Overloads the subtraction operator for element-wise array
/// subtraction.
template <class T1, class T2>
  requires array_operands<T1, T2>
inline constexpr auto operator-(const T1 &c1, const T2 &c2) {
  return std::invoke(minus_transform{}, c1, c2);
}

/// @brief Functor for broadcasting subtraction operation between arrays and
/// scalars.
struct minus_broadcast : broadcast_operation<minus_broadcast> {
  /// @brief Applies subtraction to each array element and scalar.
  template <class T1, class T2>
  constexpr auto transform(const T1 &n1, const T2 &n2) const {
    return n1 - n2;
  }
};

/// @brief Overloads the subtraction operator for broadcasting subtraction
/// between arrays and scalars.
template <class T1, class T2>
  requires broadcast_operands<T1, T2>
inline constexpr auto operator-(const T1 &c1, const T2 &c2) {
  return std::invoke(minus_broadcast{}, c1, c2);
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_OPERATIONS_MINUS_HPP
