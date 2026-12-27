/// ===============================================================================================
/// @file
///
/// @brief Defines exponentiation operations for dual numbers, including
/// derivative computations, element-wise array exponentiation, and broadcasting.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_OPERATIONS_POW_HPP
#define UZU_FOUNDATION_DUAL_OPERATIONS_POW_HPP

#include <cmath>
#include <functional>

#include "uzu/foundation/dual/operations/base.hpp"
#include "uzu/foundation/dual/operations/log.hpp"
#include "uzu/foundation/dual/operations/minus.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"
#include "uzu/foundation/dual/operations/plus.hpp"

namespace dual {
/// @brief Binary functor for exponentiation and its derivatives for dual
/// numbers.
struct pow_operation : binary_operation_cached<pow_operation> {
  /// @brief Computes the exponentiation of two values.
  template <class T>
  auto value(const T &v1, const T &v2) const {
    using std::pow;
    return pow(v1, v2);
  }

  /// @brief Derivative of pow(n1.v, n2.v) when base and exponent both carry the index.
  template <class T>
  auto dvalue(const duo<T> &n1, const duo<T> &n2, const T &value) const {
    return base_term(n1.v, n2.v, n1.d) + exponent_term(n1.v, n2.v, n2.d, value);
  }

  /// @brief Derivative of pow(v1, n2.v) when only the exponent carries the index.
  template <class T>
  auto dvalue(const T &v1, const duo<T> &n2, const T &value) const {
    return exponent_term(v1, n2.v, n2.d, value);
  }

  /// @brief Derivative of pow(n1.v, v2) when only the base carries the index.
  template <class T>
  auto dvalue(const duo<T> &n1, const T &v2, const T &) const {
    return base_term(n1.v, v2, n1.d);
  }

 private:
  /// @brief Whether @p x is the constant zero: at every level, its derivatives too. A number that
  /// is zero but varies is not, and has to go through the formula for them to come out.
  template <class T>
  static auto vanishes(const T &x) -> bool {
    return x == T{0};
  }

  template <class T, std::size_t... Dn>
  static auto vanishes(const number<T, Dn...> &x) -> bool {
    return vanishes(x.value()) && (vanishes(x.template dvalue<Dn>()) && ...);
  }

  /// @brief What the base contributes: `y * x^(y-1) * dx`. Not taken from `x^y`, which would have
  /// to be divided by an `x` that may be zero.
  ///
  /// Zero when the exponent is zero: `x^0` is the constant one, and evaluating the formula at
  /// `x = 0` would multiply zero by `0^-1`, which is NaN.
  template <class T>
  static auto base_term(const T &x, const T &y, const T &dx) -> T {
    if (vanishes(y)) {
      return T{0};
    }
    using std::pow;
    return y * pow(x, y - T{1}) * dx;
  }

  /// @brief What the exponent contributes: `x^y * ln(x) * dy`, where @p value is `x^y`.
  ///
  /// Zero when the exponent does not vary (`dy == 0`), whatever the base, and zero at `x = 0`
  /// with a positive exponent, which is the limit of `x^y * ln(x)`. Evaluating the formula in
  /// either case would multiply zero by `ln(0)`, which is NaN. A negative base with a varying
  /// exponent has no real derivative and stays NaN.
  ///
  /// Where `x` is itself a number passing through zero, the limit's own derivative is zero only
  /// for `y > 1`.
  template <class T>
  static auto exponent_term(const T &x, const T &y, const T &dy, const T &value) -> T {
    if (vanishes(dy) || (vanishes(x) && y > 0) || (x == 0 && y > 1)) {
      return T{0};
    }
    using std::log;
    return value * log(x) * dy;
  }
};

/// @brief `pow` for dual numbers and scalars. Found by ADL: call it unqualified.
template <class T1, class T2>
  requires number_operands<T1, T2>
inline auto pow(const T1 &n1, const T2 &n2) {
  return std::invoke(pow_operation{}, n1, n2);
}

/// @brief Functor for element-wise exponentiation transformation on arrays.
struct pow_transform : transform_binary_operation<pow_transform> {
  /// @brief Applies exponentiation to each corresponding pair of elements.
  template <class T1, class T2>
  auto transform(const T1 &n1, const T2 &n2) const {
    return pow(n1, n2);
  }
};

/// @brief `pow` for element-wise array exponentiation. Found by ADL: call it unqualified.
template <class T1, class T2>
  requires array_operands<T1, T2>
inline auto pow(const T1 &n1, const T2 &n2) {
  return std::invoke(pow_transform{}, n1, n2);
}

/// @brief Functor for broadcasting exponentiation operation between arrays and
/// scalars.
struct pow_broadcast : broadcast_operation<pow_broadcast> {
  /// @brief Applies exponentiation to each array element and scalar.
  template <class T1, class T2>
  auto transform(const T1 &n1, const T2 &n2) const {
    return pow(n1, n2);
  }
};

/// @brief `pow` broadcast between an array and a scalar. Found by ADL: call it unqualified.
template <class T1, class T2>
  requires broadcast_operands<T1, T2>
inline auto pow(const T1 &c1, const T2 &c2) {
  return std::invoke(pow_broadcast{}, c1, c2);
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_OPERATIONS_POW_HPP
