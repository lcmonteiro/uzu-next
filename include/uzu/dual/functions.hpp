/// ===============================================================================================
/// @file
///
/// @brief Elementary functions on dual numbers at any depth, and `abs`, `min`, `max`.
///
/// Each function's value and derivative call the same function unqualified with `std::` brought
/// in, so a plain value goes to `<cmath>` and a nested dual comes back here through ADL. `<cmath>`
/// is not `constexpr` before C++26, so these are only usable at compile time on compilers that
/// treat it as such (GCC does); `abs`, `min` and `max` are pure branches and always are.
/// ===============================================================================================
#ifndef UZU_DUAL_FUNCTIONS_HPP
#define UZU_DUAL_FUNCTIONS_HPP

#include <cmath>
#include <cstddef>

#include "uzu/dual/lift.hpp"
#include "uzu/dual/number.hpp"
#include "uzu/dual/operations.hpp"

namespace dual {

struct sqrt_op : unary_operation<sqrt_op> {
  template <class T>
  constexpr auto value(const T& v) const {
    using std::sqrt;
    return sqrt(v);
  }
  template <class T>
  constexpr auto dvalue(const T& v, const T& d) const {
    using std::sqrt;
    return d / (2.0 * sqrt(v));
  }
};

struct exp_op : unary_operation<exp_op> {
  template <class T>
  constexpr auto value(const T& v) const {
    using std::exp;
    return exp(v);
  }
  template <class T>
  constexpr auto dvalue(const T& v, const T& d) const {
    using std::exp;
    return exp(v) * d;
  }
};

struct log_op : unary_operation<log_op> {
  template <class T>
  constexpr auto value(const T& v) const {
    using std::log;
    return log(v);
  }
  template <class T>
  constexpr auto dvalue(const T& v, const T& d) const {
    return d / v;
  }
};

struct sin_op : unary_operation<sin_op> {
  template <class T>
  constexpr auto value(const T& v) const {
    using std::sin;
    return sin(v);
  }
  template <class T>
  constexpr auto dvalue(const T& v, const T& d) const {
    using std::cos;
    return cos(v) * d;
  }
};

struct cos_op : unary_operation<cos_op> {
  template <class T>
  constexpr auto value(const T& v) const {
    using std::cos;
    return cos(v);
  }
  template <class T>
  constexpr auto dvalue(const T& v, const T& d) const {
    using std::sin;
    return -(sin(v) * d);
  }
};

struct pow_op : binary_operation<pow_op> {
  template <class A, class B>
  constexpr auto value(const A& a, const B& b) const {
    using std::pow;
    return pow(a, b);
  }
  template <class T>
  constexpr auto left(const T& a, const T& da, const T& b) const {
    using std::pow;
    return b * pow(a, b - 1.0) * da;
  }
  template <class T>
  constexpr auto right(const T& a, const T& b, const T& db) const {
    using std::log;
    using std::pow;
    return pow(a, b) * log(a) * db;
  }
  template <class T>
  constexpr auto both(const T& a, const T& da, const T& b, const T& db) const {
    return left(a, da, b) + right(a, b, db);
  }
};

template <class T, std::size_t... D>
constexpr auto sqrt(const number<T, D...>& n) {
  return sqrt_op{}(n);
}

template <class T, std::size_t... D>
constexpr auto exp(const number<T, D...>& n) {
  return exp_op{}(n);
}

template <class T, std::size_t... D>
constexpr auto log(const number<T, D...>& n) {
  return log_op{}(n);
}

template <class T, std::size_t... D>
constexpr auto sin(const number<T, D...>& n) {
  return sin_op{}(n);
}

template <class T, std::size_t... D>
constexpr auto cos(const number<T, D...>& n) {
  return cos_op{}(n);
}

template <class A, class B>
  requires operands<A, B>
constexpr auto pow(const A& a, const B& b) {
  return pow_op{}(a, b);
}

/// @brief `|x|`, at any depth. The derivative at zero is taken from the positive side.
template <class T>
  requires number_like<T>
constexpr auto abs(const T& x) -> T {
  return scalar(x) < 0 ? T{-x} : x;
}

/// @brief The larger of @p a and @p b, in their common type, with the derivatives of whichever
/// it is. Ties go to @p a.
template <class A, class B>
  requires number_like<A> && number_like<B>
constexpr auto max(const A& a, const B& b) -> common_t<A, B> {
  using C = common_t<A, B>;
  return scalar(a) < scalar(b) ? lift<C>(b) : lift<C>(a);
}

/// @brief The smaller of @p a and @p b, the same way `max` picks the larger. Ties go to @p a.
template <class A, class B>
  requires number_like<A> && number_like<B>
constexpr auto min(const A& a, const B& b) -> common_t<A, B> {
  using C = common_t<A, B>;
  return scalar(b) < scalar(a) ? lift<C>(b) : lift<C>(a);
}

}  // namespace dual

#endif  // UZU_DUAL_FUNCTIONS_HPP
