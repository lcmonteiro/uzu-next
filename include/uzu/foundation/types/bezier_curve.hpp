/// ===============================================================================================
/// @file
///
/// @brief Bezier curves in the plane, of degree 3, 4 or 5, all with the same API.
///
///     auto curve = dual::bezier_curve<double, 3>{xs, ys};  // 4 control points
///     curve.get_x(0.5);                                    // the curve at a parameter in [0, 1]
///     curve.closest(1.0, 2.0);                             // the parameter nearest to a point
///     curve.fit(px, py, 200, 0.1);                         // moves the curve onto points
///
/// It is also the wide-index benchmark, at degree 5: `fit` seeds one dual index per control point
/// plus one per fitted point, so the derivative set is `12 + POINTS` wide and the error expression
/// merges all of it.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_TYPES_BEZIER_CURVE_HPP
#define UZU_FOUNDATION_TYPES_BEZIER_CURVE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>
#include <utility>

#include "uzu/foundation/dual/functional/concat.hpp"
#include "uzu/foundation/dual/functional/summation.hpp"
#include "uzu/foundation/dual/functional/zip.hpp"
#include "uzu/foundation/dual/operations/divides.hpp"
#include "uzu/foundation/dual/operations/exp.hpp"
#include "uzu/foundation/dual/operations/minus.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"
#include "uzu/foundation/dual/operations/plus.hpp"
#include "uzu/foundation/dual/operations/pow.hpp"
#include "uzu/foundation/dual/print.hpp"

namespace dual {
namespace detail {
template <class T, size_t... Is>
constexpr auto iota(std::index_sequence<Is...>) {
  return std::array{T{Is}...};
}
template <class T, size_t N, size_t... Is>
constexpr auto range(std::index_sequence<Is...>) {
  return std::array{(T{Is} / N)...};
}
template <class T, size_t... Dn, size_t... Is>
constexpr auto dratio(const number<T, Dn...> &n, std::index_sequence<Is...>) {
  constexpr auto lr = sizeof...(Dn);
  return std::array{T{n.value() / (n.template dvalue<Is>() * lr * lr)}...};
}

template <class T, size_t... Dn, size_t... Is>
constexpr auto dvalue(const number<T, Dn...> &n, T lr, std::index_sequence<Is...>) {
  return std::array{(lr * n.template dvalue<Is>())...};
}

}  // namespace detail

template <class T, size_t N>
constexpr auto iota() {
  return detail::iota<T>(std::make_index_sequence<N>{});
}

template <class T, size_t N>
constexpr auto range() {
  return detail::range<T, N - 1>(std::make_index_sequence<N>{});
}

template <size_t N, class T, size_t... Dn>
constexpr auto dratio(const number<T, Dn...> &n) {
  return detail::dratio(n, std::make_index_sequence<N>{});
}

template <size_t N, class T, size_t... Dn>
constexpr auto dvalue(const number<T, Dn...> &n, T lr) {
  return detail::dvalue(n, lr, std::make_index_sequence<N>{});
}

template <class T>
constexpr auto sigmoid(const T &n) {
  using std::exp;
  return 1.0 / (1.0 + exp(-1.0 * n));
}

namespace detail {
/// @brief How many ways there are to choose @p k of @p n.
constexpr auto binomial(std::size_t n, std::size_t k) -> double {
  double out = 1.0;
  for (std::size_t i = 0; i < k; ++i) {
    out = out * static_cast<double>(n - i) / static_cast<double>(i + 1);
  }
  return out;
}

/// @brief `x^N`, for @p N of one or more.
///
/// Every term computes the powers it needs, and the compiler shares them between the terms: an
/// array of them, filled once, makes GCC generate a slower fit.
template <std::size_t N, class Number>
constexpr auto power(const Number &x) -> Number {
  if constexpr (N == 1) {
    return x;
  } else {
    return power<N - 1>(x) * x;
  }
}

/// @brief One term of the curve: `binomial(Degree, I) * u^(Degree - I) * t^I * c_I`, where @p u
/// is `1 - t`.
template <std::size_t Degree, std::size_t I, class Number, class Vector>
constexpr auto curve_line_term(const Number &u, const Number &t, const Vector &c) {
  if constexpr (I == 0) {
    return power<Degree>(u) * get<0>(c);
  } else if constexpr (I == Degree) {
    return power<Degree>(t) * get<Degree>(c);
  } else {
    return binomial(Degree, I) * power<Degree - I>(u) * power<I>(t) * get<I>(c);
  }
}

/// @brief The curve whose control points are @p c, one more of them than its degree, at @p t.
template <class Number, class Vector>
constexpr auto curve_line_value(const Number &t, const Vector &c) {
  constexpr auto degree = std::tuple_size_v<Vector> - 1;
  const auto u = Number{1.0 - t};
  return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    return (... + curve_line_term<degree, Is>(u, t, c));
  }(std::make_index_sequence<degree + 1>{});
}

/// @brief The control points of a curve's derivative, which is a curve of one degree less.
template <class T, std::size_t N>
constexpr auto curve_line_derivative(const std::array<T, N> &c) {
  std::array<T, N - 1> out{};
  for (std::size_t i = 0; i + 1 < N; ++i) {
    out[i] = static_cast<T>(N - 1) * (c[i + 1] - c[i]);
  }
  return out;
}
}  // namespace detail

/// @brief A Bezier curve in the plane.
/// @tparam Degree 3, 4 or 5. A curve has one control point more than its degree.
template <class T, std::size_t Degree = 5>
  requires(Degree >= 3 && Degree <= 5)
class bezier_curve {
 public:
  /// @brief One coordinate of every control point.
  using array = std::array<T, Degree + 1>;

  bezier_curve() = default;
  constexpr bezier_curve(const array &cx, const array &cy) : cx_{cx}, cy_{cy} {
  }

  /// @brief The curve at @p t, from 0 at the first control point to 1 at the last.
  template <class U>
  constexpr auto get_x(const U &t) const {
    return detail::curve_line_value(t, cx_);
  }
  template <class U>
  constexpr auto get_y(const U &t) const {
    return detail::curve_line_value(t, cy_);
  }

  /// @brief The parameter, in [0, 1], where the curve comes closest to `(x, y)`.
  constexpr auto closest(const T &x, const T &y) const -> T;

  /// @brief Moves the control points so that the curve passes near the points `(xs, ys)`, by
  /// @p steps of gradient descent at @p rate.
  /// @return Where along the curve each point ended up, before the sigmoid that keeps it in range:
  /// `sigmoid(ts[i])` is the parameter of point `i`.
  template <std::size_t N>
  auto fit(
      const std::array<T, N> &xs, const std::array<T, N> &ys, const std::size_t steps,
      const T rate);

 private:
  array cx_{iota<T, Degree + 1>()};
  array cy_{iota<T, Degree + 1>()};
};

/// The distance can have several minima along the curve, so it is sampled first, and Newton's
/// method then refines the best sample for as long as that brings the curve closer.
template <class T, std::size_t Degree>
  requires(Degree >= 3 && Degree <= 5)
constexpr auto bezier_curve<T, Degree>::closest(const T &x, const T &y) const -> T {
  constexpr std::size_t samples = 16 * Degree;
  constexpr std::size_t refinements = 10;

  const auto distance = [&](const T &t) {
    const T dx = get_x(t) - x;
    const T dy = get_y(t) - y;
    return dx * dx + dy * dy;
  };

  auto t = T{0};
  for (std::size_t i = 1; i <= samples; ++i) {
    const T next = static_cast<T>(i) / static_cast<T>(samples);
    t = distance(next) < distance(t) ? next : t;
  }

  const auto vx = detail::curve_line_derivative(cx_);
  const auto vy = detail::curve_line_derivative(cy_);
  const auto ax = detail::curve_line_derivative(vx);
  const auto ay = detail::curve_line_derivative(vy);
  for (std::size_t i = 0; i < refinements; ++i) {
    const T dx = detail::curve_line_value(t, vx);
    const T dy = detail::curve_line_value(t, vy);
    const T rx = get_x(t) - x;
    const T ry = get_y(t) - y;
    const T slope = rx * dx + ry * dy;
    const T curvature = dx * dx + dy * dy + rx * detail::curve_line_value(t, ax) +
                        ry * detail::curve_line_value(t, ay);
    if (!(curvature > 0)) {
      break;
    }
    const T next = std::clamp(t - slope / curvature, T{0}, T{1});
    if (distance(next) > distance(t)) {
      break;
    }
    t = next;
  }
  return t;
}

template <class T, std::size_t Degree>
  requires(Degree >= 3 && Degree <= 5)
template <std::size_t N>
auto bezier_curve<T, Degree>::fit(
    const std::array<T, N> &xs, const std::array<T, N> &ys, const std::size_t steps, const T rate) {
  auto cx = make_array<0>(this->cx_);
  auto cy = make_array<cx.size()>(this->cy_);
  auto ts = make_array<cx.size() + cy.size()>(range<T, N>());

  auto error_function = [&] {
    return dual::summation(zip(xs, ys, ts), [&](const auto &x, const auto &y, const auto &t) {
      const auto st = sigmoid(t);
      const auto dx = x - detail::curve_line_value(st, cx);
      const auto dy = y - detail::curve_line_value(st, cy);
      return dx * dx + dy * dy;
    });
  };

  constexpr auto width = cx.size() + cy.size() + ts.size();
  for (size_t i = 0; i < steps; ++i) {
    const auto error = error_function();
    const auto delta = dvalue<width>(error, rate);
    concat(cx, cy, ts) = concat(cx, cy, ts) - delta;
  }
  this->cx_ = cx.to_array();
  this->cy_ = cy.to_array();

  return ts.to_array();
}

}  // namespace dual

#endif  // UZU_FOUNDATION_TYPES_BEZIER_CURVE_HPP
