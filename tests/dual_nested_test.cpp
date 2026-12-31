/// ===============================================================================================
/// @file
///
/// @brief Duals of duals: `number<number<double, t...>, x...>`, whose every derivative is
/// differentiated in turn.
///
/// The arithmetic is checked at compile time. The elementary functions bottom out in `<cmath>`,
/// which cannot run there, so they are checked when this runs.
/// ===============================================================================================

#include <array>
#include <cmath>
#include <cstdio>
#include <type_traits>

#include "tests/helpers/run_time.hpp"
#include "uzu/foundation/dual.hpp"
#include "uzu/foundation/dual/derivatives.hpp"

namespace {

using dual::variable;

// An outer variable x, and an inner one t: the shape a fit differentiated by its parameters has.
using inner = dual::number<double, 7>;
using outer = dual::number<inner, 0>;

constexpr auto t = variable<inner, 7>(3.0);
constexpr auto x = variable<outer, 0>(2.0);

/// @brief The value, `d/dt`, `d/dx` and `d2/dxdt` of @p n.
constexpr auto parts(const outer &n) -> std::array<double, 4> {
  return {
      n.value().value(), n.value().dvalue<7>(), n.dvalue<0>().value(), n.dvalue<0>().dvalue<7>()};
}

constexpr auto is(const outer &n, const std::array<double, 4> &wanted) -> bool {
  return parts(n) == wanted;
}

// ---------------------------------------------------------------------------------------------
// Constants: a number depends on nothing it was not told to.
// ---------------------------------------------------------------------------------------------

static_assert(is(x, {2.0, 0.0, 1.0, 0.0}), "x varies along x, at a constant rate");
static_assert(is(outer{}, {0.0, 0.0, 0.0, 0.0}), "a default number is zero throughout");
static_assert(is(outer{5}, {5.0, 0.0, 0.0, 0.0}), "one made from a scalar depends on nothing");
static_assert(is(outer{t}, {3.0, 1.0, 0.0, 0.0}), "and one from an inner number on what that did");
static_assert(dual::zero<inner, 2>().dvalue<1>().dvalue<7>() == 0.0, "and zero is zero");

// ---------------------------------------------------------------------------------------------
// Variables: one index each, whatever else the type carries.
// ---------------------------------------------------------------------------------------------

using pair = dual::number<double, 0, 1>;

constexpr auto first = variable<pair, 0>(3);
constexpr auto second = variable<pair, 1>(4.0);
constexpr auto combined = first * first * second;

static_assert(first.value() == 3.0 && first.dvalue<0>() == 1.0 && first.dvalue<1>() == 0.0);
static_assert(second.value() == 4.0 && second.dvalue<0>() == 0.0 && second.dvalue<1>() == 1.0);
static_assert(combined.dvalue<0>() == 24.0 && combined.dvalue<1>() == 9.0, "2xy and x^2");

static_assert(is(variable<outer, 0>(2.0), {2.0, 0.0, 1.0, 0.0}), "an outer variable");
static_assert(is(variable<outer, 0>(t), {3.0, 1.0, 1.0, 0.0}), "whose value varies too");

template <class T, std::size_t D, class S>
concept makes_variable = requires(const S &from) { variable<T, D>(from); };

static_assert(makes_variable<pair, 1, double>);
static_assert(!makes_variable<pair, 2, double>, "an index the number does not carry");
static_assert(!makes_variable<outer, 7, double>, "nor one that only the inner level carries");
static_assert(!makes_variable<double, 0, double>, "nor a plain type, which carries none");
static_assert(!makes_variable<pair, 0, pair>, "nor from a number that varies already");

// ---------------------------------------------------------------------------------------------
// Arithmetic, with a scalar, an inner number and another outer one.
// ---------------------------------------------------------------------------------------------

static_assert(is(x * 2.0, {4.0, 0.0, 2.0, 0.0}) && is(2 * x, {4.0, 0.0, 2.0, 0.0}), "scalar");
static_assert(is(x + 1.0, {3.0, 0.0, 1.0, 0.0}) && is(1 - x, {-1.0, 0.0, -1.0, 0.0}), "scalar");
static_assert(is(x * t, {6.0, 2.0, 3.0, 1.0}) && is(t * x, {6.0, 2.0, 3.0, 1.0}), "d2(xt) = 1");
static_assert(is(x * x * t, {12.0, 4.0, 12.0, 4.0}), "d2(x^2 t)/dxdt = 2x");
static_assert(is(t / x, {1.5, 0.5, -0.75, -0.25}), "d2(t/x)/dxdt = -1/x^2");
static_assert(is(-(x - t), {1.0, 1.0, -1.0, 0.0}), "t - x");

// With both levels seeded along the same variable, the innermost derivative is the second one.
constexpr auto both = variable<outer, 0>(variable<inner, 7>(2.0));
constexpr auto cubed = both * both * both;

static_assert(is(cubed, {8.0, 12.0, 12.0, 12.0}), "x^3, 3x^2 twice, 6x");

// An index may be used at both levels: they are told apart by depth, not by number.
using level = dual::number<double, 0>;
constexpr auto same = variable<dual::number<level, 0>, 0>(variable<level, 0>(2.0));

static_assert((same * same * same).dvalue<0>().dvalue<0>() == 12.0, "6x again");

// The inner number may carry fewer indices than the one it meets.
using wide = dual::number<dual::number<double, 7, 8>, 0>;
constexpr auto widened = variable<wide, 0>(2.0) * t;

static_assert(widened.dvalue<0>().dvalue<7>() == 1.0, "along the index it carries");
static_assert(widened.dvalue<0>().dvalue<8>() == 0.0, "and constant along the other");

// ---------------------------------------------------------------------------------------------
// In place, comparisons, arrays.
// ---------------------------------------------------------------------------------------------

constexpr auto accumulated = [] {
  auto total = dual::zero<inner, 1>();
  total += x * t;
  total -= x;
  return total;
}();

static_assert(is(accumulated, {4.0, 2.0, 2.0, 1.0}), "xt - x");

static_assert(x > 0.0 && x < 3 && x == 2.0 && x < t && t > x && x != t, "by the innermost value");

constexpr auto scaled = dual::make_array<0>(std::array{t, t}) * t;

static_assert(get<1>(scaled).value().value() == 9.0, "an array of them, times an inner number");
static_assert(get<1>(scaled).dvalue<1>().dvalue<7>() == 1.0, "d2(xt)/dxdt, element by element");

// ---------------------------------------------------------------------------------------------
// What is rejected.
// ---------------------------------------------------------------------------------------------

template <class A, class B>
constexpr bool multipliable = requires(const A &a, const B &b) { operator*(a, b); };

static_assert(multipliable<outer, inner> && multipliable<inner, outer>, "the level below");
static_assert(!multipliable<outer, dual::number<double, 9>>, "but not an index it would drop");
static_assert(!multipliable<outer, dual::number<float, 7>>, "nor another scalar type");
static_assert(!multipliable<outer, bool>, "nor a bool, at any depth");

}  // namespace

auto main() -> int {
  uzu::test::checks check;

  // Seeded along the same variable at both levels, so the four parts are f, f', f' and f''.
  const double v = 0.7;
  const auto u = variable<outer, 0>(variable<inner, 7>(v));
  const auto expect = [&](const outer &n, double f, double df, double ddf, const char *what) {
    const auto got = parts(n);
    check.expect_close(got[0], f, what);
    check.expect_close(got[1], df, what);
    check.expect_close(got[2], df, what);
    check.expect_close(got[3], ddf, what);
  };

  expect(sin(u), std::sin(v), std::cos(v), -std::sin(v), "sin");
  expect(cos(u), std::cos(v), -std::sin(v), -std::cos(v), "cos");
  expect(exp(u), std::exp(v), std::exp(v), std::exp(v), "exp");
  expect(log(u), std::log(v), 1.0 / v, -1.0 / (v * v), "log");
  expect(sqrt(u), std::sqrt(v), 0.5 / std::sqrt(v), -0.25 / (v * std::sqrt(v)), "sqrt");
  const double s = 1.0 / (1.0 + std::exp(-v));
  const double slope = s * (1.0 - s);
  expect(sigmoid(u), s, slope, slope * (1.0 - 2.0 * s), "sigmoid");
  for (const double far : {-1e4, 1e4}) {
    const auto n = sigmoid(variable<outer, 0>(variable<inner, 7>(far)));
    const auto got = parts(n);
    check.expect(got[0] == (far < 0.0 ? 0.0 : 1.0), "sigmoid far out");
    check.expect(got[1] == 0.0 && got[2] == 0.0 && got[3] == 0.0, "and flat there, not NaN");
  }
  expect(pow(u, 3.0), v * v * v, 3.0 * v * v, 6.0 * v, "pow(x, 3)");
  const double ln2 = std::log(2.0);
  expect(
      pow(2.0, u),
      std::pow(2.0, v),
      std::pow(2.0, v) * ln2,
      std::pow(2.0, v) * ln2 * ln2,
      "pow(2, x)");

  // x^t: d2/dxdt = x^(t-1) (1 + t ln x), here at x = 2, t = 3.
  const auto power = parts(pow(x, t));
  check.expect_close(power[0], 8.0, "x^t");
  check.expect_close(power[1], 8.0 * ln2, "d/dt x^t");
  check.expect_close(power[2], 12.0, "d/dx x^t");
  check.expect_close(power[3], 4.0 * (1.0 + 3.0 * ln2), "d2/dxdt x^t");

  // An exponent that is zero but varies is not the constant zero: d2/dxdt x^t = 1/x at t = 0.
  const auto at_zero_exponent = parts(pow(x, variable<inner, 7>(0.0)));
  check.expect_close(at_zero_exponent[2], 0.0, "d/dx x^0");
  check.expect_close(at_zero_exponent[3], 0.5, "d2/dxdt x^t at t = 0");

  // And at a zero base, where the formulas multiply zero by infinity.
  const auto zero = variable<outer, 0>(variable<inner, 7>(0.0));
  expect(pow(zero, 2.0), 0.0, 0.0, 2.0, "x^2 at 0");
  expect(pow(zero, 1.0), 0.0, 1.0, 0.0, "x^1 at 0");

  // Outside its domain the logarithm is NaN at every level, not zero at some.
  const auto outside = parts(log(variable<outer, 0>(variable<inner, 7>(-1.0))));
  for (const double part : outside) {
    check.expect(std::isnan(part), "log(-1) is NaN throughout");
  }

  // At zero, what does not vary has no slope, and what does has an infinite one.
  const auto still = inner{0.0};
  const auto varying = variable<inner, 7>(0.0);
  check.expect(sqrt(still).dvalue<7>() == 0.0, "sqrt of a constant zero");
  check.expect(log(still).dvalue<7>() == 0.0, "log of a constant zero");
  check.expect(sqrt(varying * varying).dvalue<7>() == 0.0, "sqrt(x * x) at 0");
  check.expect(std::isinf(sqrt(varying).dvalue<7>()), "sqrt(x) at 0");
  check.expect(std::isinf(log(varying).dvalue<7>()), "log(x) at 0");
  check.expect(std::isnan(sqrt(inner{-1.0}).dvalue<7>()), "sqrt(-1) stays NaN");
  for (const double part : parts(sqrt(outer{0.0}))) {
    check.expect(part == 0.0, "sqrt of a constant zero, at every level");
  }

  if (check.result() != 0) {
    return 1;
  }
  std::printf("dual_nested: all passed\n");
  return 0;
}
