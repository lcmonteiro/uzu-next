/// ===============================================================================================
/// @file
///
/// @brief What the arithmetic operators accept: a number with a plain scalar of any arithmetic
/// type, and two numbers of the same scalar type. The comparisons accept the same, by value.
///
/// Every check here is a `static_assert`, so this file passing its tests *is* this file compiling.
/// The operators are constrained rather than failing in their bodies, so what they reject can be
/// asserted too: a `requires` expression is false for a call that would not compile.
/// ===============================================================================================

#include <array>
#include <type_traits>

#include "tests/helpers/compile_time.hpp"
#include "uzu/foundation/dual/array.hpp"
#include "uzu/foundation/dual/number.hpp"
#include "uzu/foundation/dual/operations/divides.hpp"
#include "uzu/foundation/dual/operations/minus.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"
#include "uzu/foundation/dual/operations/plus.hpp"
#include "uzu/foundation/dual/operations/pow.hpp"

namespace {

using x_type = dual::number<double, 0>;
using y_type = dual::number<double, 1>;
using f_type = dual::number<float, 0>;

constexpr auto x = dual::variable<x_type, 0>(3.0);

// ---------------------------------------------------------------------------------------------
// A scalar of any arithmetic type is converted to the number's own.
// ---------------------------------------------------------------------------------------------

static_assert((x * 2).value() == 6.0 && (x * 2).dvalue<0>() == 2.0, "an int, on the right");
static_assert((2 - x).value() == -1.0 && (2 - x).dvalue<0>() == -1.0, "an int, on the left");
static_assert((x / 2.0f).value() == 1.5 && (x / 2.0f).dvalue<0>() == 0.5, "a float");
static_assert((x + 1u).value() == 4.0, "an unsigned");

// The result keeps the number's scalar type, whatever the scalar was.
static_assert(std::is_same_v<decltype(x * 2), x_type>, "a double number stays double");
static_assert(std::is_same_v<decltype(f_type{1.0f} * 2.5), f_type>, "a float number stays float");

// Broadcasting over an array goes through the same conversion.
constexpr auto scaled = dual::make_array<0>(1.0, 2.0) * 3;

static_assert(get<1>(scaled).value() == 6.0 && get<1>(scaled).dvalue<1>() == 3.0, "array * int");

// ---------------------------------------------------------------------------------------------
// Comparison is by value, so that a residual can branch on a number.
// ---------------------------------------------------------------------------------------------

constexpr auto y = dual::variable<y_type, 1>(4.0);

static_assert(x > 0.0 && x >= 3.0 && x < 4 && x <= 3 && x == 3.0 && x != 2, "scalar, right");
static_assert(0.0 < x && 3.0 <= x && 4 > x && 3 >= x && 3.0 == x && 2 != x, "scalar, left");
static_assert(x < y && x <= y && y > x && y >= x && x != y, "numbers of different indices");
static_assert(x == x_type(3.0, 7.0), "whatever their derivatives");

constexpr auto magnitude(const x_type &n) -> x_type {
  return n < 0.0 ? -1.0 * n : n;
}

static_assert(magnitude(x_type{-2.0}).value() == 2.0, "a branch takes the value");
static_assert(
    magnitude(dual::variable<x_type, 0>(-2.0)).dvalue<0>() == -1.0, "and keeps the derivative");

// ---------------------------------------------------------------------------------------------
// What is rejected, at the operator rather than inside it.
// ---------------------------------------------------------------------------------------------

template <class A, class B>
constexpr bool addable = requires(const A &a, const B &b) { a + b; };

static_assert(addable<x_type, y_type>, "two numbers of the same scalar type");
static_assert(!addable<x_type, f_type>, "but not of different ones: which would the sum be?");
static_assert(!addable<x_type, bool>, "nor a bool, which is a mistake more often than a 1");
static_assert(!addable<bool, x_type>, "on either side");

// Two arrays pair by position, so they must be the same length, whichever is the longer.
using two = decltype(dual::make_array<0>(1.0, 2.0));
using three = decltype(dual::make_array<2>(1.0, 2.0, 3.0));

template <class A, class B>
constexpr bool subtractable = requires(const A &a, const B &b) { a - b; };
template <class A, class B>
constexpr bool multipliable = requires(const A &a, const B &b) {
  { a *b };
};
template <class A, class B>
constexpr bool divisible = requires(const A &a, const B &b) { a / b; };
template <class A, class B>
constexpr bool raisable = requires(const A &a, const B &b) { pow(a, b); };

/// @brief Whether any of the element-wise operations takes an `A` and a `B`, or all of them do.
template <class A, class B>
constexpr bool any_elementwise =
    addable<A, B> || subtractable<A, B> || multipliable<A, B> || divisible<A, B> || raisable<A, B>;
template <class A, class B>
constexpr bool all_elementwise =
    addable<A, B> && subtractable<A, B> && multipliable<A, B> && divisible<A, B> && raisable<A, B>;

static_assert(all_elementwise<two, two> && all_elementwise<three, three>, "the same length");
static_assert(!any_elementwise<two, three> && !any_elementwise<three, two>, "and only that");
static_assert(all_elementwise<two, std::array<double, 2>>, "a std::array pairs the same way");
static_assert(all_elementwise<std::array<double, 2>, two>, "on either side");
static_assert(!any_elementwise<two, std::array<double, 3>>, "and is held to the same length");
static_assert(!any_elementwise<std::array<double, 3>, two>, "on either side");
static_assert(all_elementwise<two, double> && all_elementwise<x_type, two>, "or one value for all");

template <class A, class B>
constexpr bool comparable = requires(const A &a, const B &b) {
  a < b;
  a == b;
};

static_assert(comparable<x_type, y_type> && comparable<x_type, int>, "comparison takes the same");
static_assert(!comparable<x_type, f_type> && !comparable<x_type, bool>, "and rejects the same");
static_assert(
    !dual::number_operands<double, int>, "and two plain scalars are left to the language");

// Two plain arrays, of the same scalar and length, give another. The operators are found by the
// elements when those are dual, and named by whoever adds doubles.
using dual::operator+;
using dual::operator-;
using plain = std::array<double, 2>;
static_assert(plain{1.0, 2.0} + plain{0.5, -2.0} == plain{1.5, 0.0});
static_assert(plain{1.0, 2.0} - plain{0.5, -2.0} == plain{0.5, 4.0});
static_assert(std::array<double, 0>{} + std::array<double, 0>{} == std::array<double, 0>{});
static_assert(dual::array_operands<plain, plain>);
static_assert(!dual::array_operands<plain, std::array<double, 3>>, "of different lengths");
static_assert(!dual::array_operands<plain, std::array<float, 2>>, "of different scalars");

// ---- division ---------------------------------------------------------------------------------

constexpr auto one = dual::variable<x_type, 0>(1.0);
constexpr auto tiny = dual::variable<x_type, 0>(1e-160);

static_assert((one / 1e-200).dvalue<0>() == 1.0 / 1e-200, "by what is too small to square");
static_assert((one / 1e200).dvalue<0>() == 1.0 / 1e200, "or too large");
static_assert((dual::variable<f_type, 0>(1.0F) / 1e20F).dvalue<0>() == 1.0F / 1e20F, "in float");
static_assert((1e-160 / tiny).dvalue<0>() < -0.99e160, "nor is a denominator that varies squared");
static_assert((tiny / tiny).dvalue<0>() == 0.0, "nor one that both share");

// ---- one array from another -------------------------------------------------------------------

static_assert(std::is_constructible_v<two, two> && std::is_assignable_v<two &, two>);
static_assert(!std::is_constructible_v<two, three>, "an array is not cut short");
static_assert(!std::is_constructible_v<three, two>, "nor left half filled");
static_assert(!std::is_assignable_v<two &, three> && !std::is_assignable_v<three &, two>);

}  // namespace

/// @brief Everything above has already passed by the time this runs.
auto main() -> int {
  return uzu::test::passed("dual_operators");
}
