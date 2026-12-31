/// ===============================================================================================
/// @file
///
/// @brief `dual::product`, over one container and over two, and `dual::transform`.
///
/// Every check here is a `static_assert`, so this file passing its tests *is* this file compiling.
/// ===============================================================================================

#include <array>
#include <tuple>
#include <type_traits>
#include <utility>

#include "tests/helpers/compile_time.hpp"
#include "uzu/foundation/dual/array.hpp"
#include "uzu/foundation/dual/functional/product.hpp"
#include "uzu/foundation/dual/functional/transform.hpp"
#include "uzu/foundation/dual/functional/zip.hpp"
#include "uzu/foundation/dual/operations/multiplies.hpp"
#include "uzu/foundation/dual/operations/plus.hpp"

namespace {

using std::get;

constexpr std::array xs{1.0, 2.0};
constexpr std::array ys{10.0, 20.0};

constexpr auto a = dual::make_array<0>(2.0, 3.0);
constexpr auto b = dual::make_array<2>(4.0, 5.0);

// ---------------------------------------------------------------------------------------------
// The product of a function over one container: summation, with * for +.
// ---------------------------------------------------------------------------------------------

constexpr auto reduced = dual::product(a, [](const auto &x) { return x + 1.0; });

static_assert(reduced.value() == 12.0, "(2 + 1) * (3 + 1)");
static_assert(reduced.dvalue<0>() == 4.0 && reduced.dvalue<1>() == 3.0, "each the other factor");

static_assert(
    dual::product(std::tuple{2.0, 3.0, 4.0}, [](double x) { return x; }) == 24.0, "a tuple");
static_assert(
    dual::product(dual::zip(xs, ys), [](double x, double y) { return x + y; }) == 242.0,
    "a zipped row is spread over f's arguments, as summation does: 11 * 22");

// ---------------------------------------------------------------------------------------------
// The dot product of two containers.
// ---------------------------------------------------------------------------------------------

static_assert(dual::product(xs, ys) == 50.0, "1 * 10 + 2 * 20");
static_assert(dual::product(std::tuple{1.0, 2.0}, std::tuple{3.0, 4.0}) == 11.0, "of tuples");

constexpr auto dot = dual::product(a, b);

static_assert(dot.value() == 23.0, "2 * 4 + 3 * 5");
static_assert(dot.dvalue<0>() == 4.0 && dot.dvalue<1>() == 5.0, "d/da is b");
static_assert(dot.dvalue<2>() == 2.0 && dot.dvalue<3>() == 3.0, "d/db is a");

static_assert(dual::product(a, xs).dvalue<1>() == 2.0, "a dual array with a plain one");

template <class A, class B>
constexpr bool has_dot = requires(const A &x, const B &y) { dual::product(x, y); };

static_assert(has_dot<std::array<double, 2>, std::array<double, 2>>, "the same size");
static_assert(!has_dot<std::array<double, 2>, std::array<double, 3>>, "and only the same size");

// ---------------------------------------------------------------------------------------------
// An array copies and moves implicitly. It is not trivially copyable - its std::tuple storage is
// not - but nothing it declares stands in the way of either.
// ---------------------------------------------------------------------------------------------

using pair_type = std::remove_const_t<decltype(a)>;

static_assert(std::is_copy_constructible_v<pair_type>, "copied");
static_assert(std::is_copy_assignable_v<pair_type>, "both ways");
static_assert(std::is_nothrow_move_constructible_v<pair_type>, "and moved");
static_assert(std::is_nothrow_move_assignable_v<pair_type>, "both ways");

// ---------------------------------------------------------------------------------------------
// transform.
// ---------------------------------------------------------------------------------------------

constexpr auto doubled = dual::transform(a, [](const auto &x) { return x * 2.0; });

static_assert(doubled.size() == 2, "one element per element");
static_assert(get<0>(doubled).value() == 4.0 && get<1>(doubled).value() == 6.0, "f applied");
static_assert(get<1>(doubled).dvalue<1>() == 2.0, "the derivatives carried through f");

constexpr auto squares = dual::transform(xs, [](double x) { return x * x; });

static_assert(squares[0] == 1.0 && squares[1] == 4.0, "and over a std::array");

// ---- zip --------------------------------------------------------------------------------------

template <class A, class B>
concept zippable = requires(A &&x, B &&y) { dual::zip(std::forward<A>(x), std::forward<B>(y)); };

using plain = std::array<double, 2>;
static_assert(zippable<plain &, const plain &>, "what outlives the call");
static_assert(!zippable<plain, plain &> && !zippable<plain &, const plain>, "not a temporary");

}  // namespace

/// @brief Everything above has already passed by the time this runs.
auto main() -> int {
  return uzu::test::passed("dual_functional");
}
