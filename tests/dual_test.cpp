/// The dual numbers on their own: nesting, mixing depths, and the helpers the graph is built on.
/// Every check is a static_assert, so this file compiling is the test passing.

#include "uzu/dual.hpp"

#include <array>

namespace {

using dual::lift, dual::number, dual::scalar;

using inner = number<double, 100>;
using outer = number<inner, 0>;

constexpr auto seeded_inner(double v, double d) {
  inner x{v};
  x.dvalue<100>(d);
  return x;
}

constexpr auto seeded_outer(double v, double tangent) {
  outer x{seeded_inner(v, tangent)};
  x.dvalue<0>(lift<inner>(1.0));
  return x;
}

// A constant has zero derivatives; a seed says so explicitly.
static_assert(number<double, 3>{2.0}.dvalue<3>() == 0.0);
static_assert(number<double, 3>{2.0, 1.0}.dvalue<3>() == 1.0);

// Nesting gives second derivatives, cross terms included.
//   y = x^2 θ + 1 - 2x, at x = 2, θ = 3, dx/dθ = 0.5
//   y = 9,  dy/dθ (total) = 2xθ·x' + x^2 - 2x' = 6 + 4 - 1 = 9
//   ∂y/∂x = 2xθ - 2 = 10,  d/dθ ∂y/∂x (total) = 2θ·x' + 2x = 3 + 4 = 7
constexpr auto nested = [] {
  const auto theta = seeded_inner(3.0, 1.0);
  const auto x = seeded_outer(2.0, 0.5);
  const auto y = x * x * theta + 1.0 - 2 * x;
  const auto g = y.dvalue<0>();
  return std::array{y.value().value(), y.value().dvalue<100>(), g.value(), g.dvalue<100>()};
}();
static_assert(nested[0] == 9.0 && nested[1] == 9.0, "the value and its total derivative");
static_assert(nested[2] == 10.0 && nested[3] == 7.0, "the gradient and its total derivative");

// Same depth: the result carries the union of the indices.
constexpr auto joined = [] {
  const auto a = number<double, 0>{2.0, 1.0};
  const auto b = number<double, 1>{5.0, 1.0};
  const auto c = a * b;
  return std::array{c.value(), c.dvalue<0>(), c.dvalue<1>()};
}();
static_assert(joined[0] == 10.0 && joined[1] == 5.0 && joined[2] == 2.0);

// A shallower operand meeting a deeper one widens its inner level.
using widened = dual::common_t<number<number<double, 100>, 0>, number<double, 101>>;
static_assert(std::is_same_v<widened, number<number<double, 100, 101>, 0>>);
static_assert(std::is_same_v<dual::common_t<number<double, 1>, double>, number<double, 1>>);

constexpr auto widening = [] {
  const auto x = seeded_outer(2.0, 0.0);
  const auto p = number<double, 101>{4.0, 1.0};
  const auto y = x * p;  // ∂y/∂x = p, and d/dp of that is 1
  return std::array{y.dvalue<0>().value(), y.dvalue<0>().dvalue<101>(), y.value().dvalue<101>()};
}();
static_assert(widening[0] == 4.0 && widening[1] == 1.0 && widening[2] == 2.0);

// Lifting fills in zero derivatives, and keeps the ones there were.
constexpr auto lifted = lift<number<double, 0, 1>>(number<double, 1>{3.0, 2.0});
static_assert(lifted.value() == 3.0 && lifted.dvalue<0>() == 0.0 && lifted.dvalue<1>() == 2.0);

// += takes a shallower operand as a constant.
constexpr auto accumulated = [] {
  auto total = seeded_outer(1.0, 0.0);
  total += number<double, 100>{2.0, 1.0};
  return std::array{total.value().value(), total.value().dvalue<100>(), scalar(total.dvalue<0>())};
}();
static_assert(accumulated[0] == 3.0 && accumulated[1] == 1.0 && accumulated[2] == 1.0);

// Comparisons, min, max and abs read the innermost value and carry the chosen branch's
// derivatives.
static_assert(seeded_outer(2.0, 0.0) < 3.0 && 3.0 > seeded_outer(2.0, 0.0));
static_assert(dual::max(seeded_inner(1.0, 1.0), 2.0).dvalue<100>() == 0.0);
static_assert(dual::max(seeded_inner(3.0, 1.0), 2.0).dvalue<100>() == 1.0);
static_assert(dual::min(seeded_inner(3.0, 1.0), 2.0).value() == 2.0);
static_assert(dual::abs(seeded_inner(-3.0, 1.0)).dvalue<100>() == -1.0);
static_assert(dual::max(1.0, 2.0) == 2.0);

// A block seeds every coordinate over the whole block, so they share one type.
constexpr auto block = dual::seed<4>(std::array{1.0, 2.0});
static_assert(std::is_same_v<decltype(block)::value_type, number<double, 4, 5>>);
static_assert(block[0].dvalue<4>() == 1.0 && block[0].dvalue<5>() == 0.0);
static_assert(block[1].dvalue<4>() == 0.0 && block[1].dvalue<5>() == 1.0);

// Arrays of duals subtract element-wise, and a gradient reads back out as a block.
constexpr auto slope = [] {
  const auto a = dual::seed<0>(std::array{1.0, 2.0});
  const auto b = dual::seed<2>(std::array{3.0, 4.0});
  const auto d = b - a;
  return dual::derivatives<0, 4>(d[0] * d[0] + d[1] * d[1]);
}();
static_assert(slope[0] == -4.0 && slope[1] == -4.0 && slope[2] == 4.0 && slope[3] == 4.0);

}  // namespace

auto main() -> int {
  // The elementary functions go through <cmath>, which is not constexpr everywhere.
  const auto x = number<inner, 0>{seeded_inner(4.0, 1.0), seeded_inner(1.0, 0.0)};
  const auto r = dual::sqrt(x);
  const bool ok = scalar(r) == 2.0 && r.value().dvalue<100>() == 0.25 &&
                  r.dvalue<0>().value() == 0.25 && r.dvalue<0>().dvalue<100>() == -1.0 / 32.0;
  return ok ? 0 : 1;
}
