/// A value kept between two limits: that it stays there, that its derivatives are right at one
/// level and at two, and that a graph moving the free number behind it finds what it looks for.
/// Run time, because the sigmoid is built on `exp`.

#include <array>
#include <cmath>

#include "tests/helpers/run_time.hpp"
#include "uzu.h"

namespace {

using namespace uzu;

constexpr auto spread = bounded{0.3, 3.0};

struct unknown : uzu::node<unknown, std::array<double, 1>, 1> {
  using base = uzu::node<unknown, std::array<double, 1>, 1>;
  using base::base;
  auto plus(const base::point &delta) const -> std::array<double, 1> {
    return {estimation()[0] + delta[0]};
  }
};

/// @brief How far the bounded value is from the measured one.
struct reading : uzu::edge<reading, std::array<double, 1>, 1> {
  using base = uzu::edge<reading, std::array<double, 1>, 1>;
  using base::base;
  template <class A>
  auto error(const A &a) const {
    return dual::array{spread(get<0>(a)) - measurement()[0]};
  }
};

/// @brief Where a fit started at @p from ends, asked for @p target.
auto fitted(double from, double target) -> double {
  auto x = unknown(init = {spread.inverse(from)});
  auto seen = reading(sigma = {1.0});
  seen.measurement({target});
  auto g = graph{rprop{lr = 0.1}, nodes{key<0>(x)}, edges{link<0>(seen)}};
  g.fit(iterations = 200);
  return spread(x.estimation()[0]);
}

}  // namespace

auto main() -> int {
  uzu::test::checks check;

  check.expect_close(spread(0.0), 1.65, "halfway at zero");
  for (const double value : {0.3001, 0.5, 1.65, 2.9}) {
    check.expect_close(spread(spread.inverse(value)), value, "inverse undoes it");
  }

  // Both sides of zero, where the two forms of the sigmoid meet, and zero itself.
  using inner = dual::number<double, 7>;
  using outer = dual::number<inner, 0>;
  for (const double x : {-3.0, -0.2, 0.0, 0.2, 3.0}) {
    const double s = 1.0 / (1.0 + std::exp(-x));
    const double slope = 2.7 * s * (1.0 - s);
    const auto n = spread(dual::variable<outer, 0>(dual::variable<inner, 7>(x)));
    check.expect_close(n.value().value(), 0.3 + 2.7 * s, "value");
    check.expect_close(n.value().dvalue<7>(), slope, "inner derivative");
    check.expect_close(n.dvalue<0>().value(), slope, "outer derivative");
    check.expect_close(n.dvalue<0>().dvalue<7>(), slope * (1.0 - 2.0 * s), "second derivative");
  }

  // Far out it rests on the limit: no overflow, and a derivative of zero rather than a NaN.
  for (const double x : {-1e4, 1e4}) {
    const auto n = spread(dual::variable<inner, 7>(x));
    check.expect(n.value() == (x < 0.0 ? 0.3 : 3.0), "the limit itself");
    check.expect(n.dvalue<7>() == 0.0, "flat there");
  }

  check.expect_close(fitted(0.5, 2.0), 2.0, "a target in range is reached", 1e-6);
  check.expect_close(fitted(2.9, 0.4), 0.4, "from the far side too", 1e-6);
  const double held = fitted(0.5, 5.0);
  check.expect(held > 2.99 && held <= 3.0, "a target out of range is met at the limit");

  return check.result();
}
