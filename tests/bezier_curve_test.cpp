/// ===============================================================================================
/// @file
///
/// @brief `dual::bezier_curve` at degree 3, 4 and 5: the same checks on each, through the one API.
///
/// Run time, because `fit` keeps its parameters in range with a sigmoid, which is built on `exp`.
/// ===============================================================================================

#include "uzu/foundation/types/bezier_curve.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>

#include "tests/helpers/run_time.hpp"

namespace {

template <std::size_t Degree>
concept has_curve = requires { typename dual::bezier_curve<double, Degree>; };

static_assert(has_curve<3> && has_curve<4> && has_curve<5>, "the three degrees");
static_assert(!has_curve<2> && !has_curve<6>, "and no other");

// The curve and `closest` need nothing from <cmath>, so they work in a constant expression.
constexpr auto line = dual::bezier_curve<double, 3>{{0.0, 1.0, 2.0, 3.0}, {0.0, 0.0, 0.0, 0.0}};
static_assert(line.get_x(0.5) == 1.5 && line.get_y(0.5) == 0.0, "halfway along a line");
static_assert(line.closest(-1.0, 1.0) == 0.0 && line.closest(4.0, 1.0) == 1.0, "held to the ends");

/// @brief The curve by de Casteljau's construction: repeated interpolation, no binomials.
template <std::size_t N>
auto casteljau(std::array<double, N> c, double t) -> double {
  for (std::size_t left = N - 1; left > 0; --left) {
    for (std::size_t i = 0; i < left; ++i) {
      c[i] = (1.0 - t) * c[i] + t * c[i + 1];
    }
  }
  return c[0];
}

template <std::size_t Degree>
auto check_degree(uzu::test::checks &check) -> void {
  using curve = dual::bezier_curve<double, Degree>;
  using points = typename curve::array;

  std::mt19937 engine{7};
  const auto draw = [&] { return 10.0 * static_cast<double>(engine()) / 4294967296.0; };

  for (int round = 0; round < 300; ++round) {
    points cx{};
    points cy{};
    std::generate(cx.begin(), cx.end(), draw);
    std::generate(cy.begin(), cy.end(), draw);
    const auto c = curve{cx, cy};

    for (const double t : {0.0, 0.3, 0.75, 1.0}) {
      check.expect_close(c.get_x(t), casteljau(cx, t), "x along the curve");
      check.expect_close(c.get_y(t), casteljau(cy, t), "y along the curve");
    }

    const auto along = [&](const std::array<double, 1> &t) { return c.get_x(t[0]); };
    const auto n = c.get_x(dual::variable<dual::number<double, 0>, 0>(0.3));
    check.expect_close(
        n.template dvalue<0>(),
        uzu::test::central_difference(along, std::array{0.3}, 0),
        "dx/dt",
        uzu::test::difference_tolerance);

    const double x = draw();
    const double y = draw();
    const auto distance = [&](double t) { return std::hypot(c.get_x(t) - x, c.get_y(t) - y); };
    double best = distance(0.0);
    for (int i = 1; i <= 2000; ++i) {
      best = std::min(best, distance(i / 2000.0));
    }
    const double nearest = c.closest(x, y);
    check.expect(nearest >= 0.0 && nearest <= 1.0, "closest is a parameter of the curve");
    check.expect(distance(nearest) <= best + 1e-9, "nothing on the curve is closer");
  }

  // A fit onto points of an arch: each ends up on the curve, at the parameter `fit` gives back.
  constexpr std::array xs{0.0, 1.0, 2.0, 3.0, 4.0};
  constexpr std::array ys{0.0, 1.5, 2.0, 1.5, 0.0};
  auto fitted = curve{};
  const auto ts = fitted.fit(xs, ys, 5000, 0.05);
  for (std::size_t i = 0; i < xs.size(); ++i) {
    const double t = dual::sigmoid(ts[i]);
    check.expect_close(fitted.get_x(t), xs[i], "fitted x", 0.05);
    check.expect_close(fitted.get_y(t), ys[i], "fitted y", 0.05);
  }
}

}  // namespace

auto main() -> int {
  uzu::test::checks check;
  check_degree<3>(check);
  check_degree<4>(check);
  check_degree<5>(check);
  return check.result();
}
