/// The graph on its own, online: the fit converges, its derivatives are right, switching nodes
/// and edges off does what it says, ranges move the indices and nothing else. All at compile time.

#include <array>

#include "uzu.h"

namespace {

using uzu::beta, uzu::edges, uzu::init, uzu::iterations, uzu::lr, uzu::momentum, uzu::gradient;
using uzu::key, uzu::link, uzu::nodes, uzu::range, uzu::sigma;
using uzu::rprop;

struct point : uzu::node<point, std::array<double, 2>, 2> {
  using base::base;

  template <class X, class D>
  constexpr auto plus(const X& x, const D& d) const {
    return std::array{x[0] + d[0], x[1] + d[1]};
  }
};

struct between : uzu::edge<between, std::array<double, 2>, 2> {
  using base::base;

  template <class A, class B>
  constexpr auto error(const A& a, const B& b) const {
    return (b - a) - measurement();
  }
};

struct anchor : uzu::edge<anchor, std::array<double, 2>, 2> {
  using base::base;

  template <class A>
  constexpr auto error(const A& a) const {
    return a - measurement();
  }
};

constexpr auto near(double a, double b, double tolerance = 1e-3) -> bool {
  return (a - b) * (a - b) < tolerance * tolerance;
}

struct problem {
  point a{init = {0.0, 0.0}, sigma = {0.005}};
  point b{init = {3.0, 1.0}, sigma = {0.005}};
  between e{init = {2.0, 1.0}, sigma = {4.0}};
  anchor at{init = {1.0, 1.0}, sigma = {4.0}};

  template <class Range = range<>>
  constexpr auto graph(Range r = {}) {
    return uzu::graph{
        r,
        momentum{lr = 0.05, beta = 0.9},
        nodes{key<1>(a), key<2>(b)},
        edges{link<1, 2>(e), link<1>(at)}};
  }
};

// The fit, run by the compiler, lands where the constraints agree.
constexpr auto fitted = [] {
  problem p;
  auto g = p.graph();
  g.fit(iterations = 200);
  return std::array{
      p.a.estimation()[0],
      p.a.estimation()[1],
      p.b.estimation()[0],
      p.b.estimation()[1],
      g.error()};
}();
static_assert(near(fitted[0], 1.0) && near(fitted[1], 1.0), "a is anchored at (1, 1)");
static_assert(near(fitted[2], 3.0) && near(fitted[3], 2.0), "b sits (2, 1) from it");
static_assert(fitted[4] < 1e-8, "both constraints are satisfied");

// Plain descent never lets the error rise.
static_assert([] {
  problem p;
  auto g = uzu::graph{
      gradient{lr = 0.01}, nodes{key<1>(p.a), key<2>(p.b)}, edges{link<1, 2>(p.e), link<1>(p.at)}};
  double last = g.error();
  for (int i = 0; i < 100; ++i) {
    g.fit(iterations = 1);
    if (g.error() > last + 1e-12) {
      return false;
    }
    last = g.error();
  }
  return true;
}());

// Every derivative against a central finite difference.
static_assert([] {
  problem p;
  auto g = p.graph();
  p.a.estimation({0.3, -0.2});
  p.b.estimation({1.7, 0.4});
  const auto analytic = g.gradient();
  constexpr double h = 1e-6;
  for (std::size_t i = 0; i < 4; ++i) {
    auto& n = i < 2 ? p.a : p.b;
    auto x = n.estimation();
    x[i % 2] += h;
    n.estimation(x);
    const double up = g.error();
    x[i % 2] -= 2 * h;
    n.estimation(x);
    const double down = g.error();
    x[i % 2] += h;
    n.estimation(x);
    if (!near(analytic[i], (up - down) / (2 * h), 1e-6)) {
      return false;
    }
  }
  return true;
}());

// A range moves the indices; it does not change the fit.
constexpr auto ranged = [] {
  problem p;
  auto g = p.graph(range<10, 20>{});
  static_assert(decltype(g)::begin == 10 && decltype(g)::end == 20 && decltype(g)::width == 4);
  g.fit(iterations = 200);
  return std::array{
      p.a.estimation()[0],
      p.a.estimation()[1],
      p.b.estimation()[0],
      p.b.estimation()[1],
      g.error()};
}();
static_assert(ranged == fitted);

// A disabled edge is as if it were not declared; a disabled node is held.
static_assert([] {
  problem p;
  auto g = p.graph();
  p.at.disable();
  p.a.disable();
  g.fit(iterations = 200);
  return p.a.estimation() == std::array{0.0, 0.0} && near(p.b.estimation()[0], 2.0, 1e-2) &&
         near(p.b.estimation()[1], 1.0, 1e-2);
}());

// beta = 0 is plain descent exactly.
static_assert([] {
  problem p;
  problem q;
  auto g = uzu::graph{
      momentum{lr = 0.05, beta = 0.0},
      nodes{key<1>(p.a), key<2>(p.b)},
      edges{link<1, 2>(p.e), link<1>(p.at)}};
  auto h = uzu::graph{
      gradient{lr = 0.05}, nodes{key<1>(q.a), key<2>(q.b)}, edges{link<1, 2>(q.e), link<1>(q.at)}};
  g.fit(iterations = 50);
  h.fit(iterations = 50);
  return p.a.estimation() == q.a.estimation() && p.b.estimation() == q.b.estimation();
}());

// rprop: the first pass moves every index by exactly `lr` towards the measurement, however far
// away it is - only the sign is read.
constexpr auto first_step = [] {
  point a{init = {1.0, 1.0}, sigma = {0.5}};
  point b{init = {1.0, 1.0}, sigma = {0.5}};
  anchor near{init = {1.5, 1.0}, sigma = {2.0}};
  anchor far{init = {9.0, -7.0}, sigma = {20.0}};
  auto ga = uzu::graph{rprop{lr = 0.25}, nodes{key<1>(a)}, edges{link<1>(near)}};
  auto gb = uzu::graph{rprop{lr = 0.25}, nodes{key<1>(b)}, edges{link<1>(far)}};
  ga.fit(iterations = 1);
  gb.fit(iterations = 1);
  return std::array{a.estimation()[0], b.estimation()[0], b.estimation()[1]};
}();
static_assert(near(first_step[0], 1.25, 1e-12), "the first step is lr, towards the measurement");
static_assert(near(first_step[1], 1.25, 1e-12), "however far away the measurement is");
static_assert(near(first_step[2], 0.75, 1e-12), "and in each dimension by its own sign");

/// @brief Passes until one point pulled by one measurement has an error below @p target, or 0.
template <class Algorithm>
constexpr auto passes_to(Algorithm algorithm, double target, int limit) -> int {
  point n{init = {1.0, 1.0}, sigma = {0.5}};
  anchor e{init = {3.0, -2.0}, sigma = {2.0}};
  auto g = uzu::graph{algorithm, nodes{key<1>(n)}, edges{link<1>(e)}};
  for (int i = 1; i <= limit; ++i) {
    g.fit(iterations = 1);
    if (g.error() < target) {
      return i;
    }
  }
  return 0;
}

// rprop keeps closing in where the descent rules crawl: their steps shrink with the square of the
// bounded gradient near the minimum, rprop's halve each time they overshoot.
constexpr auto heavy_passes = passes_to(momentum{lr = 0.02, beta = 0.9}, 0.02, 2000);
constexpr auto rprop_passes = passes_to(rprop{lr = 0.02}, 0.02, 2000);
constexpr auto rprop_exact = passes_to(rprop{lr = 0.02}, 1e-12, 2000);
constexpr auto heavy_exact = passes_to(momentum{lr = 0.02, beta = 0.9}, 1e-12, 2000);
static_assert(
    heavy_passes > 0 && rprop_passes > 0 && rprop_passes < heavy_passes,
    "rprop reaches the threshold before momentum");
static_assert(rprop_exact > 0 && rprop_exact < 100, "and reaches 1e-12 within a hundred passes");
static_assert(heavy_exact == 0, "where momentum does not in two thousand");

// Keywords: sigma broadcasts, and order does not matter.
static_assert(point(sigma = {2.0}, init = {1.0, 2.0}).sigma() == std::array{2.0, 2.0});
static_assert(point(init = {1.0, 2.0}).sigma() == std::array{1.0, 1.0});
static_assert(between(sigma = {1.0, 3.0}).sigma() == std::array{1.0, 3.0});

// The layout checks keys at compile time.
using layout =
    uzu::meta::keyed_layout<uzu::impl::node_entry<1, point>, uzu::impl::node_entry<2, point>>;
static_assert(uzu::impl::resolves<layout>(std::array<std::size_t, 2>{1, 2}));
static_assert(!uzu::impl::resolves<layout>(std::array<std::size_t, 2>{1, 3}));
static_assert(layout::offset_of(2) == 2 && layout::width == 4);

}  // namespace

auto main() -> int {
  return 0;
}
