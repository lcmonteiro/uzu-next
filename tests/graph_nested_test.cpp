/// ===============================================================================================
/// @file
///
/// @brief A graph whose nodes hold dual numbers: the fit, differentiated by the values it was
/// built from.
///
/// Two properties. The fit itself must not change: the estimates and the error are, to the bit,
/// those of the same problem over `double`. And the derivatives it carries must be those of the
/// whole fit - every pass, the algorithm's state included - which is checked by running the plain
/// fit again a little to either side of each value.
///
/// Every check is a `static_assert`, so this file passing its tests *is* this file compiling.
/// ===============================================================================================

#include <array>
#include <cstddef>

#include "tests/helpers/compile_time.hpp"
#include "uzu.h"

using uzu::beta;
using uzu::edges;
using uzu::gradient;
using uzu::init;
using uzu::iterations;
using uzu::key;
using uzu::link;
using uzu::lr;
using uzu::momentum;
using uzu::nodes;
using uzu::sigma;
using uzu::test::close;

namespace {

// ---------------------------------------------------------------------------------------------
// The problem, written once over its scalar.
// ---------------------------------------------------------------------------------------------

template <class T>
struct place : uzu::node<place<T>, std::array<T, 2>, 2> {
  using base = uzu::node<place<T>, std::array<T, 2>, 2>;
  using base::base;

  constexpr auto plus(const typename base::point &delta) const -> std::array<T, 2> {
    return {this->estimation()[0] + delta[0], this->estimation()[1] + delta[1]};
  }
};

/// @brief A sensor that reads the point off by an unknown amount, with an unknown noise.
template <class T>
struct biased : uzu::edge<biased<T>, std::array<T, 2>, 2> {
  using base = uzu::edge<biased<T>, std::array<T, 2>, 2>;
  using base::base;

  template <class A>
  constexpr auto error(const A &a) const {
    return a - this->measurement();
  }
};

/// @brief Depends on nothing unknown, so it stays over `double` whatever the nodes hold.
struct step : uzu::edge<step, std::array<double, 2>, 2> {
  using base = uzu::edge<step, std::array<double, 2>, 2>;
  using base::base;

  template <class A, class B>
  constexpr auto error(const A &a, const B &b) const {
    return (b - a) - measurement();
  }
};

/// @brief What the fit is differentiated by: a sensor's bias and sigma, and a node's sigma.
template <class T>
using unknowns = std::array<T, 3>;

/// @brief What comes out of a fit: the four coordinates, and the error.
template <class T>
using outcome = std::array<T, 5>;

template <class T, class Algorithm>
constexpr auto solve(const unknowns<T> &u, Algorithm algorithm, int passes) -> outcome<T> {
  // The first node is given no estimate: it starts at a zero that depends on nothing.
  auto a = place<T>(sigma = {u[2]});
  auto b = place<T>(init = {0.5, -0.5}, sigma = {1.0});

  auto at = biased<T>(init = {1.0 + u[0], 2.0 - u[0]}, sigma = {u[1]});
  auto far = biased<T>(init = {2.5, 1.0}, sigma = {2.0, 3.0});
  auto between = step(init = {1.0, -0.5}, sigma = {1.5});

  auto g = uzu::graph{
      algorithm,
      nodes{key<0>(a), key<1>(b)},
      edges{link<0>(at), link<1>(far), link<0, 1>(between)}};
  g.fit(iterations = passes);

  return {a.estimation()[0], a.estimation()[1], b.estimation()[0], b.estimation()[1], g.error()};
}

// ---------------------------------------------------------------------------------------------
// The same problem over double, and over a dual number with one index per unknown.
// ---------------------------------------------------------------------------------------------

using tracked = dual::number<double, 0, 1, 2>;

constexpr unknowns<double> at{0.3, 1.2, 0.8};

constexpr auto seeded() -> unknowns<tracked> {
  auto out = unknowns<tracked>{
      dual::lift<tracked>(at[0]), dual::lift<tracked>(at[1]), dual::lift<tracked>(at[2])};
  out[0].dvalue<0>(1.0);
  out[1].dvalue<1>(1.0);
  out[2].dvalue<2>(1.0);
  return out;
}

/// @brief Whether carrying the derivatives leaves the fit exactly as it was.
template <class Algorithm>
constexpr auto unchanged(Algorithm algorithm, int passes) -> bool {
  const auto plain = solve(at, algorithm, passes);
  const auto with = solve(seeded(), algorithm, passes);
  for (std::size_t i = 0; i < plain.size(); ++i) {
    if (plain[i] != with[i].value()) {
      return false;
    }
  }
  return true;
}

struct report {
  double worst;     ///< The furthest any derivative is from its central difference.
  double smallest;  ///< The largest derivative of the unknown that matters least.
};

template <std::size_t K, class Algorithm>
constexpr auto compare(const outcome<tracked> &fitted, Algorithm algorithm, int passes, report &out)
    -> void {
  const double h = 1e-5;
  auto up = at;
  auto down = at;
  up[K] += h;
  down[K] -= h;
  const auto above = solve(up, algorithm, passes);
  const auto below = solve(down, algorithm, passes);

  double largest = 0.0;
  for (std::size_t i = 0; i < fitted.size(); ++i) {
    const auto carried = fitted[i].template dvalue<K>();
    const auto apart = uzu::test::magnitude(carried - (above[i] - below[i]) / (2 * h));
    out.worst = apart > out.worst ? apart : out.worst;
    largest = uzu::test::magnitude(carried) > largest ? uzu::test::magnitude(carried) : largest;
  }
  out.smallest = largest < out.smallest ? largest : out.smallest;
}

template <class Algorithm>
constexpr auto differentiate(Algorithm algorithm, int passes) -> report {
  const auto fitted = solve(seeded(), algorithm, passes);
  auto out = report{.worst = 0.0, .smallest = 1e9};
  compare<0>(fitted, algorithm, passes, out);
  compare<1>(fitted, algorithm, passes, out);
  compare<2>(fitted, algorithm, passes, out);
  return out;
}

static_assert(unchanged(gradient{lr = 0.1}, 30), "gradient: the same fit, to the bit");
static_assert(unchanged(momentum{lr = 0.1, beta = 0.8}, 30), "momentum: the same fit, to the bit");

constexpr auto descent = differentiate(gradient{lr = 0.1}, 30);
constexpr auto heavy = differentiate(momentum{lr = 0.1, beta = 0.8}, 30);

static_assert(descent.worst < 1e-7, "gradient: the derivative of the whole fit");
static_assert(heavy.worst < 1e-7, "momentum: the velocity carries its derivative too");
static_assert(descent.smallest > 1e-3 && heavy.smallest > 1e-3, "and each unknown does matter");

// ---------------------------------------------------------------------------------------------
// What is left out is a constant.
// ---------------------------------------------------------------------------------------------

constexpr auto defaults_vary = [] {
  const auto n = place<tracked>();
  const auto e = biased<tracked>();
  return n.estimation()[0].dvalue<0>() != 0.0 || n.sigma()[0].dvalue<0>() != 0.0 ||
         e.measurement()[0].dvalue<0>() != 0.0 || e.sigma()[0].dvalue<0>() != 0.0;
}();

static_assert(!defaults_vary, "no init and no sigma leave nothing that depends on an unknown");

constexpr auto held = [] {
  auto a = place<tracked>(init = {1.0, 1.0});
  auto e = biased<tracked>(init = {seeded()[0], seeded()[0]});
  auto g = uzu::graph{momentum{}, nodes{key<0>(a)}, edges{link<0>(e)}};
  a.disable();
  g.fit(iterations = 5);
  return a.estimation()[0].value() == 1.0 && a.estimation()[0].dvalue<0>() == 0.0;
}();

static_assert(held, "a disabled node stays where it is, and does not come to depend on anything");

}  // namespace

/// @brief Everything above has already passed by the time this runs.
auto main() -> int {
  return uzu::test::passed("graph_nested");
}
