/// ===============================================================================================
/// @file
///
/// @brief Learning `lr` and `beta`: the ones that get a fit closest in the passes it is given.
///
/// A fit that runs on every new reading has a fixed number of passes to spend, and how far they
/// get depends on `lr` and `beta`. Too small and it stops short; too large and it overshoots. They
/// are usually picked by trying a few.
///
/// Here a graph picks them. `lr` and `beta` take dual numbers, so the inner fit carries the
/// derivatives of where it ended by the two of them, and they are learnt like any other constant:
///
///     node  what is unknown: `lr` and `beta`
///     edge  one problem whose answer is known: how far from it the inner fit is when it stops
///
/// What is learnt is then tried on problems that were not among them.
///
/// This is a harder thing to learn than a bias. Where a fit has got to after a few passes is not a
/// smooth bowl in `lr` and `beta`: it has several minima, and which one is reached can depend on
/// where the search starts. It is worth starting from more than one place, and always worth
/// checking on problems it did not learn from.
/// ===============================================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>

#include "uzu.h"

using uzu::beta;
using uzu::edges;
using uzu::init;
using uzu::iterations;
using uzu::key;
using uzu::link;
using uzu::lr;
using uzu::momentum;
using uzu::nodes;
using uzu::rprop;
using uzu::sigma;

namespace {

/// @brief How many passes the inner fit is given. It does not get to settle: that is the point.
constexpr int budget = 30;

// ---------------------------------------------------------------------------------------------
// The inner graph: three positions along a line. The first is measured, and each of the others
// only from the one before it, so what the measurement says has to travel down the chain.
// ---------------------------------------------------------------------------------------------

template <class T>
struct position : uzu::node<position<T>, std::array<T, 1>, 1> {
  using base = uzu::node<position<T>, std::array<T, 1>, 1>;
  using base::base;

  constexpr auto plus(const typename base::point &delta) const -> std::array<T, 1> {
    return {this->estimation()[0] + delta[0]};
  }
};

struct measured : uzu::edge<measured, std::array<double, 1>, 1> {
  using base = uzu::edge<measured, std::array<double, 1>, 1>;
  using base::base;

  template <class A>
  constexpr auto error(const A &at) const {
    return at - measurement();
  }
};

struct step : uzu::edge<step, std::array<double, 1>, 1> {
  using base = uzu::edge<step, std::array<double, 1>, 1>;
  using base::base;

  template <class A, class B>
  constexpr auto error(const A &from, const B &to) const {
    return (to - from) - measurement();
  }
};

/// @brief Where the three positions are after `budget` passes, starting from zero, with the `lr`
/// and `beta` given. @p T is `double`, or a dual number that carries every index the two do.
template <class T, class R, class B>
constexpr auto fit(const std::array<double, 3> &truth, const R &rate, const B &decay)
    -> std::array<T, 3> {
  auto p0 = position<T>(sigma = {0.3});
  auto p1 = position<T>(sigma = {0.3});
  auto p2 = position<T>(sigma = {0.3});

  auto first = measured(init = {truth[0]}, sigma = {2.0});
  auto second = step(init = {truth[1] - truth[0]}, sigma = {2.0});
  auto third = step(init = {truth[2] - truth[1]}, sigma = {2.0});

  auto graph = uzu::graph{
      momentum{lr = rate, beta = decay},
      nodes{key<0>(p0), key<1>(p1), key<2>(p2)},
      edges{link<0>(first), link<0, 1>(second), link<1, 2>(third)}};
  graph.fit(iterations = budget);

  return {p0.estimation()[0], p1.estimation()[0], p2.estimation()[0]};
}

// ---------------------------------------------------------------------------------------------
// The outer graph: how to step.
// ---------------------------------------------------------------------------------------------

/// @brief `lr`, then `beta`. `plus` keeps them where the rule means something: a step forwards,
/// and a velocity that dies out.
struct rates : uzu::node<rates, std::array<double, 2>, 2> {
  using base = uzu::node<rates, std::array<double, 2>, 2>;
  using base::base;

  constexpr auto plus(const base::point &delta) const -> std::array<double, 2> {
    return {
        std::max(estimation()[0] + delta[0], 1e-3),
        std::clamp(estimation()[1] + delta[1], 0.0, 0.99)};
  }
};

/// @brief One problem whose answer is known.
struct problem : uzu::edge<problem, std::array<double, 3>, 3> {
  using base = uzu::edge<problem, std::array<double, 3>, 3>;
  using base::base;

  template <class A>
  constexpr auto error(const A &by) const {
    // `lr` carries one index and `beta` another, and the inner graph works in what carries both.
    using scalar = decltype(get<0>(by) + get<1>(by));

    const auto &truth = measurement();
    const auto at = fit<scalar>(truth, get<0>(by), get<1>(by));
    return dual::array{at[0] - truth[0], at[1] - truth[1], at[2] - truth[2]};
  }
};

/// @brief Problems that are not learnt from.
constexpr std::array<std::array<double, 3>, 5> unseen{{
    {0.6, -0.1, 0.4},
    {-0.7, -0.2, 0.1},
    {0.3, 0.9, 0.2},
    {1.0, 0.5, 1.2},
    {-0.2, -0.8, -0.3},
}};

/// @brief The furthest any position of any unseen problem is from the truth after `budget` passes.
auto furthest(double rate, double decay) -> double {
  double out = 0.0;
  for (const auto &truth : unseen) {
    const auto at = fit<double>(truth, rate, decay);
    for (std::size_t i = 0; i < truth.size(); ++i) {
      out = std::max({out, at[i] - truth[i], truth[i] - at[i]});
    }
  }
  return out;
}

}  // namespace

auto main() -> int {
  auto a = problem(init = {0.5, 1.0, 1.4});
  auto b = problem(init = {-0.4, 0.3, 0.9});
  auto c = problem(init = {0.8, 0.2, -0.5});

  // A guess to start from: the library's own defaults.
  auto by = rates(init = {0.1, 0.9});

  auto tuner =
      uzu::graph{rprop{lr = 0.05}, nodes{key<0>(by)}, edges{link<0>(a), link<0>(b), link<0>(c)}};

  std::printf("pass    lr      beta    error\n");
  for (int pass = 0; pass <= 60; pass += 15) {
    std::printf(
        "%4d  %.4f  %.4f  %.3e\n", pass, by.estimation()[0], by.estimation()[1], tuner.error());
    tuner.fit(iterations = 15);
  }

  const auto [rate, decay] = by.estimation();
  const auto before = furthest(0.1, 0.9);
  const auto after = furthest(rate, decay);

  std::printf(
      "\nproblems not learnt from, %d passes: at most %.3f off before, %.3f after\n",
      budget,
      before,
      after);

  return after < 0.5 * before ? 0 : 1;
}
