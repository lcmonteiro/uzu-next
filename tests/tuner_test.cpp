/// The tuner: parameter slots, the tracked fit agreeing with the online one bit for bit, and its
/// gradient agreeing with a finite difference of the whole replay - for one graph and for two
/// chained. Every check is a static_assert: the tuner runs at compile time like the graph does.

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "tests/fixtures/lane_problem.hpp"
#include "uzu.h"

namespace {

using namespace fixture;
using uzu::input, uzu::range;

constexpr auto near(double a, double b, double relative) -> bool {
  const double scale = (a < 0 ? -a : a) + (b < 0 ? -b : b) + 1e-12;
  return (a - b) * (a - b) < (relative * scale) * (relative * scale);
}

// ------------------------------------------------------------------------------------------------
// A slot is where a parameter's derivative goes; a 2-D one takes two.
// ------------------------------------------------------------------------------------------------

struct pair : uzu::parameter<pair, std::array<double, 2>, 2> {
  using base::base;
  template <class X, class D>
  constexpr auto plus(const X& x, const D& d) const {
    return std::array{x[0] + d[0], x[1] + d[1]};
  }
};

static_assert(std::is_same_v<decltype(uzu::slot<4>(pair())), uzu::keyed<4, pair>>);
static_assert(std::is_same_v<
              decltype(uzu::value(uzu::slot<4>(pair())))::value_type, dual::number<double, 4, 5>>);

// The tuner's tangent carries every slot it was given, and nothing else.
static_assert([] {
  auto a = uzu::slot<0>(deviation());
  auto b = uzu::slot<1>(pair());
  auto c = uzu::slot<3>(scale());
  using tuner_type = decltype(uzu::tuner{uzu::gradient{}, a, b, c});
  return std::is_same_v<tuner_type::tangent_type, dual::number<double, 0, 1, 2, 3>>;
}());

// Reading a keyed parameter seeds it at its slot; a plain one reads as a constant.
static_assert(uzu::value(uzu::slot<7>(deviation(init = {0.5})))[0].dvalue<7>() == 1.0);
static_assert(uzu::value(deviation(init = {0.5}))[0] == 0.5);

// Overlapping stretches are what the tuner and the run refuse.
static_assert(uzu::impl::disjoint<2>({0, 10}, {10, 20}));
static_assert(!uzu::impl::disjoint<2>({0, 5}, {10, 20}));

// ------------------------------------------------------------------------------------------------
// One graph.
// ------------------------------------------------------------------------------------------------

constexpr std::array<msg, 4> recording{{
    {{-1.0, -1.1}, {1.0, 0.0}},
    {{-1.2, -0.9}, {1.0, 0.1}},
    {{-0.8, -1.0}, {1.0, 0.0}},
    {{-1.0, -1.0}, {1.0, 0.0}},
}};

constexpr double truth = 0.2;

/// @brief The online replay: plain values (or untracked parameters), `graph.fit`.
template <class S, class B>
constexpr auto replay(const S& s, const B& b) {
  problem p{s, b};
  auto g = p.graph();
  double loss = 0.0;
  for (const auto& m : recording) {
    p.measure(m);
    g.fit(iterations = 5);
    const double d = p.p1.estimation()[1] - truth;
    loss += d * d;
  }
  return std::array{loss, p.p1.estimation()[0], p.p1.estimation()[1]};
}

/// @brief The same replay, tracked: its loss, the estimate it ended on, and the gradient.
constexpr auto tracked() {
  auto noise = uzu::slot<0>(deviation(init = {0.3}));
  auto bias = uzu::slot<1>(scale(init = {0.2}));
  auto tuner = uzu::tuner{uzu::gradient{lr = 1e-2}, noise, bias};
  problem p{noise, bias};
  auto run = tuner.track(p.graph());
  double loss = 0.0;
  for (const auto& m : recording) {
    p.measure(m);
    run.fit(iterations = 5);
    loss += run.loss([&](const auto& at) {
      const auto d = at(p.p1)[1] - truth;
      return d * d;
    });
  }
  return std::array{
      loss, p.p1.estimation()[0], p.p1.estimation()[1], tuner.gradient()[0], tuner.gradient()[1]};
}

constexpr auto online = replay(std::array{0.3}, std::array{0.2});
constexpr auto offline = tracked();

static_assert(
    online[0] == offline[0] && online[1] == offline[1] && online[2] == offline[2],
    "tracking changes nothing about the fit: the same estimates, bit for bit");

// A plain fit over parameters (no tuner) treats them as constants, and agrees as well.
static_assert([] {
  const auto noise = uzu::slot<0>(deviation(init = {0.3}));
  const auto bias = uzu::slot<1>(scale(init = {0.2}));
  return replay(noise, bias) == online;
}());

constexpr double h = 1e-6;
constexpr double fd_sigma = (replay(std::array{0.3 + h}, std::array{0.2})[0] -
                             replay(std::array{0.3 - h}, std::array{0.2})[0]) /
                            (2 * h);
constexpr double fd_bias = (replay(std::array{0.3}, std::array{0.2 + h})[0] -
                            replay(std::array{0.3}, std::array{0.2 - h})[0]) /
                           (2 * h);

static_assert(near(offline[3], fd_sigma, 1e-6), "d loss / d sigma, through 20 passes of momentum");
static_assert(near(offline[4], fd_bias, 1e-6), "d loss / d bias, through 20 passes of momentum");

// An update steps through each parameter's own plus, and starts the gradient afresh.
static_assert([] {
  auto noise = uzu::slot<0>(deviation(init = {0.002}, sigma = {1.0}));
  auto bias = uzu::slot<1>(scale());
  auto tuner = uzu::tuner{uzu::gradient{lr = 1.0}, noise, bias};
  tuner.accumulate(uzu::value(noise)[0] * 10.0);  // a loss rising with noise: step it down, hard
  tuner.update();
  return noise.value()[0] == 1e-3 && bias.value()[0] == 0.0 && tuner.gradient()[0] == 0.0;
}());

// ------------------------------------------------------------------------------------------------
// Two graphs, the second reading the first's node: the tangent crosses over.
// ------------------------------------------------------------------------------------------------

template <class S, class B>
struct chain {
  constexpr chain(const S& s, const B& b) : s{s}, b{b} {
  }
  chain(const chain&) = delete;

  const S& s;
  const B& b;

  pose a{init = {0.0, 0.0}, sigma = {1.0}};
  pose c{init = {0.0, 0.0}, sigma = {1.0}};
  lane<S, B> l{s, b};
  odometry follow{init = {1.0, 0.5}, sigma = {0.5}};

  constexpr auto first() {
    return uzu::graph{
        range<0, 10>{}, momentum{lr = 0.1, beta = 0.5}, nodes{key<0>(a)}, edges{link<0>(l)}};
  }

  constexpr auto second() {
    return uzu::graph{
        range<10, 20>{},
        momentum{lr = 0.1, beta = 0.5},
        nodes{key<0>(c), input<1>(a)},
        edges{link<1, 0>(follow)}};
  }
};

constexpr std::array<double, 3> lanes{-1.0, -1.2, -0.9};

template <class S, class B>
constexpr auto chained(const S& s, const B& b) {
  chain p{s, b};
  auto g1 = p.first();
  auto g2 = p.second();
  double loss = 0.0;
  for (double m : lanes) {
    p.l.measurement({m});
    g1.fit(iterations = 5);
    g2.fit(iterations = 5);
    const double d = p.c.estimation()[1] - 1.0;
    loss += d * d;
  }
  return loss;
}

constexpr auto chained_gradient = [] {
  auto noise = uzu::slot<100>(deviation(init = {0.3}));
  auto bias = uzu::slot<101>(scale(init = {0.2}));
  auto tuner = uzu::tuner{uzu::gradient{lr = 1e-2}, noise, bias};
  chain p{noise, bias};
  auto run = tuner.track(p.first(), p.second());
  for (double m : lanes) {
    p.l.measurement({m});
    run.fit(iterations = 5);
    run.loss([&](const auto& at) {
      const auto d = at(p.c)[1] - 1.0;
      return d * d;
    });
  }
  return tuner.gradient();
}();

static_assert(
    near(
        chained_gradient[0],
        (chained(std::array{0.3 + h}, std::array{0.2}) -
         chained(std::array{0.3 - h}, std::array{0.2})) /
            (2 * h),
        1e-6),
    "d loss / d sigma, where the loss only sees the second graph");
static_assert(
    near(
        chained_gradient[1],
        (chained(std::array{0.3}, std::array{0.2 + h}) -
         chained(std::array{0.3}, std::array{0.2 - h})) /
            (2 * h),
        1e-6),
    "d loss / d bias, carried from the first graph into the second");

}  // namespace

auto main() -> int {
  return 0;
}
