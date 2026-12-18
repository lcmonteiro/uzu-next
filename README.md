# uzu-next

**One factor-graph problem, fitted online and tuned offline.**

uzu-next is a header-only C++20 library for small, embedded optimisation
problems. You write a problem once: nodes, edges, and the values it depends on.
Online, those values are plain numbers and the fit is as lean as
[uzu](https://github.com/lcmonteiro/uzu)'s. Offline, the same values become
learnable parameters, and the library gives you the **exact derivative of a
loss with respect to them, through the online fit as it actually runs**: the
same passes, the same algorithm, the same kernel, over a whole recording.

```cpp
// online: plain values, nothing extra
auto p = problem{lane_sigma, width_bias};   // std::array<double, 1> each
auto g = p.graph();
on_step: p.measure(m); g.fit(iterations = 5); publish(p.p1.estimation());

// offline: the same problem, the values learnable, replayed against ground truth
auto lane_sigma = uzu::slot<0>(deviation(init = {0.5}));   // learnable, slot 0
auto width_bias = uzu::slot<1>(scale(init = {0.0}));       // learnable, slot 1
auto tuner = uzu::tuner{gradient{lr = 1e-2}, lane_sigma, width_bias};
per recording:
  auto p = problem{lane_sigma, width_bias};
  auto run = tuner.track(p.graph());
  per step: p.measure(m); run.fit(iterations = 5);
            run.loss([&](auto at) { auto d = at(p.p1)[1] - gt[1]; return d * d; });
  tuner.update();                                   // steps lane_sigma and width_bias
```

No dependencies, no heap, no tape. Everything is `constexpr`, so the compiler
can run a whole tuning: [tuner_test.cpp](tests/tuner_test.cpp) checks the
gradient against finite differences in `static_assert`s.

---

## The problem, written once

Everything below is [examples/lane_tuning.cpp](examples/lane_tuning.cpp).

```cpp
#include "uzu.h"
using namespace uzu;

struct deviation : uzu::parameter<deviation, std::array<double, 1>, 1> {   // learnable, kept > 0
  using base::base;
  template <class X, class D>
  constexpr auto plus(const X &x, const D &d) const { return std::array{max(x[0] + d[0], 1e-3)}; }
};

struct scale : uzu::parameter<scale, std::array<double, 1>, 1> {           // learnable, free
  using base::base;
  template <class X, class D>
  constexpr auto plus(const X &x, const D &d) const { return std::array{x[0] + d[0]}; }
};

struct pose : uzu::node<pose, std::array<double, 2>, 2> {
  using base::base;
  template <class X, class D>
  constexpr auto plus(const X &x, const D &d) const { return std::array{x[0] + d[0], x[1] + d[1]}; }
};

template <class Sigma, class Bias>                  // sigma from a value or a parameter
struct lane : uzu::edge<lane<Sigma, Bias>, std::array<double, 1>, 1, Sigma> {
  using base = uzu::edge<lane, std::array<double, 1>, 1, Sigma>;
  constexpr lane(const Sigma &s, const Bias &b) : base(sigma = s), bias{b} {}

  template <class P>
  constexpr auto error(const P &p) const {
    constexpr double assumed_width = 3.0;
    return std::array{p[1] - (this->measurement()[0] + 0.5 * (assumed_width + value(bias)[0]))};
  }
  const Bias &bias;
};

struct odometry : uzu::edge<odometry, std::array<double, 2>, 2> {
  using base::base;
  template <class A, class B>
  constexpr auto error(const A &a, const B &b) const { return (b - a) - measurement(); }
};

template <class S, class B>
struct problem {
  problem(const S &s, const B &b) : lane_sigma{s}, width_bias{b} {}
  problem(const problem &) = delete;

  const S &lane_sigma;   // declared first: the edges below are built from them
  const B &width_bias;

  pose p0{init = {0.0, 0.0}, sigma = {1.0}};
  pose p1{init = {0.0, 0.0}, sigma = {1.0}};
  lane<S, B> left0{lane_sigma, width_bias};
  lane<S, B> left1{lane_sigma, width_bias};
  odometry step{sigma = {0.2}};

  auto graph() {
    return uzu::graph{momentum{lr = 0.1, beta = 0.5},
                      nodes{key<0>(p0), key<1>(p1)},
                      edges{link<0>(left0), link<1>(left1), link<0, 1>(step)}};
  }

  void measure(const msg &m) {
    left0.measurement({m.lane[0]});
    left1.measurement({m.lane[1]});
    step.measurement(m.odometry);
  }
};
```

What you write:

| | |
| --- | --- |
| `node::plus(x, delta)` | How a step is applied: addition, a wrap, a retraction. A template, because it runs on duals when tracking. |
| `edge::error(nodes...)` | The residuals. Nodes arrive as `std::array`s of duals, so `p[1]`, `b - a` read as written. |
| `parameter::plus(x, delta)` | The same for a parameter. Where a bound goes: `max(x + d, 1e-3)` keeps a sigma positive. |
| `uzu::value(x)` | Reads a `std::array` or a parameter. Online it is the array itself; offline it is duals seeded at the parameter's slot. |
| `sigma = s` | An edge's sigmas are values (`sigma = {0.2}`, `sigma = some_array`) or a parameter (`sigma = lane_sigma`), chosen by the edge's 4th template argument. |

Running the example: after 20 epochs over three recordings, the loss on an
unseen recording drops from 0.85 untuned to 0.003 tuned.

---

## How the offline gradient works

Forward-mode differentiation of the fit itself.

Every node coordinate carries a **tangent**: its derivative with respect to
every parameter. That is the inner level of a nested dual,
`number<number<double, θ...>, n...>`, where the outer level is the graph's
node indices and the inner level is the parameters.

A pass seeds the nodes from their value *and* tangent. The robustified
error's derivative with respect to each node then comes out with its own
total derivative with respect to the parameters, `∂²E/∂x∂θ + ∂²E/∂x² · tangent`,
with no extra code. The kernel that bounds that gradient, the algorithm's
state (a momentum velocity is a dual too) and `plus` all carry it on. What
comes out is the next estimate and its tangent.

The tangent is carried forward across passes and across steps. Nothing is
recorded, so memory is one dual per index however long the recording.
`run.loss` reads nodes through `at(node)` as duals over the parameters, and
adds the loss's derivatives to the tuner. `tuner.update()` bounds them with
the kernel against each parameter's sigma, steps through the algorithm and
the parameter's `plus`, and starts over.

The tests check, at compile time, that the result is the gradient of the
online replay:
- tracking leaves the estimates **bit-identical** to the online fit;
- the gradient matches a central finite difference of the whole replay to
  1e-6, through 20 momentum passes, for a single graph and for two chained
  ones.

---

## Parameters and slots

```cpp
auto lane_sigma = uzu::slot<0>(deviation(init = {0.5}, sigma = {0.1}));
auto width_bias = uzu::slot<1>(scale(init = {0.0}, sigma = {0.1}));
auto tuner = uzu::tuner{gradient{lr = 1e-2}, lane_sigma, width_bias};
auto p = problem{lane_sigma, width_bias};
```

`slot<K>(param)` makes a parameter learnable. It returns `keyed<K, P>`: the
parameter itself (it owns its value) plus the slot its derivative goes to.
`K` is the first slot, so a 2-D parameter at `slot<4>` takes slots 4 and 5.
The tuner keeps references, and `tuner.update()` writes into your variables,
so `lane_sigma.value()` is always the current value.

The slot has to be in the parameter's type, because that is how it reaches
the edge. An edge's `error` is compiled from the types the problem was built
with and never sees the tuner, so `value(bias)` can only return a derivative
if `bias`'s type says where it goes. A plain `deviation` reads as a constant:
`problem{deviation(...), ...}` is a valid fit with fixed parameters, and there
is nothing to tune in it.

These are compile errors:
- two parameters of one tuner whose slots overlap;
- a problem reading a slotted parameter that the tuner wasn't given;
- an unslotted parameter handed to the tuner.

Nodes and parameters sit on different levels of the nested dual, so a
parameter's slots never compete with a graph's node indices: both can start
at 0.

## Ranges

A graph's nodes take indices `[0, width)` by default. A `range` moves them:

```cpp
auto g1 = uzu::graph{range<0, 10>{},  momentum{...}, nodes{...}, edges{...}};
auto g2 = uzu::graph{range<10, 20>{}, momentum{...}, nodes{...}, edges{...}};
```

Ranges are optional. They keep apart graphs tracked by one run, and make an
index read as what it is. Overlapping ranges in one run, and a graph whose
nodes don't fit its range, are compile errors.

## Algorithms

The graph and the tuner each take an algorithm, which turns a bounded
gradient into a step:

| Algorithm | Rule | Tune through it? |
| --- | --- | --- |
| `gradient{lr}` | `-lr * g` | yes |
| `momentum{lr, beta}` | heavy ball: `v = beta * v + g`, step `-lr * v` | yes |
| `rprop{lr}` | a step size per index, grown ×1.2 while the sign of `g` holds and halved when it flips; `lr` is the starting step | **no** |

`rprop` converges fastest online. On one point pulled by one measurement it
takes 19 passes to an error of 0.02, where `momentum` takes 141 and
`gradient` 1638. It reaches 1e-12 in 64 passes, which `momentum` doesn't
reach in 2000.

It can't be tuned *through*, though. Its step depends on the gradient only
through its sign, so the step's derivative with respect to any parameter is
exactly zero, and a tracked fit would report a zero gradient forever. So
tracking a graph that uses `rprop` is a compile error that says why. It
still works for an untracked graph, and as the **tuner's** algorithm, where
it steps the parameters themselves:
`uzu::tuner{rprop{lr = 0.05}, lane_sigma, width_bias}`.

## Several graphs, chained

A run can track several graphs. They are fitted in the order given, and a
later one can read an earlier one's node through `input<K>(node)`. The input
node takes no index there and is never moved, but its tangent crosses over:

```cpp
auto first()  { return uzu::graph{range<0, 10>{},  algo, nodes{key<0>(a)}, edges{link<0>(lane)}}; }
auto second() { return uzu::graph{range<10, 20>{}, algo, nodes{key<0>(c), input<1>(a)}, edges{link<1, 0>(follow)}}; }

auto run = tuner.track(p.first(), p.second());   // a loss on c differentiates through a
```

---

## What it costs

One step of the lane problem (measure, then 5 passes, 2 poses, 3 edges), at
`-O3`, measured on this machine with both libraries in the same harness:

| | GCC 13 | Clang 18 |
| --- | ---: | ---: |
| uzu, online | 117 ns | 213 ns |
| uzu-next, online | 136 ns | 166 ns |

The tracked run costs about 3.5× the online one at two parameters
([benchmarks/cost_bench.cpp](benchmarks/cost_bench.cpp)). It grows with the
number of parameters, since each derivative carries one inner value per
parameter dimension.

uzu-next carries more derivatives than uzu: so that an edge can write `p[1]` on
a plain `std::array`, every coordinate of a node carries the node's whole
block of them ([block seeding](docs/design.md#block-seeding)). The kernel
makes up for it: it is applied by the chain rule, one multiplication per
derivative where uzu's squarings cost a dozen. That puts the online path
ahead of uzu on Clang and 1.15× behind on GCC.

---

## Things to know

- **A saturated kernel gives no tuning signal.** The node gradient is bounded
  by `sign(g)·radial(g, σ)` (uzu's kernel), which is exactly ±1 once
  `|g| > 5.66σ`. A fit run entirely there is sign descent: its output does
  not move when a parameter moves a little, so the exact derivative is zero.
  Give nodes sigmas that keep the fit in the kernel's graded range when you
  mean to tune through it. The example uses `sigma = {1.0}`.
- **The tuner optimises your pipeline, not the physics.** With 5 passes per
  step the fit lags, and the bias that minimises the online loss is not the
  one the data was made with. [learning_test.cpp](tests/learning_test.cpp)
  shows both sides: it finds 0.341 rather than 0.4 on the 5-pass budget, and
  that value beats the true bias on the online loss (0.026 vs 0.059). Given
  30 passes, it recovers 0.398.
- **Every parameter a tracked graph reads must be handed to the tuner.** A
  parameter it doesn't know is a compile error naming the cause.
- **`sigma` is a keyword.** Name your parameter types something else.
- **The problem holds references.** Declare them before the members built
  from them, as above.

---

## Build & test

```bash
cmake -S . -B build && cmake --build build -j && ctest --test-dir build --output-on-failure
```

```cmake
add_subdirectory(uzu-next)
target_link_libraries(my_app PRIVATE uzu::uzu)
```

| Test | What it holds |
| --- | --- |
| [dual_test.cpp](tests/dual_test.cpp) | Nested duals: exact cross second derivatives, mixed depths widening the inner level, `+=` of a shallower operand, `min`/`max`/`abs`, block seeding. |
| [graph_test.cpp](tests/graph_test.cpp) | Online fit: converges, gradient vs finite differences, plain descent never rises, ranges change indices only, disabled node/edge, keywords; rprop's first step is `lr` whatever the distance, and it reaches 1e-12 where momentum doesn't. |
| [tuner_test.cpp](tests/tuner_test.cpp) | Slots and the tangent they make; tracked fit bit-identical to online; gradient vs finite differences for one graph and for two chained; `update` through `plus`. |
| [learning_test.cpp](tests/learning_test.cpp) | End to end at run time: a bias recovered, and a pipeline-optimal value beating the true one on the online budget. |

All but the last are `static_assert`s: the suite passing *is* it compiling.
That takes about 3 s with `-j` on either compiler.
`uzu_constexpr_budget()` in [CMakeLists.txt](CMakeLists.txt) raises the
compiler's constant-evaluation budget for those.

## Layout

| Path | |
| --- | --- |
| [include/uzu/dual/](include/uzu/dual/) | Sparse dual numbers, vendored from uzu and made nestable. |
| [include/uzu/core/](include/uzu/core/) | Keywords, ranges and the keyed layout, entries, the tuple. |
| [include/uzu/model/](include/uzu/model/) | `node`, `edge`, `parameter`, `slot<K>(...)`, `uzu::value`. |
| [include/uzu/solve/](include/uzu/solve/) | The graph, the kernel, `gradient`, `momentum` and `rprop`. |
| [include/uzu/tune/](include/uzu/tune/) | The tuner and its run. |
| [docs/design.md](docs/design.md) | The mechanism and its trade-offs. |

## Changes from uzu

- `plus(x, delta)` takes the estimate as an argument, since it runs on duals
  when tracking.
- Nodes arrive in `error` as `std::array`s, so `p[1]` works.
- Derivatives start at zero rather than one.
- `rprop` can't be tracked by a tuner; see [Algorithms](#algorithms).
- Dropped for now: the Bézier types and the compile-time benchmarks.

## Acknowledgements

- **[uzu](https://github.com/lcmonteiro/uzu)**: the graph, the kernel, the
  keywords and the layout this is built from.
- **[library-dual](https://github.com/lcmonteiro/library-dual)**: the sparse
  dual numbers, by way of uzu.
