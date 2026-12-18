# The design, in detail

How uzu-next differentiates a fit, and why it is put together the way it is.
The [README](../README.md) is the short version.

## One problem, two scalars

A problem is a class template over the things that may be learned. Online
they are `std::array<double, N>`. Offline they are *slotted parameters*,
`keyed<K, P>`, made by `uzu::slot<K>(param)`: the parameter plus the slot its
derivative goes to, in its type. The tuner keeps references to them and writes
its updates through them. The slot has to be in the type because an edge's
`error` sees only the types it was compiled with, never the tuner. The edges
read them through `uzu::value`:

| `x` | `uzu::value(x)` |
| --- | --- |
| `std::array<double, N>` | `x` itself, by reference |
| `keyed<Offset, P>` | `P`'s value seeded as duals over `[Offset, Offset + N)` |
| an unkeyed parameter | its value, a constant |

So an online `error` sees `double`s where an offline one sees duals. Nothing
in the problem says which mode it is in, and nothing costs extra online.

## Nested duals

The duals are uzu's sparse `dual::number<T, D...>`: a value and one
derivative per compile-time index. They were changed so they can nest.

- Derivatives start at zero, so a constant is `number{v}`.
- There is no implicit conversion to the value. `dual::scalar(x)` reads the
  innermost value at any depth.
- An operator on two operands of different **depth** treats the shallower one
  as a constant at the outer level. It lifts it into the deeper one's value
  type, *widening* that type if the shallower one carries indices it lacks:

  ```
  number<number<double, 100>, 0>  *  number<double, 101>
      -> number<number<double, 100, 101>, 0>
  ```

  At the same depth the result carries the union of the indices, as in uzu.
- `common_t<A, B>` and `lift<To>(x)` ([lift.hpp](../include/uzu/dual/lift.hpp))
  are those two rules. `lift` never drops an index: lifting into a type that
  lacks one is a `static_assert`, and that is how a parameter the tuner does
  not know is caught.

A fit sees, at most:

```
number< number<double, θ...>,  n... >
        └ inner: parameters    └ outer: node indices of this graph
```

## The fit, over an `Inner`

uzu's descent:
1. seed every node over its block;
2. sum the robustified residuals;
3. read each node's gradient back out;
4. bound it with the kernel against the node's sigma;
5. hand it to the algorithm;
6. apply the step through `plus`.

uzu-next runs the same descent with the nodes seeded from an `Inner` scalar:

| | `Inner` | what reaches the algorithm |
| --- | --- | --- |
| `graph.fit`, no parameters | `double` | `double`: uzu's cost |
| `graph.fit`, with parameters | dual over the parameters the edges read, with zero tangents | `double`: dropped past the gradient |
| `run.fit` | the tuner's `tangent_type`, with each index's tangent | the tangent dual, all the way through `plus` |

A plain fit over parameters has to evaluate its edges with *some* inner level
to mix with, because the parameters arrive as duals. The graph works out
which one by probing: it instantiates each edge's cost on nodes seeded from
an inner level with no index, `number<double>`, and reads off what the inner
level grew into. That is the union of the parameters the edges actually read.
When that union is empty, `Inner` is `double`.

### The tangent recursion

Write a pass as `x' = plus(x, step(κ(∂E/∂x(x, θ))))`, where `κ` is the
kernel. Seeding `x` as `number<J, n>` with value `J{x, dx/dθ}` makes
`∂E/∂x` come out as a `J` whose inner derivatives are

```
d/dθ ∂E/∂x = ∂²E/∂x∂θ + ∂²E/∂x² · dx/dθ
```

That is the total derivative the chain rule needs, with nothing written for
it. `κ`, the algorithm's state, the step and `plus` are ordinary arithmetic
on `J`, so `x'` comes out with `dx'/dθ`. The run stores it as the index's
tangent for the next pass and the next step. This is forward-mode
(real-time recurrent) differentiation: memory is constant in the length of
the replay, and the cost is linear in the number of parameter dimensions.

The algorithm's state is a function of the parameters too. A momentum
velocity is `beta·v + g`, and `g` depends on θ. So a tracking run builds its
own instance of the algorithm over `J`, and the graph's plain instance
(over `double`) is left alone.

An algorithm can only be tracked if its step depends smoothly on the
gradient. `rprop` doesn't: it reads the sign of `g`, and its step sizes
change by fixed factors chosen by sign history. Signs are piecewise constant,
so `d step / dθ = 0`, every tangent passes through the fit unchanged, and the
loss gradient is exactly zero. An algorithm declares this with
`static constexpr bool differentiable = false;`, and a run refuses to track
a graph using it. Algorithms that don't declare it count as differentiable.
The tuner's own algorithm is exempt: it steps the parameters from a gradient
that is already computed, and isn't differentiated itself.

### Input nodes and several graphs

`input<K>(node)` puts a node in a graph's key space without giving it an
index. The graph reads it and never moves it. A plain fit reads its estimate
as a constant. A run first looks it up in every graph it tracks, comparing
by address, and reads it with that graph's tangent, so derivatives flow
through a cascade of graphs. `at(node)` in a loss uses the same lookup, and a
node no tracked graph moves reads as a constant.

## Ranges

`range<Begin, End>` is the stretch of indices a graph's nodes take up.

Nodes and parameters sit on different levels of the nested dual, so they
cannot collide, and a graph's range does not change its fit (`graph_test`
holds that). Ranges matter between graphs tracked together: each keeps its
own outer level today, but disjoint ranges are what a joint fit of several
graphs would need, and they make an index read as what it is.

Parameters are placed by their own `slot<K>`. The tuner's `tangent_type` is
the union of the slots it is given, and two parameters whose slots overlap
are a `static_assert`, as are overlapping graph ranges in one run.

## Block seeding

uzu seeded each coordinate of a node with its own index, so coordinates had
different types and lived in a heterogeneous `dual::array`, read with
`std::get<1>(p)`. uzu-next seeds a node as a **block**: every coordinate
carries all of the node's indices (coordinate `c` has derivative 1 along
`offset + c` and 0 along the rest). The coordinates share one type and sit in
a `std::array`, so `p[1]`, `b - a` and `std::array{...}` work as they read.

The price is the zeros. A 2-D node's coordinates carry two derivatives where
uzu's carried one, so on the lane problem the residuals carry 12 derivatives
per pass where uzu's carried 6. The compiler can't drop them: `0 * x` is not
`0` in IEEE arithmetic (`x` might be infinite or NaN), so the known zeros cost
full price.

What pays for them is the kernel, below. Before it was applied by the chain
rule, block seeding measured 1.4× uzu on GCC; with it, the online lane step is
1.15× uzu on GCC and 0.8× on Clang. If the rest matters on a target, the
alternative is a per-coordinate-typed array read with `get<I>`, at the cost of
the `p[1]` spelling.

## The kernel and tuning

The radial kernel is uzu's, generic over what flows through it. A learned
sigma is differentiated through it like anything else.

It is applied by the chain rule. The kernel is a scalar function of the
residual's value as far as the residual's own derivatives are concerned.
That holds whenever the sigma sits at a shallower level, which is every case
the fit meets: a plain sigma, or a learned one a level further in. So the
value and the slope are worked out once, on the value (the squarings build
`b^N` and `b^(N-1)` together), and each derivative is then one
multiplication, `slope * d`. Done naively, each of the four squarings costs
every derivative a product rule. This is the same function, differentiated
exactly, and it is what makes block seeding affordable (above).

Its use on the gradient has a consequence uzu never had to face.
`signed_radial(g, σ)` is exactly ±1 once `|g| > sqrt(2N)·σ`. A fit run there
is sign descent: piecewise constant in the parameters, with a zero
derivative almost everywhere. That is the correct derivative of what the fit
does, and it is useless for tuning. Node sigmas that keep the gradient in the
kernel's graded range give a fit whose output responds smoothly to the
parameters. Converging tightly favours the opposite: uzu's convergence tests
use small node sigmas. A problem that is both tuned and converged tightly has
to choose, or tune with the sigma it will run with and accept what that
gives.

## What it is not

It is still first-order descent with a bounded step, not Gauss-Newton: there
is no linear solve and no information matrix. The tuner adds no second-order
step of its own either. It is gradient descent, or momentum, on the
parameters, normalised by the same kernel.
