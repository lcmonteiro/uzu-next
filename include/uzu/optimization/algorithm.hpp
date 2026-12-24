/// ===============================================================================================
/// @file
///
/// @brief What an algorithm is, and every algorithm there is.
///
/// The graph works out what the derivatives are and normalises each one against the sigma of the
/// dimension it belongs to; what to do with the result is a separate question, and this is where
/// the answers live. Splitting them out is what lets the update rule be stated at the point the
/// graph is built, next to the nodes and edges it applies to, instead of being fixed in the fit.
///
/// The kernel is deliberately *not* here. It reads a node's sigma, which is the graph's data, and
/// it is what makes a gradient comparable across dimensions of different scales - a property of
/// the problem, not of the method used to descend it. An algorithm sees only what comes out of it.
///
/// That is why the algorithm headers include nothing from `graph/` or `kernel.hpp` - and why they
/// sit beside the graph rather than inside it - and why the graph names no algorithm, only the
/// template parameter it was handed. The two share only `uzu/helpers/keywords.hpp` and the dual
/// numbers, which are neither one's -- and that is why those sit above both rather than inside
/// either.
///
/// ## An algorithm builds a template instance
///
/// What the caller writes is not the thing that runs. An algorithm keeping one value per dual
/// index wants `std::array<T, Width>` for it, and `Width` and the scalar `T` are the graph's to
/// know - but the algorithm is written down before the graph it is handed to exists. So an
/// algorithm is a builder: it carries the hyper-parameters, names the instance a given width and
/// scalar call for, and builds one on request.
///
/// ```cpp
/// template <std::size_t Width, class T>
/// using instance = ...;                                // on the builder
///
/// template <std::size_t Width, class T>
/// constexpr auto build() const -> instance<Width, T>;  // on the builder
///
/// template <std::size_t Index>
/// T step(const T &slope);                              // on the instance
/// ```
///
/// `T` is what the graph's nodes hold: `double`, or a dual number for a graph that differentiates
/// its own fit. State kept in it starts from `dual::filled<...>(0)`, which is a constant either
/// way.
///
/// The split is invisible at the call site - `momentum{lr = 0.01, beta = 0.9}` is still what gets
/// written - and it buys four things over sizing the state at run time: the storage is an array
/// rather than a heap allocation, the index can be checked against the width at compile time
/// instead of being an unchecked subscript, no second call is needed to size the state, and a
/// builder holds no state, so one can be handed to two graphs without them treading on each
/// other.
///
/// A stateless algorithm is its own instance and builds a copy of itself.
///
/// The graph checks all of this with `uzu::algorithm_for`, in `graph/contracts.hpp`, so a type
/// that falls short is named at the graph rather than failing inside it.
///
/// The graph calls `step` once per index per pass, in index order, and holds the instance by
/// value. `step` is non-const so that an instance may keep state between calls.
/// ===============================================================================================
#ifndef UZU_OPTIMIZATION_ALGORITHM_HPP
#define UZU_OPTIMIZATION_ALGORITHM_HPP

#include "uzu/optimization/algorithm/gradient.hpp"
#include "uzu/optimization/algorithm/momentum.hpp"
#include "uzu/optimization/algorithm/rprop.hpp"

#endif  // UZU_OPTIMIZATION_ALGORITHM_HPP
