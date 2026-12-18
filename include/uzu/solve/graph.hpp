/// ===============================================================================================
/// @file
///
/// @brief The graph: keyed nodes, the edges over them, and the fit that moves the nodes.
///
/// The fit is uzu's - seed every node as duals over its block, sum the robustified residuals,
/// read each node's gradient back out, bound it with the kernel, and hand it to the algorithm -
/// with one generalisation: the scalar the nodes are seeded *from* is a type parameter, `Inner`.
///
///   - `double` when no parameter is involved: the online fit, exactly uzu's cost.
///   - a dual over the parameters a tuner is tracking: each node coordinate is seeded with its
///     value *and* its tangent (its derivative with respect to the parameters), so every
///     gradient comes out carrying its own derivative with respect to the parameters, the
///     algorithm's state and the step carry it on, and `plus` hands back the next estimate's
///     tangent. That is forward-mode differentiation of the fit itself.
///
/// The graph holds its own state (algorithm and all) for `fit`, and lends `descend` to a tuner's
/// run, which keeps a tracking state of its own.
///
///     error()     -> total_error() -> edge_cost() for each edge
///     gradient()  -> dual::derivatives(total_error())
///     fit()       -> descend() -> total_error(), then update_node() for each node
/// ===============================================================================================
#ifndef UZU_SOLVE_GRAPH_HPP
#define UZU_SOLVE_GRAPH_HPP

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "uzu/core/entries.hpp"
#include "uzu/core/keywords.hpp"
#include "uzu/core/layout.hpp"
#include "uzu/core/tuple.hpp"
#include "uzu/dual/array.hpp"
#include "uzu/dual/lift.hpp"
#include "uzu/dual/number.hpp"
#include "uzu/dual/operations.hpp"
#include "uzu/dual/seed.hpp"
#include "uzu/solve/kernel.hpp"

namespace uzu {
namespace impl {

/// @brief What a fit carries from one pass to the next: the algorithm's state, and - when it is
/// tracking - each index's value and tangent, as one dual per index.
template <class T, std::size_t Width, class Algorithm>
struct graph_state {
  static constexpr bool tracking = !std::is_arithmetic_v<T>;

  typename Algorithm::template instance<Width, T> algorithm;
  std::array<T, Width> point{};
};

/// @brief Where a fit that is not tracking reads an input node: its estimate, as a constant.
struct constant_inputs {
  template <class Inner, class Node>
  constexpr auto read(const Node& node) const {
    std::array<Inner, Node::dimension> out{};
    for (std::size_t c = 0; c < Node::dimension; ++c) {
      out[c] = dual::lift<Inner>(node.estimation()[c]);
    }
    return out;
  }
};

/// @brief The innermost-but-one level of a cost: what the nodes were seeded from.
template <class T>
struct inner_of {
  using type = double;
};

template <class T, std::size_t... D>
struct inner_of<dual::number<T, D...>> {
  using type = T;
};

/// @brief Whether every key an edge links is declared in @p Layout.
template <class Layout, std::size_t N>
constexpr auto resolves(const std::array<std::size_t, N>& keys) -> bool {
  for (auto k : keys) {
    if (!Layout::contains(k)) {
      return false;
    }
  }
  return true;
}

/// @brief `double` for an inner level with no index at all: nothing to differentiate.
template <class T>
using plain_t = std::conditional_t<std::is_same_v<T, dual::number<double>>, double, T>;

}  // namespace impl

template <class Range, class Algorithm, class Nodes, class Edges>
class graph;

/// @brief A factor graph over keyed nodes and the edges between them, fitted by @p Algorithm.
///
/// @tparam Range The stretch of dual indices the nodes take up; see `uzu::range`.
/// @tparam Algorithm Builds what turns a bounded gradient into a step.
/// @tparam Ns The node entries, whose order fixes the index layout.
/// @tparam Es The edges and the keys each links, in any order.
template <class Range, class Algorithm, class... Ns, class... Es>
class graph<Range, Algorithm, nodes<Ns...>, edges<Es...>> {
  using layout = meta::keyed_layout<Ns...>;

  static_assert(layout::distinct_keys, "two nodes are declared under the same key");
  static_assert((impl::resolves<layout>(Es::keys) && ...), "an edge links a key no node declares");

 public:
  /// @brief How many dual indices the moving nodes take up.
  static constexpr std::size_t width = layout::width;

  /// @brief Where they start, and where the graph's range ends.
  static constexpr std::size_t begin = Range::begin;
  static constexpr std::size_t end = Range::template end_for<width>;

  static_assert(Range::template fits<width>, "the graph's nodes need more indices than its range");

  template <class T>
  using state_type = impl::graph_state<T, width, Algorithm>;

  /// @brief What the graph was given to step with: the builder, not the instance.
  using algorithm_builder = Algorithm;

  constexpr graph(Range, const Algorithm& algorithm, nodes<Ns...> ns, edges<Es...> es)
      : builder_{algorithm}, nodes_{ns.entries}, edges_{es.entries}, state_{make_state<double>()} {
  }

  constexpr graph(const Algorithm& algorithm, nodes<Ns...> ns, edges<Es...> es)
      : graph(Range{}, algorithm, ns, es) {
  }

  /// @brief Runs the fit, in place: `fit(iterations = 5)`. The algorithm's state carries over
  /// from one call to the next, as it would between the steps of an online filter.
  template <class... Args>
  constexpr auto fit(const Args&... args) -> void {
    const auto passes = impl::find_one<impl::iterations_tag>(10, args...);
    for (auto i = decltype(passes){0}; i < passes; ++i) {
      descend<plain_inner_t<>>(state_, impl::constant_inputs{});
    }
  }

  /// @brief The total robustified error of the current estimates.
  constexpr auto error() const -> double {
    return dual::scalar(total_error<plain_inner_t<>>(state_, impl::constant_inputs{}));
  }

  /// @brief The derivative of that error with respect to every index, in declaration order.
  constexpr auto gradient() const -> std::array<double, width> {
    const auto slope = dual::derivatives<begin, width>(
        total_error<plain_inner_t<>>(state_, impl::constant_inputs{}));
    std::array<double, width> out{};
    for (std::size_t i = 0; i < width; ++i) {
      out[i] = dual::scalar(slope[i]);
    }
    return out;
  }

  // ---------------------------------------------------------------------------------------------
  // What a tuner's run drives: a state of its own, and one pass at a time.
  // ---------------------------------------------------------------------------------------------

  /// @brief A fresh state over scalar @p T, the algorithm at rest.
  template <class T>
  constexpr auto make_state() const -> state_type<T> {
    return state_type<T>{builder_.template build<width, T>(), {}};
  }

  /// @brief One pass: every enabled node steps once along the same gradient.
  ///
  /// @tparam Inner What the nodes are seeded from: `double`, or the tracked tangent dual.
  /// @param state The algorithm's state and, when tracking, each index's tangent.
  /// @param inputs Where an input node is read from.
  template <class Inner, class State, class Inputs>
  constexpr auto descend(State& state, const Inputs& inputs) -> void {
    const auto total = total_error<Inner>(state, inputs);
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      (update_node<I>(total, state), ...);
    }(std::index_sequence_for<Ns...>{});
  }

  /// @brief If @p node is one this graph moves, writes its estimate and tangent to @p out.
  template <class Node, class State, class T>
  constexpr auto read(
      const Node& node, const State& state, std::array<T, Node::dimension>& out) const -> bool {
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return (read_one<I>(node, state, out) || ...);
    }(std::index_sequence_for<Ns...>{});
  }

 private:
  // ---------------------------------------------------------------------------------------------
  // The error.
  // ---------------------------------------------------------------------------------------------

  template <std::size_t I>
  using node_entry_t =
      std::remove_cvref_t<decltype(uzu::get<I>(std::declval<uzu::tuple<Ns...>&>()))>;

  template <std::size_t I>
  using edge_entry_t =
      std::remove_cvref_t<decltype(uzu::get<I>(std::declval<uzu::tuple<Es...>&>()))>;

  /// @brief The sum of every enabled edge's cost, carrying every index of the graph.
  template <class Inner, class State, class Inputs>
  constexpr auto total_error(const State& state, const Inputs& inputs) const {
    auto total = dual::zero<Inner, begin, width>();
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      ((uzu::get<I>(edges_).target->enabled() ? void(total += edge_cost<I, Inner>(state, inputs))
                                              : void()),
       ...);
    }(std::index_sequence_for<Es...>{});
    return total;
  }

  /// @brief One edge's cost: its residuals, each through the kernel against its sigma, summed.
  template <std::size_t I, class Inner, class State, class Inputs>
  constexpr auto edge_cost(const State& state, const Inputs& inputs) const {
    using entry = edge_entry_t<I>;
    const auto& edge = *uzu::get<I>(edges_).target;

    const auto residuals = [&]<std::size_t... J>(std::index_sequence<J...>) {
      return edge.error(coordinates<entry::keys[J], Inner>(state, inputs)...);
    }(std::make_index_sequence<entry::arity>{});

    using residual_type = std::remove_cvref_t<decltype(residuals)>;
    static_assert(
        std::tuple_size_v<residual_type> == entry::target_type::dimension,
        "an edge's error returns a different number of residuals than it declares");
    static_assert(entry::target_type::dimension > 0, "an edge must have at least one residual");

    const auto sigmas = edge.sigma();
    return [&]<std::size_t... R>(std::index_sequence<R...>) {
      return (kernel::radial(residuals[R], sigmas[R]) + ...);
    }(std::make_index_sequence<entry::target_type::dimension>{});
  }

  /// @brief What an edge is handed for the node under @p Key: seeded duals over its block, or,
  /// for an input node, its values as constants.
  template <std::size_t Key, class Inner, class State, class Inputs>
  constexpr auto coordinates(const State& state, const Inputs& inputs) const {
    constexpr std::size_t index = layout::index_of(Key);
    using entry = node_entry_t<index>;
    const auto& node = *uzu::get<index>(nodes_).target;

    if constexpr (entry::is_input) {
      return inputs.template read<Inner>(node);
    } else {
      constexpr std::size_t offset = layout::offset_of(Key);
      return dual::seed<begin + offset>(start<Inner, offset>(node, state));
    }
  }

  /// @brief A moving node's coordinates before seeding: its estimate, and, when tracking, the
  /// tangent the state holds for it.
  template <class Inner, std::size_t Offset, class Node, class State>
  static constexpr auto start(const Node& node, const State& state) {
    std::array<Inner, Node::dimension> out{};
    for (std::size_t c = 0; c < Node::dimension; ++c) {
      if constexpr (
          State::tracking && std::is_same_v<Inner, typename decltype(state.point)::value_type>) {
        out[c] = state.point[Offset + c];
        out[c].value(node.estimation()[c]);
      } else {
        out[c] = dual::lift<Inner>(node.estimation()[c]);
      }
    }
    return out;
  }

  // ---------------------------------------------------------------------------------------------
  // The inner type a plain fit needs.
  // ---------------------------------------------------------------------------------------------

  /// @brief The inner level an edge's cost ends up with when the nodes are seeded from an inner
  /// level with no index: whatever parameters the edge reads, or nothing.
  template <class G, std::size_t I>
  using probed_inner_t = typename impl::inner_of<std::remove_cvref_t<
      decltype(std::declval<const G&>().template edge_cost<I, dual::number<double>>(
          std::declval<const state_type<double>&>(), impl::constant_inputs{}))>>::type;

  template <class Joined, class... Rest>
  struct join {
    using type = Joined;
  };

  template <class Joined, class Next, class... Rest>
  struct join<Joined, Next, Rest...> {
    using type = typename join<dual::common_t<Joined, Next>, Rest...>::type;
  };

  template <class G>
  static auto probe() {
    return []<std::size_t... I>(std::index_sequence<I...>) {
      return std::type_identity<
          typename join<dual::number<double>, probed_inner_t<G, I>...>::type>{};
    }(std::index_sequence_for<Es...>{});
  }

  /// @brief `double` online; a dual over every parameter any edge reads otherwise. A plain fit
  /// then runs with parameters as constants, and only drops to `double` past the gradient.
  /// A template only so it is worked out once the graph is complete.
  template <class G = graph>
  using plain_inner_t = impl::plain_t<typename decltype(probe<G>())::type>;

  // ---------------------------------------------------------------------------------------------
  // The fit.
  // ---------------------------------------------------------------------------------------------

  /// @brief Steps node @p I along its slice of the total's derivatives, bounded by the kernel
  /// against its sigma. A disabled node, or an input, is left alone - and keeps its tangent.
  template <std::size_t I, class Total, class State>
  constexpr auto update_node(const Total& total, State& state) -> void {
    using entry = node_entry_t<I>;
    if constexpr (!entry::is_input) {
      auto& node = *uzu::get<I>(nodes_).target;
      if (!node.enabled()) {
        return;
      }

      using node_type = typename entry::target_type;
      constexpr std::size_t dim = node_type::dimension;
      constexpr std::size_t offset = layout::offset_of(entry::key);
      const auto slope = dual::derivatives<begin + offset, dim>(total);

      [&]<std::size_t... C>(std::index_sequence<C...>) {
        typename node_type::estimation_type next_estimate{};
        if constexpr (State::tracking) {
          using T = typename decltype(state.point)::value_type;
          const std::array<T, dim> delta{state.algorithm.template step<offset + C>(
              kernel::signed_radial(dual::lift<T>(slope[C]), node.sigma()[C]))...};
          const auto next = node.plus(start<T, offset>(node, state), delta);
          ((state.point[offset + C] = dual::lift<T>(next[C]),
            next_estimate[C] = dual::scalar(next[C])),
           ...);
        } else {
          const std::array<double, dim> delta{state.algorithm.template step<offset + C>(
              kernel::signed_radial(dual::scalar(slope[C]), node.sigma()[C]))...};
          const auto next = node.plus(node.estimation(), delta);
          ((next_estimate[C] = dual::scalar(next[C])), ...);
        }
        node.estimation(next_estimate);
      }(std::make_index_sequence<dim>{});
    }
  }

  template <std::size_t I, class Node, class State, class T>
  constexpr auto read_one(
      const Node& node, const State& state, std::array<T, Node::dimension>& out) const -> bool {
    using entry = node_entry_t<I>;
    if constexpr (!entry::is_input && std::is_same_v<typename entry::target_type, Node>) {
      const auto& mine = *uzu::get<I>(nodes_).target;
      if (&mine == &node) {
        out = start<T, layout::offset_of(entry::key)>(mine, state);
        return true;
      }
    }
    return false;
  }

  Algorithm builder_;
  uzu::tuple<Ns...> nodes_;
  uzu::tuple<Es...> edges_;
  state_type<double> state_;
};

template <class Algorithm, class... Ns, class... Es>
graph(Algorithm, nodes<Ns...>, edges<Es...>)
    -> graph<range<>, Algorithm, nodes<Ns...>, edges<Es...>>;

template <std::size_t B, std::size_t E, class Algorithm, class... Ns, class... Es>
graph(range<B, E>, Algorithm, nodes<Ns...>, edges<Es...>)
    -> graph<range<B, E>, Algorithm, nodes<Ns...>, edges<Es...>>;

}  // namespace uzu

#endif  // UZU_SOLVE_GRAPH_HPP
