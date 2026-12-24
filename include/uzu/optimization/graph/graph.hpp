/// ===============================================================================================
/// @file
///
/// @brief The graph: keyed nodes, the edges over them, and the fit that moves the nodes.
///
/// This header is the orchestration and little else. The pieces it puts together each live where
/// they can be read on their own:
///
///     meta::keyed_layout      which block of dual indices each node takes up
///     graph/entries.hpp       how a node or an edge enters the graph
///     graph/contracts.hpp     what the edges must satisfy
///     dual::zero/derivatives  a total that tracks every index, and reading it back out
///     kernel.hpp              robustifying an error, bounding a gradient
///     the Algorithm           turning a bounded gradient into a step
///
/// and what is left is the flow between them:
///
///     error()     -> total_error() -> edge_error() for each edge
///     gradient()  -> dual::derivatives(total_error())
///     fit()       -> descend() -> total_error(), then update_node() for each node
/// ===============================================================================================
#ifndef UZU_OPTIMIZATION_GRAPH_GRAPH_HPP
#define UZU_OPTIMIZATION_GRAPH_GRAPH_HPP

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include "uzu/foundation/dual/derivatives.hpp"
#include "uzu/foundation/dual/functional/apply.hpp"
#include "uzu/foundation/dual/functional/summation.hpp"
#include "uzu/foundation/dual/functional/zip.hpp"
#include "uzu/foundation/dual/operations/plus.hpp"
#include "uzu/foundation/meta/keyed_layout.hpp"
#include "uzu/helpers/keywords.hpp"
#include "uzu/optimization/graph/contracts.hpp"
#include "uzu/optimization/graph/edge.hpp"
#include "uzu/optimization/graph/entries.hpp"
#include "uzu/optimization/graph/node.hpp"
#include "uzu/optimization/kernel.hpp"

namespace uzu {

/// @brief A factor graph over keyed nodes and the edges between them, fitted
/// by the algorithm it is given.
template <class Algorithm, class Nodes, class Edges>
class graph;

/// @brief The graph proper.
///
/// Keys are what make the index layout possible. A node's identity is a
/// compile-time constant, so it gets exactly one block of dual indices no
/// matter how many edges name it, and each edge finds its nodes by looking
/// their keys up in the layout. Nothing has to be matched at run time.
///
/// @tparam Algorithm Builds what turns a gradient into a step.
/// @tparam Ns The node entries, whose order fixes the index layout.
/// @tparam Es The edges and the keys each links, in any order.
template <class Algorithm, class... Ns, class... Es>
class graph<Algorithm, nodes<Ns...>, edges<Es...>> {
  /// @brief One block of dual indices per node, in declaration order.
  using layout = meta::keyed_layout<Ns...>;

  static_assert(
      impl::nodes_are_nodes<typename Ns::target_type...>,
      "a node is not a uzu::node_like: derive it from uzu::node<itself, ...> and give it a plus");
  static_assert(
      impl::edges_are_edges<typename Es::target_type...>,
      "an edge is not a uzu::edge_like: derive it from uzu::edge<itself, ...>");
  static_assert(layout::distinct_keys, "two nodes are declared under the same key");
  static_assert(impl::edges_resolve<layout, Es...>, "an edge links a key no node declares");

 public:
  /// @brief The scalar the graph is worked out in: the one its nodes hold.
  ///
  /// With `double` nodes it is `double`. With nodes that hold a dual number, every pass carries
  /// that number's derivatives through the error, the kernel, the algorithm and `plus`, so that
  /// after a fit each estimate holds the derivative of the fit itself.
  using value_type = impl::scalar_of<typename Ns::target_type...>;

  static_assert(
      (std::is_same_v<value_type, typename Ns::target_type::value_type> && ...),
      "the nodes of a graph must all hold the same scalar");
  static_assert(
      algorithm_for<Algorithm, layout::width, value_type>,
      "the algorithm is not a uzu::algorithm_for this scalar: see uzu/optimization/algorithm.hpp");

  /// @brief How many dual indices the graph takes up: one per dimension of
  /// each declared node, and nothing more.
  static constexpr std::size_t width = layout::width;

  explicit constexpr graph(const Algorithm &algorithm, nodes<Ns...> ns, edges<Es...> es)
      : algorithm_{algorithm.template build<width, value_type>()},
        nodes_{ns.entries},
        edges_{es.entries} {
  }

  /// @brief Runs the fit, in place. The step size belongs to the algorithm;
  /// what is said here is only how many passes to take: `iterations`, which defaults to 10.
  template <impl::keyword_argument... Args>
  constexpr auto fit(const Args &...args) -> void {
    impl::keyword_set<impl::iterations_tag>::check<Args...>();

    const auto passes = impl::find_one<impl::iterations_tag>(10, args...);

    for (auto i = decltype(passes){0}; i < passes; ++i) {
      descend();
    }
  }

  /// @brief The total error of the current estimates, robustified.
  constexpr auto error() const {
    return total_error().value();
  }

  /// @brief The derivative of that error with respect to every graph index,
  /// in the order the nodes were declared. Exposed for diagnostics and for
  /// checking the derivatives against finite differences.
  constexpr auto gradient() const {
    return dual::derivatives<0, width>(total_error());
  }

 private:
  /// @brief What the algorithm builds for a graph this wide.
  ///
  /// An algorithm keeping one value per dual index wants that storage sized by the width, and the
  /// width is not known where the algorithm is written, nor the scalar - so the algorithm is a
  /// builder, and this is what it builds, asked for here where the width is settled.
  using algorithm_type = typename Algorithm::template instance<width, value_type>;

  // ---------------------------------------------------------------------------------------------
  // The error.
  // ---------------------------------------------------------------------------------------------

  /// @brief The total error across every edge, as a dual carrying every graph index.
  ///
  /// It starts from a zero over the whole index space so that the result tracks every index:
  /// an edge that happens not to depend on one of its nodes' dimensions would otherwise leave
  /// that index out of the result's type, and asking for its derivative would not compile. The
  /// zero is also what the total is when there are no edges, or none enabled.
  constexpr auto total_error() const {
    return total_error(std::make_index_sequence<sizeof...(Es)>{});
  }

  template <std::size_t... Is>
  constexpr auto total_error(std::index_sequence<Is...>) const {
    auto total = dual::zero<value_type, width>();
    [[maybe_unused]] const std::array<int, sizeof...(Is)> in_order{
        (add_edge_error<Is, Es>(total), 0)...};
    return total;
  }

  /// @brief Adds edge @p I's error to @p total, if the edge is enabled. A disabled edge is not
  /// evaluated at all.
  ///
  /// Added in place, so only the indices the edge carries are touched: an edge costs what it
  /// links, not what the whole graph spans.
  template <std::size_t I, class Entry, class Total>
  constexpr auto add_edge_error(Total &total) const -> void {
    if (edge_at<I, Entry>().enabled()) {
      total += edge_error<I, Entry>();
    }
  }

  /// @brief One edge's contribution to the total: its error evaluated on its nodes' seeded
  /// estimates, each residual robustified against that dimension's sigma, and summed.
  ///
  /// Whether the error takes one estimate per linked node is checked before it is called, so
  /// that linking an edge to the wrong number of nodes is one message rather than a trace through
  /// the call.
  template <std::size_t I, class Entry>
  constexpr auto edge_error() const {
    using entry = Entry;
    const auto &edge = edge_at<I, Entry>();

    using inputs = decltype(edge_inputs<Entry>(std::make_index_sequence<entry::arity>{}));
    constexpr bool callable = impl::scores<typename entry::target_type, inputs>;
    static_assert(callable, "an edge's error does not take one estimate per node it links");
    if constexpr (!callable) {
      return dual::zero<value_type, width>();  // only to stop here, after the message above
    } else {
      return robustified(edge, edge_inputs<Entry>(std::make_index_sequence<entry::arity>{}));
    }
  }

  /// @brief An edge's residuals on @p inputs, each robustified against its sigma, and summed.
  ///
  /// The residuals are zipped against the sigmas and summed with the library's own summation, so
  /// the shape here is the same one the bezier fit uses - a fold over paired sequences rather
  /// than an index-driven loop.
  template <class Edge, class Inputs>
  constexpr auto robustified(const Edge &edge, const Inputs &inputs) const {
    const auto residuals =
        dual::apply([&](const auto &...in) { return edge.error(in...); }, inputs);

    static_assert(
        std::decay_t<decltype(residuals)>::size() == Edge::dimension,
        "an edge's error returns a different number of residuals than it declares");

    return dual::summation(
        dual::zip(residuals, edge.sigma()),
        [](const auto &residual, const auto &scale) { return kernel::radial(residual, scale); });
  }

  /// @brief What the edge entered as @p Entry is evaluated on: the estimate of each node it links,
  /// seeded as duals at that node's block in the graph's index space.
  template <class Entry, std::size_t... Js>
  constexpr auto edge_inputs(std::index_sequence<Js...>) const {
    return std::tuple{seeded_node<Entry::keys[Js]>()...};
  }

  /// @brief The estimate of the node under @p Key, seeded as duals at that node's own block.
  template <std::size_t Key>
  constexpr auto seeded_node() const {
    return node_by_key<Key>().template seed<layout::offset_of(Key)>();
  }

  /// @brief The edge declared @p I-th, as @p Entry. `uzu::get` finds it by its base in the
  /// tuple, so no lookup is instantiated per edge.
  template <std::size_t I, class Entry>
  constexpr auto edge_at() const -> auto & {
    return *uzu::get<I>(edges_).target;
  }

  /// @brief The node declared under @p Key.
  template <std::size_t Key>
  constexpr auto node_by_key() const -> auto & {
    return node_at<layout::index_of(Key)>();
  }

  /// @brief The node declared @p I-th.
  template <std::size_t I>
  constexpr auto node_at() const -> auto & {
    return *uzu::get<I>(nodes_).target;
  }

  // ---------------------------------------------------------------------------------------------
  // The fit.
  // ---------------------------------------------------------------------------------------------

  /// @brief Moves every node once, along the gradient of the total error.
  ///
  /// The error is evaluated once per pass, before any node moves, so every node steps along the
  /// same gradient. Nodes are updated in declaration order - which is index order - so a stateful
  /// algorithm sees its indices in order.
  constexpr auto descend() -> void {
    descend(std::make_index_sequence<layout::size>{});
  }

  template <std::size_t... Is>
  constexpr auto descend(std::index_sequence<Is...>) -> void {
    const auto total = total_error();

    [[maybe_unused]] const std::array<int, sizeof...(Is)> in_order{
        (update_node<Is, Ns>(total, std::make_index_sequence<Ns::width>{}), 0)...};
  }

  /// @brief Steps node @p I along its own slice of the total error's derivatives.
  ///
  /// Each derivative is bounded by the kernel against the node's sigma before the algorithm sees
  /// it. That is applied here, not in the algorithm: sigma is the graph's data, and making a
  /// gradient comparable across dimensions of different scales is a property of the problem
  /// rather than of the rule used to descend it. What reaches the algorithm is the sign of the
  /// derivative and a magnitude below one, whichever dimension it came from.
  ///
  /// A disabled node is left where it is, and the algorithm is not called for its indices at
  /// all - so a stateful one, like `momentum`, keeps that node's velocity until it is enabled.
  ///
  /// The kernel is pure, so the whole slope is normalised before the algorithm is called. The
  /// braced list then fixes the order the algorithm is called in: its elements are evaluated left
  /// to right, so within a node, too, the algorithm sees its indices in order.
  template <std::size_t I, class Entry, class Total, std::size_t... Ks>
  constexpr auto update_node(const Total &total, std::index_sequence<Ks...>) -> void {
    using entry = Entry;
    constexpr auto offset = layout::offset_of(entry::key);
    auto &node = node_at<I>();
    if (node.enabled()) {
      const auto slope = dual::derivatives<offset, entry::width>(total);
      const auto slope_normalized = kernel::signed_radial(slope, node.sigma());
      node.update({algorithm_.template step<offset + Ks>(slope_normalized[Ks])...});
    }
  }

  algorithm_type algorithm_;
  uzu::tuple<Ns...> nodes_;
  uzu::tuple<Es...> edges_;
};

template <class Algorithm, class... Ns, class... Es>
graph(Algorithm, nodes<Ns...>, edges<Es...>) -> graph<Algorithm, nodes<Ns...>, edges<Es...>>;

}  // namespace uzu

#endif  // UZU_OPTIMIZATION_GRAPH_GRAPH_HPP
