/// ===============================================================================================
/// @file
///
/// @brief How a node or an edge enters a graph: `key<K>(node)`, `input<K>(node)`,
/// `link<K...>(edge)`, and the `nodes` and `edges` lists that hold them.
/// ===============================================================================================
#ifndef UZU_CORE_ENTRIES_HPP
#define UZU_CORE_ENTRIES_HPP

#include <array>
#include <cstddef>

#include "uzu/core/tuple.hpp"

namespace uzu {
namespace impl {

/// @brief A node the graph moves: it takes a block of `width` dual indices.
template <std::size_t Key, class Node>
struct node_entry {
  using target_type = Node;

  static constexpr std::size_t key = Key;
  static constexpr std::size_t width = Node::dimension;
  static constexpr bool is_input = false;

  Node* target;
};

/// @brief A node the graph only reads - typically another graph's. It takes no dual index here,
/// and is never moved; a tracking run still carries its tangent through.
template <std::size_t Key, class Node>
struct input_entry {
  using target_type = Node;

  static constexpr std::size_t key = Key;
  static constexpr std::size_t width = 0;
  static constexpr bool is_input = true;

  Node* target;
};

template <class Edge, std::size_t... Keys>
struct edge_entry {
  using target_type = Edge;

  static constexpr std::size_t arity = sizeof...(Keys);
  static constexpr std::array<std::size_t, arity> keys{Keys...};

  Edge* target;
};

}  // namespace impl

/// @brief Enters @p target as a node the graph moves, under @p Key.
template <std::size_t Key, class Node>
constexpr auto key(Node& target) {
  return impl::node_entry<Key, Node>{&target};
}

/// @brief Enters @p target as a node the graph only reads, under @p Key.
template <std::size_t Key, class Node>
constexpr auto input(Node& target) {
  return impl::input_entry<Key, Node>{&target};
}

/// @brief Enters @p target as an edge over the nodes under @p Keys, in the order its `error`
/// takes them.
template <std::size_t... Keys, class Edge>
constexpr auto link(Edge& target) {
  return impl::edge_entry<Edge, Keys...>{&target};
}

template <class... Entries>
struct nodes {
  explicit constexpr nodes(Entries... es) : entries{es...} {
  }

  uzu::tuple<Entries...> entries;
};

template <class... Entries>
nodes(Entries...) -> nodes<Entries...>;

template <class... Entries>
struct edges {
  explicit constexpr edges(Entries... es) : entries{es...} {
  }

  uzu::tuple<Entries...> entries;
};

template <class... Entries>
edges(Entries...) -> edges<Entries...>;

}  // namespace uzu

#endif  // UZU_CORE_ENTRIES_HPP
