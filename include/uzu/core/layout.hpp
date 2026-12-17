/// ===============================================================================================
/// @file
///
/// @brief Index ranges, and the keyed layout that hands each node its block of dual indices.
/// ===============================================================================================
#ifndef UZU_CORE_LAYOUT_HPP
#define UZU_CORE_LAYOUT_HPP

#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace uzu {

/// @brief A stretch `[Begin, End)` of dual indices, reserved for one graph or one set of
/// parameters. `End` may be left open, and is then wherever the contents end.
///
/// Inside one graph, nodes are differentiated at the outer level and parameters at the inner one,
/// so they never compete for an index. A range is what keeps apart things at the *same* level:
/// two sets of parameters handed to one tuner, or two graphs tracked by one run. It also makes an
/// index read as what it is - 105 is a parameter, 12 belongs to the second graph.
template <std::size_t Begin = 0, std::size_t End = std::numeric_limits<std::size_t>::max()>
struct range {
  static_assert(Begin <= End, "a range ends before it begins");

  static constexpr std::size_t begin = Begin;
  static constexpr std::size_t end = End;
  static constexpr bool open = End == std::numeric_limits<std::size_t>::max();

  /// @brief Where the range ends once its contents are known to take @p Width indices.
  template <std::size_t Width>
  static constexpr std::size_t end_for = open ? Begin + Width : End;

  template <std::size_t Width>
  static constexpr bool fits = Begin + Width <= end_for<Width>;
};

template <class T>
struct is_range : std::false_type {};

template <std::size_t B, std::size_t E>
struct is_range<range<B, E>> : std::true_type {};

template <class T>
inline constexpr bool is_range_v = is_range<std::remove_cvref_t<T>>::value;

namespace impl {

/// @brief Whether the ranges `[b, e)` given pairwise overlap anywhere.
template <std::size_t N>
constexpr auto disjoint(
    const std::array<std::size_t, N>& begins, const std::array<std::size_t, N>& ends) -> bool {
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = i + 1; j < N; ++j) {
      if (begins[i] < ends[j] && begins[j] < ends[i]) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace impl

namespace meta {

/// @brief Keyed blocks laid end to end in one index space, in declaration order.
///
/// Each entry supplies a `key` and a `width`. A key names its entry at compile time, so an edge
/// finds the block of every node it links without anything being looked up at run time.
template <class... Entries>
struct keyed_layout {
  static constexpr std::size_t size = sizeof...(Entries);

  static constexpr std::array<std::size_t, size> keys{Entries::key...};
  static constexpr std::array<std::size_t, size> widths{Entries::width...};

  static constexpr std::size_t width = [] {
    std::size_t total = 0;
    for (auto w : widths) {
      total += w;
    }
    return total;
  }();

  static constexpr auto index_of(std::size_t key) -> std::size_t {
    for (std::size_t i = 0; i < size; ++i) {
      if (keys[i] == key) {
        return i;
      }
    }
    return size;
  }

  static constexpr auto contains(std::size_t key) -> bool {
    return index_of(key) != size;
  }

  /// @brief Where the block of the entry under @p key starts, relative to the layout.
  static constexpr auto offset_of(std::size_t key) -> std::size_t {
    const std::size_t index = index_of(key);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < index; ++i) {
      offset += widths[i];
    }
    return offset;
  }

  static constexpr bool distinct_keys = [] {
    for (std::size_t i = 0; i < size; ++i) {
      for (std::size_t j = i + 1; j < size; ++j) {
        if (keys[i] == keys[j]) {
          return false;
        }
      }
    }
    return true;
  }();
};

}  // namespace meta
}  // namespace uzu

#endif  // UZU_CORE_LAYOUT_HPP
