/// ===============================================================================================
/// @file
///
/// @brief `uzu::accumulate`, `uzu::any_of` and `uzu::all_of`: the three loops the library keeps
/// writing over a `std::array` of values computed from a pack.
///
/// The pattern they serve is a pack turned into an array and then walked:
///
///     static constexpr std::size_t width = uzu::accumulate(widths, std::size_t{0});
///     inline constexpr bool ok = uzu::all_of(std::array<bool, N>{check(Ts)...});
///
/// rather than folded, `(Ts::width + ... + 0)`. A fold nests as deep as the pack is long, and
/// clang refuses one past 256 elements; an array is flat at any length.
///
/// C++20 has `constexpr` versions of all three in `<numeric>` and `<algorithm>`. These exist
/// anyway for the reason `dual::number` keeps a hand-written search instead of `std::find`: the
/// standard ones are slower to compile, for no difference in what they compute.
///
/// Beside them, `uzu::for_each_index`, a loop whose index is a compile-time constant, and a `+` for
/// two arrays, which the standard one lacks.
/// ===============================================================================================
#ifndef UZU_HELPERS_RANGES_HPP
#define UZU_HELPERS_RANGES_HPP

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace uzu {
namespace impl {

/// @brief The predicate `any_of` and `all_of` use when given none: the value itself, as a bool.
struct truthy {
  template <class T>
  constexpr auto operator()(const T &value) const -> bool {
    return static_cast<bool>(value);
  }
};

}  // namespace impl

/// @brief @p total plus every element of @p range, added left to right.
template <class Range, class T>
constexpr auto accumulate(const Range &range, T total) -> T {
  for (const auto &value : range) {
    total = std::move(total) + value;
  }
  return total;
}

/// @brief Whether @p pred holds for at least one element of @p range. Stops at the first that
/// does; false for an empty range.
template <class Range, class Pred = impl::truthy>
constexpr auto any_of(const Range &range, Pred pred = {}) -> bool {
  for (const auto &value : range) {
    if (pred(value)) {
      return true;
    }
  }
  return false;
}

/// @brief Whether @p pred holds for every element of @p range. Stops at the first that does
/// not; true for an empty range.
template <class Range, class Pred = impl::truthy>
constexpr auto all_of(const Range &range, Pred pred = {}) -> bool {
  for (const auto &value : range) {
    if (!pred(value)) {
      return false;
    }
  }
  return true;
}

/// @brief Calls @p f with each of 0 to @p N - 1 in order, as a `std::integral_constant`, so that it
/// can be a template argument inside.
///
///     uzu::for_each_index<3>([&](auto i) { total += x.template dvalue<i>(); });
template <std::size_t N, class F>
constexpr auto for_each_index(F f) -> void {
  [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    (static_cast<void>(f(std::integral_constant<std::size_t, Is>{})), ...);
  }(std::make_index_sequence<N>{});
}

/// @brief Element by element. Outside this namespace it takes a `using uzu::operator+;`.
template <class T, std::size_t N>
constexpr auto operator+(const std::array<T, N> &a, const std::array<T, N> &b) {
  auto sum = a;
  for (std::size_t i = 0; i < N; ++i) {
    sum[i] += b[i];
  }
  return sum;
}

}  // namespace uzu

#endif  // UZU_HELPERS_RANGES_HPP
