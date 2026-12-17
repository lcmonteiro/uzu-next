/// ===============================================================================================
/// @file
///
/// @brief Seeding a block of values as duals, and reading a block of derivatives back out.
/// ===============================================================================================
#ifndef UZU_DUAL_SEED_HPP
#define UZU_DUAL_SEED_HPP

#include <array>
#include <cstddef>
#include <utility>

#include "uzu/dual/indices.hpp"
#include "uzu/dual/lift.hpp"
#include "uzu/dual/number.hpp"

namespace dual {

/// @brief The dual type of one coordinate of a block of @p Count indices starting at @p Begin.
template <class T, std::size_t Begin, std::size_t Count>
using block_t = typename indices_sequence_t<Begin, Count>::template type<number, T>;

namespace impl {

template <std::size_t Begin, class T, std::size_t N, std::size_t... C>
constexpr auto seed(const std::array<T, N>& values, std::index_sequence<C...>) {
  std::array<block_t<T, Begin, N>, N> out{};
  ((out[C].value(values[C]), out[C].template dvalue<Begin + C>(lift<T>(1.0))), ...);
  return out;
}

template <std::size_t Begin, class T, std::size_t... Dn, std::size_t... K>
constexpr auto derivatives(const number<T, Dn...>& x, std::index_sequence<K...>) {
  return std::array<T, sizeof...(K)>{x.template dvalue<Begin + K>()...};
}

}  // namespace impl

/// @brief Seeds @p values as a block of duals at indices `[Begin, Begin + N)`.
///
/// Every coordinate carries the whole block - so they share one type, sit in a plain
/// `std::array`, and index as `x[1]` - and coordinate `c` has derivative one along `Begin + c`.
/// The values may themselves be duals: that is how a node carrying a tangent with respect to the
/// parameters is seeded for the fit.
template <std::size_t Begin, class T, std::size_t N>
constexpr auto seed(const std::array<T, N>& values) {
  return impl::seed<Begin>(values, std::make_index_sequence<N>{});
}

/// @brief A zero carrying every index in `[Begin, Begin + Count)`.
template <class T, std::size_t Begin, std::size_t Count>
constexpr auto zero() {
  return block_t<T, Begin, Count>{};
}

/// @brief The derivatives of @p x along `[Begin, Begin + Count)`.
template <std::size_t Begin, std::size_t Count, class T, std::size_t... Dn>
constexpr auto derivatives(const number<T, Dn...>& x) -> std::array<T, Count> {
  return impl::derivatives<Begin>(x, std::make_index_sequence<Count>{});
}

}  // namespace dual

#endif  // UZU_DUAL_SEED_HPP
