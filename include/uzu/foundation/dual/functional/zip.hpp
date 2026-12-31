/// ===============================================================================================
/// @file
///
/// @brief Provides utilities to zip multiple containers or tuples together,
/// element-wise, producing tuples of corresponding elements from each container.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_FUNCTIONAL_ZIP_HPP
#define UZU_FOUNDATION_DUAL_FUNCTIONAL_ZIP_HPP

#include <algorithm>
#include <tuple>
#include <type_traits>

#include "uzu/foundation/dual/indices.hpp"

namespace dual {

/// @brief Internal details for zipping containers.
namespace details {
/// @brief Zips the I-th element from each container into a tuple.
template <size_t I, class... Ts>
constexpr auto zip(const Ts &...containers) {
  using std::get;  // std containers by name, dual::array by ADL
  return std::tie(get<I>(containers)...);
}
}  // namespace details

/// @brief Zips the elements at specified indices from each container into
/// tuples.
///
/// The index sequence is a tag: it is there to deduce `Is...` and is never read, so it is left
/// unnamed rather than named and ignored.
///
/// `std::make_tuple` rather than `std::tuple(...)`: with one index, `std::tuple(x)` over a tuple
/// `x` deduces a copy of `x` -- CTAD prefers the copy deduction candidate -- so a single row would
/// come back unwrapped, as its own elements, and an edge with one residual would not compile.
template <size_t... Is, class... Ts>
  requires(std::is_lvalue_reference_v<Ts> && ...)
constexpr auto zip(indices<Is...>, Ts &&...containers) {
  return std::make_tuple(details::zip<Is>(containers...)...);
}

/// @brief Zips multiple containers together, element-wise.
///
/// The result contains tuples where each tuple holds the elements from each container at the same
/// index. The number of tuples is determined by the smallest container size.
///
/// The elements are references into the containers, so a temporary, which would be gone before
/// they are read, is refused.
template <class... Ts>
  requires(std::is_lvalue_reference_v<Ts> && ...)
constexpr auto zip(Ts &&...containers) {
  constexpr auto N = std::min({std::tuple_size_v<std::remove_cvref_t<Ts>>...});
  return zip(indices_sequence_t<0, N>{}, containers...);
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_FUNCTIONAL_ZIP_HPP
