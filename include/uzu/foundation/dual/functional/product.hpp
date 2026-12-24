/// ===============================================================================================
/// @file
///
/// @brief `product`: the product of a function over the elements of one container, or the dot
/// product of two.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_FUNCTIONAL_PRODUCT_HPP
#define UZU_FOUNDATION_DUAL_FUNCTIONAL_PRODUCT_HPP

#include <tuple>

#include "uzu/foundation/dual/array.hpp"
#include "uzu/foundation/dual/functional/apply.hpp"
#include "uzu/foundation/dual/functional/summation.hpp"
#include "uzu/foundation/dual/functional/zip.hpp"

namespace dual {

/// @brief Computes the product of applying a function to each element of a
/// std::tuple.
template <class F, class... Ts>
  requires(!is_array_like_v<F>)
inline constexpr auto product(const std::tuple<Ts...> &data, F f) {
  return apply([&](const auto &...elems) { return (apply(f, elems) * ...); }, data);
}

/// @brief Computes the product of applying a function to each element of a
/// dual::array.
template <class F, class... Ts>
  requires(!is_array_like_v<F>)
inline constexpr auto product(const array<Ts...> &data, F f) {
  return apply([&](const auto &...elems) { return (apply(f, elems) * ...); }, data.storage());
}

/// @brief Computes the dot product of two containers of the same size.
template <class T1, class T2>
  requires(is_array_like_v<T1> && is_array_like_v<T2>) &&
          (std::tuple_size_v<T1> == std::tuple_size_v<T2>)
inline constexpr auto product(const T1 &c1, const T2 &c2) {
  return summation(zip(c1, c2), [](const auto &x, const auto &y) { return x * y; });
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_FUNCTIONAL_PRODUCT_HPP
