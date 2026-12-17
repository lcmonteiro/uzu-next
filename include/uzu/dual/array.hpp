/// ===============================================================================================
/// @file
///
/// @brief Element-wise `+`, `-`, `*`, `/` on `std::array`s of duals.
///
/// Nodes are handed to an edge as `std::array`s of duals, so `b - a` and `at(pose) - gt` are
/// written the way they read. These live in `dual` and are found by ADL through the element
/// type, so they only ever apply when a dual is involved: two arrays of `double` are untouched.
/// ===============================================================================================
#ifndef UZU_DUAL_ARRAY_HPP
#define UZU_DUAL_ARRAY_HPP

#include <array>
#include <cstddef>
#include <utility>

#include "uzu/dual/number.hpp"
#include "uzu/dual/operations.hpp"

namespace dual {
namespace impl {

template <std::size_t N, class F>
constexpr auto generate(F&& f) {
  return [&]<std::size_t... I>(std::index_sequence<I...>) {
    using R = decltype(f(std::size_t{0}));
    return std::array<R, N>{f(I)...};
  }(std::make_index_sequence<N>{});
}

}  // namespace impl

template <class A, class B, std::size_t N>
  requires operands<A, B>
constexpr auto operator+(const std::array<A, N>& a, const std::array<B, N>& b) {
  return impl::generate<N>([&](std::size_t i) { return a[i] + b[i]; });
}

template <class A, class B, std::size_t N>
  requires operands<A, B>
constexpr auto operator-(const std::array<A, N>& a, const std::array<B, N>& b) {
  return impl::generate<N>([&](std::size_t i) { return a[i] - b[i]; });
}

template <class A, class S, std::size_t N>
  requires operands<A, S>
constexpr auto operator*(const std::array<A, N>& a, const S& s) {
  return impl::generate<N>([&](std::size_t i) { return a[i] * s; });
}

template <class S, class A, std::size_t N>
  requires operands<S, A>
constexpr auto operator*(const S& s, const std::array<A, N>& a) {
  return impl::generate<N>([&](std::size_t i) { return s * a[i]; });
}

template <class A, class S, std::size_t N>
  requires operands<A, S>
constexpr auto operator/(const std::array<A, N>& a, const S& s) {
  return impl::generate<N>([&](std::size_t i) { return a[i] / s; });
}

template <class T, std::size_t... D, std::size_t N>
constexpr auto operator-(const std::array<number<T, D...>, N>& a) {
  return impl::generate<N>([&](std::size_t i) { return -a[i]; });
}

}  // namespace dual

#endif  // UZU_DUAL_ARRAY_HPP
