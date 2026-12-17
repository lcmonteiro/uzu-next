/// ===============================================================================================
/// @file
///
/// @brief Moving a value between depths and index sets: the common type of two numbers, and the
/// lift of one into it.
///
/// This is what lets a residual mix what it reads. A node seeded for the fit is two levels deep
/// (node indices outside, parameter indices inside), a parameter read inside an edge is one level
/// deep, and a literal is none; each operator lifts the shallower operand into the deeper one's
/// value type before combining them.
/// ===============================================================================================
#ifndef UZU_DUAL_LIFT_HPP
#define UZU_DUAL_LIFT_HPP

#include <cstddef>
#include <type_traits>

#include "uzu/dual/indices.hpp"
#include "uzu/dual/number.hpp"

namespace dual {
namespace impl {

template <class A, class B>
struct common;

/// @brief Union of two index sets, keeping the order of @p A and appending what only @p B has.
template <class A, class B>
using indices_union_t = indices_concat_t<A, indices_difference_t<B, A>, indices<>>;

template <class A, class B>
struct common {
  static constexpr auto da = depth_v<A>;
  static constexpr auto db = depth_v<B>;

  static auto pick() {
    if constexpr (std::is_same_v<A, B>) {
      return std::type_identity<A>{};
    } else if constexpr (da == 0 && db == 0) {
      return std::type_identity<std::common_type_t<A, B>>{};
    } else if constexpr (da > db) {
      using value = typename common<typename A::value_type, B>::type;
      return std::type_identity<typename A::indices_type::template type<number, value>>{};
    } else if constexpr (da < db) {
      using value = typename common<A, typename B::value_type>::type;
      return std::type_identity<typename B::indices_type::template type<number, value>>{};
    } else {
      using value = typename common<typename A::value_type, typename B::value_type>::type;
      using joined = indices_union_t<typename A::indices_type, typename B::indices_type>;
      return std::type_identity<typename joined::template type<number, value>>{};
    }
  }

  using type = typename decltype(pick())::type;
};

template <class To, class T, std::size_t... Ds>
constexpr auto widen(const number<T, Ds...>& from) -> To {
  static_assert(
      (To::template carries<Ds> && ...),
      "a dual carries an index its destination does not - for a tuner, this is a parameter "
      "used by the problem but not handed to the tuner");
  using V = typename To::value_type;
  To out{lift<V>(from.value())};
  (out.template dvalue<Ds>(lift<V>(from.template dvalue<Ds>())), ...);
  return out;
}

}  // namespace impl

/// @brief The type both @p A and @p B lift into.
///
/// At the same depth it is the union of their indices over the common value type. At different
/// depths it is the deeper one's indices over the common of its value type and the shallower
/// operand - so a parameter read inside an edge widens the inner level of a node it meets,
/// rather than having to be declared there in advance. The deeper one's own indices are kept.
template <class A, class B>
using common_t = typename impl::common<std::remove_cvref_t<A>, std::remove_cvref_t<B>>::type;

template <class To, class From>
constexpr auto lift(const From& from) -> To {
  if constexpr (std::is_same_v<To, From>) {
    return from;
  } else if constexpr (depth_v<To> == 0) {
    static_assert(depth_v<From> == 0, "cannot drop the derivatives of a dual by lifting it");
    return static_cast<To>(from);
  } else if constexpr (depth_v<From> < depth_v<To>) {
    return To{lift<typename To::value_type>(from)};
  } else {
    static_assert(depth_v<From> == depth_v<To>, "cannot lift a dual into a shallower one");
    return impl::widen<To>(from);
  }
}

}  // namespace dual

#endif  // UZU_DUAL_LIFT_HPP
