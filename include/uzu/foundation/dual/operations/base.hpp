/// ===============================================================================================
/// @file
///
/// @brief Defines dual number operations and generic operation templates
/// (unary, binary, transform, broadcast).
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_OPERATIONS_BASE_HPP
#define UZU_FOUNDATION_DUAL_OPERATIONS_BASE_HPP

#include <cstddef>
#include <tuple>
#include <type_traits>

#include "uzu/foundation/dual/array.hpp"
#include "uzu/foundation/dual/number.hpp"

namespace dual {

/// @brief What each operation base accepts, as a concept per base.
///
/// An operator or function is written next to its functor and constrains itself with the concept
/// that pairs with that functor's base:
///
///     unary_operation             number_operand
///     unary_operation_cached      number_operand
///     binary_operation            number_operands
///     binary_operation_cached     number_operands
///     transform_unary_operation   array_operand
///     transform_binary_operation  array_operands
///     broadcast_operation         broadcast_operands
///
/// A binary rule is symmetric on purpose, so `n - 1.0` and `1.0 - n` both resolve. Two numbers
/// must share their value type. Anything else a number combines with is a constant to it, and is
/// converted to its value type first: a plain `scalar`, always, or a number its value nests.
template <class T>
concept number_operand = is_number_v<T>;

template <class N, class S>
concept number_and_constant = is_number_v<N> && convertible_to<S, typename N::value_type>;

template <class T1, class T2>
concept number_operands = (is_number_v<T1> && is_number_v<T2> &&
                           std::is_same_v<typename T1::value_type, typename T2::value_type>) ||
                          number_and_constant<T1, T2> || number_and_constant<T2, T1>;

template <class T>
concept array_operand = is_array_v<T>;

/// @brief Two tuple-like operands with as many elements as each other.
template <class T1, class T2>
concept same_length = std::tuple_size_v<T1> == std::tuple_size_v<T2>;

/// @brief Two arrays an element-wise operation pairs by position. They must be the same length: it
/// has no answer for an element without a partner.
template <class T1, class T2>
concept array_operands =
    ((is_array_v<T1> && is_array_like_v<T2>) || (is_array_v<T2> && is_array_like_v<T1>)) &&
    same_length<T1, T2>;

template <class T1, class T2>
concept broadcast_operands = (is_array_v<T1> && (is_number_v<T2> || scalar<T2>)) ||
                             (is_array_v<T2> && (is_number_v<T1> || scalar<T1>));

/// @brief A result about to have its value and its every derivative written.
///
/// What it holds until then is never read. It is ones because GCC turns zeros into a `memset` it
/// then cannot remove, which made the bezier benchmark a fifth slower.
template <class N>
constexpr auto overwritten() -> N {
  using value_type = typename N::value_type;
  return N{value_type{}, value_type{1}};
}

/// @brief One number seen through one index: its value, and its derivative at that index.
template <class T>
struct duo {
  const T &v;  ///< The value.
  const T &d;  ///< The derivative.
};

/// @brief Creates a duo object from a number.
template <std::size_t D, class T, std::size_t... Dn>
inline constexpr auto make_duo(const number<T, Dn...> &n) {
  return duo<T>{n.value(), n.template dvalue<D>()};
}

/// @brief Base class for unary operations on numbers.
template <class Derived>
struct unary_operation {
  /// @brief Applies the unary operation to a number.
  template <class T, std::size_t... D1>
  constexpr auto operator()(const number<T, D1...> &n1) const {
    auto result = overwritten<number<T, D1...>>();
    update_value(n1.value(), result);
    update_dvalues(indices<D1...>{}, n1, result);
    return result;
  }

 protected:
  /// @brief Retrieves the derived class instance.
  constexpr auto self() const {
    return static_cast<const Derived *>(this);
  }

  /// @brief Updates the value of the result.
  template <class T, class N>
  constexpr void update_value(const T &v1, N &n) const {
    n.value(self()->value(v1));
  }

  /// @brief Updates the derivative value of the result for a specific index.
  template <std::size_t D, class N>
  constexpr void update_dvalue(const N &n1, N &n) const {
    n.template dvalue<D>(self()->dvalue(make_duo<D>(n1)));
  }

 private:
  /// @brief Updates all derivative values in a pack.
  template <std::size_t... Dn, class N>
  constexpr void update_dvalues(const indices<Dn...>, const N &n1, N &n) const {
    (update_dvalue<Dn>(n1, n), ...);
  }
};

/// @brief Base class for unary operations on numbers whose derivative reuses their value.
///
/// As `unary_operation`, except that `dvalue` also takes the result's value, already computed: the
/// derivative of `exp` is `exp` itself, and need not be computed again.
template <class Derived>
struct unary_operation_cached {
  /// @brief Applies the unary operation to a number.
  template <class T, std::size_t... D1>
  constexpr auto operator()(const number<T, D1...> &n1) const {
    auto result = overwritten<number<T, D1...>>();
    update_value(n1.value(), result);
    update_dvalues(indices<D1...>{}, n1, result);
    return result;
  }

 protected:
  /// @brief Retrieves the derived class instance.
  constexpr auto self() const {
    return static_cast<const Derived *>(this);
  }

  /// @brief Updates the value of the result.
  template <class T, class N>
  constexpr void update_value(const T &v1, N &n) const {
    n.value(self()->value(v1));
  }

  /// @brief Updates the derivative value of the result for a specific index, from its value, which
  /// is already there.
  template <std::size_t D, class N>
  constexpr void update_dvalue(const N &n1, N &n) const {
    n.template dvalue<D>(self()->dvalue(make_duo<D>(n1), n.value()));
  }

 private:
  /// @brief Updates all derivative values in a pack.
  template <std::size_t... Dn, class N>
  constexpr void update_dvalues(const indices<Dn...>, const N &n1, N &n) const {
    (update_dvalue<Dn>(n1, n), ...);
  }
};

/// @brief Helper types for managing indices in binary operations.
template <class N1, class N2>
struct binary_operation_indices {
  using common = indices_intersection_t<N1, N2>;
  using only_1 = indices_difference_t<N1, common>;
  using only_2 = indices_difference_t<N2, common>;
  using result = indices_concat_t<only_1, common, only_2>;
};

/// @brief Base class for binary operations on numbers.
template <class Derived>
struct binary_operation {
  /// @brief Applies the binary operation to a number and a constant.
  /// @tparam T The number's value type, which @p s2 is converted to.
  template <class T, std::size_t... D1, convertible_to<T> S>
  constexpr auto operator()(const number<T, D1...> &n1, const S &s2) const {
    const auto v2 = static_cast<T>(s2);
    auto result = overwritten<number<T, D1...>>();
    update_value(n1.value(), v2, result);
    update_dvalues(indices<D1...>{}, n1, v2, result);
    return result;
  }

  /// @brief Applies the binary operation to a constant and a number.
  /// @tparam T The number's value type, which @p s1 is converted to.
  template <class S, class T, std::size_t... D2>
    requires convertible_to<S, T>
  constexpr auto operator()(const S &s1, const number<T, D2...> &n2) const {
    const auto v1 = static_cast<T>(s1);
    auto result = overwritten<number<T, D2...>>();
    update_value(v1, n2.value(), result);
    update_dvalues(indices<D2...>{}, v1, n2, result);
    return result;
  }

  /// @brief Applies the binary operation to two numbers.
  template <class T, std::size_t... D1, std::size_t... D2>
  constexpr auto operator()(const number<T, D1...> &n1, const number<T, D2...> &n2) const {
    using indices = binary_operation_indices<indices<D1...>, indices<D2...>>;
    using result_type = typename indices::result::template type<number, T>;
    auto result = overwritten<result_type>();
    update_value(n1.value(), n2.value(), result);
    update_dvalues(typename indices::only_1{}, n1, n2.value(), result);
    update_dvalues(typename indices::only_2{}, n1.value(), n2, result);
    update_dvalues(typename indices::common{}, n1, n2, result);
    return result;
  }

 protected:
  /// @brief Retrieves the derived class instance.
  constexpr auto self() const {
    return static_cast<const Derived *>(this);
  }

  /// @brief Updates the value of the result.
  template <class T, class N>
  constexpr void update_value(const T &v1, const T &v2, N &n) const {
    n.value(self()->value(v1, v2));
  }

  /// @brief Updates the derivative value for a specific index. An operand that is constant along
  /// it arrives as a bare value, which may itself be a number.
  template <std::size_t D, class N1, class N2, class N>
  constexpr void update_dvalue(const N1 &n1, const N2 &n2, N &n) const {
    using constant = typename N::value_type;
    if constexpr (std::is_same_v<N1, constant>) {
      n.template dvalue<D>(self()->dvalue(n1, make_duo<D>(n2)));
    } else if constexpr (std::is_same_v<N2, constant>) {
      n.template dvalue<D>(self()->dvalue(make_duo<D>(n1), n2));
    } else {
      n.template dvalue<D>(self()->dvalue(make_duo<D>(n1), make_duo<D>(n2)));
    }
  }

 private:
  /// @brief Updates all derivative values for a pack of indices.
  template <std::size_t... Dn, class N1, class N2, class N>
  constexpr void update_dvalues(const indices<Dn...>, const N1 &n1, const N2 &n2, N &n) const {
    (update_dvalue<Dn>(n1, n2, n), ...);
  }
};

/// @brief Base class for binary operations on numbers whose derivative reuses their value.
///
/// As `binary_operation`, except that `dvalue` also takes the result's value, already computed:
/// the derivative of `x^y` along `y` is `x^y * ln(x)`, and `x^y` need not be computed again.
template <class Derived>
struct binary_operation_cached {
  /// @brief Applies the binary operation to a number and a constant.
  /// @tparam T The number's value type, which @p s2 is converted to.
  template <class T, std::size_t... D1, convertible_to<T> S>
  constexpr auto operator()(const number<T, D1...> &n1, const S &s2) const {
    const auto v2 = static_cast<T>(s2);
    auto result = overwritten<number<T, D1...>>();
    update_value(n1.value(), v2, result);
    update_dvalues(indices<D1...>{}, n1, v2, result);
    return result;
  }

  /// @brief Applies the binary operation to a constant and a number.
  /// @tparam T The number's value type, which @p s1 is converted to.
  template <class S, class T, std::size_t... D2>
    requires convertible_to<S, T>
  constexpr auto operator()(const S &s1, const number<T, D2...> &n2) const {
    const auto v1 = static_cast<T>(s1);
    auto result = overwritten<number<T, D2...>>();
    update_value(v1, n2.value(), result);
    update_dvalues(indices<D2...>{}, v1, n2, result);
    return result;
  }

  /// @brief Applies the binary operation to two numbers.
  template <class T, std::size_t... D1, std::size_t... D2>
  constexpr auto operator()(const number<T, D1...> &n1, const number<T, D2...> &n2) const {
    using indices = binary_operation_indices<indices<D1...>, indices<D2...>>;
    using result_type = typename indices::result::template type<number, T>;
    auto result = overwritten<result_type>();
    update_value(n1.value(), n2.value(), result);
    update_dvalues(typename indices::only_1{}, n1, n2.value(), result);
    update_dvalues(typename indices::only_2{}, n1.value(), n2, result);
    update_dvalues(typename indices::common{}, n1, n2, result);
    return result;
  }

 protected:
  /// @brief Retrieves the derived class instance.
  constexpr auto self() const {
    return static_cast<const Derived *>(this);
  }

  /// @brief Updates the value of the result.
  template <class T, class N>
  constexpr void update_value(const T &v1, const T &v2, N &n) const {
    n.value(self()->value(v1, v2));
  }

  /// @brief Updates the derivative value for a specific index, from the result's value, which is
  /// already there. An operand that is constant along it arrives as a bare value, which may itself
  /// be a number.
  template <std::size_t D, class N1, class N2, class N>
  constexpr void update_dvalue(const N1 &n1, const N2 &n2, N &n) const {
    using constant = typename N::value_type;
    if constexpr (std::is_same_v<N1, constant>) {
      n.template dvalue<D>(self()->dvalue(n1, make_duo<D>(n2), n.value()));
    } else if constexpr (std::is_same_v<N2, constant>) {
      n.template dvalue<D>(self()->dvalue(make_duo<D>(n1), n2, n.value()));
    } else {
      n.template dvalue<D>(self()->dvalue(make_duo<D>(n1), make_duo<D>(n2), n.value()));
    }
  }

 private:
  /// @brief Updates all derivative values for a pack of indices.
  template <std::size_t... Dn, class N1, class N2, class N>
  constexpr void update_dvalues(const indices<Dn...>, const N1 &n1, const N2 &n2, N &n) const {
    (update_dvalue<Dn>(n1, n2, n), ...);
  }
};

/// @brief Base class for element-wise unary operations on arrays.
template <class Derived>
struct transform_unary_operation {
  /// @brief Applies the unary operation to an array.
  template <class... T>
  constexpr auto operator()(const array<T...> &c) const {
    return transform(c, c.indices());
  }

 protected:
  /// @brief Retrieves the derived class instance.
  constexpr auto self() const {
    return static_cast<const Derived *>(this);
  }

  /// @brief Helper for transforming each element of the array.
  template <class T, std::size_t... Is>
  constexpr auto transform(const T &c, indices<Is...>) const {
    return array{self()->transform(get<Is>(c))...};
  }
};

/// @brief Base class for element-wise binary operations on arrays.
template <class Derived>
struct transform_binary_operation {
  /// @brief Applies the binary operation to two arrays or array-like objects.
  template <class... T1, class T2>
  constexpr auto operator()(const array<T1...> &c1, const T2 &c2) const {
    return transform(c1, c2, c1.indices());
  }

  template <class T1, class... T2>
  constexpr auto operator()(const T1 &c1, const array<T2...> &c2) const {
    return transform(c1, c2, c2.indices());
  }

  template <class... T1, class... T2>
  constexpr auto operator()(const array<T1...> &c1, const array<T2...> &c2) const {
    return transform(c1, c2, c2.indices());
  }

 protected:
  /// @brief Retrieves the derived class instance.
  constexpr auto self() const {
    return static_cast<const Derived *>(this);
  }

  /// @brief Applies the operation to each pair of elements at the same position. The operands are
  /// the same length: `array_operands` rejects a mismatch at the operator.
  template <class T1, class T2, std::size_t... Is>
  constexpr auto transform(const T1 &c1, const T2 &c2, indices<Is...>) const {
    return array{self()->transform(get<Is>(c1), get<Is>(c2))...};
  }
};

/// @brief Base class for broadcasting operations on arrays and scalars.
template <class Derived>
struct broadcast_operation {
  /// @brief Applies the broadcast operation to an array and a scalar.
  template <class... T1, class T2>
  constexpr auto operator()(const array<T1...> &c1, const T2 &c2) const {
    return transform(c1, c2, c1.indices());
  }

  /// @brief Applies the broadcast operation to a scalar and an array.
  template <class T1, class... T2>
  constexpr auto operator()(const T1 &c1, const array<T2...> &c2) const {
    return transform(c1, c2, c2.indices());
  }

 protected:
  /// @brief Retrieves the derived class instance.
  constexpr auto self() const {
    return static_cast<const Derived *>(this);
  }

  /// @brief Helper for applying the operation across all elements of an array
  /// and a scalar.
  template <class... T1, class T2, std::size_t... Is>
  constexpr auto transform(const array<T1...> &c1, const T2 &c2, indices<Is...>) const {
    return array{self()->transform(get<Is>(c1), c2)...};
  }

  /// @brief Helper for applying the operation across all elements of a scalar
  /// and an array.
  template <class T1, class... T2, std::size_t... Is>
  constexpr auto transform(const T1 &c1, const array<T2...> &c2, indices<Is...>) const {
    return array{self()->transform(c1, get<Is>(c2))...};
  }
};

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_OPERATIONS_BASE_HPP
