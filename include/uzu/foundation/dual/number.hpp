/// ===============================================================================================
/// @file
///
/// @brief Defines the dual::number class template and its associated utilities.
/// ===============================================================================================
#ifndef UZU_FOUNDATION_DUAL_NUMBER_HPP
#define UZU_FOUNDATION_DUAL_NUMBER_HPP

#include <array>
#include <compare>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace dual {

/// @brief @p from as a constant of type @p T: a value nothing carried by @p T depends on, beyond
/// what @p from already says. Defined below, once `number` is.
template <class T, class S>
constexpr auto lift(const S &from) -> T;

/// @brief A value and its derivatives with respect to the variables `Dn...`, one per index.
///
/// `T` may itself be a number, and then every derivative is differentiated in turn:
/// `number<number<double, 7>, 0>` carries `d/dx0`, and `d/dx7` of both the value and of `d/dx0`.
/// The two levels are separate, so an index may be used at both without the two being confused.
/// To get a constant of such a type write `lift<T>(2.0)`, never `T{2.0}`: a number built from a
/// value alone is a fresh variable, with its derivatives seeded at one.
template <class T, std::size_t... Dn>
struct number {
  using value_type = T;

  /// @brief How many derivatives it carries: one per index in `Dn`.
  static constexpr std::size_t size = sizeof...(Dn);

  /// @brief Whether it carries index @p D.
  template <std::size_t D>
  static constexpr bool carries = ((D == Dn) || ...);

  /// @brief A value of zero, every derivative seeded at one.
  constexpr explicit number() = default;

  /// @brief @p value, every derivative seeded at one: a fresh variable for each index.
  constexpr explicit number(const T &value) : value_{value} {
  }

  /// @brief @p value, every derivative set to @p dvalue.
  constexpr explicit number(const T &value, const T dvalue)
      : value_{value}, dvalues_{{((void)Dn, dvalue)...}} {
  }

  /// @brief Widens @p other to this number's indices: its value and its derivatives are copied,
  /// and every index it does not carry reads zero - it does not depend on them.
  ///
  /// Each of @p other's indices must be one this number carries too, so nothing is ever dropped.
  template <std::size_t... Ds>
  constexpr number(const number<T, Ds...> &other)
      : value_{other.value()}, dvalues_{((void)Dn, zero)...} {
    (dvalue<Ds>(other.template dvalue<Ds>()), ...);
  }

  /// @brief Adds @p other in place: its value, and each of its derivatives into the slot of the
  /// same index. Only the indices @p other carries are touched, and each must be one this number
  /// carries too.
  template <std::size_t... Ds>
  constexpr auto operator+=(const number<T, Ds...> &other) -> number & {
    value_ += other.value();
    (dvalue<Ds>(dvalue<Ds>() + other.template dvalue<Ds>()), ...);
    return *this;
  }

  /// @brief Subtracts @p other in place, the same way `+=` adds it: only the indices @p other
  /// carries are touched, and each must be one this number carries too.
  template <std::size_t... Ds>
  constexpr auto operator-=(const number<T, Ds...> &other) -> number & {
    value_ -= other.value();
    (dvalue<Ds>(dvalue<Ds>() - other.template dvalue<Ds>()), ...);
    return *this;
  }

  /// @brief Explicit conversion to the stored scalar value. Explicit so that a call such as
  /// `std::sin(n)` is an error rather than a silent conversion that drops the derivatives.
  constexpr explicit operator const T &() const {
    return value_;
  }

  /// @brief Returns the stored scalar value.
  constexpr auto value() const -> const auto & {
    return value_;
  }

  /// @brief Sets the stored scalar value.
  constexpr void value(const T &value) {
    value_ = value;
  }

  /// @brief Retrieves the value of the D-th associated derivative.
  /// @tparam D The derivative index to retrieve (must be in Dn...).
  template <std::size_t D>
  constexpr auto dvalue() const -> const auto & {
    static_assert(index_of(D) != npos, "index is not tracked by this number");
    constexpr std::size_t at = index_of(D);
    return dvalues_[at];
  }

  /// @brief Sets the value of the D-th associated derivative.
  /// @tparam D The derivative index to set (must be in Dn...).
  template <std::size_t D>
  constexpr void dvalue(const T &value) {
    static_assert(index_of(D) != npos, "index is not tracked by this number");
    constexpr std::size_t at = index_of(D);
    dvalues_[at] = value;
  }

 protected:
  /// @brief Marker for "index not tracked by this number".
  static constexpr std::size_t npos = static_cast<std::size_t>(-1);

  /// @brief Storage position of derivative index @p d, or #npos if absent.
  ///
  /// Every call site passes a template parameter and binds the result to a `constexpr` local, so
  /// the scan is folded to a constant and never reaches the generated code. A hand-written loop
  /// and a sentinel, rather than `std::find` and `std::optional`, because both compile measurably
  /// slower here; see `docs/dual-storage.md`.
  static constexpr std::size_t index_of(std::size_t d) {
    constexpr std::array<std::size_t, sizeof...(Dn)> keys{Dn...};
    for (std::size_t i = 0; i < keys.size(); ++i) {
      if (keys[i] == d) {
        return i;
      }
    }

    return npos;
  }

 private:
  /// @brief Seed given to a derivative that is not explicitly set.
  static constexpr T one = lift<T>(1);

  /// @brief What a number holds until told otherwise, and the derivative of a constant.
  static constexpr T zero = lift<T>(0);

  /// @brief The stored value.
  T value_ = zero;

  /// @brief Flat derivative storage, one slot per index in Dn.
  std::array<T, sizeof...(Dn)> dvalues_{((void)Dn, one)...};
};

/// @brief Whether @p T is a `dual::number`.
template <class T>
struct is_number : std::false_type {};

template <class T, std::size_t... Ds>
struct is_number<number<T, Ds...>> : std::true_type {};

/// @brief Helper variable template for is_number.
template <class T>
constexpr bool is_number_v = is_number<T>::value;

/// @brief Trait to detect arithmetic types and number specializations.
template <class T>
struct is_number_like : std::is_arithmetic<T> {};

/// @brief Trait specialization for number<T, Ds...>.
template <class T, std::size_t... Ds>
struct is_number_like<number<T, Ds...>> : std::true_type {};

/// @brief Helper variable template for is_number_like.
template <class T>
constexpr bool is_number_like_v = is_number_like<T>::value;

/// @brief A plain value a number combines with: any arithmetic type but `bool`.
///
/// An operation converts it to the number's own scalar type first, so `n * 2` means `n * 2.0` and a
/// `float` number stays a `float` number. `bool` is left out because `n + true` is a mistake far
/// more often than it is a 1.
template <class S>
concept scalar = std::is_arithmetic_v<S> && !std::is_same_v<S, bool>;

namespace impl {
/// @brief Whether an @p S lifts to a @p T: a scalar does to anything, and a number to one of the
/// same level that carries all of its indices, or to one that nests such a number.
template <class S, class T>
struct is_liftable : std::bool_constant<scalar<S>> {};

template <class S, std::size_t... Ds, class T, std::size_t... Dn>
struct is_liftable<number<S, Ds...>, number<T, Dn...>>
    : std::bool_constant<
          (std::is_same_v<S, T> && (number<T, Dn...>::template carries<Ds> && ...)) ||
          is_liftable<number<S, Ds...>, T>::value> {};
}  // namespace impl

/// @brief A type whose values `lift<T>` takes.
template <class S, class T>
concept liftable_to = impl::is_liftable<S, T>::value;

template <class T, class S>
constexpr auto lift(const S &from) -> T {
  static_assert(liftable_to<S, T>, "lifting to a type that cannot hold every derivative given");
  if constexpr (!is_number_v<T>) {
    return static_cast<T>(from);
  } else if constexpr (liftable_to<S, typename T::value_type>) {
    using inner = typename T::value_type;
    return T(lift<inner>(from), lift<inner>(0));
  } else {
    return T(from);
  }
}

/// @brief The variable @p D of a @p T: it holds @p from, varies along index @p D and no other.
///
///     using t = dual::number<double, 0, 1>;
///     auto noise = dual::variable<t, 0>(0.5);
///     auto bias = dual::variable<t, 1>(0.0);
///
/// `t{0.5}` is not that: it is seeded along both indices at once. Of a nested number, @p D is an
/// index of the outer level, and @p from may be a number the value nests.
template <class T, std::size_t D, class S>
  requires(T::template carries<D>) && liftable_to<S, typename T::value_type>
constexpr auto variable(const S &from) -> T {
  auto out = lift<T>(from);
  out.template dvalue<D>(lift<typename T::value_type>(1));
  return out;
}

/// @brief An array with every element the constant @p from, lifted.
///
/// `Array{}` is not that for dual numbers: like any made from a value alone, its elements would
/// be seeded.
/// @tparam Array A `std::array`, or a type built from its elements in braces like one.
template <class Array, class S>
constexpr auto filled(const S &from) -> Array {
  using value_type = typename Array::value_type;
  return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    return Array{((void)Is, lift<value_type>(from))...};
  }(std::make_index_sequence<std::tuple_size_v<Array>>{});
}

/// @brief Numbers compare by value, with each other and with a constant on either side - a scalar,
/// or a number the value nests - so that a residual can branch: `x > 0.0 ? x : -x`.
///
/// The derivatives take no part, not even in `==`: two numbers that are equal here may still
/// differ in them. The other operators, and the scalar on the left, are rewritten by the compiler
/// from these four.
template <class T, std::size_t... D1, std::size_t... D2>
constexpr auto operator==(const number<T, D1...> &n1, const number<T, D2...> &n2) -> bool {
  return n1.value() == n2.value();
}

template <class T, std::size_t... Ds, liftable_to<T> S>
constexpr auto operator==(const number<T, Ds...> &n, const S &s) -> bool {
  return n.value() == s;
}

template <class T, std::size_t... D1, std::size_t... D2>
constexpr auto operator<=>(const number<T, D1...> &n1, const number<T, D2...> &n2) {
  return n1.value() <=> n2.value();
}

template <class T, std::size_t... Ds, liftable_to<T> S>
constexpr auto operator<=>(const number<T, Ds...> &n, const S &s) {
  return n.value() <=> s;
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_NUMBER_HPP
