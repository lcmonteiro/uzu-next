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

namespace dual {

template <class T, std::size_t... Dn>
struct number;

/// @brief A plain value a number combines with: any arithmetic type but `bool`.
///
/// An operation converts it to the number's own scalar type first, so `n * 2` means `n * 2.0` and a
/// `float` number stays a `float` number. `bool` is left out because `n + true` is a mistake far
/// more often than it is a 1.
template <class S>
concept scalar = std::is_arithmetic_v<S> && !std::is_same_v<S, bool>;

namespace impl {
/// @brief Whether an @p S converts to a @p T: a scalar does to anything, and a number to one of the
/// same level that carries all of its indices, or to one that nests such a number.
template <class S, class T>
struct is_convertible : std::bool_constant<scalar<S>> {};

template <class S, std::size_t... Ds, class T, std::size_t... Dn>
struct is_convertible<number<S, Ds...>, number<T, Dn...>>
    : std::bool_constant<
          (std::is_same_v<S, T> && (number<T, Dn...>::template carries<Ds> && ...)) ||
          is_convertible<number<S, Ds...>, T>::value> {};
}  // namespace impl

/// @brief A type `static_cast<T>` takes, @p T being a plain type or a number of any depth. The
/// result depends on what the value given depends on, and on nothing else.
template <class S, class T>
concept convertible_to = impl::is_convertible<S, T>::value;

/// @brief A value and its derivatives with respect to the variables `Dn...`, one per index.
///
/// `T` may itself be a number, and then every derivative is differentiated in turn:
/// `number<number<double, 7>, 0>` carries `d/dx0`, and `d/dx7` of both the value and of `d/dx0`.
/// The two levels are separate, so an index may be used at both without the two being confused.
///
/// A number depends on nothing until told otherwise: `T{2.0}` has every derivative at zero, just as
/// a plain `2.0` would. What is differentiated by is made with #variable.
template <class T, std::size_t... Dn>
struct number {
  using value_type = T;

  /// @brief How many derivatives it carries: one per index in `Dn`.
  static constexpr std::size_t size = sizeof...(Dn);

  /// @brief Whether it carries index @p D.
  template <std::size_t D>
  static constexpr bool carries = ((D == Dn) || ...);

  /// @brief Zero, and every derivative zero.
  constexpr number() = default;

  /// @brief @p value, every derivative zero: it depends on none of the indices.
  template <convertible_to<T> S>
  constexpr explicit number(const S &value) : value_{static_cast<T>(value)} {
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
  constexpr number(const number<T, Ds...> &other) : value_{other.value()} {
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
  /// @brief The stored value.
  T value_{};

  /// @brief Flat derivative storage, one slot per index in Dn.
  ///
  /// Each is written out: over a nested `T`, GCC 13 rejects a plain `{}` in a constant expression.
  std::array<T, sizeof...(Dn)> dvalues_{((void)Dn, T{})...};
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

/// @brief The variable @p D of a @p T: it holds @p from, varies along index @p D and no other.
///
///     using t = dual::number<double, 0, 1>;
///     auto noise = dual::variable<t, 0>(0.5);
///     auto bias = dual::variable<t, 1>(0.0);
///
/// Of a nested number, @p D is an index of the outer level, and @p from may be a number the value
/// nests.
template <class T, std::size_t D, class S>
  requires(T::template carries<D>) && convertible_to<S, typename T::value_type>
constexpr auto variable(const S &from) -> T {
  auto out = T{from};
  out.template dvalue<D>(typename T::value_type{1});
  return out;
}

/// @brief The derivative of @p x by index @p D.
template <std::size_t D, class T, std::size_t... Dn>
constexpr auto dvalue(const number<T, Dn...> &x) -> const T & {
  return x.template dvalue<D>();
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

template <class T, std::size_t... Ds, convertible_to<T> S>
constexpr auto operator==(const number<T, Ds...> &n, const S &s) -> bool {
  return n.value() == s;
}

template <class T, std::size_t... D1, std::size_t... D2>
constexpr auto operator<=>(const number<T, D1...> &n1, const number<T, D2...> &n2) {
  return n1.value() <=> n2.value();
}

template <class T, std::size_t... Ds, convertible_to<T> S>
constexpr auto operator<=>(const number<T, Ds...> &n, const S &s) {
  return n.value() <=> s;
}

}  // namespace dual

#endif  // UZU_FOUNDATION_DUAL_NUMBER_HPP
