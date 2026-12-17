/// ===============================================================================================
/// @file
///
/// @brief dual::number: a value and its derivatives along a sparse, compile-time set of indices.
///
/// Vendored from uzu (itself from library-dual) and changed in three ways:
///
///   - derivatives start at **zero**, so a constant is `number{v}` and a seed says so explicitly;
///   - the value type may itself be a number, so duals nest: `number<number<double, θ...>, n...>`
///     carries derivatives along `n` whose entries are themselves differentiated along `θ`;
///   - there is no implicit conversion to the value. `dual::scalar(x)` reads the innermost value
///     out of any depth, and keeps overload resolution from wandering through conversions.
/// ===============================================================================================
#ifndef UZU_DUAL_NUMBER_HPP
#define UZU_DUAL_NUMBER_HPP

#include <array>
#include <cstddef>
#include <type_traits>

#include "uzu/dual/indices.hpp"

namespace dual {

/// @brief Converts @p from to @p To, adding zero derivatives where @p To carries more. Defined in
/// lift.hpp; declared here so that `+=` can take an operand of a lower depth.
template <class To, class From>
constexpr auto lift(const From& from) -> To;

template <class T>
struct depth;

/// @brief A value of type @p T with one derivative per index in @p Dn.
template <class T, std::size_t... Dn>
struct number {
  using value_type = T;
  using indices_type = indices<Dn...>;

  static constexpr std::size_t size = sizeof...(Dn);

  constexpr number() = default;

  /// @brief A constant: every derivative is zero.
  constexpr explicit number(const T& value) : value_{value} {
  }

  /// @brief Every derivative set to @p dvalue.
  constexpr number(const T& value, const T& dvalue)
      : value_{value}, dvalues_{{((void)Dn, dvalue)...}} {
  }

  /// @brief Widens a number carrying a subset of these indices; the rest stay zero.
  template <std::size_t... Ds>
  constexpr number(const number<T, Ds...>& other) : value_{other.value()} {
    (dvalue<Ds>(other.template dvalue<Ds>()), ...);
  }

  /// @brief Adds @p other in place. Only the indices @p other carries are touched, and each must
  /// be one this number carries too. A shallower @p other is a constant here, added to the value.
  template <class U, std::size_t... Ds>
  constexpr auto operator+=(const number<U, Ds...>& other) -> number& {
    if constexpr (depth<number<U, Ds...>>::value < depth<number>::value) {
      value_ += lift<T>(other);
    } else {
      value_ += lift<T>(other.value());
      (dvalue<Ds>(dvalue<Ds>() + lift<T>(other.template dvalue<Ds>())), ...);
    }
    return *this;
  }

  /// @brief Subtracts @p other in place, the same way `+=` adds it.
  template <class U, std::size_t... Ds>
  constexpr auto operator-=(const number<U, Ds...>& other) -> number& {
    if constexpr (depth<number<U, Ds...>>::value < depth<number>::value) {
      value_ -= lift<T>(other);
    } else {
      value_ -= lift<T>(other.value());
      (dvalue<Ds>(dvalue<Ds>() - lift<T>(other.template dvalue<Ds>())), ...);
    }
    return *this;
  }

  constexpr auto value() const -> const T& {
    return value_;
  }

  constexpr void value(const T& value) {
    value_ = value;
  }

  /// @brief Whether index @p D is carried.
  template <std::size_t D>
  static constexpr bool carries = ((D == Dn) || ...);

  template <std::size_t D>
  constexpr auto dvalue() const -> const T& {
    static_assert(carries<D>, "index is not tracked by this number");
    return dvalues_[index_of(D)];
  }

  template <std::size_t D>
  constexpr void dvalue(const T& value) {
    static_assert(carries<D>, "index is not tracked by this number");
    dvalues_[index_of(D)] = value;
  }

 private:
  /// @brief Storage position of index @p d. Every caller passes a template parameter, so the scan
  /// folds to a constant.
  static constexpr auto index_of(std::size_t d) -> std::size_t {
    constexpr std::array<std::size_t, sizeof...(Dn)> keys{Dn...};
    for (std::size_t i = 0; i < keys.size(); ++i) {
      if (keys[i] == d) {
        return i;
      }
    }
    return sizeof...(Dn);
  }

  T value_{};
  std::array<T, sizeof...(Dn)> dvalues_{};
};

template <class T>
struct is_number : std::false_type {};

template <class T, std::size_t... Ds>
struct is_number<number<T, Ds...>> : std::true_type {};

template <class T>
inline constexpr bool is_number_v = is_number<std::remove_cvref_t<T>>::value;

/// @brief An arithmetic value or a number: what the operators take.
template <class T>
concept number_like = std::is_arithmetic_v<std::remove_cvref_t<T>> || is_number_v<T>;

/// @brief How many levels of number wrap the innermost arithmetic value. Zero for a plain value.
template <class T>
struct depth : std::integral_constant<std::size_t, 0> {};

template <class T, std::size_t... Ds>
struct depth<number<T, Ds...>> : std::integral_constant<std::size_t, 1 + depth<T>::value> {};

template <class T>
inline constexpr std::size_t depth_v = depth<std::remove_cvref_t<T>>::value;

/// @brief The innermost value, at any depth.
template <class T>
constexpr auto scalar(const T& x) {
  if constexpr (is_number_v<T>) {
    return scalar(x.value());
  } else {
    return x;
  }
}

}  // namespace dual

#endif  // UZU_DUAL_NUMBER_HPP
