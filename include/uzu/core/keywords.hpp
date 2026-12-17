/// ===============================================================================================
/// @file
///
/// @brief Named arguments, so that a node, an edge, a parameter or an algorithm is built from what
/// its values mean rather than from the order they are written in.
///
///     pose p{init = {0.0, 0.0}, sigma = {0.01}};
///     lane e{sigma = lane_sigma};                // a std::array, or a parameter by reference
///     graph.fit(iterations = 5);
/// ===============================================================================================
#ifndef UZU_CORE_KEYWORDS_HPP
#define UZU_CORE_KEYWORDS_HPP

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace uzu {
namespace impl {

struct init_tag;
struct sigma_tag;
struct lr_tag;
struct beta_tag;
struct iterations_tag;

/// @brief What every parameter derives from, so a keyword can tell one apart from a value.
struct parameter_tag {};

template <class T>
concept parameter_like = std::derived_from<std::remove_cvref_t<T>, parameter_tag>;

/// @brief A keyword given values: copied in.
template <class Tag, class T, std::size_t N>
struct argument {
  using tag_type = Tag;
  using value_type = T;

  static constexpr std::size_t size = N;

  std::array<T, N> values;
};

/// @brief A keyword given a parameter: held by reference, so the receiver sees it change.
template <class Tag, class P>
struct reference {
  using tag_type = Tag;
  using target_type = P;

  const P* target;
};

/// @brief A keyword. Assigning to it produces the argument it names.
///
/// Taking a braced list as a reference to a raw array is what makes `init = {1.0, 1.0}` work: a
/// braced list cannot deduce a std::array, but it binds to `const T (&)[N]` and carries its
/// length with it.
template <class Tag>
struct keyword {
  template <class T, std::size_t N>
  constexpr auto operator=(const T (&values)[N]) const {
    return argument<Tag, T, N>{std::to_array(values)};
  }

  template <class T, std::size_t N>
  constexpr auto operator=(const std::array<T, N>& values) const {
    return argument<Tag, T, N>{values};
  }

  template <class T>
    requires std::is_arithmetic_v<T>
  constexpr auto operator=(T value) const {
    return argument<Tag, T, 1>{{value}};
  }

  template <parameter_like P>
  constexpr auto operator=(const P& target) const {
    return reference<Tag, P>{&target};
  }
};

template <class T>
struct is_argument : std::false_type {};

template <class Tag, class T, std::size_t N>
struct is_argument<argument<Tag, T, N>> : std::true_type {};

template <class Tag, class P>
struct is_argument<reference<Tag, P>> : std::true_type {};

/// @brief Constrains keyword constructors, so they never compete with the copy constructor.
template <class T>
concept keyword_argument = is_argument<std::decay_t<T>>::value;

template <class Tag, class Argument>
constexpr bool tagged = std::is_same_v<Tag, typename std::decay_t<Argument>::tag_type>;

/// @brief The values given to @p Tag, or @p fallback. The count must match exactly.
template <class Tag, class T, std::size_t N>
constexpr auto find(const std::array<T, N>& fallback) {
  return fallback;
}

template <class Tag, class T, std::size_t N, class Argument, class... Rest>
constexpr auto find(const std::array<T, N>& fallback, const Argument& head, const Rest&... rest) {
  if constexpr (tagged<Tag, Argument>) {
    static_assert(std::decay_t<Argument>::size == N, "keyword given the wrong number of values");
    (void)fallback;
    std::array<T, N> out{};
    for (std::size_t i = 0; i < N; ++i) {
      out[i] = static_cast<T>(head.values[i]);
    }
    return out;
  } else {
    return find<Tag>(fallback, rest...);
  }
}

/// @brief Copies @p given into @p N slots, broadcasting a single value across them all.
template <class T, std::size_t N, class U, std::size_t M>
constexpr auto broadcast(const std::array<U, M>& given) -> std::array<T, N> {
  static_assert(M == 1 || M == N, "a keyword takes one value per slot, or a single one for all");

  std::array<T, N> out{};
  for (std::size_t i = 0; i < N; ++i) {
    out[i] = static_cast<T>(given[M == 1 ? 0 : i]);
  }
  return out;
}

/// @brief The values given to @p Tag spread over the fallback's width, or the fallback.
template <class Tag, class T, std::size_t N>
constexpr auto find_all(const std::array<T, N>& fallback) {
  return fallback;
}

template <class Tag, class T, std::size_t N, class Argument, class... Rest>
constexpr auto find_all(
    const std::array<T, N>& fallback, const Argument& head, const Rest&... rest) {
  if constexpr (tagged<Tag, Argument>) {
    (void)fallback;
    return broadcast<T, N>(head.values);
  } else {
    return find_all<Tag>(fallback, rest...);
  }
}

/// @brief A single value given to @p Tag, in the fallback's type, or the fallback.
template <class Tag, class T, class... Args>
constexpr auto find_one(T fallback, const Args&... args) {
  return static_cast<T>(find<Tag>(std::array<T, 1>{fallback}, args...)[0]);
}

/// @brief The parameter @p Tag was given by reference.
template <class Tag, class P>
constexpr auto find_reference() -> const P* {
  static_assert(sizeof(P) == 0, "this takes its value from a parameter: pass `keyword = param`");
  return nullptr;
}

template <class Tag, class P, class Argument, class... Rest>
constexpr auto find_reference(const Argument& head, const Rest&... rest) -> const P* {
  if constexpr (tagged<Tag, Argument>) {
    static_assert(
        std::is_same_v<typename std::decay_t<Argument>::target_type, P>,
        "keyword given a parameter of a different type than the one declared");
    return head.target;
  } else {
    return find_reference<Tag, P>(rest...);
  }
}

}  // namespace impl

inline constexpr impl::keyword<impl::init_tag> init{};
inline constexpr impl::keyword<impl::sigma_tag> sigma{};
inline constexpr impl::keyword<impl::lr_tag> lr{};
inline constexpr impl::keyword<impl::beta_tag> beta{};
inline constexpr impl::keyword<impl::iterations_tag> iterations{};

}  // namespace uzu

#endif  // UZU_CORE_KEYWORDS_HPP
