/// ===============================================================================================
/// @file
///
/// @brief Learnable parameters: the base, and `uzu::slot<K>(...)`, which gives one the slot a
/// tuner differentiates it at.
/// ===============================================================================================
#ifndef UZU_MODEL_PARAMETER_HPP
#define UZU_MODEL_PARAMETER_HPP

#include <array>
#include <cstddef>
#include <type_traits>

#include "uzu/core/keywords.hpp"

namespace uzu {

/// @brief Base for a learnable parameter: a value the tuner moves between replays.
///
/// The derived class supplies `plus(x, delta)`, the same retraction a node writes: how a step is
/// applied, which is also where a bound or a projection goes (`max(x[0] + d[0], 1e-3)` keeps a
/// sigma positive). It is a template because the tuner calls it with plain values.
///
/// A parameter on its own is a constant wherever it is read. To be learned it is given a slot in
/// the tuner's index space with `uzu::slot<K>(...)`.
///
/// @tparam Derived The derived parameter type.
/// @tparam Value What the value is - a `std::array` of `Dimension` scalars.
/// @tparam Dimension How many numbers the tuner moves it in.
template <class Derived, class Value, std::size_t Dimension>
class parameter : public impl::parameter_tag {
 public:
  using value_type = Value;
  using scalar_type = typename Value::value_type;
  using point = std::array<scalar_type, Dimension>;

  static constexpr std::size_t dimension = Dimension;

  static_assert(
      std::tuple_size_v<Value> == Dimension,
      "a parameter's value and the step that moves it must be the same width");

  /// @brief Builds the parameter from `init` (its starting value) and `sigma` (the scale its
  /// gradient is normalised against), in either order.
  template <impl::keyword_argument... Args>
  explicit constexpr parameter(const Args&... args)
      : value_{impl::find<impl::init_tag>(value_type{}, args...)},
        sigma_{impl::find_all<impl::sigma_tag>(ones(), args...)} {
  }

  constexpr auto value() const -> const value_type& {
    return value_;
  }

  constexpr auto value(const value_type& v) -> void {
    value_ = v;
  }

  constexpr auto sigma() const -> const point& {
    return sigma_;
  }

 protected:
  using base = parameter;

 private:
  static constexpr auto ones() -> point {
    point out{};
    out.fill(scalar_type{1});
    return out;
  }

  value_type value_{};
  point sigma_{};
};

/// @brief A parameter given its slot: dual indices `[Offset, Offset + dimension)`.
///
/// Everything the parameter is - it owns its value - plus where its derivative goes. Reading it
/// through `uzu::value` seeds the value at its slot, so whatever is computed from it carries its
/// derivative. Made by `uzu::slot<K>(...)`.
template <std::size_t Offset, class P>
class keyed : public P {
 public:
  using parameter_type = P;

  static constexpr std::size_t offset = Offset;

  constexpr explicit keyed(const P& p) : P{p} {
  }
};

template <class T>
struct is_keyed : std::false_type {};

template <std::size_t Offset, class P>
struct is_keyed<keyed<Offset, P>> : std::true_type {};

template <class T>
inline constexpr bool is_keyed_v = is_keyed<std::remove_cvref_t<T>>::value;

/// @brief Makes @p p learnable, its derivative at dual indices `[K, K + dimension)`.
///
///     auto lane_sigma = uzu::slot<0>(deviation(init = {0.5}, sigma = {0.1}));
///     auto width_bias = uzu::slot<1>(scale(init = {0.0}, sigma = {0.1}));
///     auto tuner = uzu::tuner{gradient{lr = 1e-2}, lane_sigma, width_bias};
///     auto p = problem{lane_sigma, width_bias};
///
/// `K` is the first slot: a 2-D parameter at `slot<4>` takes 4 and 5. Slots only have to be
/// distinct among the parameters one tuner learns - the tuner checks - and never compete with a
/// graph's node indices, which sit on another level of the dual.
template <std::size_t K, impl::parameter_like P>
  requires(!is_keyed_v<P>)
constexpr auto slot(const P& p) -> keyed<K, P> {
  return keyed<K, P>{p};
}

}  // namespace uzu

#endif  // UZU_MODEL_PARAMETER_HPP
