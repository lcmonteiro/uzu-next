/// ===============================================================================================
/// @file
///
/// @brief The edge base: a constraint between nodes, scored as an error.
/// ===============================================================================================
#ifndef UZU_MODEL_EDGE_HPP
#define UZU_MODEL_EDGE_HPP

#include <array>
#include <cstddef>
#include <type_traits>

#include "uzu/core/keywords.hpp"
#include "uzu/model/value.hpp"

namespace uzu {
namespace impl {

template <class T>
struct is_std_array : std::false_type {};

template <class T, std::size_t N>
struct is_std_array<std::array<T, N>> : std::true_type {};

}  // namespace impl

/// @brief Base for an edge scoring one constraint.
///
/// The derived class supplies `error`, taking one estimate per node it links and returning
/// `Dimension` residuals. It is a template: the graph hands it `std::array`s of duals.
///
/// The sigmas weigh the residuals, one per residual or one for all. They are either values -
/// `sigma = {0.2}` - or a parameter, `sigma = noise`, when they are to be learned. Which one is
/// part of the type, through @p Sigma, so the online edge carries plain numbers and nothing more.
///
/// @tparam Derived The derived edge type.
/// @tparam Measurement What the edge is scored against, a `std::array`.
/// @tparam Dimension How many residuals `error` returns.
/// @tparam Sigma Where the sigmas come from: a `std::array` of values (the default), or a
/// parameter type, held by reference.
template <
    class Derived, class Measurement, std::size_t Dimension,
    class Sigma = std::array<double, Dimension>>
class edge {
 public:
  using measurement_type = Measurement;
  using value_type = typename Measurement::value_type;

  static constexpr std::size_t dimension = Dimension;

  /// @brief Whether the sigmas are a parameter's.
  static constexpr bool learned_sigma = !impl::is_std_array<Sigma>::value;

  /// @brief Builds an edge from `init` (the measurement) and `sigma`, in either order. Either
  /// may be left out, except a parameter sigma: the measurement then starts zeroed, and value
  /// sigmas at one.
  template <impl::keyword_argument... Args>
  explicit constexpr edge(const Args&... args)
      : measurement_{impl::find<impl::init_tag>(measurement_type{}, args...)},
        sigma_{sigma_from(args...)} {
  }

  /// @brief The sigmas, one per residual: plain values, or the parameter's as `uzu::value`
  /// reads it.
  constexpr auto sigma() const {
    if constexpr (learned_sigma) {
      return spread(uzu::value(*sigma_));
    } else {
      return sigma_;
    }
  }

  constexpr auto measurement() const -> const measurement_type& {
    return measurement_;
  }

  constexpr auto measurement(const measurement_type& value) -> void {
    measurement_ = value;
  }

  /// @brief Whether this edge counts. A disabled edge is not evaluated at all.
  constexpr auto enabled() const -> bool {
    return enabled_;
  }

  constexpr auto enable() -> void {
    enabled_ = true;
  }

  constexpr auto disable() -> void {
    enabled_ = false;
  }

 protected:
  using base = edge;

 private:
  using sigma_storage =
      std::conditional_t<learned_sigma, const Sigma*, std::array<value_type, Dimension>>;

  template <class... Args>
  static constexpr auto sigma_from(const Args&... args) -> sigma_storage {
    if constexpr (learned_sigma) {
      return impl::find_reference<impl::sigma_tag, Sigma>(args...);
    } else {
      std::array<value_type, Dimension> ones{};
      ones.fill(value_type{1});
      return impl::find_all<impl::sigma_tag>(ones, args...);
    }
  }

  template <class T, std::size_t M>
  static constexpr auto spread(const std::array<T, M>& given) -> std::array<T, Dimension> {
    static_assert(M == 1 || M == Dimension, "a sigma parameter has one value per residual, or one");
    std::array<T, Dimension> out{};
    for (std::size_t i = 0; i < Dimension; ++i) {
      out[i] = given[M == 1 ? 0 : i];
    }
    return out;
  }

  measurement_type measurement_{};
  sigma_storage sigma_{};
  bool enabled_{true};
};

}  // namespace uzu

#endif  // UZU_MODEL_EDGE_HPP
