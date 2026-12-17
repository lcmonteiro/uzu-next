/// ===============================================================================================
/// @file
///
/// @brief The node base: an estimate the graph is free to move.
/// ===============================================================================================
#ifndef UZU_MODEL_NODE_HPP
#define UZU_MODEL_NODE_HPP

#include <array>
#include <cstddef>
#include <tuple>

#include "uzu/core/keywords.hpp"

namespace uzu {

/// @brief Base for a node holding an estimate the fit may move.
///
/// The derived class supplies `plus(x, delta)`, the retraction: how a step is applied to an
/// estimate. It takes the estimate as an argument rather than reading its own, because the fit
/// calls it with the estimate as a dual when it is tracking derivatives - so write it as a
/// template, and return `std::array{...}` of whatever the arithmetic gives.
///
/// The estimate itself stays a plain `std::array` of scalars in both modes, so reading it is
/// the same online and offline.
///
/// @tparam Derived The derived node type.
/// @tparam Estimation What the estimate is - a `std::array` of `Dimension` scalars.
/// @tparam Dimension How many numbers the graph moves this node in.
template <class Derived, class Estimation, std::size_t Dimension>
class node {
 public:
  using estimation_type = Estimation;
  using value_type = typename Estimation::value_type;
  using point = std::array<value_type, Dimension>;

  static constexpr std::size_t dimension = Dimension;

  static_assert(
      std::tuple_size_v<Estimation> == dimension,
      "an estimate and the step that moves it must be the same width");

  /// @brief Builds a node from `init` (the starting estimate) and `sigma` (the scale its gradient
  /// is normalised against, one per dimension or one for all), in either order.
  template <impl::keyword_argument... Args>
  explicit constexpr node(const Args&... args)
      : estimation_{impl::find<impl::init_tag>(estimation_type{}, args...)},
        sigma_{impl::find_all<impl::sigma_tag>(ones(), args...)} {
  }

  constexpr auto estimation() const -> const estimation_type& {
    return estimation_;
  }

  constexpr auto estimation(const estimation_type& value) -> void {
    estimation_ = value;
  }

  constexpr auto sigma() const -> const point& {
    return sigma_;
  }

  /// @brief Whether the fit may move this node. A disabled node is held where it is; edges still
  /// read it, as a constant.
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
  using base = node;

 private:
  static constexpr auto ones() -> point {
    point out{};
    out.fill(value_type{1});
    return out;
  }

  estimation_type estimation_{};
  point sigma_{};
  bool enabled_{true};
};

}  // namespace uzu

#endif  // UZU_MODEL_NODE_HPP
