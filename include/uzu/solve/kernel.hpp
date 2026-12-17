/// ===============================================================================================
/// @file
///
/// @brief The radial kernel: robustifies an edge's residual, and bounds a gradient.
///
/// Carried over from uzu unchanged in shape - `1 - (1 - z/N)^N` with `z = x^2 / 2s^2` and
/// `N = 2^order`, Tukey's biweight generalised - and made generic over what flows through it:
/// a residual or a sigma may each be a plain value, a dual, or a nested dual, so a learned sigma
/// is differentiated through the kernel like anything else.
///
/// Near zero it is `z`, a plain squared error. It saturates at one, exactly, at
/// `x = sqrt(2N) * s` (5.66 sigma at order 4): past that an outlier contributes nothing and no
/// derivative. Built from squarings only, so it needs nothing from `<cmath>` and stays a constant
/// expression on every compiler.
/// ===============================================================================================
#ifndef UZU_SOLVE_KERNEL_HPP
#define UZU_SOLVE_KERNEL_HPP

#include <cstddef>

#include "uzu/dual/number.hpp"
#include "uzu/dual/operations.hpp"

namespace uzu {
namespace kernel {

/// @brief How many squarings the kernel is built from, so `N = 2^order`.
inline constexpr std::size_t order = 4;

/// @brief `1 - (1 - z/N)^N`, clamped where the base turns negative.
template <class X, class S>
constexpr auto radial(const X& x, const S& s) {
  using dual::operator*, dual::operator-, dual::operator/;

  constexpr double count = static_cast<double>(std::size_t{1} << order);

  const auto scale = 1.0 / (2.0 * count * s * s);
  const auto base = 1.0 - scale * (x * x);

  auto folded = dual::scalar(base) <= 0.0 ? base * 0.0 : base;
  for (std::size_t i = 0; i < order; ++i) {
    folded = folded * folded;
  }

  return 1.0 - folded;
}

/// @brief `sign(g) * radial(g, s)`: a gradient component bounded into (-1, 1), its direction
/// kept. What an algorithm is handed, whichever dimension or scale the gradient came from.
template <class G, class S>
constexpr auto signed_radial(const G& g, const S& s) {
  using dual::operator-;

  const auto magnitude = radial(g, s);
  return dual::scalar(g) < 0.0 ? -magnitude : magnitude;
}

}  // namespace kernel
}  // namespace uzu

#endif  // UZU_SOLVE_KERNEL_HPP
