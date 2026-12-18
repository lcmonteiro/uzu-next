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

#include <array>
#include <cstddef>

#include "uzu/dual/lift.hpp"
#include "uzu/dual/number.hpp"
#include "uzu/dual/operations.hpp"

namespace uzu {
namespace kernel {

/// @brief How many squarings the kernel is built from, so `N = 2^order`.
inline constexpr std::size_t order = 4;

namespace impl {

/// @brief The kernel and its slope on a value @p v, both in @p T: `{radial(v), d radial / d v}`.
///
/// The squarings build `b^N` and, along the way, `b^(N-1) = b * b^2 * ... * b^(N/2)`, which the
/// slope needs: `d/dv [1 - b^N] = N * b^(N-1) * 2 * scale * v`. Past the rejection point the value
/// is one and the slope zero.
/// Without @p Slope only the value is worked out, and the second entry is left at zero.
template <bool Slope = true, class T, class S>
constexpr auto radial_and_slope(const T& v, const S& s) -> std::array<T, 2> {
  using dual::operator*, dual::operator-, dual::operator/;

  constexpr double count = static_cast<double>(std::size_t{1} << order);

  const T scale = dual::lift<T>(1.0 / (2.0 * count * s * s));
  const T base = dual::lift<T>(1.0 - scale * (v * v));
  if (dual::scalar(base) <= 0.0) {
    return {dual::lift<T>(1.0), dual::lift<T>(0.0)};
  }

  T power = base;                // b^(2^i), and b^N once the loop is done
  T below = dual::lift<T>(1.0);  // b^(2^i - 1), and b^(N-1)
  for (std::size_t i = 0; i < order; ++i) {
    if constexpr (Slope) {
      below = dual::lift<T>(below * power);
    }
    power = dual::lift<T>(power * power);
  }

  if constexpr (Slope) {
    return {dual::lift<T>(1.0 - power), dual::lift<T>(count * below * (2.0 * scale * v))};
  } else {
    return {dual::lift<T>(1.0 - power), dual::lift<T>(0.0)};
  }
}

}  // namespace impl

/// @brief `1 - (1 - z/N)^N`, clamped where the base turns negative.
///
/// When the residual @p x is a dual deeper than the sigma @p s - which is every case the fit
/// meets: a seeded residual against a plain sigma, or against a learned one, which sits a level
/// further in - the kernel is a scalar function of `x.value()` as far as `x`'s own derivatives
/// go. So it is worked out once on the value, with its slope, and applied to the derivatives by
/// the chain rule: one multiplication each, rather than the dozen or so the squarings would cost
/// every derivative the residual carries. The result is the same function, differentiated
/// exactly.
template <class X, class S>
constexpr auto radial(const X& x, const S& s) {
  using dual::operator*, dual::operator-, dual::operator/;

  if constexpr (dual::depth_v<X> > dual::depth_v<S>) {
    using T = dual::common_t<typename X::value_type, S>;
    using R = typename X::indices_type::template type<dual::number, T>;
    const auto r = dual::lift<R>(x);
    const auto [f, df] = impl::radial_and_slope(r.value(), s);
    return dual::chain(r, f, df);
  } else if constexpr (dual::depth_v<X> == 0 && dual::depth_v<S> == 0) {
    return impl::radial_and_slope<false>(x, s)[0];
  } else {
    constexpr double count = static_cast<double>(std::size_t{1} << order);

    const auto scale = 1.0 / (2.0 * count * s * s);
    const auto base = 1.0 - scale * (x * x);

    auto folded = dual::scalar(base) <= 0.0 ? base * 0.0 : base;
    for (std::size_t i = 0; i < order; ++i) {
      folded = folded * folded;
    }

    return 1.0 - folded;
  }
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
