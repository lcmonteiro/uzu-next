/// ===============================================================================================
/// @file
///
/// @brief `uzu::value(x)`: reading something that is either a plain value or a parameter.
///
/// This is what lets a problem be written once. Inside an edge, `uzu::value(bias)[0]` is a
/// `double` when `bias` is a `std::array` - the online case, at no cost - and a dual seeded at
/// the parameter's slot when `bias` is a keyed parameter, so the residual carries its derivative.
/// ===============================================================================================
#ifndef UZU_MODEL_VALUE_HPP
#define UZU_MODEL_VALUE_HPP

#include <array>
#include <cstddef>

#include "uzu/core/keywords.hpp"
#include "uzu/dual/seed.hpp"
#include "uzu/model/parameter.hpp"

namespace uzu {

/// @brief A plain value reads as itself.
template <class T, std::size_t N>
constexpr auto value(const std::array<T, N>& x) -> const std::array<T, N>& {
  return x;
}

/// @brief A keyed parameter reads as duals seeded over its own slot.
template <std::size_t Offset, class P>
constexpr auto value(const keyed<Offset, P>& p) {
  return dual::seed<Offset>(p.value());
}

/// @brief A parameter with no slot is a constant.
template <impl::parameter_like P>
requires(!is_keyed_v<P>)
constexpr auto value(const P& p) -> const auto& {
  return p.value();
}

}  // namespace uzu

#endif  // UZU_MODEL_VALUE_HPP
