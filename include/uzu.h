/// ===============================================================================================
/// @file
///
/// @brief uzu-next: one factor-graph problem, fitted online and tuned offline.
///
/// The node, edge and parameter bases, the graph, the algorithms, the tuner, and the keyword
/// vocabulary they are built from. `uzu::max`, `uzu::sqrt` and friends work on plain values and
/// on duals alike, for writing `plus` and `error`.
/// ===============================================================================================
#ifndef UZU_H
#define UZU_H

#include <cmath>

#include "uzu/core/entries.hpp"              // IWYU pragma: export
#include "uzu/core/keywords.hpp"             // IWYU pragma: export
#include "uzu/core/layout.hpp"               // IWYU pragma: export
#include "uzu/dual.hpp"                      // IWYU pragma: export
#include "uzu/model/edge.hpp"                // IWYU pragma: export
#include "uzu/model/node.hpp"                // IWYU pragma: export
#include "uzu/model/parameter.hpp"           // IWYU pragma: export
#include "uzu/model/value.hpp"               // IWYU pragma: export
#include "uzu/solve/algorithm/gradient.hpp"  // IWYU pragma: export
#include "uzu/solve/algorithm/momentum.hpp"  // IWYU pragma: export
#include "uzu/solve/algorithm/rprop.hpp"     // IWYU pragma: export
#include "uzu/solve/graph.hpp"               // IWYU pragma: export
#include "uzu/solve/kernel.hpp"              // IWYU pragma: export
#include "uzu/tune/tuner.hpp"                // IWYU pragma: export

namespace uzu {

using dual::abs;
using dual::max;
using dual::min;

#define UZU_FORWARD_FUNCTION(name)  \
  template <class T>                \
  constexpr auto name(const T& x) { \
    using std::name;                \
    return name(x);                 \
  }

UZU_FORWARD_FUNCTION(sqrt)
UZU_FORWARD_FUNCTION(exp)
UZU_FORWARD_FUNCTION(log)
UZU_FORWARD_FUNCTION(sin)
UZU_FORWARD_FUNCTION(cos)

#undef UZU_FORWARD_FUNCTION

template <class A, class B>
constexpr auto pow(const A& a, const B& b) {
  using std::pow;
  return pow(a, b);
}

}  // namespace uzu

#endif  // UZU_H
