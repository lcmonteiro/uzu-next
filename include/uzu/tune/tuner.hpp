/// ===============================================================================================
/// @file
///
/// @brief The tuner: learns parameters by differentiating the online fit itself.
///
///     auto noise = uzu::slot<0>(deviation(init = {0.5}));
///     auto bias = uzu::slot<1>(scale(init = {0.0}));
///     auto tuner = uzu::tuner{gradient{lr = 1e-2}, noise, bias};   // keeps references
///
///     for (const auto &recording : recordings) {
///       auto p = problem{noise, bias};
///       auto run = tuner.track(p.graph());           // one or more graphs
///       for (const auto &[m, gt] : recording) {
///         p.measure(m);
///         run.fit(iterations = 5);                    // the online budget, exactly
///         run.loss([&](auto at) { ... at(p.p1) ... }); // at(node): its estimate, with tangent
///       }
///       tuner.update();                               // steps noise and bias themselves
///     }
///
/// How. Every index of every tracked graph carries a tangent - its derivative with respect to
/// every parameter - as the inner level of a nested dual. A pass seeds the nodes with it, so the
/// gradient comes out differentiated too, the algorithm's state (a momentum velocity, say) and
/// the step carry it on, and `plus` returns the next estimate's tangent. Across passes and across
/// steps it is carried forward, never stored as a history: memory is one dual per index, however
/// long the recording. A loss read through `at` is then a dual over the parameters, and its
/// derivatives are summed until `update` steps the parameters along them.
///
/// The result is the exact derivative of what the online fit does - the same passes, the same
/// algorithm, the same kernel - not of an idealised optimum it may never reach.
/// ===============================================================================================
#ifndef UZU_TUNE_TUNER_HPP
#define UZU_TUNE_TUNER_HPP

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include "uzu/core/keywords.hpp"
#include "uzu/core/layout.hpp"
#include "uzu/core/tuple.hpp"
#include "uzu/dual/indices.hpp"
#include "uzu/dual/lift.hpp"
#include "uzu/dual/number.hpp"
#include "uzu/model/parameter.hpp"
#include "uzu/solve/kernel.hpp"

namespace uzu {

template <class Tuner, class... Graphs>
class run;

namespace impl {

/// @brief Whether a fit can be differentiated through algorithm @p A: what it says as
/// `differentiable`, or yes if it says nothing.
template <class A>
constexpr auto differentiable() -> bool {
  if constexpr (requires { A::differentiable; }) {
    return A::differentiable;
  } else {
    return true;
  }
}

}  // namespace impl

/// @brief Learns the parameters @p Ps, each made learnable by `uzu::slot<K>(...)`.
template <class Algorithm, class... Ps>
class tuner {
  static_assert(
      (is_keyed_v<Ps> && ...), "a tuner learns slotted parameters: uzu::slot<K>(parameter)");
  static_assert(
      impl::disjoint<sizeof...(Ps)>({Ps::offset...}, {(Ps::offset + Ps::dimension)...}),
      "two parameters handed to the tuner share slots: slot<K> on a parameter of dimension D "
      "takes slots K to K + D - 1");

 public:
  /// @brief How many numbers the tuner moves.
  static constexpr std::size_t width = (std::size_t{0} + ... + Ps::dimension);

  /// @brief A tangent: one derivative per parameter dimension, at the parameters' own indices.
  using tangent_type = typename decltype((
      dual::indices<>{} + ... +
      dual::indices_sequence_t<Ps::offset, Ps::dimension>{}))::template type<dual::number, double>;

  /// @brief Keeps references to @p ps. They stay where they were declared - and must outlive the
  /// tuner - and `update` writes into them.
  constexpr tuner(const Algorithm& algorithm, Ps&... ps)
      : params_{&ps...}, algorithm_{algorithm.template build<width, double>()} {
  }

  tuner(const tuner&) = delete;
  auto operator=(const tuner&) -> tuner& = delete;

  /// @brief Starts tracking @p graphs, fitted in the order given: a later one may read an
  /// earlier one's nodes through `input<K>(node)`, and the tangents carry across.
  template <class... Graphs>
  constexpr auto track(Graphs&&... graphs) {
    return run<tuner, std::remove_cvref_t<Graphs>...>{*this, static_cast<Graphs&&>(graphs)...};
  }

  /// @brief Adds the derivatives of a loss to what `update` will step along.
  template <class L>
  constexpr auto accumulate(const L& loss) -> void {
    const auto l = dual::lift<tangent_type>(loss);
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      (add<I, Ps>(l), ...);
    }(std::index_sequence_for<Ps...>{});
  }

  /// @brief The derivative of every loss since the last update, one per parameter dimension.
  constexpr auto gradient() const -> const std::array<double, width>& {
    return gradient_;
  }

  /// @brief Steps every parameter once along the accumulated gradient, through its own `plus`,
  /// and starts accumulating afresh. The gradient is bounded by the kernel against each
  /// parameter's sigma first, as a node's is.
  constexpr auto update() -> void {
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      (step<I>(), ...);
    }(std::index_sequence_for<Ps...>{});
    gradient_.fill(0.0);
  }

 private:
  /// @brief Where each parameter's dimensions start in the tuner's own arrays.
  static constexpr auto bases = [] {
    std::array<std::size_t, sizeof...(Ps)> out{};
    std::size_t at = 0;
    std::size_t i = 0;
    ((out[i++] = at, at += Ps::dimension), ...);
    return out;
  }();

  template <std::size_t I, class P>
  constexpr auto add(const tangent_type& l) -> void {
    [&]<std::size_t... C>(std::index_sequence<C...>) {
      ((gradient_[bases[I] + C] += l.template dvalue<P::offset + C>()), ...);
    }(std::make_index_sequence<P::dimension>{});
  }

  template <std::size_t I>
  constexpr auto step() -> void {
    auto& p = *std::get<I>(params_);
    using P = std::remove_cvref_t<decltype(p)>;
    constexpr std::size_t base = bases[I];
    [&]<std::size_t... C>(std::index_sequence<C...>) {
      const std::array<double, P::dimension> delta{algorithm_.template step<base + C>(
          kernel::signed_radial(gradient_[base + C], p.sigma()[C]))...};
      const auto next = p.plus(p.value(), delta);
      typename P::value_type value{};
      ((value[C] = dual::scalar(next[C])), ...);
      p.value(value);
    }(std::make_index_sequence<P::dimension>{});
  }

  std::tuple<Ps*...> params_;
  typename Algorithm::template instance<width, double> algorithm_;
  std::array<double, width> gradient_{};
};

template <class Algorithm, class... Ps>
tuner(Algorithm, Ps&...) -> tuner<Algorithm, Ps...>;

/// @brief One tracked replay: the graphs, a tracking state for each, and the tuner to report to.
template <class Tuner, class... Graphs>
class run {
  static_assert(
      impl::disjoint<sizeof...(Graphs)>({Graphs::begin...}, {Graphs::end...}),
      "two graphs tracked together share dual indices: give them disjoint range<>s");
  static_assert(
      (impl::differentiable<typename Graphs::algorithm_builder>() && ...),
      "a tracked graph steps with an algorithm whose step does not depend smoothly on its "
      "gradient (rprop reads only its sign), so every derivative through it is zero: fit it with "
      "momentum or gradient to tune through it, or fit it with its own graph.fit() and track only "
      "the graphs the parameters act through");

 public:
  using tangent_type = typename Tuner::tangent_type;

  constexpr run(Tuner& tuner, Graphs... graphs)
      : tuner_{&tuner}, graphs_{graphs...}, states_{graphs.template make_state<tangent_type>()...} {
  }

  /// @brief Fits every tracked graph in turn, `fit(iterations = 5)` passes each - what the online
  /// code does, with the tangents carried along.
  template <class... Args>
  constexpr auto fit(const Args&... args) -> void {
    const auto passes = impl::find_one<impl::iterations_tag>(10, args...);
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      ((fit_one<I>(passes)), ...);
    }(std::index_sequence_for<Graphs...>{});
  }

  /// @brief Scores the current estimates with @p f and adds the loss's derivatives to the
  /// tuner. `f(at)` reads a node as `at(node)`: its estimate as duals carrying its tangent - or as
  /// a constant, for a node no tracked graph moves. Returns the loss's value.
  template <class F>
  constexpr auto loss(F&& f) -> double {
    const auto at = [self = this](const auto& node) { return self->read(node); };
    const auto l = f(at);
    tuner_->accumulate(l);
    return dual::scalar(l);
  }

  /// @brief Node @p node as a tracked graph holds it: estimate and tangent.
  template <class Node>
  constexpr auto read(const Node& node) const -> std::array<tangent_type, Node::dimension> {
    std::array<tangent_type, Node::dimension> out{};
    const bool found = [&]<std::size_t... I>(std::index_sequence<I...>) {
      return (uzu::get<I>(graphs_).read(node, uzu::get<I>(states_), out) || ...);
    }(std::index_sequence_for<Graphs...>{});
    if (!found) {
      for (std::size_t c = 0; c < Node::dimension; ++c) {
        out[c] = tangent_type{node.estimation()[c]};
      }
    }
    return out;
  }

  /// @brief The graphs, as tracked. They point at the same nodes and edges the caller's do.
  template <std::size_t I>
  constexpr auto graph() -> auto& {
    return uzu::get<I>(graphs_);
  }

 private:
  /// @brief Where a tracked graph reads an input node: wherever another tracked graph holds it.
  struct inputs {
    const run* self;

    template <class Inner, class Node>
    constexpr auto read(const Node& node) const {
      return self->read(node);
    }
  };

  template <std::size_t I, class Count>
  constexpr auto fit_one(Count passes) -> void {
    for (auto i = Count{0}; i < passes; ++i) {
      uzu::get<I>(graphs_).template descend<tangent_type>(uzu::get<I>(states_), inputs{this});
    }
  }

  Tuner* tuner_;
  uzu::tuple<Graphs...> graphs_;
  uzu::tuple<typename Graphs::template state_type<typename Tuner::tangent_type>...> states_;
};

}  // namespace uzu

#endif  // UZU_TUNE_TUNER_HPP
