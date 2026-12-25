/// ===============================================================================================
/// @file
///
/// @brief The keyword arguments: broadcasting, and that order does not matter.
///
/// `sigma = {2.0}` stands for a whole row of alike sigmas and `sigma = {2.0, 3.0}` sets them
/// apart, and a node built `init` first means the same as one built `sigma` first.
///
/// Every check here is a `static_assert`, so the fits below are run by the compiler and this file
/// passing its tests *is* this file compiling. Nothing is deferred to a run: each scenario is a
/// `constexpr` function returning what it measured, each result is a `constexpr` variable, and
/// each property is asserted against it by name.
/// ===============================================================================================

#include <array>
#include <cstddef>

#include "tests/fixtures/simple_graph.hpp"
#include "tests/helpers/compile_time.hpp"
#include "uzu.h"

using uzu::init;
using uzu::sigma;
using uzu::test::absolute;
using uzu::test::point2;
using uzu::test::relative;
namespace {

// ---------------------------------------------------------------------------------------------
// The keywords.
// ---------------------------------------------------------------------------------------------

constexpr auto one_sigma = absolute(sigma = {2.5});
constexpr auto two_sigmas = relative(sigma = {2.0, 3.0});

static_assert(one_sigma.sigma()[0] == 2.5, "sigma broadcasts to dimension 0");
static_assert(one_sigma.sigma()[1] == 2.5, "sigma broadcasts to dimension 1");
static_assert(two_sigmas.sigma()[0] == 2.0, "sigma per dimension, first");
static_assert(two_sigmas.sigma()[1] == 3.0, "sigma per dimension, second");

constexpr auto in_order = point2(init = {1.0, 2.0}, sigma = {3.0, 4.0});
constexpr auto reversed = point2(sigma = {3.0, 4.0}, init = {1.0, 2.0});

static_assert(in_order.estimation()[0] == reversed.estimation()[0], "init found either way");
static_assert(in_order.sigma()[1] == reversed.sigma()[1], "sigma found either way");

// ---------------------------------------------------------------------------------------------
// `init` on an edge, which is its measurement.
//
// An edge is a measurement and the sigmas it is weighed with, so it takes the same two keywords a
// node does and reads the same way. The setter stays for a measurement that arrives later; what
// is checked here is that the keyword and the setter agree, and that the keyword's defaults are
// the ones a default-constructed edge already had.
// ---------------------------------------------------------------------------------------------

constexpr auto measured = absolute(init = {1.5, -2.5}, sigma = {2.0});
constexpr auto backwards = absolute(sigma = {2.0}, init = {1.5, -2.5});

static_assert(measured.measurement()[0] == 1.5, "an edge's init is its measurement");
static_assert(measured.measurement()[1] == -2.5, "one value per coordinate of it");
static_assert(measured.sigma()[1] == 2.0, "and sigma still broadcasts alongside it");
static_assert(backwards.measurement()[1] == measured.measurement()[1], "in either order");

constexpr auto via_setter = [] {
  auto edge = absolute(sigma = {2.0});
  edge.measurement({1.5, -2.5});
  return edge;
}();

static_assert(
    via_setter.measurement()[0] == measured.measurement()[0] &&
        via_setter.measurement()[1] == measured.measurement()[1],
    "the keyword and the setter put the measurement in the same place");

constexpr auto bare = absolute(sigma = {2.0});

static_assert(bare.measurement()[0] == 0.0, "a measurement left out starts zeroed");
static_assert(bare.measurement()[1] == 0.0, "in every coordinate");

// An edge that declares no measurement keeps taking sigma alone. Handing *it* an `init` is a
// compile error naming the mistake -- which cannot be asserted here, since a translation unit
// that contains it does not compile. See edge::measured() for the message.
constexpr auto unmeasured = relative(sigma = {2.0, 3.0});

static_assert(unmeasured.sigma()[0] == 2.0, "a measurement-free edge still takes sigma");
static_assert(unmeasured.sigma()[1] == 3.0, "one per residual");

// ---------------------------------------------------------------------------------------------
// A keyword's values are converted to the scalar they are for, unless that drops derivatives.
// ---------------------------------------------------------------------------------------------

template <class T, class U>
concept broadcasts = requires(const std::array<U, 1> &given) { uzu::impl::broadcast<T, 2>(given); };

using by_one = dual::number<double, 0>;
using by_two = dual::number<double, 0, 1>;

static_assert(broadcasts<double, int>, "a plain value, to any scalar");
static_assert(broadcasts<by_one, double>, "or to a dual number, which it then does not vary");
static_assert(broadcasts<by_two, by_one>, "a dual number, to one that carries its indices");
static_assert(!broadcasts<double, by_one>, "but not to a plain scalar");
static_assert(!broadcasts<by_one, by_two>, "nor to a dual number that lacks an index");

// ---------------------------------------------------------------------------------------------
// Only the keywords a thing takes, each at most once.
//
// Passing a stray or repeated keyword is a compile error, which cannot be asserted here for the
// same reason. What can be is the pair of properties that error is made of.
// ---------------------------------------------------------------------------------------------

using lr_argument = decltype(uzu::lr = 0.1);
using beta_argument = decltype(uzu::beta = 0.9);
using sigma_argument = decltype(sigma = {2.0});

using momentum_keywords = uzu::impl::keyword_set<uzu::impl::lr_tag, uzu::impl::beta_tag>;

static_assert(momentum_keywords::known<>, "no keywords at all is fine: each has a default");
static_assert(momentum_keywords::known<lr_argument, beta_argument>, "the ones it takes");
static_assert(momentum_keywords::known<beta_argument, lr_argument>, "in either order");
static_assert(!momentum_keywords::known<lr_argument, sigma_argument>, "and no other");

static_assert(momentum_keywords::unique<lr_argument, beta_argument>, "each once");
static_assert(!momentum_keywords::unique<lr_argument, beta_argument, lr_argument>, "never twice");
static_assert(
    !momentum_keywords::unique<lr_argument, decltype(uzu::lr = 1)>,
    "whatever type the second one was written with");

}  // namespace

/// @brief Everything above has already passed by the time this runs; reaching it means the
/// compiler evaluated every fit and every assertion held.
auto main() -> int {
  return uzu::test::passed("keywords");
}
