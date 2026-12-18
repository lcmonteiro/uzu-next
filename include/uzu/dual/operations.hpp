/// ===============================================================================================
/// @file
///
/// @brief Arithmetic and comparison on dual numbers, at any depth.
///
/// The shape is uzu's: an operation is a small functor saying what the value is and what each
/// derivative is, and a base that walks the indices. What is new is the dispatch in front of it:
///
///   - operands of different depth: the shallower one is a constant at the outer level, lifted
///     into the deeper one's value type (widening it if the shallower one carries indices the
///     inner level does not have yet);
///   - operands of the same depth: the result carries the union of their indices, exactly as in
///     uzu - an index only one side carries takes that side's derivative alone.
///
/// Comparisons read the innermost value and nothing else: a branch is piecewise, and its
/// derivative is that of whichever piece was taken.
/// ===============================================================================================
#ifndef UZU_DUAL_OPERATIONS_HPP
#define UZU_DUAL_OPERATIONS_HPP

#include <cstddef>
#include <type_traits>

#include "uzu/dual/indices.hpp"
#include "uzu/dual/lift.hpp"
#include "uzu/dual/number.hpp"

namespace dual {

/// @brief Two operands an operator accepts: arithmetic or numbers, at least one a number.
template <class A, class B>
concept operands = number_like<A> && number_like<B> && (is_number_v<A> || is_number_v<B>);

/// @brief Base for a unary operation. @p Derived supplies `value(v)` and `dvalue(v, d)`, the
/// derivative of the result given the operand's value and its derivative along one index.
template <class Derived>
struct unary_operation {
  template <class T, std::size_t... D>
  constexpr auto operator()(const number<T, D...>& n) const {
    const auto& self = static_cast<const Derived&>(*this);
    number<T, D...> out{lift<T>(self.value(n.value()))};
    (out.template dvalue<D>(lift<T>(self.dvalue(n.value(), n.template dvalue<D>()))), ...);
    return out;
  }
};

/// @brief Base for a binary operation. @p Derived supplies `value(a, b)` and the derivative in
/// each case: `left(a, da, b)` when only the left operand carries the index, `right(a, b, db)`
/// when only the right one does, and `both(a, da, b, db)`.
template <class Derived>
struct binary_operation {
  template <class A, class B>
    requires operands<A, B>
  constexpr auto operator()(const A& a, const B& b) const {
    using C = common_t<A, B>;
    if constexpr (depth_v<A> > depth_v<B>) {
      if constexpr (std::is_same_v<C, A>) {
        return left_only(a, lift<typename A::value_type>(b));
      } else {
        return left_only(lift<C>(a), lift<typename C::value_type>(b));
      }
    } else if constexpr (depth_v<A> < depth_v<B>) {
      if constexpr (std::is_same_v<C, B>) {
        return right_only(lift<typename B::value_type>(a), b);
      } else {
        return right_only(lift<typename C::value_type>(a), lift<C>(b));
      }
    } else if constexpr (std::is_same_v<typename A::value_type, typename B::value_type>) {
      return combined(a, b);
    } else {
      return combined(lift<C>(a), lift<C>(b));
    }
  }

 private:
  constexpr auto self() const -> const Derived& {
    return static_cast<const Derived&>(*this);
  }

  template <class T, std::size_t... D>
  constexpr auto left_only(const number<T, D...>& a, const T& b) const {
    number<T, D...> out{lift<T>(self().value(a.value(), b))};
    (out.template dvalue<D>(lift<T>(self().left(a.value(), a.template dvalue<D>(), b))), ...);
    return out;
  }

  template <class T, std::size_t... D>
  constexpr auto right_only(const T& a, const number<T, D...>& b) const {
    number<T, D...> out{lift<T>(self().value(a, b.value()))};
    (out.template dvalue<D>(lift<T>(self().right(a, b.value(), b.template dvalue<D>()))), ...);
    return out;
  }

  template <class T, std::size_t... D1, std::size_t... D2>
  constexpr auto combined(const number<T, D1...>& a, const number<T, D2...>& b) const {
    using shared = indices_interception_t<indices<D1...>, indices<D2...>>;
    using only_a = indices_difference_t<indices<D1...>, shared>;
    using only_b = indices_difference_t<indices<D2...>, shared>;
    using result = typename indices_concat_t<only_a, shared, only_b>::template type<number, T>;

    result out{lift<T>(self().value(a.value(), b.value()))};
    fill_left(out, a, b.value(), only_a{});
    fill_right(out, a.value(), b, only_b{});
    fill_both(out, a, b, shared{});
    return out;
  }

  template <class R, class N, class T, std::size_t... D>
  constexpr void fill_left(R& out, const N& a, const T& b, indices<D...>) const {
    (out.template dvalue<D>(lift<T>(self().left(a.value(), a.template dvalue<D>(), b))), ...);
  }

  template <class R, class T, class N, std::size_t... D>
  constexpr void fill_right(R& out, const T& a, const N& b, indices<D...>) const {
    (out.template dvalue<D>(lift<T>(self().right(a, b.value(), b.template dvalue<D>()))), ...);
  }

  template <class R, class N1, class N2, std::size_t... D>
  constexpr void fill_both(R& out, const N1& a, const N2& b, indices<D...>) const {
    using T = typename R::value_type;
    (out.template dvalue<D>(lift<T>(
         self().both(a.value(), a.template dvalue<D>(), b.value(), b.template dvalue<D>()))),
     ...);
  }
};

struct plus_op : binary_operation<plus_op> {
  template <class A, class B>
  constexpr auto value(const A& a, const B& b) const {
    return a + b;
  }
  template <class T>
  constexpr auto left(const T&, const T& da, const T&) const {
    return da;
  }
  template <class T>
  constexpr auto right(const T&, const T&, const T& db) const {
    return db;
  }
  template <class T>
  constexpr auto both(const T&, const T& da, const T&, const T& db) const {
    return da + db;
  }
};

struct minus_op : binary_operation<minus_op> {
  template <class A, class B>
  constexpr auto value(const A& a, const B& b) const {
    return a - b;
  }
  template <class T>
  constexpr auto left(const T&, const T& da, const T&) const {
    return da;
  }
  template <class T>
  constexpr auto right(const T&, const T&, const T& db) const {
    return -db;
  }
  template <class T>
  constexpr auto both(const T&, const T& da, const T&, const T& db) const {
    return da - db;
  }
};

struct multiplies_op : binary_operation<multiplies_op> {
  template <class A, class B>
  constexpr auto value(const A& a, const B& b) const {
    return a * b;
  }
  template <class T>
  constexpr auto left(const T&, const T& da, const T& b) const {
    return da * b;
  }
  template <class T>
  constexpr auto right(const T& a, const T&, const T& db) const {
    return a * db;
  }
  template <class T>
  constexpr auto both(const T& a, const T& da, const T& b, const T& db) const {
    return da * b + a * db;
  }
};

struct divides_op : binary_operation<divides_op> {
  template <class A, class B>
  constexpr auto value(const A& a, const B& b) const {
    return a / b;
  }
  template <class T>
  constexpr auto left(const T&, const T& da, const T& b) const {
    return da / b;
  }
  template <class T>
  constexpr auto right(const T& a, const T& b, const T& db) const {
    return -(a * db) / (b * b);
  }
  template <class T>
  constexpr auto both(const T& a, const T& da, const T& b, const T& db) const {
    return (da * b - a * db) / (b * b);
  }
};

struct negate_op : unary_operation<negate_op> {
  template <class T>
  constexpr auto value(const T& v) const {
    return -v;
  }
  template <class T>
  constexpr auto dvalue(const T&, const T& d) const {
    return -d;
  }
};

/// @brief The chain rule at the outer level, in one step: a number with value @p f and every
/// derivative of @p x scaled by @p df.
///
/// For a scalar function `g` applied to @p x, pass `f = g(x.value())` and `df = g'(x.value())`.
/// Each derivative then costs one multiplication, however much arithmetic `g` takes - the work of
/// `g` is done once, on the value, rather than once per derivative it would otherwise carry.
template <class T, std::size_t... D>
constexpr auto chain(const number<T, D...>& x, const T& f, const T& df) -> number<T, D...> {
  number<T, D...> out{f};
  (out.template dvalue<D>(df * x.template dvalue<D>()), ...);
  return out;
}

template <class A, class B>
  requires operands<A, B>
constexpr auto operator+(const A& a, const B& b) {
  return plus_op{}(a, b);
}

template <class A, class B>
  requires operands<A, B>
constexpr auto operator-(const A& a, const B& b) {
  return minus_op{}(a, b);
}

template <class A, class B>
  requires operands<A, B>
constexpr auto operator*(const A& a, const B& b) {
  return multiplies_op{}(a, b);
}

template <class A, class B>
  requires operands<A, B>
constexpr auto operator/(const A& a, const B& b) {
  return divides_op{}(a, b);
}

template <class T, std::size_t... D>
constexpr auto operator-(const number<T, D...>& n) {
  return negate_op{}(n);
}

template <class T, std::size_t... D>
constexpr auto operator+(const number<T, D...>& n) {
  return n;
}

template <class A, class B>
  requires operands<A, B>
constexpr auto operator==(const A& a, const B& b) -> bool {
  return scalar(a) == scalar(b);
}

template <class A, class B>
  requires operands<A, B>
constexpr auto operator<(const A& a, const B& b) -> bool {
  return scalar(a) < scalar(b);
}

template <class A, class B>
  requires operands<A, B>
constexpr auto operator<=(const A& a, const B& b) -> bool {
  return scalar(a) <= scalar(b);
}

template <class A, class B>
  requires operands<A, B>
constexpr auto operator>(const A& a, const B& b) -> bool {
  return scalar(a) > scalar(b);
}

template <class A, class B>
  requires operands<A, B>
constexpr auto operator>=(const A& a, const B& b) -> bool {
  return scalar(a) >= scalar(b);
}

}  // namespace dual

#endif  // UZU_DUAL_OPERATIONS_HPP
