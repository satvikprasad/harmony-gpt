#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <ranges>
#include <type_traits>
#include "backend.h"
#include "tensor.h"
#include "views.h"

namespace harmony {

namespace {
/*
 * @brief copies every element of src into dst; the views share a shape
 */
template <typename T, Layout dst_layout, Layout src_layout>
void copy(View<T, dst_layout> dst, View<T, src_layout> src) {
  for_each_element([](T& r, T x) { r = x; }, dst, src);
}

/*
 * @brief folds f over the innermost axis of one row of a (rows, n) view:
 * f(...f(f(init, v(row, 0)), v(row, 1))..., v(row, n - 1))
 */
template <typename T, Layout layout, typename F>
T reduce(View<T, layout> v, size_t row, T init, F f) {
  static_assert(layout.rank_v == 2, "reduce: view must be (rows, n)");

  for (size_t c = 0; c < layout.shape[1]; ++c) {
    init = f(init, v(row, c));
  }

  return init;
}

/*
 * @brief unary elementwise operation: out = f(a)
 */
template <StaticTensor Out, StaticTensor A, typename F>
void unary(Arena const& arena, Out out, A a, F f) {
  static_assert(
      std::is_same_v<typename Out::element, typename A::element>,
      "unary: out and a must have the same element type");

  for_each_element(
      [&](auto& r, auto x) { r = f(x); }, view(arena, out), view(arena, a));
}

/*
 * @brief backward of a unary operation. With g the gradient of out, x the
 * input and y the output, adds g * da(x, y) into a's gradient.
 */
template <StaticTensor Out, StaticTensor A, typename Da>
void unary_backward(Arena const& arena, Out out, A a, Da da) {
  if constexpr (has_grad(A::location_v.reg)) {
    for_each_element(
        [&](auto& ga, auto g, auto x, auto y) { ga += g * da(x, y); },
        grad_view(arena, a),
        grad_view(arena, out),
        view(arena, a),
        view(arena, out));
  }
}

/*
 * @brief binary operation between a and b, broadcasting b to a if required
 */
template <StaticTensor Out, StaticTensor A, StaticTensor B, typename F>
void binary(Arena const& arena, Out out, A a, B b, F f) {
  static_assert(a.layout_v.shape == out.layout_v.shape);

  auto const out_view = view(arena, out);
  auto const a_view = view(arena, a);
  auto const b_view = broadcast_to<A::layout_v>(view(arena, b));

  for_each_element(
      [&](auto& r, auto x, auto y) { r = f(x, y); }, out_view, a_view, b_view);
}

/*
 * @brief backward of a binary operation. With g the gradient of out, adds
 * da(g, a, b) into a's gradient and db(g, a, b) into b's.
 *
 * b's gradient is written through the same broadcast as its value, so the
 * contributions along a repeated axis add up into one element. An operand
 * whose region has no gradient is skipped.
 */
template <
    StaticTensor Out,
    StaticTensor A,
    StaticTensor B,
    typename Da,
    typename Db>
void binary_backward(Arena const& arena, Out out, A a, B b, Da da, Db db) {
  static_assert(a.layout_v.shape == out.layout_v.shape);

  auto const g_view = grad_view(arena, out);
  auto const a_view = view(arena, a);
  auto const b_view = broadcast_to<A::layout_v>(view(arena, b));

  if constexpr (has_grad(A::location_v.reg)) {
    for_each_element(
        [&](auto& ga, auto g, auto x, auto y) { ga += da(g, x, y); },
        grad_view(arena, a),
        g_view,
        a_view,
        b_view);
  }

  if constexpr (has_grad(B::location_v.reg)) {
    for_each_element(
        [&](auto& gb, auto g, auto x, auto y) { gb += db(g, x, y); },
        broadcast_to<A::layout_v>(grad_view(arena, b)),
        g_view,
        a_view,
        b_view);
  }
}

/*
 * @brief the layout an operand of a batched matrix op is broadcast to: out's
 * batch axes followed by the operand's own last two axes
 */
template <Layout out_layout, Layout in_layout>
constexpr Layout<out_layout.rank_v> batched_layout() {
  size_t const R = out_layout.rank_v;

  Layout<R> layout{};
  for (size_t k = 0; k + 2 < R; ++k) {
    layout.shape[k] = out_layout.shape[k];
  }
  layout.shape[R - 2] = in_layout.shape[in_layout.rank_v - 2];
  layout.shape[R - 1] = in_layout.shape[in_layout.rank_v - 1];

  return layout;
}

/*
 * @brief c += a . b, matrix by matrix, on (batch, row, column) views:
 * c(batch, i, j) += a(batch, i, p) * b(batch, p, j)
 */
template <typename T, Layout c_layout, Layout a_layout, Layout b_layout>
void gemm(View<T, c_layout> c, View<T, a_layout> a, View<T, b_layout> b) {
  static_assert(
      c_layout.rank_v == 3 && a_layout.rank_v == 3 && b_layout.rank_v == 3,
      "gemm: views must be (batch, row, column)");
  static_assert(
      a_layout.shape[0] == c_layout.shape[0] &&
          b_layout.shape[0] == c_layout.shape[0],
      "gemm: views must have the same batch count");
  static_assert(
      a_layout.shape[2] == b_layout.shape[1] &&
          c_layout.shape[1] == a_layout.shape[1] &&
          c_layout.shape[2] == b_layout.shape[2],
      "gemm: needs c (n, m), a (n, k), b (k, m)");

  size_t const batches = c_layout.shape[0];
  size_t const n = c_layout.shape[1];
  size_t const m = c_layout.shape[2];
  size_t const k = a_layout.shape[2];

  for (size_t batch = 0; batch < batches; ++batch) {
    for (size_t i = 0; i < n; ++i) {
      for (size_t p = 0; p < k; ++p) {
        T const x = a(batch, i, p);

        for (size_t j = 0; j < m; ++j) {
          c(batch, i, j) += x * b(batch, p, j);
        }
      }
    }
  }
}
} // namespace

// input: filled from outside before the pass, nothing to compute
template <>
struct Kernel<LayerOp::Input> {
  template <StaticTensor Out>
  static void forward(Arena const&, Out) {}

  template <StaticTensor Out>
  static void backward(Arena const&, Out) {}
};

// param: a learned tensor, nothing to compute
template <>
struct Kernel<LayerOp::Param> {
  template <StaticTensor Out>
  static void forward(Arena const&, Out) {}

  template <StaticTensor Out>
  static void backward(Arena const&, Out) {}
};

// const: a fixed tensor, nothing to compute and no gradient
template <>
struct Kernel<LayerOp::Const> {
  template <StaticTensor Out>
  static void forward(Arena const&, Out) {}

  template <StaticTensor Out>
  static void backward(Arena const&, Out) {}
};

// gather(table, indices): out[..., :] = table[indices[...], :]
// table (rows, width), indices int32 of any shape, out indices' shape + (width)
template <>
struct Kernel<LayerOp::Gather> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void check_shapes() {
    constexpr auto out_layout = Out::layout_v;
    constexpr auto table_layout = A::layout_v;
    constexpr auto idx_layout = B::layout_v;

    static_assert(
        std::is_same_v<typename B::element, int32_t>,
        "gather: indices must be int32");
    static_assert(
        std::is_same_v<typename Out::element, typename A::element>,
        "gather: out and table must have the same element type");
    static_assert(
        table_layout.rank_v == 2, "gather: table must be (rows, width)");
    static_assert(
        out_layout.rank_v == idx_layout.rank_v + 1,
        "gather: out has one more axis than indices");
    static_assert(
        out_layout.shape.back() == table_layout.shape[1],
        "gather: out's last axis must be the table's width");
    static_assert(
        std::ranges::equal(
            out_layout.shape | std::views::take(idx_layout.rank_v),
            idx_layout.shape),
        "gather: out's leading axes must match indices");
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    constexpr auto table_layout = A::layout_v;
    constexpr auto idx_layout = B::layout_v;

    check_shapes<Out, A, B>();

    auto const out_view = rows(view(arena, out));
    auto const table_view = view(arena, a);
    auto const idx_view = view(arena, b);

    size_t const width = table_layout.shape[1];
    size_t r = 0;

    // for each entry in the indices table, compute the corresponding
    // row, and find it in the table -> use row view of out to fill it
    // correctly
    for_each_index<idx_layout>([&](auto... i) {
      auto const row = static_cast<size_t>(idx_view(i...));
      assert(row < table_layout.shape[0] && "gather: index out of range");

      for (size_t c = 0; c < width; ++c) {
        out_view(r, c) = table_view(row, c);
      }

      r++;
    });
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    constexpr auto table_layout = A::layout_v;
    constexpr auto idx_layout = B::layout_v;

    check_shapes<Out, A, B>();

    if constexpr (has_grad(A::location_v.reg)) {
      auto const g_view = rows(grad_view(arena, out));
      auto const table_grad = grad_view(arena, a);
      auto const idx_view = view(arena, b);

      size_t const width = table_layout.shape[1];
      size_t r = 0;

      // each out row hands its gradient back to the table row it was copied
      // from; a row gathered more than once collects every contribution
      for_each_index<idx_layout>([&](auto... i) {
        auto const row = static_cast<size_t>(idx_view(i...));
        assert(row < table_layout.shape[0] && "gather: index out of range");

        for (size_t c = 0; c < width; ++c) {
          table_grad(row, c) += g_view(r, c);
        }

        r++;
      });
    }
  }
};

// transpose(a): swaps the last two axes
// a (..., n, m), out (..., m, n)
template <>
struct Kernel<LayerOp::Transpose> {
  template <StaticTensor Out, StaticTensor A>
  static void check_shapes() {
    static_assert(
        std::is_same_v<typename Out::element, typename A::element>,
        "transpose: out and a must have the same element type");
    static_assert(
        Out::layout_v.rank_v >= 2 && A::layout_v.rank_v == Out::layout_v.rank_v,
        "transpose: out and a need the same rank, at least two");
    static_assert(
        Out::layout_v.shape == transpose_layout<A::layout_v>().shape,
        "transpose: out must be a's shape with the last two axes swapped");
  }

  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const& arena, Out out, A a) {
    check_shapes<Out, A>();

    copy(view(arena, out), transposed(view(arena, a)));
  }

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const& arena, Out out, A a) {
    check_shapes<Out, A>();

    if constexpr (has_grad(A::location_v.reg)) {
      for_each_element(
          [](auto& ga, auto g) { ga += g; },
          transposed(grad_view(arena, a)),
          grad_view(arena, out));
    }
  }
};

// matmul(a, b): matrix product over the last two axes
// a (..., n, k), b (..., k, m), out (..., n, m), leading axes broadcast
template <>
struct Kernel<LayerOp::MatMul> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void check_shapes() {
    constexpr auto out_layout = Out::layout_v;
    constexpr auto a_layout = A::layout_v;
    constexpr auto b_layout = B::layout_v;

    static_assert(
        std::is_same_v<typename Out::element, typename A::element> &&
            std::is_same_v<typename Out::element, typename B::element>,
        "matmul: out, a and b must have the same element type");
    static_assert(
        out_layout.rank_v >= 2 && a_layout.rank_v >= 2 && b_layout.rank_v >= 2,
        "matmul: out, a and b need at least two axes");
    static_assert(
        a_layout.rank_v <= out_layout.rank_v &&
            b_layout.rank_v <= out_layout.rank_v,
        "matmul: a and b cannot have more axes than out");
    static_assert(
        a_layout.shape[a_layout.rank_v - 1] ==
            b_layout.shape[b_layout.rank_v - 2],
        "matmul: a's last axis must match b's second-to-last axis");
    static_assert(
        out_layout.shape[out_layout.rank_v - 2] ==
            a_layout.shape[a_layout.rank_v - 2],
        "matmul: out must have as many rows as a");
    static_assert(
        out_layout.shape[out_layout.rank_v - 1] ==
            b_layout.shape[b_layout.rank_v - 1],
        "matmul: out must have as many columns as b");
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    using T = typename Out::element;

    check_shapes<Out, A, B>();

    constexpr auto a_batched = batched_layout<Out::layout_v, A::layout_v>();
    constexpr auto b_batched = batched_layout<Out::layout_v, B::layout_v>();

    auto const out_view = matrices(view(arena, out));
    auto const a_view = matrices(broadcast_to<a_batched>(view(arena, a)));
    auto const b_view = matrices(broadcast_to<b_batched>(view(arena, b)));

    for_each_element([](T& r) { r = T{}; }, out_view);
    gemm(out_view, a_view, b_view);
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    check_shapes<Out, A, B>();

    constexpr auto a_batched = batched_layout<Out::layout_v, A::layout_v>();
    constexpr auto b_batched = batched_layout<Out::layout_v, B::layout_v>();

    auto const g_view = matrices(grad_view(arena, out));
    auto const a_view = matrices(broadcast_to<a_batched>(view(arena, a)));
    auto const b_view = matrices(broadcast_to<b_batched>(view(arena, b)));

    // a_grad += g . b^T
    if constexpr (has_grad(A::location_v.reg)) {
      gemm(
          matrices(broadcast_to<a_batched>(grad_view(arena, a))),
          g_view,
          transposed(b_view));
    }

    // b_grad += a^T . g
    if constexpr (has_grad(B::location_v.reg)) {
      gemm(
          matrices(broadcast_to<b_batched>(grad_view(arena, b))),
          transposed(a_view),
          g_view);
    }
  }
};

// add(a, b): out = a + b, elementwise
// a and b broadcast to out's shape
template <>
struct Kernel<LayerOp::Add> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    binary(arena, out, a, b, std::plus<>{});
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    binary_backward(
        arena,
        out,
        a,
        b,
        [](auto g, auto, auto) { return g; },
        [](auto g, auto, auto) { return g; });
  }
};

// sub(a, b): out = a - b, elementwise
// a and b broadcast to out's shape
template <>
struct Kernel<LayerOp::Sub> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    binary(arena, out, a, b, std::minus<>{});
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    binary_backward(
        arena,
        out,
        a,
        b,
        [](auto g, auto, auto) { return g; },
        [](auto g, auto, auto) { return -g; });
  }
};

// mul(a, b): out = a * b, elementwise
// a and b broadcast to out's shape
template <>
struct Kernel<LayerOp::Mul> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    binary(arena, out, a, b, std::multiplies<>{});
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    binary_backward(
        arena,
        out,
        a,
        b,
        [](auto g, auto, auto y) { return g * y; },
        [](auto g, auto x, auto) { return g * x; });
  }
};

// rsqrt(a): out = 1 / sqrt(a), elementwise
// out has a's shape
template <>
struct Kernel<LayerOp::Rsqrt> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    unary(arena, out, a, [](T x) { return T{1} / std::sqrt(x); });
  }

  // d/dx x^(-1/2) = -1/2 x^(-3/2) = -y^3 / 2
  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    unary_backward(arena, out, a, [](T, T y) { return T(-0.5) * y * y * y; });
  }
};

// gelu(a): out = a * cdf(a), elementwise, cdf the standard normal's
// out has a's shape
template <>
struct Kernel<LayerOp::Gelu> {
  template <std::floating_point T>
  static T cdf(T x) {
    return T(0.5) * (T{1} + std::erf(x / std::numbers::sqrt2_v<T>));
  }

  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    unary(arena, out, a, [](T x) { return x * cdf(x); });
  }

  // d/dx x cdf(x) = cdf(x) + x pdf(x)
  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    unary_backward(arena, out, a, [](T x, T) {
      T const pdf = std::exp(T(-0.5) * x * x) * std::numbers::inv_sqrtpi_v<T> /
          std::numbers::sqrt2_v<T>;

      return cdf(x) + x * pdf;
    });
  }
};

// rope(a): rotary position encoding. a (..., positions, width), out the same
// shape. Each position's vector is split into pairs (2i, 2i + 1), and the
// pair at position t is turned by the angle t * 10000^(-2i / width), so the
// dot product of two rotated vectors depends on how far apart their
// positions are and not on where they are.
template <>
struct Kernel<LayerOp::Rope> {
  template <StaticTensor Out, StaticTensor A>
  static void check_shapes() {
    static_assert(
        std::floating_point<typename A::element> &&
            std::is_same_v<typename Out::element, typename A::element>,
        "rope: out and a must share a floating-point type");
    static_assert(
        A::layout_v.rank_v >= 2 && Out::layout_v.shape == A::layout_v.shape,
        "rope: out must have a's shape, with at least two axes");
    static_assert(
        A::layout_v.shape.back() % 2 == 0, "rope: the width must be even");
  }

  // calls f(batch, position, pair, cosine, sine) for every pair of every vector
  template <Layout layout, typename F>
  static void for_each_pair(F&& f) {
    size_t const width = layout.shape[2];

    for (size_t t = 0; t < layout.shape[1]; ++t) {
      for (size_t i = 0; i < width / 2; ++i) {
        double const angle = static_cast<double>(t) *
            std::pow(10000.0,
                     -2.0 * static_cast<double>(i) /
                         static_cast<double>(width));
        double const c = std::cos(angle);
        double const s = std::sin(angle);

        for (size_t batch = 0; batch < layout.shape[0]; ++batch) {
          f(batch, t, i, c, s);
        }
      }
    }
  }

  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    check_shapes<Out, A>();

    auto const out_view = matrices(view(arena, out));
    auto const a_view = matrices(view(arena, a));

    for_each_pair<a_view.layout_v>(
        [&](size_t batch, size_t t, size_t i, double c, double s) {
          T const x = a_view(batch, t, 2 * i);
          T const y = a_view(batch, t, 2 * i + 1);

          out_view(batch, t, 2 * i) = static_cast<T>(x * c - y * s);
          out_view(batch, t, 2 * i + 1) = static_cast<T>(x * s + y * c);
        });
  }

  // a rotation's transpose turns the other way: a_grad += g turned by -angle
  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    check_shapes<Out, A>();

    if constexpr (has_grad(A::location_v.reg)) {
      auto const g_view = matrices(grad_view(arena, out));
      auto const a_grad = matrices(grad_view(arena, a));

      for_each_pair<g_view.layout_v>(
          [&](size_t batch, size_t t, size_t i, double c, double s) {
            T const gx = g_view(batch, t, 2 * i);
            T const gy = g_view(batch, t, 2 * i + 1);

            a_grad(batch, t, 2 * i) += static_cast<T>(gx * c + gy * s);
            a_grad(batch, t, 2 * i + 1) += static_cast<T>(-gx * s + gy * c);
          });
    }
  }
};

// mean(a): mean over the last axis, which is kept with size 1
// a (..., n), out (..., 1)
template <>
struct Kernel<LayerOp::Mean> {
  template <StaticTensor Out, StaticTensor A>
  static void check_shapes() {
    constexpr auto out_layout = Out::layout_v;
    constexpr auto a_layout = A::layout_v;

    static_assert(
        std::is_same_v<typename Out::element, typename A::element>,
        "mean: out and a must have the same element type");
    static_assert(
        a_layout.rank_v >= 1 && out_layout.rank_v == a_layout.rank_v,
        "mean: out and a need the same rank, at least one");
    static_assert(
        out_layout.shape.back() == 1, "mean: out's last axis must be 1");
    static_assert(
        std::ranges::equal(
            out_layout.shape | std::views::take(out_layout.rank_v - 1),
            a_layout.shape | std::views::take(a_layout.rank_v - 1)),
        "mean: out's leading axes must match a's");
  }

  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    check_shapes<Out, A>();

    auto const out_rows = rows(view(arena, out));
    auto const a_rows = rows(view(arena, a));
    T const n = static_cast<T>(a_rows.layout_v.shape[1]);

    for (size_t r = 0; r < a_rows.layout_v.shape[0]; ++r) {
      out_rows(r, 0) = reduce(a_rows, r, T{}, std::plus<>{}) / n;
    }
  }

  // every element of a row contributed 1 / n of its mean
  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    check_shapes<Out, A>();

    if constexpr (has_grad(A::location_v.reg)) {
      T const n = static_cast<T>(A::layout_v.shape.back());

      for_each_element(
          [n](T& ga, T g) { ga += g / n; },
          grad_view(arena, a),
          broadcast_to<A::layout_v>(grad_view(arena, out)));
    }
  }
};

// softmax(a): over the last axis
// out has a's shape
template <>
struct Kernel<LayerOp::Softmax> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const& arena, Out out_tensor, A a_tensor) {
    static_assert(
        std::is_same_v<typename A::element, typename Out::element>,
        "softmax: out must have a's dtype");
    static_assert(
        a_tensor.layout_v.shape == out_tensor.layout_v.shape,
        "softmax: out must have a's shape");

    using T = typename A::element;

    auto const a_view = view(arena, a_tensor);
    auto const out_view = view(arena, out_tensor);

    auto const a_rows = rows(a_view), out_rows = rows(out_view);
    size_t const outer = a_rows.layout_v.shape[0],
                 inner = a_rows.layout_v.shape[1];

    for (size_t i = 0; i < outer; ++i) {
      T const global_max =
          reduce(a_rows, i, std::numeric_limits<T>::lowest(), [](T acc, T x) {
            return std::max(acc, x);
          });

      for (size_t j = 0; j < inner; ++j) {
        out_rows(i, j) = std::exp(a_rows(i, j) - global_max);
      }

      T const denom = reduce(out_rows, i, T{}, std::plus<>{});

      // divide by denominator
      for (size_t j = 0; j < inner; ++j) {
        out_rows(i, j) /= denom;
      }
    }
  }

  // with y the output, a_grad += y * (g - sum over the row of g * y)
  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const& arena, Out out_tensor, A a_tensor) {
    static_assert(
        std::is_same_v<typename A::element, typename Out::element>,
        "softmax: out must have a's dtype");
    static_assert(
        a_tensor.layout_v.shape == out_tensor.layout_v.shape,
        "softmax: out must have a's shape");

    using T = typename A::element;

    if constexpr (has_grad(A::location_v.reg)) {
      auto const out_rows = rows(view(arena, out_tensor));
      auto const g_rows = rows(grad_view(arena, out_tensor));
      auto const a_grad_rows = rows(grad_view(arena, a_tensor));

      size_t const outer = out_rows.layout_v.shape[0],
                   inner = out_rows.layout_v.shape[1];

      for (size_t i = 0; i < outer; ++i) {
        T dot{};

        for (size_t j = 0; j < inner; ++j) {
          dot += g_rows(i, j) * out_rows(i, j);
        }

        for (size_t j = 0; j < inner; ++j) {
          a_grad_rows(i, j) += out_rows(i, j) * (g_rows(i, j) - dot);
        }
      }
    }
  }
};

// cross_entropy(logits, targets): mean loss over every position
// logits (..., classes), targets int32 (...), out a scalar
template <>
struct Kernel<LayerOp::CrossEntropy> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void check_shapes() {
    constexpr auto logits_layout = A::layout_v;
    constexpr auto targets_layout = B::layout_v;

    static_assert(
        std::floating_point<typename A::element> &&
            std::is_same_v<typename Out::element, typename A::element>,
        "cross_entropy: out and logits must share a floating-point type");
    static_assert(
        std::is_same_v<typename B::element, int32_t>,
        "cross_entropy: targets must be int32");
    static_assert(Out::layout_v.rank_v == 0, "cross_entropy: out is a scalar");
    static_assert(
        logits_layout.rank_v == targets_layout.rank_v + 1,
        "cross_entropy: logits have one more axis than targets");
    static_assert(
        std::ranges::equal(
            logits_layout.shape | std::views::take(targets_layout.rank_v),
            targets_layout.shape),
        "cross_entropy: logits' leading axes must match targets");
  }

  // loss = mean over rows of -log(softmax(logits)[target])
  //      = mean of log(sum of exp(logit - largest)) + largest - logits[target]
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    using T = typename A::element;
    constexpr auto targets_layout = B::layout_v;

    check_shapes<Out, A, B>();

    auto const logits = rows(view(arena, a));
    auto const targets = view(arena, b);

    size_t r = 0;
    T total{};

    for_each_index<targets_layout>([&](auto... i) {
      auto const target = static_cast<size_t>(targets(i...));
      assert(
          target < logits.layout_v.shape[1] &&
          "cross_entropy: target out of range");

      T const largest =
          reduce(logits, r, std::numeric_limits<T>::lowest(), [](T acc, T x) {
            return std::max(acc, x);
          });
      T const sum = reduce(logits, r, T{}, [largest](T acc, T x) {
        return acc + std::exp(x - largest);
      });
      total += std::log(sum) + largest - logits(r, target);

      r++;
    });

    view(arena, out)() = total / static_cast<T>(logits.layout_v.shape[0]);
  }

  // logits_grad += g * (softmax(logits) - one_hot(target)) / rows
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    using T = typename A::element;
    constexpr auto targets_layout = B::layout_v;

    check_shapes<Out, A, B>();

    if constexpr (has_grad(A::location_v.reg)) {
      auto const logits = rows(view(arena, a));
      auto const logits_grad = rows(grad_view(arena, a));
      auto const targets = view(arena, b);

      size_t const classes = logits.layout_v.shape[1];
      T const scale =
          grad_view(arena, out)() / static_cast<T>(logits.layout_v.shape[0]);
      size_t r = 0;

      for_each_index<targets_layout>([&](auto... i) {
        auto const target = static_cast<size_t>(targets(i...));
        assert(target < classes && "cross_entropy: target out of range");

        T const largest =
            reduce(logits, r, std::numeric_limits<T>::lowest(), [](T acc, T x) {
              return std::max(acc, x);
            });
        T const sum = reduce(logits, r, T{}, [largest](T acc, T x) {
          return acc + std::exp(x - largest);
        });

        for (size_t c = 0; c < classes; ++c) {
          T const p = std::exp(logits(r, c) - largest) / sum;
          logits_grad(r, c) += scale * (p - (c == target ? T{1} : T{}));
        }

        r++;
      });
    }
  }
};

} // namespace harmony
