#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <type_traits>
#include "backend.h"
#include "tensor.h"
#include "views.h"

namespace harmony {

namespace {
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
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
};

// transpose(a): swaps the last two axes
// a (..., n, m), out (..., m, n)
template <>
struct Kernel<LayerOp::Transpose> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const&, Out, A) {}

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const&, Out, A) {}
};

// matmul(a, b): matrix product over the last two axes
// a (..., n, k), b (..., k, m), out (..., n, m), leading axes broadcast
template <>
struct Kernel<LayerOp::MatMul> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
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
  static void backward(Arena const&, Out, A, B) {}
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
  static void backward(Arena const&, Out, A, B) {}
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
  static void backward(Arena const&, Out, A, B) {}
};

// rsqrt(a): out = 1 / sqrt(a), elementwise
// out has a's shape
template <>
struct Kernel<LayerOp::Rsqrt> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const&, Out, A) {}

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const&, Out, A) {}
};

// gelu(a): elementwise
// out has a's shape
template <>
struct Kernel<LayerOp::Gelu> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const&, Out, A) {}

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const&, Out, A) {}
};

// mean(a): mean over the last axis, which is kept with size 1
// a (..., n), out (..., 1)
template <>
struct Kernel<LayerOp::Mean> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const&, Out, A) {}

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const&, Out, A) {}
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
      // find global max, and accumulate denominator
      T global_max{std::numeric_limits<T>::lowest()};
      T denom{};

      for (size_t j = 0; j < inner; ++j) {
        global_max = std::max(global_max, a_rows(i, j));
      }

      // accumulate denom
      for (size_t j = 0; j < inner; ++j) {
        out_rows(i, j) = std::exp(a_rows(i, j) - global_max);
        denom += out_rows(i, j);
      }

      // divide by denominator
      for (size_t j = 0; j < inner; ++j) {
        out_rows(i, j) /= denom;
      }
    }
  }

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const&, Out, A) {}
};

// cross_entropy(logits, targets): mean loss over every position
// logits (..., classes), targets int32 (...), out a scalar
template <>
struct Kernel<LayerOp::CrossEntropy> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
};

} // namespace harmony
