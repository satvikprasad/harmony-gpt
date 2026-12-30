#pragma once

#include "backend.h"

namespace harmony {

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
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
};

// sub(a, b): out = a - b, elementwise
// a and b broadcast to out's shape
template <>
struct Kernel<LayerOp::Sub> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
};

// mul(a, b): out = a * b, elementwise
// a and b broadcast to out's shape
template <>
struct Kernel<LayerOp::Mul> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const&, Out, A, B) {}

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
  static void forward(Arena const&, Out, A) {}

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
