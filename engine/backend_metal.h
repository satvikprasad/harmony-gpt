#pragma once

#include "backend.h"

namespace harmony {

template <>
struct Kernel<LayerOp::Input> {
  template <StaticTensor Out>
  static void forward(Arena const&, Out) {}

  template <StaticTensor Out>
  static void backward(Arena const&, Out) {}
};

template <>
struct Kernel<LayerOp::Param> {
  template <StaticTensor Out>
  static void forward(Arena const&, Out) {}

  template <StaticTensor Out>
  static void backward(Arena const&, Out) {}
};

template <>
struct Kernel<LayerOp::Const> {
  template <StaticTensor Out>
  static void forward(Arena const&, Out) {}

  template <StaticTensor Out>
  static void backward(Arena const&, Out) {}
};

template <>
struct Kernel<LayerOp::Gather> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
};

template <>
struct Kernel<LayerOp::Transpose> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const&, Out, A) {}

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const&, Out, A) {}
};

template <>
struct Kernel<LayerOp::MatMul> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
};

template <>
struct Kernel<LayerOp::Add> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
};

template <>
struct Kernel<LayerOp::Sub> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
};

template <>
struct Kernel<LayerOp::Mul> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
};

template <>
struct Kernel<LayerOp::Rsqrt> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const&, Out, A) {}

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const&, Out, A) {}
};

template <>
struct Kernel<LayerOp::Gelu> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const&, Out, A) {}

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const&, Out, A) {}
};

template <>
struct Kernel<LayerOp::Rope> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
};

template <>
struct Kernel<LayerOp::Mean> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const&, Out, A) {}

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const&, Out, A) {}
};

template <>
struct Kernel<LayerOp::Softmax> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const&, Out, A) {}

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const&, Out, A) {}
};

template <>
struct Kernel<LayerOp::CrossEntropy> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const&, Out, A, B) {}

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const&, Out, A, B) {}
};

} // namespace harmony
