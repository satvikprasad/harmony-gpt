#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include "backend.h"
#include "memory.h"
#include "model.h"
#include "planner.h"
#include "tensor.h"
#include "views.h"

namespace harmony {

template <DType dtype>
struct ElementOf;

template <>
struct ElementOf<DType::F32> {
  using type = float;
};

template <>
struct ElementOf<DType::I32> {
  using type = int32_t;
};

template <size_t R>
constexpr Layout<R> row_major(ShapeSpec const& shape) {
  Layout<R> layout{};
  size_t step = 1;

  for (size_t k = R; k-- > 0;) {
    layout.shape[k] = shape.dims[k];
    layout.stride[k] = step;
    step *= shape.dims[k];
  }

  return layout;
}

template <auto const& model, size_t I>
inline constexpr auto layout_of =
    row_major<model.nodes[I].spec.shape.rank>(model.nodes[I].spec.shape);

template <auto const& model, size_t I>
using ElementAt = typename ElementOf<model.nodes[I].spec.dtype>::type;

template <auto const& model, auto const& plan, size_t I>
using TensorAt =
    Tensor<ElementAt<model, I>, layout_of<model, I>, plan.locations[I]>;

template <auto const& model, auto const& plan, size_t I>
auto view_at(Arena const& arena) {
  return view(arena, TensorAt<model, plan, I>{});
}

template <auto const& model, auto const& plan, size_t I>
auto grad_view_at(Arena const& arena) {
  return grad_view(arena, TensorAt<model, plan, I>{});
}

template <auto const& model, auto const& plan, size_t I>
auto momentum_view_at(Arena const& arena) {
  return momentum_view(arena, TensorAt<model, plan, I>{});
}

template <auto const& model, auto const& plan, size_t I>
auto grad_scale_view_at(Arena const& arena) {
  return grad_scale_view(arena, TensorAt<model, plan, I>{});
}

template <auto const& model, auto const& plan, size_t I, size_t... K>
void forward_node(Arena const& arena, std::index_sequence<K...>) {
  forward<model.nodes[I].spec.op>(
      arena,
      TensorAt<model, plan, I>{},
      TensorAt<model, plan, model.nodes[I].inputs[K]>{}...);
}

template <auto const& model, auto const& plan, size_t... I>
void forward_nodes(Arena const& arena, std::index_sequence<I...>) {
  (forward_node<model, plan, I>(
       arena, std::make_index_sequence<input_count(model.nodes[I])>()),
   ...);
}

template <auto const& model, auto const& plan>
void execute_forward(Arena const& arena) {
  forward_nodes<model, plan>(
      arena, std::make_index_sequence<model.nodes.size()>());
}

template <auto const& model, auto const& plan, size_t I, size_t... K>
void backward_node(Arena const& arena, std::index_sequence<K...>) {
  backward<model.nodes[I].spec.op>(
      arena,
      TensorAt<model, plan, I>{},
      TensorAt<model, plan, model.nodes[I].inputs[K]>{}...);
}

template <auto const& model, auto const& plan, size_t... I>
void backward_nodes(Arena const& arena, std::index_sequence<I...>) {
  (backward_node<model, plan, sizeof...(I) - 1 - I>(
       arena,
       std::make_index_sequence<input_count(
           model.nodes[sizeof...(I) - 1 - I])>()),
   ...);
}

/*
 * @brief the backward pass: sets the gradient of the last node to 1 and
 * calls each node's backward kernel from last to first.
 *
 * Kernels add into gradients, so call zero_grads before this unless the
 * gradients are meant to accumulate. Run execute_forward first; the kernels
 * read the values it computed.
 */
template <auto const& model, auto const& plan>
void execute_backward(Arena const& arena) {
  constexpr size_t N = model.nodes.size();
  using Last = TensorAt<model, plan, N - 1>;

  static_assert(
      has_grad(Last::location_v.reg),
      "execute_backward: the last node needs a gradient to start from");

  auto* const seed = grad(arena, Last{});
  for (size_t i = 0; i < element_count(model.nodes[N - 1].spec.shape); ++i) {
    seed[i] = 1;
  }

  backward_nodes<model, plan>(arena, std::make_index_sequence<N>());
}

} // namespace harmony
