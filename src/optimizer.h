#pragma once

#include <cmath>
#include <cstddef>
#include <utility>

#include "execute.h"
#include "memory.h"
#include "model.h"
#include "views.h"

namespace harmony {

template <auto const& model, auto const& plan, size_t I>
void add_squared_grads(Arena const& arena, double& total) {
  if constexpr (model.nodes[I].spec.op == LayerOp::Param) {
    using T = ElementAt<model, I>;

    for_each_element(
        [&](T g) { total += static_cast<double>(g) * static_cast<double>(g); },
        grad_view_at<model, plan, I>(arena));
  }
}

template <auto const& model, auto const& plan, size_t I>
void scale_grads(Arena const& arena, float factor) {
  if constexpr (model.nodes[I].spec.op == LayerOp::Param) {
    using T = ElementAt<model, I>;

    for_each_element(
        [factor](T& g) { g *= static_cast<T>(factor); },
        grad_view_at<model, plan, I>(arena));
  }
}

template <auto const& model, auto const& plan, size_t... I>
float clip_nodes(
    Arena const& arena,
    float max_norm,
    std::index_sequence<I...>) {
  double total = 0.0;
  (add_squared_grads<model, plan, I>(arena, total), ...);

  float const norm = static_cast<float>(std::sqrt(total));
  if (norm > max_norm) {
    (scale_grads<model, plan, I>(arena, max_norm / norm), ...);
  }

  return norm;
}

/*
 * @brief scales the parameters' gradients down so that their combined length
 * is at most max_norm, and leaves shorter gradients alone.
 *
 * @returns the length before clipping
 */
template <auto const& model, auto const& plan>
float clip_grads(Arena const& arena, float max_norm) {
  return clip_nodes<model, plan>(
      arena, max_norm, std::make_index_sequence<model.nodes.size()>());
}

template <auto const& model, auto const& plan, size_t I>
void sgd_node(Arena const& arena, float lr) {
  if constexpr (model.nodes[I].spec.op == LayerOp::Param) {
    using T = ElementAt<model, I>;

    for_each_element(
        [lr](T& w, T g) { w -= static_cast<T>(lr) * g; },
        view_at<model, plan, I>(arena),
        grad_view_at<model, plan, I>(arena));
  }
}

template <auto const& model, auto const& plan, size_t... I>
void sgd_nodes(Arena const& arena, float lr, std::index_sequence<I...>) {
  (sgd_node<model, plan, I>(arena, lr), ...);
}

/*
 * @brief plain gradient descent: w -= lr * gradient, for every parameter.
 * Run execute_backward first to fill the gradients.
 */
template <auto const& model, auto const& plan>
void sgd_step(Arena const& arena, float lr) {
  sgd_nodes<model, plan>(
      arena, lr, std::make_index_sequence<model.nodes.size()>());
}

} // namespace harmony
