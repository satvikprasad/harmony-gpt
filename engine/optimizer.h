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

struct AdamW {
  float lr = 1e-3f;
  float beta1 = 0.9f; // how long momentum remembers
  float beta2 = 0.999f; // how long the gradient scale remembers
  float eps = 1e-8f;
  float weight_decay = 0.01f;
};

template <auto const& model, auto const& plan, size_t I>
void adamw_node(
    Arena const& arena,
    AdamW const& opt,
    float warmup1,
    float warmup2) {
  if constexpr (model.nodes[I].spec.op == LayerOp::Param) {
    using T = ElementAt<model, I>;

    // matrices decay towards zero; gains and biases are left alone
    T const decay = layout_of<model, I>.rank_v >= 2
        ? static_cast<T>(opt.weight_decay)
        : T{};

    for_each_element(
        [&](T& w, T g, T& m, T& s) {
          m = opt.beta1 * m + (1 - opt.beta1) * g;
          s = opt.beta2 * s + (1 - opt.beta2) * g * g;

          T const step = (m / warmup1) / (std::sqrt(s / warmup2) + opt.eps);
          w -= opt.lr * (step + decay * w);
        },
        view_at<model, plan, I>(arena),
        grad_view_at<model, plan, I>(arena),
        momentum_view_at<model, plan, I>(arena),
        grad_scale_view_at<model, plan, I>(arena));
  }
}

template <auto const& model, auto const& plan, size_t... I>
void adamw_nodes(
    Arena const& arena,
    AdamW const& opt,
    float warmup1,
    float warmup2,
    std::index_sequence<I...>) {
  (adamw_node<model, plan, I>(arena, opt, warmup1, warmup2), ...);
}

/*
 * @brief one AdamW update of every parameter. Run execute_backward first to
 * fill the gradients.
 *
 * Momentum is a running mean of each gradient and the gradient scale a
 * running mean of its square, both kept in the arena next to the weights.
 * A weight moves by momentum / sqrt(gradient scale), so every weight takes
 * steps of about lr whatever the size of its gradient.
 *
 * @param step the number of this update, counted from 1; the two running
 * means start at zero, and the step corrects for that
 */
template <auto const& model, auto const& plan>
void adamw_step(Arena const& arena, AdamW const& opt, int step) {
  float const warmup1 = 1 - std::pow(opt.beta1, static_cast<float>(step));
  float const warmup2 = 1 - std::pow(opt.beta2, static_cast<float>(step));

  adamw_nodes<model, plan>(
      arena,
      opt,
      warmup1,
      warmup2,
      std::make_index_sequence<model.nodes.size()>());
}

} // namespace harmony
