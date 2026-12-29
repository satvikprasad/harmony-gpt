/*
 * Evaluate model graph at compile time, keep everything static so we can
 * type check inputs and outputs.
 */
#pragma once

#include <array>
#include <cstddef>
#include <ranges>
#include <string_view>
#include <utility>

#include "arena/arena.h"

// DAG where nodes are ops, edges are tensors between them (dataflow), and each
// node owns its output tensor
enum class LayerOp {
  Input, // a value supplied from outside: token ids, targets, positions
  Embedding, // table lookup by integer index
  Linear, // weight matrix and bias
  LayerNorm,
  Attention, // causal self-attention
  Gelu,
  Add, // elementwise sum of two inputs
  CrossEntropy, // loss of logits against integer targets
};

inline constexpr size_t max_inputs = 3;
struct LayerSpec {
  LayerOp op;

  std::string_view inputs[max_inputs];
  size_t n_inputs;
};

struct Node {
  LayerOp op;

  std::array<size_t, max_inputs> inputs;
  size_t n_inputs;
};

template <size_t N>
struct Model {
  std::array<Node, N> nodes;
};

template <size_t N>
using ModelSpec = std::array<std::pair<std::string_view, LayerSpec>, N>;

// a one-block GPT, from token ids to a loss: enough to exercise build_model
// with every kind of op and with values that are used more than once.
inline constexpr ModelSpec<16> dummy_spec = {{
    // inputs to the model
    {"tokens", {LayerOp::Input, {}, 0}},
    {"targets", {LayerOp::Input, {}, 0}},
    {"positions", {LayerOp::Input, {}, 0}},

    // token and position embeddings, summed
    {"tok_emb", {LayerOp::Embedding, {"tokens"}, 1}},
    {"pos_emb", {LayerOp::Embedding, {"positions"}, 1}},
    {"embed", {LayerOp::Add, {"tok_emb", "pos_emb"}, 2}},

    // attention sub-block, with a residual connection around it
    {"ln_1", {LayerOp::LayerNorm, {"embed"}, 1}},
    {"attn", {LayerOp::Attention, {"ln_1"}, 1}},
    {"resid_1", {LayerOp::Add, {"embed", "attn"}, 2}},

    // feed-forward sub-block, with a residual connection around it
    {"ln_2", {LayerOp::LayerNorm, {"resid_1"}, 1}},
    {"mlp_fc", {LayerOp::Linear, {"ln_2"}, 1}},
    {"mlp_act", {LayerOp::Gelu, {"mlp_fc"}, 1}},
    {"mlp_proj", {LayerOp::Linear, {"mlp_act"}, 1}},
    {"resid_2", {LayerOp::Add, {"resid_1", "mlp_proj"}, 2}},

    // output head and loss
    {"logits", {LayerOp::Linear, {"resid_2"}, 1}},
    {"loss", {LayerOp::CrossEntropy, {"logits", "targets"}, 2}},
}};

template <size_t N>
constexpr Model<N> build_model(ModelSpec<N> const& layers) {
  Model<N> m{};

  for (size_t i = 0; i < N; ++i) {
    auto const& [layer_name, layer] = layers[i];
    Node& n = m.nodes[i];
    n.n_inputs = layer.n_inputs;
    n.op = layer.op;

    for (size_t k = 0; k < layer.n_inputs; ++k) {
      auto const& input_name = layer.inputs[k];

      bool resolved = false;
      for (size_t j = 0; j < i; ++j) {
        auto const& [search_name, _] = layers[j];
        if (search_name == input_name) {
          n.inputs[k] = j;
          resolved = true;
          break;
        }
      }

      if (!resolved)
        throw "input layer must resolve to an index.";
    }
  }

  return m;
}
