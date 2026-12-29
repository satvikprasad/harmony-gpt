#pragma once

#include <array>
#include <cstddef>
#include <ranges>
#include <string_view>
#include <utility>

#include "arena/arena.h"

// DAG where nodes are ops, edges are tensors between them (dataflow), and each
// node owns its output tensor
enum LayerOp {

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
constexpr Model<N> build_model(
    std::array<std::pair<std::string_view, LayerSpec>, N> const& layers) {
  Model<N> m;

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
