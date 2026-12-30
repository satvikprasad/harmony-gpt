/*
 * Evaluate model graph at compile time, keep everything static so we can
 * type check inputs and outputs.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string_view>

namespace harmony {

inline constexpr size_t max_rank = 4;
inline constexpr size_t max_inputs = 3;

inline constexpr size_t no_input = static_cast<size_t>(-1);

enum DType {
  F32,
  I32,
};

constexpr size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::F32:
      return sizeof(float);
    case DType::I32:
      return sizeof(int32_t);
  }

  throw "unknown dtype.";
}

// DAG where nodes are ops, edges are tensors between them (dataflow), and each
// node owns its output tensor
enum class LayerOp {
  Input,
  Param,
  Const,

  Gather,
  Transpose,
  MatMul,

  Add,
  Sub,
  Mul,
  Rsqrt,
  Gelu,

  Mean,
  Softmax,
  CrossEntropy,
};

enum class Fill { None, Zeros, Ones, Scalar, Normal, CausalMask };

struct ShapeSpec {
  std::array<uint32_t, max_rank> dims{};
  uint32_t rank = 0;
};

struct FillSpec {
  Fill kind = Fill::None;
  float value = 0.0f; // the scalar, or the std dev for Normal
};

struct LayerAttributes {
  LayerOp op = LayerOp::Input;
  ShapeSpec shape;
  DType dtype = DType::F32;
  FillSpec fill{};
  std::string_view name = "";
};

constexpr size_t element_count(ShapeSpec const& shape) {
  size_t count = 1;
  for (uint32_t k = 0; k < shape.rank; ++k) {
    count *= shape.dims[k];
  }

  return count;
}

constexpr size_t tensor_size(LayerAttributes const& attrib) {
  return element_count(attrib.shape) * dtype_size(attrib.dtype);
}

struct LayerSpec {
  LayerAttributes attrib{};
  std::array<std::string_view, max_inputs> inputs;
};

template <size_t N>
using ModelSpec = std::array<LayerSpec, N>;

struct Node {
  LayerAttributes spec;

  std::array<size_t, max_inputs> inputs{no_input, no_input, no_input};
};

template <size_t N>
struct Model {
  std::array<Node, N> nodes;
};

constexpr size_t input_count(Node const& node) {
  size_t count = 0;
  for (size_t const input : node.inputs) {
    count += input != no_input ? 1 : 0;
  }

  return count;
}

template <size_t N>
constexpr Model<N> build_model(ModelSpec<N> const& layers) {
  Model<N> m{};

  for (size_t i = 0; i < N; ++i) {
    LayerSpec const& layer = layers[i];
    Node& n = m.nodes[i];
    n.spec = layer.attrib;

    for (size_t k = 0; k < max_inputs; ++k) {
      std::string_view const input_name = layer.inputs[k];
      n.inputs[k] = no_input;
      if (input_name.empty()) {
        continue;
      }

      for (size_t j = 0; j < i; ++j) {
        if (layers[j].attrib.name == input_name) {
          n.inputs[k] = j;
          break;
        }
      }

      if (n.inputs[k] == no_input)
        throw "input layer must resolve to an index.";
    }
  }

  return m;
}

namespace make {
constexpr ShapeSpec shape(std::initializer_list<uint32_t> dims) {
  if (dims.size() > max_rank)
    throw "shape has more than max_rank dimensions.";

  ShapeSpec s{};
  for (uint32_t const dim : dims) {
    s.dims[s.rank++] = dim;
  }

  return s;
}

constexpr FillSpec zeros() {
  return {Fill::Zeros, 0.0f};
}
constexpr FillSpec ones() {
  return {Fill::Ones, 0.0f};
}
constexpr FillSpec scalar(float value) {
  return {Fill::Scalar, value};
}
constexpr FillSpec normal(float std_dev) {
  return {Fill::Normal, std_dev};
}
constexpr FillSpec causal_mask() {
  return {Fill::CausalMask, 0.0f};
}

constexpr LayerSpec layer(
    std::string_view name,
    LayerOp kind,
    DType dtype,
    ShapeSpec s,
    FillSpec f,
    std::array<std::string_view, max_inputs> inputs) {
  return {
      .attrib =
          {.op = kind, .shape = s, .dtype = dtype, .fill = f, .name = name},
      .inputs = inputs,
  };
}

constexpr LayerSpec input(std::string_view name, DType dtype, ShapeSpec s) {
  return layer(name, LayerOp::Input, dtype, s, {}, {});
}
constexpr LayerSpec param(std::string_view name, ShapeSpec s, FillSpec f) {
  return layer(name, LayerOp::Param, DType::F32, s, f, {});
}
constexpr LayerSpec constant(std::string_view name, ShapeSpec s, FillSpec f) {
  return layer(name, LayerOp::Const, DType::F32, s, f, {});
}

constexpr LayerSpec op(
    std::string_view name,
    LayerOp kind,
    std::array<std::string_view, max_inputs> inputs,
    ShapeSpec s) {
  return layer(name, kind, DType::F32, s, {}, inputs);
}

} // namespace make

template <size_t N>
constexpr size_t index_of(Model<N> const& model, std::string_view name) {
  for (size_t i = 0; i < N; ++i) {
    if (model.nodes[i].spec.name == name) {
      return i;
    }
  }

  throw "no layer has that name.";
}

namespace {
constexpr float inv_sqrt(float x) {
  float root = x;
  for (int i = 0; i < 40; ++i) {
    root = 0.5f * (root + x / root);
  }

  return 1.0f / root;
}

// one block, one attention head
constexpr auto make_gpt_spec(uint32_t B, uint32_t T, uint32_t C, uint32_t V) {
  using namespace make;

  uint32_t const H = 4 * C; // feed-forward width

  constexpr FillSpec weight = normal(0.02f);

  return std::to_array<LayerSpec>({
      input("tokens", DType::I32, shape({B, T})),
      input("targets", DType::I32, shape({B, T})),
      input("positions", DType::I32, shape({T})),

      constant("ln_eps", shape({}), scalar(1e-5f)),
      constant(
          "attn_scale", shape({}), scalar(inv_sqrt(static_cast<float>(C)))),
      constant("causal_mask", shape({T, T}), causal_mask()),

      param("wte", shape({V, C}), weight),
      param("wpe", shape({T, C}), weight),
      op("tok_emb", LayerOp::Gather, {"wte", "tokens"}, shape({B, T, C})),
      op("pos_emb", LayerOp::Gather, {"wpe", "positions"}, shape({T, C})),
      op("embed", LayerOp::Add, {"tok_emb", "pos_emb"}, shape({B, T, C})),

      param("ln_1.gain", shape({C}), ones()),
      param("ln_1.bias", shape({C}), zeros()),
      op("ln_1.mean", LayerOp::Mean, {"embed"}, shape({B, T, 1})),
      op("ln_1.centered",
         LayerOp::Sub,
         {"embed", "ln_1.mean"},
         shape({B, T, C})),
      op("ln_1.squared",
         LayerOp::Mul,
         {"ln_1.centered", "ln_1.centered"},
         shape({B, T, C})),
      op("ln_1.var", LayerOp::Mean, {"ln_1.squared"}, shape({B, T, 1})),
      op("ln_1.var_eps",
         LayerOp::Add,
         {"ln_1.var", "ln_eps"},
         shape({B, T, 1})),
      op("ln_1.inv_std", LayerOp::Rsqrt, {"ln_1.var_eps"}, shape({B, T, 1})),
      op("ln_1.normed",
         LayerOp::Mul,
         {"ln_1.centered", "ln_1.inv_std"},
         shape({B, T, C})),
      op("ln_1.scaled",
         LayerOp::Mul,
         {"ln_1.normed", "ln_1.gain"},
         shape({B, T, C})),
      op("ln_1", LayerOp::Add, {"ln_1.scaled", "ln_1.bias"}, shape({B, T, C})),

      param("attn.wq", shape({C, C}), weight),
      param("attn.wk", shape({C, C}), weight),
      param("attn.wv", shape({C, C}), weight),
      op("attn.q", LayerOp::MatMul, {"ln_1", "attn.wq"}, shape({B, T, C})),
      op("attn.k", LayerOp::MatMul, {"ln_1", "attn.wk"}, shape({B, T, C})),
      op("attn.v", LayerOp::MatMul, {"ln_1", "attn.wv"}, shape({B, T, C})),
      op("attn.k_t", LayerOp::Transpose, {"attn.k"}, shape({B, C, T})),
      op("attn.scores",
         LayerOp::MatMul,
         {"attn.q", "attn.k_t"},
         shape({B, T, T})),
      op("attn.scaled",
         LayerOp::Mul,
         {"attn.scores", "attn_scale"},
         shape({B, T, T})),
      op("attn.masked",
         LayerOp::Add,
         {"attn.scaled", "causal_mask"},
         shape({B, T, T})),
      op("attn.weights", LayerOp::Softmax, {"attn.masked"}, shape({B, T, T})),
      op("attn.mixed",
         LayerOp::MatMul,
         {"attn.weights", "attn.v"},
         shape({B, T, C})),
      param("attn.wo", shape({C, C}), weight),
      param("attn.bo", shape({C}), zeros()),
      op("attn.proj",
         LayerOp::MatMul,
         {"attn.mixed", "attn.wo"},
         shape({B, T, C})),
      op("attn", LayerOp::Add, {"attn.proj", "attn.bo"}, shape({B, T, C})),

      op("resid_1", LayerOp::Add, {"embed", "attn"}, shape({B, T, C})),

      param("ln_2.gain", shape({C}), ones()),
      param("ln_2.bias", shape({C}), zeros()),
      op("ln_2.mean", LayerOp::Mean, {"resid_1"}, shape({B, T, 1})),
      op("ln_2.centered",
         LayerOp::Sub,
         {"resid_1", "ln_2.mean"},
         shape({B, T, C})),
      op("ln_2.squared",
         LayerOp::Mul,
         {"ln_2.centered", "ln_2.centered"},
         shape({B, T, C})),
      op("ln_2.var", LayerOp::Mean, {"ln_2.squared"}, shape({B, T, 1})),
      op("ln_2.var_eps",
         LayerOp::Add,
         {"ln_2.var", "ln_eps"},
         shape({B, T, 1})),
      op("ln_2.inv_std", LayerOp::Rsqrt, {"ln_2.var_eps"}, shape({B, T, 1})),
      op("ln_2.normed",
         LayerOp::Mul,
         {"ln_2.centered", "ln_2.inv_std"},
         shape({B, T, C})),
      op("ln_2.scaled",
         LayerOp::Mul,
         {"ln_2.normed", "ln_2.gain"},
         shape({B, T, C})),
      op("ln_2", LayerOp::Add, {"ln_2.scaled", "ln_2.bias"}, shape({B, T, C})),

      param("mlp.w_fc", shape({C, H}), weight),
      param("mlp.b_fc", shape({H}), zeros()),
      op("mlp.fc_mm", LayerOp::MatMul, {"ln_2", "mlp.w_fc"}, shape({B, T, H})),
      op("mlp.fc", LayerOp::Add, {"mlp.fc_mm", "mlp.b_fc"}, shape({B, T, H})),
      op("mlp.act", LayerOp::Gelu, {"mlp.fc"}, shape({B, T, H})),
      param("mlp.w_proj", shape({H, C}), weight),
      param("mlp.b_proj", shape({C}), zeros()),
      op("mlp.proj_mm",
         LayerOp::MatMul,
         {"mlp.act", "mlp.w_proj"},
         shape({B, T, C})),
      op("mlp.proj",
         LayerOp::Add,
         {"mlp.proj_mm", "mlp.b_proj"},
         shape({B, T, C})),

      op("resid_2", LayerOp::Add, {"resid_1", "mlp.proj"}, shape({B, T, C})),

      param("w_head", shape({C, V}), weight),
      op("logits", LayerOp::MatMul, {"resid_2", "w_head"}, shape({B, T, V})),
      op("loss", LayerOp::CrossEntropy, {"logits", "targets"}, shape({})),
  });
}

constexpr auto make_dummy_spec() {
  constexpr uint32_t B = 2; // batch
  constexpr uint32_t T = 8; // sequence length
  constexpr uint32_t C = 16; // model width
  constexpr uint32_t V = 32; // vocabulary size

  return make_gpt_spec(B, T, C, V);
}

constexpr auto dummy_spec = make_dummy_spec();

} // namespace

} // namespace harmony
