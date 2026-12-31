/*
 * Evaluate model graph at compile time, keep everything static so we can
 * type check inputs and outputs.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string_view>
#include <utility>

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
  Rope,

  Mean,
  Softmax,
  CrossEntropy,
};

constexpr std::string_view op_name(LayerOp op) {
  constexpr std::string_view names[] = {
      "input",
      "param",
      "const",
      "gather",
      "transpose",
      "matmul",
      "add",
      "sub",
      "mul",
      "rsqrt",
      "gelu",
      "rope",
      "mean",
      "softmax",
      "cross_entropy",
  };

  return names[static_cast<size_t>(op)];
}

enum class Fill { None, Zeros, Ones, Scalar, Normal, CausalMask, Rotary };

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
// the cosine and sine of every position's angle for every pair, for rope
constexpr FillSpec rotary(float base = 10000.0f) {
  return {Fill::Rotary, base};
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

// the number of trainable values in a model
template <size_t N>
constexpr size_t param_count(Model<N> const& model) {
  size_t count = 0;
  for (Node const& node : model.nodes) {
    count +=
        node.spec.op == LayerOp::Param ? element_count(node.spec.shape) : 0;
  }

  return count;
}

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
// a string usable as a template argument
template <size_t N>
struct Text {
  char chars[N]{};

  constexpr Text() = default;
  constexpr Text(char const (&text)[N]) {
    for (size_t i = 0; i < N; ++i) {
      chars[i] = text[i];
    }
  }
};

template <Text prefix, Text suffix>
struct Scoped {
  static constexpr auto chars = [] {
    std::array<char, sizeof(prefix.chars) + sizeof(suffix.chars)> out{};
    size_t n = 0;
    for (char const c : prefix.chars) {
      if (c != 0) {
        out[n++] = c;
      }
    }
    for (char const c : suffix.chars) {
      if (c != 0) {
        out[n++] = c;
      }
    }

    return out;
  }();
};

// prefix followed by suffix, as a name that lasts for the whole program
template <Text prefix, Text suffix>
inline constexpr std::string_view scoped{Scoped<prefix, suffix>::chars.data()};

// "h3." for block 3 of a model with several blocks; nothing for a lone block
template <size_t Blocks, size_t Block>
inline constexpr Text<8> block_prefix = [] {
  Text<8> text;
  if (Blocks > 1) {
    size_t n = 0;
    text.chars[n++] = 'h';
    if (Block >= 10) {
      text.chars[n++] = static_cast<char>('0' + Block / 10 % 10);
    }
    text.chars[n++] = static_cast<char>('0' + Block % 10);
    text.chars[n++] = '.';
  }

  return text;
}();

template <size_t... N>
constexpr std::array<LayerSpec, (N + ...)> concat(
    std::array<LayerSpec, N> const&... parts) {
  std::array<LayerSpec, (N + ...)> all{};
  size_t n = 0;
  ((std::copy(parts.begin(), parts.end(), all.begin() + n), n += N), ...);

  return all;
}

// one transformer block reading `in`: attention, then a feed-forward layer,
// each behind a layer norm and added back. Its output is p + "resid_2".
// With Rope, queries and keys are turned by their positions before they meet.
template <Text p, bool Rope>
constexpr auto
make_block(uint32_t B, uint32_t T, uint32_t C, std::string_view in) {
  using namespace make;

  uint32_t const H = 4 * C; // feed-forward width

  constexpr FillSpec weight = normal(0.02f);

  auto const before = std::to_array<LayerSpec>({
      param(scoped<p, "ln_1.gain">, shape({C}), ones()),
      param(scoped<p, "ln_1.bias">, shape({C}), zeros()),
      op(scoped<p, "ln_1.mean">, LayerOp::Mean, {in}, shape({B, T, 1})),
      op(scoped<p, "ln_1.centered">,
         LayerOp::Sub,
         {in, scoped<p, "ln_1.mean">},
         shape({B, T, C})),
      op(scoped<p, "ln_1.squared">,
         LayerOp::Mul,
         {scoped<p, "ln_1.centered">, scoped<p, "ln_1.centered">},
         shape({B, T, C})),
      op(scoped<p, "ln_1.var">,
         LayerOp::Mean,
         {scoped<p, "ln_1.squared">},
         shape({B, T, 1})),
      op(scoped<p, "ln_1.var_eps">,
         LayerOp::Add,
         {scoped<p, "ln_1.var">, "ln_eps"},
         shape({B, T, 1})),
      op(scoped<p, "ln_1.inv_std">,
         LayerOp::Rsqrt,
         {scoped<p, "ln_1.var_eps">},
         shape({B, T, 1})),
      op(scoped<p, "ln_1.normed">,
         LayerOp::Mul,
         {scoped<p, "ln_1.centered">, scoped<p, "ln_1.inv_std">},
         shape({B, T, C})),
      op(scoped<p, "ln_1.scaled">,
         LayerOp::Mul,
         {scoped<p, "ln_1.normed">, scoped<p, "ln_1.gain">},
         shape({B, T, C})),
      op(scoped<p, "ln_1">,
         LayerOp::Add,
         {scoped<p, "ln_1.scaled">, scoped<p, "ln_1.bias">},
         shape({B, T, C})),

      param(scoped<p, "attn.wq">, shape({C, C}), weight),
      param(scoped<p, "attn.wk">, shape({C, C}), weight),
      param(scoped<p, "attn.wv">, shape({C, C}), weight),
      op(scoped<p, "attn.q">,
         LayerOp::MatMul,
         {scoped<p, "ln_1">, scoped<p, "attn.wq">},
         shape({B, T, C})),
      op(scoped<p, "attn.k">,
         LayerOp::MatMul,
         {scoped<p, "ln_1">, scoped<p, "attn.wk">},
         shape({B, T, C})),
      op(scoped<p, "attn.v">,
         LayerOp::MatMul,
         {scoped<p, "ln_1">, scoped<p, "attn.wv">},
         shape({B, T, C})),
  });

  std::string_view const q =
      Rope ? scoped<p, "attn.q_rot"> : scoped<p, "attn.q">;
  std::string_view const k =
      Rope ? scoped<p, "attn.k_rot"> : scoped<p, "attn.k">;

  auto const after = std::to_array<LayerSpec>({
      op(scoped<p, "attn.k_t">, LayerOp::Transpose, {k}, shape({B, C, T})),
      op(scoped<p, "attn.scores">,
         LayerOp::MatMul,
         {q, scoped<p, "attn.k_t">},
         shape({B, T, T})),
      op(scoped<p, "attn.scaled">,
         LayerOp::Mul,
         {scoped<p, "attn.scores">, "attn_scale"},
         shape({B, T, T})),
      op(scoped<p, "attn.masked">,
         LayerOp::Add,
         {scoped<p, "attn.scaled">, "causal_mask"},
         shape({B, T, T})),
      op(scoped<p, "attn.weights">,
         LayerOp::Softmax,
         {scoped<p, "attn.masked">},
         shape({B, T, T})),
      op(scoped<p, "attn.mixed">,
         LayerOp::MatMul,
         {scoped<p, "attn.weights">, scoped<p, "attn.v">},
         shape({B, T, C})),
      param(scoped<p, "attn.wo">, shape({C, C}), weight),
      param(scoped<p, "attn.bo">, shape({C}), zeros()),
      op(scoped<p, "attn.proj">,
         LayerOp::MatMul,
         {scoped<p, "attn.mixed">, scoped<p, "attn.wo">},
         shape({B, T, C})),
      op(scoped<p, "attn">,
         LayerOp::Add,
         {scoped<p, "attn.proj">, scoped<p, "attn.bo">},
         shape({B, T, C})),

      op(scoped<p, "resid_1">,
         LayerOp::Add,
         {in, scoped<p, "attn">},
         shape({B, T, C})),

      param(scoped<p, "ln_2.gain">, shape({C}), ones()),
      param(scoped<p, "ln_2.bias">, shape({C}), zeros()),
      op(scoped<p, "ln_2.mean">,
         LayerOp::Mean,
         {scoped<p, "resid_1">},
         shape({B, T, 1})),
      op(scoped<p, "ln_2.centered">,
         LayerOp::Sub,
         {scoped<p, "resid_1">, scoped<p, "ln_2.mean">},
         shape({B, T, C})),
      op(scoped<p, "ln_2.squared">,
         LayerOp::Mul,
         {scoped<p, "ln_2.centered">, scoped<p, "ln_2.centered">},
         shape({B, T, C})),
      op(scoped<p, "ln_2.var">,
         LayerOp::Mean,
         {scoped<p, "ln_2.squared">},
         shape({B, T, 1})),
      op(scoped<p, "ln_2.var_eps">,
         LayerOp::Add,
         {scoped<p, "ln_2.var">, "ln_eps"},
         shape({B, T, 1})),
      op(scoped<p, "ln_2.inv_std">,
         LayerOp::Rsqrt,
         {scoped<p, "ln_2.var_eps">},
         shape({B, T, 1})),
      op(scoped<p, "ln_2.normed">,
         LayerOp::Mul,
         {scoped<p, "ln_2.centered">, scoped<p, "ln_2.inv_std">},
         shape({B, T, C})),
      op(scoped<p, "ln_2.scaled">,
         LayerOp::Mul,
         {scoped<p, "ln_2.normed">, scoped<p, "ln_2.gain">},
         shape({B, T, C})),
      op(scoped<p, "ln_2">,
         LayerOp::Add,
         {scoped<p, "ln_2.scaled">, scoped<p, "ln_2.bias">},
         shape({B, T, C})),

      param(scoped<p, "mlp.w_fc">, shape({C, H}), weight),
      param(scoped<p, "mlp.b_fc">, shape({H}), zeros()),
      op(scoped<p, "mlp.fc_mm">,
         LayerOp::MatMul,
         {scoped<p, "ln_2">, scoped<p, "mlp.w_fc">},
         shape({B, T, H})),
      op(scoped<p, "mlp.fc">,
         LayerOp::Add,
         {scoped<p, "mlp.fc_mm">, scoped<p, "mlp.b_fc">},
         shape({B, T, H})),
      op(scoped<p, "mlp.act">,
         LayerOp::Gelu,
         {scoped<p, "mlp.fc">},
         shape({B, T, H})),
      param(scoped<p, "mlp.w_proj">, shape({H, C}), weight),
      param(scoped<p, "mlp.b_proj">, shape({C}), zeros()),
      op(scoped<p, "mlp.proj_mm">,
         LayerOp::MatMul,
         {scoped<p, "mlp.act">, scoped<p, "mlp.w_proj">},
         shape({B, T, C})),
      op(scoped<p, "mlp.proj">,
         LayerOp::Add,
         {scoped<p, "mlp.proj_mm">, scoped<p, "mlp.b_proj">},
         shape({B, T, C})),

      op(scoped<p, "resid_2">,
         LayerOp::Add,
         {scoped<p, "resid_1">, scoped<p, "mlp.proj">},
         shape({B, T, C})),
  });

  if constexpr (Rope) {
    return concat(
        before,
        std::to_array<LayerSpec>({
            op(q,
               LayerOp::Rope,
               {scoped<p, "attn.q">, "rope_table"},
               shape({B, T, C})),
            op(k,
               LayerOp::Rope,
               {scoped<p, "attn.k">, "rope_table"},
               shape({B, T, C})),
        }),
        after);
  } else {
    return concat(before, after);
  }
}

struct GptFeatures {
  // rotary positions inside attention, in place of a learned vector per
  // position added to the embedding
  bool rope = false;
  // a learned vector for the voice each token belongs to, from a `voices`
  // input holding 0, 1 or 2, or 3 for a token that belongs to none
  bool voices = false;
};

// token ids to a loss, through `Blocks` blocks of one attention head each
template <size_t Blocks = 1, GptFeatures features = {}>
constexpr auto make_gpt_spec(uint32_t B, uint32_t T, uint32_t C, uint32_t V) {
  using namespace make;

  constexpr FillSpec weight = normal(0.02f);
  constexpr bool positions = !features.rope;
  constexpr bool voices = features.voices;

  auto const inputs = [&] {
    auto const always = std::to_array<LayerSpec>({
        input("tokens", DType::I32, shape({B, T})),
        input("targets", DType::I32, shape({B, T})),
    });
    auto const position_ids = std::to_array<LayerSpec>({
        input("positions", DType::I32, shape({T})),
    });
    auto const voice_ids = std::to_array<LayerSpec>({
        input("voices", DType::I32, shape({B, T})),
    });

    if constexpr (positions && voices) {
      return concat(always, position_ids, voice_ids);
    } else if constexpr (positions) {
      return concat(always, position_ids);
    } else if constexpr (voices) {
      return concat(always, voice_ids);
    } else {
      return always;
    }
  }();

  auto const constants = [&] {
    auto const always = std::to_array<LayerSpec>({
        constant("ln_eps", shape({}), scalar(1e-5f)),
        constant(
            "attn_scale", shape({}), scalar(inv_sqrt(static_cast<float>(C)))),
        constant("causal_mask", shape({T, T}), causal_mask()),
    });

    if constexpr (features.rope) {
      return concat(
          always,
          std::to_array<LayerSpec>({
              constant("rope_table", shape({T, C}), rotary()),
          }));
    } else {
      return always;
    }
  }();

  // the embedding: the token's vector, plus its position's and its voice's
  auto const embedding = [&] {
    auto const wte =
        std::to_array<LayerSpec>({param("wte", shape({V, C}), weight)});
    auto const wpe =
        std::to_array<LayerSpec>({param("wpe", shape({T, C}), weight)});
    auto const wve =
        std::to_array<LayerSpec>({param("wve", shape({4, C}), weight)});
    auto const tok = std::to_array<LayerSpec>({
        op("tok_emb", LayerOp::Gather, {"wte", "tokens"}, shape({B, T, C})),
    });
    auto const pos = std::to_array<LayerSpec>({
        op("pos_emb", LayerOp::Gather, {"wpe", "positions"}, shape({T, C})),
    });
    auto const voice = std::to_array<LayerSpec>({
        op("voice_emb", LayerOp::Gather, {"wve", "voices"}, shape({B, T, C})),
    });

    if constexpr (positions && voices) {
      return concat(
          wte,
          wpe,
          wve,
          tok,
          pos,
          voice,
          std::to_array<LayerSpec>({
              op("tok_pos",
                 LayerOp::Add,
                 {"tok_emb", "pos_emb"},
                 shape({B, T, C})),
              op("embed",
                 LayerOp::Add,
                 {"tok_pos", "voice_emb"},
                 shape({B, T, C})),
          }));
    } else if constexpr (positions) {
      return concat(
          wte,
          wpe,
          tok,
          pos,
          std::to_array<LayerSpec>({
              op("embed",
                 LayerOp::Add,
                 {"tok_emb", "pos_emb"},
                 shape({B, T, C})),
          }));
    } else if constexpr (voices) {
      return concat(
          wte,
          wve,
          tok,
          voice,
          std::to_array<LayerSpec>({
              op("embed",
                 LayerOp::Add,
                 {"tok_emb", "voice_emb"},
                 shape({B, T, C})),
          }));
    } else {
      return concat(wte, tok);
    }
  }();

  std::string_view const embedded = positions || voices ? "embed" : "tok_emb";

  auto const blocks = [&]<size_t... I>(std::index_sequence<I...>) {
    return concat(
        make_block<block_prefix<Blocks, I>, features.rope>(
            B,
            T,
            C,
            I == 0 ? embedded
                   : scoped<
                         block_prefix<Blocks, I == 0 ? 0 : I - 1>,
                         "resid_2">)...);
  }(std::make_index_sequence<Blocks>());

  std::string_view const last =
      scoped<block_prefix<Blocks, Blocks - 1>, "resid_2">;

  auto const tail = std::to_array<LayerSpec>({
      param("w_head", shape({C, V}), weight),
      op("logits", LayerOp::MatMul, {last, "w_head"}, shape({B, T, V})),
      op("loss", LayerOp::CrossEntropy, {"logits", "targets"}, shape({})),
  });

  return concat(inputs, constants, embedding, blocks, tail);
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
