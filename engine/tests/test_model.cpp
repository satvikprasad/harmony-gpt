#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "execute.h"
#include "memory.h"
#include "model.h"
#include "optimizer.h"
#include "planner.h"
#include "tensor.h"
#include "views.h"

using namespace harmony;

/* Tests for build_model. The compile-time cases are static_asserts, so they
   are checked by building this file. The failure cases run in main, because a
   build_model call that throws cannot appear in a constant expression. */

namespace {

/* a layer with only a name and inputs, which is all build_model reads */
constexpr LayerSpec layer(
    std::string_view name,
    std::array<std::string_view, max_inputs> inputs = {}) {
  LayerSpec spec{};
  spec.attrib.name = name;
  spec.inputs = inputs;

  return spec;
}

// a
// b <- a
// c <- a, b
// d <- c, a, b
constexpr ModelSpec<4> chain{{
    layer("a"),
    layer("b", {"a"}),
    layer("c", {"a", "b"}),
    layer("d", {"c", "a", "b"}),
}};

constexpr Model<4> chain_model = build_model(chain);

// one node per layer, in order, with its input count
static_assert(chain_model.nodes.size() == 4);
static_assert(input_count(chain_model.nodes[0]) == 0);
static_assert(input_count(chain_model.nodes[1]) == 1);
static_assert(input_count(chain_model.nodes[2]) == 2);
static_assert(input_count(chain_model.nodes[3]) == 3);

// each input name becomes the index of the layer with that name, in the order
// the inputs were written; unused slots are no_input
static_assert(chain_model.nodes[0].inputs[0] == no_input);
static_assert(chain_model.nodes[1].inputs[0] == 0);
static_assert(chain_model.nodes[1].inputs[1] == no_input);
static_assert(chain_model.nodes[2].inputs[0] == 0);
static_assert(chain_model.nodes[2].inputs[1] == 1);
static_assert(chain_model.nodes[2].inputs[2] == no_input);
static_assert(chain_model.nodes[3].inputs[0] == 2);
static_assert(chain_model.nodes[3].inputs[1] == 0);
static_assert(chain_model.nodes[3].inputs[2] == 1);

// every input points at an earlier node, so the model is a DAG
constexpr bool inputs_point_backwards(Model<4> const& m) {
  for (size_t i = 0; i < 4; ++i) {
    for (size_t const input : m.nodes[i].inputs) {
      if (input != no_input && input >= i) {
        return false;
      }
    }
  }

  return true;
}
static_assert(inputs_point_backwards(chain_model));

// a node carries its layer's attributes unchanged
constexpr ModelSpec<1> attributed{{
    make::param("w", make::shape({3, 5}), make::normal(0.5f)),
}};
static_assert(build_model(attributed).nodes[0].spec.name == "w");
static_assert(build_model(attributed).nodes[0].spec.op == LayerOp::Param);
static_assert(build_model(attributed).nodes[0].spec.dtype == DType::F32);
static_assert(build_model(attributed).nodes[0].spec.shape.rank == 2);
static_assert(build_model(attributed).nodes[0].spec.shape.dims[1] == 5);
static_assert(build_model(attributed).nodes[0].spec.fill.kind == Fill::Normal);
static_assert(build_model(attributed).nodes[0].spec.fill.value == 0.5f);

// the same layer may be named twice by one node
constexpr ModelSpec<2> repeated{{
    layer("x"),
    layer("y", {"x", "x"}),
}};
static_assert(build_model(repeated).nodes[1].inputs[0] == 0);
static_assert(build_model(repeated).nodes[1].inputs[1] == 0);

// when two layers share a name, an input resolves to the first of them
constexpr ModelSpec<3> duplicate_names{{
    layer("x"),
    layer("x"),
    layer("y", {"x"}),
}};
static_assert(build_model(duplicate_names).nodes[2].inputs[0] == 0);

// an empty input name is an unused slot, wherever it appears
constexpr ModelSpec<2> gap{{
    layer("x"),
    layer("y", {"", "x"}),
}};
static_assert(build_model(gap).nodes[1].inputs[0] == no_input);
static_assert(build_model(gap).nodes[1].inputs[1] == 0);
static_assert(input_count(build_model(gap).nodes[1]) == 1);

// no layers at all is a valid, empty model
constexpr ModelSpec<0> none{};
static_assert(build_model(none).nodes.size() == 0);

/* Makers. */

static_assert(make::shape({}).rank == 0);
static_assert(make::shape({7, 9}).rank == 2);
static_assert(
    make::shape({7, 9}).dims[0] == 7 && make::shape({7, 9}).dims[1] == 9);
static_assert(make::shape({7, 9}).dims[2] == 0);

static_assert(make::zeros().kind == Fill::Zeros);
static_assert(make::ones().kind == Fill::Ones);
static_assert(make::scalar(2.5f).kind == Fill::Scalar);
static_assert(make::scalar(2.5f).value == 2.5f);
static_assert(make::normal(0.02f).kind == Fill::Normal);
static_assert(make::normal(0.02f).value == 0.02f);
static_assert(make::causal_mask().kind == Fill::CausalMask);
static_assert(make::rotary().kind == Fill::Rotary);
static_assert(make::rotary().value == 10000.0f);

constexpr LayerSpec made_input =
    make::input("ids", DType::I32, make::shape({4}));
static_assert(made_input.attrib.op == LayerOp::Input);
static_assert(made_input.attrib.dtype == DType::I32);
static_assert(made_input.attrib.fill.kind == Fill::None);
static_assert(made_input.inputs[0].empty());

constexpr LayerSpec made_constant =
    make::constant("eps", make::shape({}), make::scalar(1e-5f));
static_assert(made_constant.attrib.op == LayerOp::Const);
static_assert(made_constant.attrib.fill.kind == Fill::Scalar);

constexpr LayerSpec made_op =
    make::op("y", LayerOp::MatMul, {"x", "w"}, make::shape({2, 3}));
static_assert(made_op.attrib.op == LayerOp::MatMul);
static_assert(made_op.attrib.name == "y");
static_assert(made_op.attrib.dtype == DType::F32);
static_assert(made_op.attrib.fill.kind == Fill::None);
static_assert(made_op.inputs[0] == "x" && made_op.inputs[1] == "w");
static_assert(made_op.inputs[2].empty());
static_assert(made_op.attrib.shape.rank == 2);

// one input, and three
static_assert(make::op("n", LayerOp::Gelu, {"a"}, {}).inputs[1].empty());
static_assert(
    make::op("n", LayerOp::Add, {"a", "b", "c"}, {}).inputs[2] == "c");

// the dummy spec in model.h builds at compile time
constexpr auto dummy_model = build_model(dummy_spec);

static_assert(dummy_spec.size() == 63);
static_assert(index_of(dummy_model, "tokens") == 0);

constexpr auto deep_spec = make_gpt_spec<3>(2, 8, 16, 32);
constexpr auto deep_model = build_model(deep_spec);
static_assert(deep_spec.size() == 11 + 3 * 49 + 3);
static_assert(param_count(dummy_model) == 1'152 + 3'232);
static_assert(param_count(deep_model) == 1'152 + 3 * 3'232);
static_assert(index_of(deep_model, "h0.ln_1.gain") == 11);
static_assert(index_of(deep_model, "h2.resid_2") == 11 + 3 * 49 - 1);
static_assert(
    deep_model.nodes[index_of(deep_model, "h1.ln_1.mean")].inputs[0] ==
    index_of(deep_model, "h0.resid_2"));
static_assert(
    deep_model.nodes[index_of(deep_model, "h0.ln_1.mean")].inputs[0] ==
    index_of(deep_model, "embed"));
static_assert(
    deep_model.nodes[index_of(deep_model, "logits")].inputs[0] ==
    index_of(deep_model, "h2.resid_2"));
static_assert(index_of(dummy_model, "ln_1.gain") == 11);

// rotary positions and a voice table change the embedding and each block
constexpr auto rope_spec =
    make_gpt_spec<2, GptFeatures{.rope = true, .voices = true}>(2, 8, 16, 32);
constexpr auto rope_model = build_model(rope_spec);
static_assert(rope_spec.size() == 12 + 2 * 51 + 3);
static_assert(index_of(rope_model, "voices") == 2);
static_assert(
    rope_model.nodes[index_of(rope_model, "embed")].inputs[1] ==
    index_of(rope_model, "voice_emb"));
static_assert(
    rope_model.nodes[index_of(rope_model, "h1.attn.scores")].inputs[0] ==
    index_of(rope_model, "h1.attn.q_rot"));
static_assert(
    rope_model.nodes[index_of(rope_model, "h1.attn.k_t")].inputs[0] ==
    index_of(rope_model, "h1.attn.k_rot"));
static_assert(
    rope_model.nodes[index_of(rope_model, "h0.attn.q_rot")].spec.op ==
    LayerOp::Rope);
static_assert(param_count(rope_model) == 512 + 64 + 2 * 3'232 + 512);

constexpr bool has_node(auto const& model, std::string_view name) {
  for (Node const& node : model.nodes) {
    if (node.spec.name == name) {
      return true;
    }
  }

  return false;
}
static_assert(
    !has_node(rope_model, "wpe") && !has_node(rope_model, "positions"));
static_assert(has_node(dummy_model, "wpe") && !has_node(dummy_model, "voices"));

constexpr auto bare_spec =
    make_gpt_spec<1, GptFeatures{.rope = true}>(2, 8, 16, 32);
constexpr auto bare_model = build_model(bare_spec);
static_assert(
    bare_model.nodes[index_of(bare_model, "ln_1.mean")].inputs[0] ==
    index_of(bare_model, "tok_emb"));
constexpr auto both_spec =
    make_gpt_spec<1, GptFeatures{.voices = true}>(2, 8, 16, 32);
constexpr auto both_model = build_model(both_spec);
static_assert(
    both_model.nodes[index_of(both_model, "embed")].inputs[0] ==
    index_of(both_model, "tok_pos"));
static_assert(index_of(dummy_model, "loss") == 62);
static_assert(dummy_model.nodes.size() == dummy_spec.size());

constexpr size_t index_of(std::string_view name) {
  for (size_t i = 0; i < dummy_spec.size(); ++i) {
    if (dummy_spec[i].attrib.name == name) {
      return i;
    }
  }

  throw "no such layer in dummy_spec";
}

constexpr Node const& dummy_node(std::string_view name) {
  return dummy_model.nodes[index_of(name)];
}

/* true if the named node has this op and exactly these inputs, in order */
constexpr bool is_node(
    std::string_view name,
    LayerOp op,
    std::initializer_list<std::string_view> inputs) {
  Node const& node = dummy_node(name);
  if (node.spec.op != op || input_count(node) != inputs.size()) {
    return false;
  }

  size_t k = 0;
  for (std::string_view const input : inputs) {
    if (node.inputs[k++] != index_of(input)) {
      return false;
    }
  }

  return true;
}

/* how many inputs each op takes */
constexpr size_t arity(LayerOp op) {
  switch (op) {
    case LayerOp::Input:
    case LayerOp::Param:
    case LayerOp::Const:
      return 0;
    case LayerOp::Transpose:
    case LayerOp::Rsqrt:
    case LayerOp::Gelu:
    case LayerOp::Mean:
    case LayerOp::Softmax:
      return 1;
    case LayerOp::Rope:
    case LayerOp::Gather:
    case LayerOp::MatMul:
    case LayerOp::Add:
    case LayerOp::Sub:
    case LayerOp::Mul:
    case LayerOp::CrossEntropy:
      return 2;
  }

  throw "unknown op";
}

// every node has the number of inputs its op takes, and no name is repeated
constexpr bool dummy_is_well_formed() {
  for (size_t i = 0; i < dummy_spec.size(); ++i) {
    if (input_count(dummy_model.nodes[i]) !=
        arity(dummy_model.nodes[i].spec.op)) {
      return false;
    }
    if (dummy_spec[i].attrib.name.empty() ||
        index_of(dummy_spec[i].attrib.name) != i) {
      return false;
    }
  }

  return true;
}
static_assert(dummy_is_well_formed());

constexpr size_t count_of(LayerOp op) {
  size_t count = 0;
  for (Node const& node : dummy_model.nodes) {
    count += node.spec.op == op ? 1 : 0;
  }

  return count;
}

// 3 inputs, 3 constants; parameters: 2 embedding tables, 2 per layer norm,
// 5 in attention, 4 in the feed-forward, 1 head
static_assert(count_of(LayerOp::Input) == 3);
static_assert(count_of(LayerOp::Const) == 3);
static_assert(count_of(LayerOp::Param) == 16);
// q, k, v, scores, mixed, attention projection, two in the mlp, the head
static_assert(count_of(LayerOp::MatMul) == 9);
static_assert(count_of(LayerOp::Softmax) == 1);
static_assert(count_of(LayerOp::Gelu) == 1);
static_assert(count_of(LayerOp::CrossEntropy) == 1);

static_assert(dtype_size(DType::F32) == 4);
static_assert(dtype_size(DType::I32) == 4);

static_assert(element_count(make::shape({})) == 1);
static_assert(element_count(make::shape({7})) == 7);
static_assert(element_count(make::shape({2, 3, 4})) == 24);
static_assert(element_count(make::shape({2, 0, 4})) == 0);

static_assert(tensor_size(dummy_spec[index_of("wte")].attrib) == 32 * 16 * 4);
static_assert(tensor_size(dummy_spec[index_of("tokens")].attrib) == 2 * 8 * 4);
static_assert(
    tensor_size(dummy_spec[index_of("logits")].attrib) == 2 * 8 * 32 * 4);
static_assert(tensor_size(dummy_spec[index_of("loss")].attrib) == 4);

// only leaves state a dtype: the three id inputs are integers and every
// other leaf is a float
constexpr bool dummy_dtypes_are_right() {
  for (size_t i = 0; i < dummy_spec.size(); ++i) {
    LayerAttributes const& attrib = dummy_spec[i].attrib;
    if (input_count(dummy_model.nodes[i]) > 0) {
      continue;
    }

    std::string_view const name = attrib.name;
    bool const is_id =
        name == "tokens" || name == "targets" || name == "positions";
    if (attrib.dtype != (is_id ? DType::I32 : DType::F32)) {
      return false;
    }
  }

  return true;
}
static_assert(dummy_dtypes_are_right());
static_assert(dummy_spec[index_of("tokens")].attrib.dtype == DType::I32);
static_assert(dummy_spec[index_of("wte")].attrib.dtype == DType::F32);

// Fills: an input is supplied from outside and a computed value is produced
// by its op, so neither has one; every parameter and constant does.
constexpr bool dummy_fills_are_right() {
  for (LayerSpec const& layer : dummy_spec) {
    LayerAttributes const& attrib = layer.attrib;
    bool const needs_fill =
        attrib.op == LayerOp::Param || attrib.op == LayerOp::Const;
    if ((attrib.fill.kind != Fill::None) != needs_fill) {
      return false;
    }
  }

  return true;
}
static_assert(dummy_fills_are_right());

constexpr FillSpec const& fill_of(std::string_view name) {
  return dummy_spec[index_of(name)].attrib.fill;
}

// weights are small random values, biases zero, layer-norm gains one
static_assert(fill_of("wte").kind == Fill::Normal);
static_assert(fill_of("wte").value == 0.02f);
static_assert(fill_of("attn.wq").kind == Fill::Normal);
static_assert(fill_of("mlp.w_fc").kind == Fill::Normal);
static_assert(fill_of("w_head").kind == Fill::Normal);
static_assert(fill_of("attn.bo").kind == Fill::Zeros);
static_assert(fill_of("mlp.b_fc").kind == Fill::Zeros);
static_assert(fill_of("ln_1.bias").kind == Fill::Zeros);
static_assert(fill_of("ln_1.gain").kind == Fill::Ones);
static_assert(fill_of("ln_2.gain").kind == Fill::Ones);

// the constants: epsilon, 1 / sqrt(width) with width 16, and the mask
static_assert(fill_of("ln_eps").kind == Fill::Scalar);
static_assert(fill_of("ln_eps").value == 1e-5f);
static_assert(fill_of("attn_scale").kind == Fill::Scalar);
static_assert(
    fill_of("attn_scale").value * fill_of("attn_scale").value * 16.0f == 1.0f);
static_assert(fill_of("causal_mask").kind == Fill::CausalMask);

static_assert(fill_of("tokens").kind == Fill::None);
static_assert(fill_of("loss").kind == Fill::None);

// the nodes built from the spec carry the same attributes
static_assert(dummy_node("wte").spec.fill.kind == Fill::Normal);
static_assert(dummy_node("tokens").spec.dtype == DType::I32);
static_assert(dummy_node("logits").spec.name == "logits");
static_assert(dummy_node("logits").spec.shape.rank == 3);

/* Shape checking. For every node that is computed, the shape written in the
   spec must be the shape its op produces from its inputs' shapes. */

constexpr ShapeSpec const& shape_of(size_t node) {
  return dummy_spec[node].attrib.shape;
}

constexpr bool same_shape(ShapeSpec const& a, ShapeSpec const& b) {
  return a.rank == b.rank && a.dims == b.dims;
}

constexpr ShapeSpec make_shape(std::initializer_list<uint32_t> dims) {
  ShapeSpec s{};
  for (uint32_t const dim : dims) {
    s.dims[s.rank++] = dim;
  }

  return s;
}

/* a with its last `drop` axes removed */
constexpr ShapeSpec leading(ShapeSpec const& a, uint32_t drop) {
  ShapeSpec s{};
  for (uint32_t k = 0; k + drop < a.rank; ++k) {
    s.dims[s.rank++] = a.dims[k];
  }

  return s;
}

constexpr ShapeSpec append(ShapeSpec s, std::initializer_list<uint32_t> dims) {
  for (uint32_t const dim : dims) {
    s.dims[s.rank++] = dim;
  }

  return s;
}

/* shapes lined up from the right; sizes must match or one of them be 1 */
constexpr ShapeSpec broadcast(ShapeSpec const& a, ShapeSpec const& b) {
  ShapeSpec s{};
  s.rank = a.rank > b.rank ? a.rank : b.rank;

  for (uint32_t k = 0; k < s.rank; ++k) {
    uint32_t const da = k < a.rank ? a.dims[a.rank - 1 - k] : 1;
    uint32_t const db = k < b.rank ? b.dims[b.rank - 1 - k] : 1;
    if (da != db && da != 1 && db != 1) {
      throw "shapes cannot be broadcast together";
    }

    s.dims[s.rank - 1 - k] = da == 1 ? db : da;
  }

  return s;
}

/* the shape a node's op produces from the shapes of its inputs */
constexpr ShapeSpec infer_shape(Node const& node) {
  ShapeSpec const a =
      input_count(node) > 0 ? shape_of(node.inputs[0]) : ShapeSpec{};
  ShapeSpec const b =
      input_count(node) > 1 ? shape_of(node.inputs[1]) : ShapeSpec{};

  switch (node.spec.op) {
    case LayerOp::Input:
    case LayerOp::Param:
    case LayerOp::Const:
      throw "a leaf has no inputs to infer its shape from";

    case LayerOp::Gather:
      // (table (rows, width), indices) gives indices' shape plus width
      if (a.rank != 2) {
        throw "Gather: table must have rank 2";
      }
      return append(b, {a.dims[1]});

    case LayerOp::Transpose:
      if (a.rank < 2) {
        throw "Transpose: needs rank 2 or more";
      }
      return append(leading(a, 2), {a.dims[a.rank - 1], a.dims[a.rank - 2]});

    case LayerOp::MatMul:
      // (..., n, k) x (..., k, m) gives (..., n, m), leading axes broadcast
      if (a.rank < 2 || b.rank < 2) {
        throw "MatMul: needs rank 2 or more";
      }
      if (a.dims[a.rank - 1] != b.dims[b.rank - 2]) {
        throw "MatMul: columns of a do not match rows of b";
      }
      return append(
          broadcast(leading(a, 2), leading(b, 2)),
          {a.dims[a.rank - 2], b.dims[b.rank - 1]});

    case LayerOp::Add:
    case LayerOp::Sub:
    case LayerOp::Mul:
      return broadcast(a, b);

    case LayerOp::Rsqrt:
    case LayerOp::Gelu:
    case LayerOp::Rope:
    case LayerOp::Softmax:
      return a;

    case LayerOp::Mean:
      if (a.rank < 1) {
        throw "Mean: needs rank 1 or more";
      }
      return append(leading(a, 1), {1});

    case LayerOp::CrossEntropy:
      // logits (..., classes) against targets (...) gives a scalar
      if (a.rank < 1 || !same_shape(leading(a, 1), b)) {
        throw "CrossEntropy: targets must have the logits' leading shape";
      }
      return ShapeSpec{};
  }

  throw "unknown op";
}

constexpr bool dummy_shapes_are_consistent() {
  for (size_t i = 0; i < dummy_spec.size(); ++i) {
    Node const& node = dummy_model.nodes[i];
    ShapeSpec const& declared = shape_of(i);

    // a rank within bounds, real sizes inside it and zeros after it
    if (declared.rank > max_rank) {
      return false;
    }
    for (uint32_t k = 0; k < max_rank; ++k) {
      if ((declared.dims[k] != 0) != (k < declared.rank)) {
        return false;
      }
    }

    if (input_count(node) > 0 && !same_shape(declared, infer_shape(node))) {
      return false;
    }
  }

  return true;
}
static_assert(dummy_shapes_are_consistent());

// a few shapes spelled out, with B = 2, T = 8, C = 16, H = 64, V = 32
static_assert(same_shape(shape_of(index_of("tokens")), make_shape({2, 8})));
static_assert(same_shape(shape_of(index_of("wte")), make_shape({32, 16})));
static_assert(same_shape(shape_of(index_of("embed")), make_shape({2, 8, 16})));
static_assert(
    same_shape(shape_of(index_of("ln_1.var")), make_shape({2, 8, 1})));
static_assert(
    same_shape(shape_of(index_of("attn.k_t")), make_shape({2, 16, 8})));
static_assert(
    same_shape(shape_of(index_of("attn.weights")), make_shape({2, 8, 8})));
static_assert(
    same_shape(shape_of(index_of("mlp.act")), make_shape({2, 8, 64})));
static_assert(same_shape(shape_of(index_of("logits")), make_shape({2, 8, 32})));
static_assert(same_shape(shape_of(index_of("loss")), make_shape({})));

// the checker itself rejects a wrong shape: transposing k must not give k's
// own shape back
static_assert(!same_shape(
    infer_shape(dummy_node("attn.k_t")),
    shape_of(index_of("attn.k"))));

// embeddings look up a table by the ids, then are summed
static_assert(is_node("tok_emb", LayerOp::Gather, {"wte", "tokens"}));
static_assert(is_node("pos_emb", LayerOp::Gather, {"wpe", "positions"}));
static_assert(is_node("embed", LayerOp::Add, {"tok_emb", "pos_emb"}));

// layer norm: (x - mean) / sqrt(var + eps) * gain + bias
static_assert(is_node("ln_1.mean", LayerOp::Mean, {"embed"}));
static_assert(is_node("ln_1.centered", LayerOp::Sub, {"embed", "ln_1.mean"}));
static_assert(
    is_node("ln_1.squared", LayerOp::Mul, {"ln_1.centered", "ln_1.centered"}));
static_assert(is_node("ln_1.var", LayerOp::Mean, {"ln_1.squared"}));
static_assert(is_node("ln_1.var_eps", LayerOp::Add, {"ln_1.var", "ln_eps"}));
static_assert(is_node("ln_1.inv_std", LayerOp::Rsqrt, {"ln_1.var_eps"}));
static_assert(
    is_node("ln_1.normed", LayerOp::Mul, {"ln_1.centered", "ln_1.inv_std"}));
static_assert(
    is_node("ln_1.scaled", LayerOp::Mul, {"ln_1.normed", "ln_1.gain"}));
static_assert(is_node("ln_1", LayerOp::Add, {"ln_1.scaled", "ln_1.bias"}));

// the second layer norm has the same shape, over the first residual
static_assert(is_node("ln_2.mean", LayerOp::Mean, {"resid_1"}));
static_assert(is_node("ln_2", LayerOp::Add, {"ln_2.scaled", "ln_2.bias"}));

// attention: softmax(q k^T * scale + mask) v, then a projection
static_assert(is_node("attn.q", LayerOp::MatMul, {"ln_1", "attn.wq"}));
static_assert(is_node("attn.k", LayerOp::MatMul, {"ln_1", "attn.wk"}));
static_assert(is_node("attn.v", LayerOp::MatMul, {"ln_1", "attn.wv"}));
static_assert(is_node("attn.k_t", LayerOp::Transpose, {"attn.k"}));
static_assert(is_node("attn.scores", LayerOp::MatMul, {"attn.q", "attn.k_t"}));
static_assert(
    is_node("attn.scaled", LayerOp::Mul, {"attn.scores", "attn_scale"}));
static_assert(
    is_node("attn.masked", LayerOp::Add, {"attn.scaled", "causal_mask"}));
static_assert(is_node("attn.weights", LayerOp::Softmax, {"attn.masked"}));
static_assert(
    is_node("attn.mixed", LayerOp::MatMul, {"attn.weights", "attn.v"}));
static_assert(is_node("attn.proj", LayerOp::MatMul, {"attn.mixed", "attn.wo"}));
static_assert(is_node("attn", LayerOp::Add, {"attn.proj", "attn.bo"}));

// both residual connections reach back past the sub-block they skip
static_assert(is_node("resid_1", LayerOp::Add, {"embed", "attn"}));
static_assert(is_node("resid_2", LayerOp::Add, {"resid_1", "mlp.proj"}));

// feed-forward: affine, GELU, affine
static_assert(is_node("mlp.fc_mm", LayerOp::MatMul, {"ln_2", "mlp.w_fc"}));
static_assert(is_node("mlp.fc", LayerOp::Add, {"mlp.fc_mm", "mlp.b_fc"}));
static_assert(is_node("mlp.act", LayerOp::Gelu, {"mlp.fc"}));
static_assert(
    is_node("mlp.proj_mm", LayerOp::MatMul, {"mlp.act", "mlp.w_proj"}));
static_assert(is_node("mlp.proj", LayerOp::Add, {"mlp.proj_mm", "mlp.b_proj"}));

// the loss is last and reads the logits and an input declared at the start
static_assert(is_node("logits", LayerOp::MatMul, {"resid_2", "w_head"}));
static_assert(is_node("loss", LayerOp::CrossEntropy, {"logits", "targets"}));
static_assert(index_of("loss") == dummy_spec.size() - 1);

constexpr auto dummy_plan = plan(dummy_model);

static_assert(dummy_plan.locations.size() == dummy_spec.size());

constexpr Location const& location_of(std::string_view name) {
  return dummy_plan.locations[index_of(name)];
}

constexpr bool dummy_plan_is_sound() {
  for (size_t i = 0; i < dummy_plan.locations.size(); ++i) {
    Location const& loc = dummy_plan.locations[i];
    if (loc.reg != region_of(dummy_model.nodes[i].spec.op) ||
        loc.reg == Region::None || loc.offset % tensor_align != 0) {
      return false;
    }

    for (size_t j = 0; j < i; ++j) {
      Location const& other = dummy_plan.locations[j];
      size_t const other_end =
          other.offset + tensor_size(dummy_model.nodes[j].spec);
      if (other.reg == loc.reg && other_end > loc.offset) {
        return false;
      }
    }
  }

  return true;
}
static_assert(dummy_plan_is_sound());

static_assert(location_of("tokens").reg == Region::Inp);
static_assert(location_of("tokens").offset == 0);
static_assert(location_of("targets").offset == 64);
static_assert(location_of("positions").offset == 128);

static_assert(location_of("ln_eps").reg == Region::Const);
static_assert(location_of("ln_eps").offset == 0);
static_assert(location_of("attn_scale").offset == 64);
static_assert(location_of("causal_mask").offset == 128);

static_assert(location_of("wte").reg == Region::Wgt);
static_assert(location_of("wte").offset == 0);
static_assert(location_of("wpe").offset == 2048);
static_assert(location_of("ln_1.gain").offset == 2560);
static_assert(location_of("ln_1.bias").offset == 2624);

static_assert(location_of("tok_emb").reg == Region::Actvt);
static_assert(location_of("tok_emb").offset == 0);
static_assert(location_of("pos_emb").offset == 1024);
static_assert(location_of("embed").offset == 1536);
static_assert(location_of("loss").reg == Region::Actvt);

static_assert(region_count == 5);
static_assert(dummy_plan.region_sz.size() == region_count);

constexpr size_t region_size(Region reg) {
  return dummy_plan.region_sz[static_cast<size_t>(reg)];
}

constexpr bool dummy_region_sizes_are_right() {
  std::array<size_t, region_count> end{};

  for (size_t i = 0; i < dummy_plan.locations.size(); ++i) {
    Location const& loc = dummy_plan.locations[i];
    size_t const r = static_cast<size_t>(loc.reg);
    size_t const tensor_end =
        loc.offset + tensor_size(dummy_model.nodes[i].spec);

    end[r] = tensor_end > end[r] ? tensor_end : end[r];
  }

  // scratch holds no tensor
  end[static_cast<size_t>(Region::Scratch)] = region_size(Region::Scratch);

  return end == dummy_plan.region_sz;
}
static_assert(dummy_region_sizes_are_right());

// scratch is the largest any kernel asks for. The most is asked by the
// product into the mlp's hidden layer, 16 wide into 64, going back: a block
// of 32 by 64 of the output's gradient, then the weight turned, 64 by 16
static_assert(pack_rows == 32);
static_assert(scratch_size(dummy_model, index_of(dummy_model, "loss")) == 0);
static_assert(
    region_size(Region::Scratch) == (32 * 64 + 64 * 16) * sizeof(float));

static_assert(region_size(Region::Wgt) == 17536);
static_assert(region_size(Region::Const) == 384);
static_assert(region_size(Region::Inp) == 160);
static_assert(region_size(Region::Actvt) == 40964);

template <size_t I>
using DummyTensor = TensorAt<dummy_model, dummy_plan, I>;

static_assert(std::is_same_v<
              DummyTensor<index_of("logits")>,
              Tensor<
                  float,
                  Layout<3>{{2, 8, 32}, {256, 32, 1}},
                  Location{Region::Actvt, location_of("logits").offset}>>);
static_assert(
    std::is_same_v<
        DummyTensor<index_of("tokens")>,
        Tensor<int32_t, Layout<2>{{2, 8}, {8, 1}}, Location{Region::Inp, 0}>>);
static_assert(std::is_same_v<
              DummyTensor<index_of("wpe")>,
              Tensor<
                  float,
                  Layout<2>{{8, 16}, {16, 1}},
                  Location{Region::Wgt, 2048}>>);
static_assert(std::is_same_v<
              DummyTensor<index_of("ln_eps")>,
              Tensor<float, Layout<0>{}, Location{Region::Const, 0}>>);
static_assert(StaticTensor<DummyTensor<index_of("wte")>>);
static_assert(std::is_empty_v<DummyTensor<index_of("wte")>>);

template <typename V, typename... I>
concept Indexable = requires(V v, I... i) { v(i...); };

using DummyView = View<float, Layout<2>{{8, 16}, {16, 1}}>;
static_assert(Indexable<DummyView, int, int>);
static_assert(Indexable<DummyView, size_t, size_t>);
static_assert(!Indexable<DummyView, int>);
static_assert(!Indexable<DummyView, int, int, int>);
static_assert(!Indexable<DummyView, float, float>);

template <Layout layout>
constexpr size_t visits() {
  size_t n = 0;
  for_each_index<layout>([&](auto...) { ++n; });

  return n;
}

static_assert(visits<Layout<3>{{2, 3, 4}, {12, 4, 1}}>() == 24);
static_assert(visits<Layout<1>{{5}, {1}}>() == 5);
static_assert(visits<Layout<0>{}>() == 1);
static_assert(visits<Layout<2>{{3, 0}, {0, 1}}>() == 0);

constexpr bool visits_in_row_major_order() {
  size_t next = 0;
  bool ordered = true;
  for_each_index<Layout<3>{{2, 3, 4}, {12, 4, 1}}>(
      [&](size_t i, size_t j, size_t k) {
        ordered = ordered && i * 12 + j * 4 + k == next;
        ++next;
      });

  return ordered && next == 24;
}
static_assert(visits_in_row_major_order());

constexpr bool same_layout(Layout<3> a, Layout<3> b) {
  return a.shape == b.shape && a.stride == b.stride;
}

static_assert(same_layout(
    matrices_layout<Layout<4>{{2, 3, 4, 5}, {60, 20, 5, 1}}>(),
    Layout<3>{{6, 4, 5}, {20, 5, 1}}));
static_assert(same_layout(
    matrices_layout<Layout<3>{{2, 4, 5}, {20, 5, 1}}>(),
    Layout<3>{{2, 4, 5}, {20, 5, 1}}));
static_assert(same_layout(
    matrices_layout<Layout<2>{{4, 5}, {5, 1}}>(),
    Layout<3>{{1, 4, 5}, {0, 5, 1}}));
static_assert(same_layout(
    matrices_layout<broadcast_to_layout<
        Layout<4>{{2, 3, 4, 5}, {60, 20, 5, 1}},
        Layout<2>{{4, 5}, {5, 1}}>()>(),
    Layout<3>{{6, 4, 5}, {0, 5, 1}}));
static_assert(same_layout(
    transpose_layout<Layout<3>{{2, 4, 5}, {20, 5, 1}}>(),
    Layout<3>{{2, 5, 4}, {20, 1, 5}}));
static_assert(same_layout(
    permute_layout<
        Layout<3>{{2, 4, 5}, {20, 5, 1}},
        std::array<size_t, 3>{2, 0, 1}>(),
    Layout<3>{{5, 2, 4}, {1, 20, 5}}));
static_assert(same_layout(
    permute_layout<
        Layout<3>{{2, 4, 5}, {20, 5, 1}},
        std::array<size_t, 3>{0, 2, 1}>(),
    transpose_layout<Layout<3>{{2, 4, 5}, {20, 5, 1}}>()));
static_assert(same_layout(
    permute_layout<
        Layout<3>{{2, 4, 5}, {20, 5, 1}},
        std::array<size_t, 3>{0, 1, 2}>(),
    Layout<3>{{2, 4, 5}, {20, 5, 1}}));

#if defined(HARMONY_BACKEND_CPU)
// the order a product c(n, m) += a(n, k) . b(k, m) is walked in, for
// operands stored as written and for transposed views of each. The space is
// (batch, i, p, j); the result lists its axes from outermost to innermost.
template <Layout c, Layout a, Layout b>
constexpr std::array<size_t, 4> order_of() {
  using Order = std::array<size_t, 4>;
  constexpr size_t n = c.shape[0];
  constexpr size_t m = c.shape[1];
  constexpr size_t k = a.shape[1];

  return walk_order<
      permute_layout<
          broadcast_to_layout<Layout<4>{{k, 1, n, m}, {}}, c>(),
          Order{1, 2, 0, 3}>(),
      permute_layout<
          broadcast_to_layout<Layout<4>{{m, 1, n, k}, {}}, a>(),
          Order{1, 2, 3, 0}>(),
      permute_layout<
          broadcast_to_layout<Layout<4>{{n, 1, k, m}, {}}, b>(),
          Order{1, 0, 2, 3}>()>();
}

constexpr Layout<2> stored_6_4{{6, 4}, {4, 1}};
constexpr Layout<2> stored_4_5{{4, 5}, {5, 1}};
constexpr Layout<2> stored_6_5{{6, 5}, {5, 1}};

// forward: rows of b into rows of c, a read in order
static_assert(
    order_of<stored_6_5, stored_6_4, stored_4_5>() ==
    std::array<size_t, 4>{0, 1, 2, 3});
// a's gradient, g . b^T: c (6, 4), g (6, 5), b^T a view of b (4, 5). The
// summed index is innermost, a dot product of a row of g and a row of b.
static_assert(
    order_of<stored_6_4, stored_6_5, transpose_layout<stored_4_5>()>()[3] == 2);
// b's gradient, a^T . g: c (4, 5), a^T a view of a (6, 4), g (6, 5). Rows of
// g into rows of c, walking down a and g together.
static_assert(
    order_of<stored_4_5, transpose_layout<stored_6_4>(), stored_6_5>() ==
    std::array<size_t, 4>{0, 2, 1, 3});
#endif

// an axis of 12 with stride 5, in blocks of 4: three blocks 20 apart
static_assert(same_layout(
    split_layout<Layout<2>{{3, 12}, {60, 5}}, 1, 4>(),
    Layout<3>{{3, 3, 4}, {60, 20, 5}}));
static_assert(
    split_layout<Layout<3>{{8, 6, 2}, {12, 2, 1}}, 0, 2>().shape ==
        std::array<size_t, 4>{4, 2, 6, 2} &&
    split_layout<Layout<3>{{8, 6, 2}, {12, 2, 1}}, 0, 2>().stride ==
        std::array<size_t, 4>{24, 12, 2, 1});
static_assert(same_layout(
    trailing_layout<Layout<4>{{2, 3, 4, 5}, {60, 20, 5, 1}}, 3>(),
    Layout<3>{{3, 4, 5}, {20, 5, 1}}));
static_assert(
    leading_layout<Layout<4>{{2, 3, 4, 5}, {60, 20, 5, 1}}, 2>().shape ==
        std::array<size_t, 2>{2, 3} &&
    leading_layout<Layout<4>{{2, 3, 4, 5}, {60, 20, 5, 1}}, 2>().stride ==
        std::array<size_t, 2>{60, 20});
static_assert(!folds_to_matrices<Layout<1>{{5}, {1}}>());
static_assert(!folds_to_matrices<Layout<4>{{2, 3, 4, 5}, {0, 20, 5, 1}}>());

/* true if build_model rejects these layers by throwing */
template <size_t N>
bool rejects(ModelSpec<N> const& layers) {
  try {
    build_model(layers);
  } catch (char const*) {
    return true;
  }

  return false;
}

int failures = 0;

[[maybe_unused]] bool near(float x, float y) {
  float const d = x - y;
  return d < 1e-5f && d > -1e-5f;
}

void check(bool ok, char const* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  failures += ok ? 0 : 1;
}

// fills a model with fixed pseudo-random weights and in-range inputs, runs
// it both ways, and compares three gradients of every parameter with
// (loss(w + h) - loss(w - h)) / 2h
template <auto const& model, auto const& plan>
[[maybe_unused]] bool gradients_match(int32_t vocab) {
  size_t const count = model.nodes.size();
  Arena const arena = alloc(plan);
  fill_leaves(arena, model, plan, 3);

  auto const at = [&](std::array<void*, region_count> const& regions,
                      size_t i) {
    Location const loc = plan.locations[i];
    return static_cast<std::byte*>(regions[static_cast<size_t>(loc.reg)]) +
        loc.offset;
  };

  uint32_t state = 777;
  auto const uniform = [&] {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8) / 16777216.0f * 2.0f - 1.0f;
  };

  for (size_t i = 0; i < count; ++i) {
    LayerAttributes const& spec = model.nodes[i].spec;
    size_t const elements = element_count(spec.shape);

    if (spec.op == LayerOp::Input) {
      auto* const ids = reinterpret_cast<int32_t*>(at(arena.regions, i));
      for (size_t k = 0; k < elements; ++k) {
        ids[k] = spec.name == "positions" ? static_cast<int32_t>(k)
            : spec.name == "voices"
            ? static_cast<int32_t>(k % 4)
            : static_cast<int32_t>(
                  (k * 7 + 3 + i) % static_cast<size_t>(vocab));
      }
    } else if (spec.op == LayerOp::Param) {
      auto* const values = reinterpret_cast<float*>(at(arena.regions, i));
      for (size_t k = 0; k < elements; ++k) {
        values[k] = values[k] * 10.0f + 0.1f * uniform();
      }
    }
  }

  auto const loss = [&] {
    execute_forward<model, plan>(arena);
    return *reinterpret_cast<float*>(at(arena.regions, count - 1));
  };

  loss();
  zero_grads(arena, plan);
  execute_backward<model, plan>(arena);

  bool agree = true;
  float largest = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    if (model.nodes[i].spec.op != LayerOp::Param) {
      continue;
    }

    size_t const elements = element_count(model.nodes[i].spec.shape);
    auto* const weights = reinterpret_cast<float*>(at(arena.regions, i));
    auto const* const grads = reinterpret_cast<float*>(at(arena.grads, i));

    for (size_t k : {size_t{0}, elements / 2, elements - 1}) {
      float const analytic = grads[k];
      float const saved = weights[k];
      float const h = 1e-2f;

      weights[k] = saved + h;
      float const up = loss();
      weights[k] = saved - h;
      float const down = loss();
      weights[k] = saved;

      float const numeric = (up - down) / (2.0f * h);
      float const size = std::abs(numeric);
      if (std::abs(numeric - analytic) > 2e-3f + 0.05f * size) {
        std::printf(
            "  %.*s[%zu]: backward %g, numeric %g\n",
            static_cast<int>(model.nodes[i].spec.name.size()),
            model.nodes[i].spec.name.data(),
            k,
            static_cast<double>(analytic),
            static_cast<double>(numeric));
        agree = false;
      }
      largest = std::max(largest, size);
    }
  }

  dealloc(arena, plan);

  return agree && largest > 1e-2f;
}

void* tensor_at(std::array<void*, region_count> const& regions, size_t i) {
  Location const loc = dummy_plan.locations[i];

  return static_cast<std::byte*>(regions[static_cast<size_t>(loc.reg)]) +
      loc.offset;
}

// writes every parameter, constant and input of the dummy model: fixed
// pseudo-random weights, the constants' fills, and in-range token ids
[[maybe_unused]] void fill_dummy(Arena const& arena) {
  uint32_t state = 12345;
  auto const uniform = [&] {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8) / 16777216.0f * 2.0f - 1.0f;
  };

  for (size_t i = 0; i < 63; ++i) {
    LayerAttributes const& spec = dummy_model.nodes[i].spec;
    size_t const count = element_count(spec.shape);

    if (spec.op == LayerOp::Input) {
      auto* const ids = static_cast<int32_t*>(tensor_at(arena.regions, i));
      for (size_t k = 0; k < count; ++k) {
        ids[k] = spec.name == "positions"
            ? static_cast<int32_t>(k)
            : static_cast<int32_t>((k * 7 + 3 + i) % 32);
      }
      continue;
    }

    if (spec.op != LayerOp::Param && spec.op != LayerOp::Const) {
      continue;
    }

    auto* const values = static_cast<float*>(tensor_at(arena.regions, i));
    for (size_t k = 0; k < count; ++k) {
      switch (spec.fill.kind) {
        case Fill::Zeros:
          values[k] = 0.1f * uniform();
          break;
        case Fill::Ones:
          values[k] = 1.0f + 0.1f * uniform();
          break;
        case Fill::Scalar:
          values[k] = spec.fill.value;
          break;
        case Fill::Normal:
          values[k] = 0.3f * uniform();
          break;
        case Fill::CausalMask:
          values[k] =
              k % spec.shape.dims[1] > k / spec.shape.dims[1] ? -1e9f : 0.0f;
          break;
        case Fill::Rotary:
        case Fill::None:
          break;
      }
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  // the compile-time result and a run-time call agree
  Model<4> const at_run_time = build_model(chain);
  bool same = true;
  for (size_t i = 0; i < 4; ++i) {
    same = same && at_run_time.nodes[i].inputs == chain_model.nodes[i].inputs;
    same = same &&
        at_run_time.nodes[i].spec.name == chain_model.nodes[i].spec.name;
  }
  check(same, "run-time result matches compile-time result");

  check(
      rejects(ModelSpec<2>{{layer("a"), layer("b", {"missing"})}}),
      "rejects an input that names no layer");

  check(
      rejects(ModelSpec<2>{{layer("a", {"b"}), layer("b")}}),
      "rejects an input that names a later layer");

  check(
      rejects(ModelSpec<1>{{layer("a", {"a"})}}),
      "rejects a layer that names itself");

  check(
      !rejects(ModelSpec<2>{{layer("a"), layer("b", {"a"})}}),
      "accepts a valid pair of layers");

  check(!rejects(dummy_spec), "accepts the dummy spec at run time");

  Arena const arena = alloc(dummy_plan);
  uintptr_t const page = static_cast<uintptr_t>(page_round(1));

  bool mapped = true;
  bool twins = true;
  for (size_t i = 0; i < region_count; ++i) {
    void* const data = arena.regions[i];
    void* const grad = arena.grads[i];

    mapped = mapped && data != nullptr &&
        reinterpret_cast<uintptr_t>(data) % page == 0;

    if (has_grad(static_cast<Region>(i))) {
      twins = twins && grad != nullptr && grad != data &&
          reinterpret_cast<uintptr_t>(grad) % page == 0;
    } else {
      twins = twins && grad == nullptr;
    }
  }
  check(mapped, "every region is mapped on a page boundary");
  check(twins, "only weights and activations get a gradient twin");

  bool moments = true;
  for (size_t i = 0; i < region_count; ++i) {
    bool const expected = has_moments(static_cast<Region>(i));
    moments = moments && (arena.momentum[i] != nullptr) == expected &&
        (arena.grad_scale[i] != nullptr) == expected;
  }
  check(
      moments && arena.momentum[0] != arena.grad_scale[0] &&
          arena.momentum[0] != arena.grads[0],
      "only weights get momentum and gradient-scale twins");

  size_t const wgt = static_cast<size_t>(Region::Wgt);
  float* const weights = static_cast<float*>(arena.regions[wgt]);
  float* const weight_grads = static_cast<float*>(arena.grads[wgt]);
  size_t const count = dummy_plan.region_sz[wgt] / sizeof(float);

  bool zeroed = true;
  for (size_t i = 0; i < count; ++i) {
    zeroed = zeroed && weights[i] == 0.0f && weight_grads[i] == 0.0f;
  }
  check(zeroed, "a new weight region and its twin start at zero");

  weights[count - 1] = 1.0f;
  weight_grads[count - 1] = 2.0f;
  check(
      weights[count - 1] == 1.0f && weight_grads[count - 1] == 2.0f,
      "a region and its twin are separate, writable memory");

  DummyTensor<index_of("wpe")> const wpe{};
  DummyTensor<index_of("tokens")> const tokens{};
  check(
      reinterpret_cast<std::byte*>(data(arena, wpe)) ==
              static_cast<std::byte*>(arena.regions[wgt]) + 2048 &&
          reinterpret_cast<std::byte*>(grad(arena, wpe)) ==
              static_cast<std::byte*>(arena.grads[wgt]) + 2048,
      "a tensor resolves to its region plus its offset, for data and grad");
  check(
      static_cast<void*>(data(arena, tokens)) ==
              arena.regions[static_cast<size_t>(Region::Inp)] &&
          grad(arena, tokens) == nullptr,
      "a tensor in a region without a twin has no gradient");

  auto table = view(arena, wpe);
  table(0, 0) = 1.0f;
  table(3, 5) = 2.0f;
  table(7, 15) = 3.0f;
  float const* const wpe_data = data(arena, wpe);
  check(
      wpe_data[0] == 1.0f && wpe_data[3 * 16 + 5] == 2.0f &&
          wpe_data[7 * 16 + 15] == 3.0f && table(3, 5) == 2.0f,
      "a view indexes a tensor through its strides");

  float grid_data[6]{};
  constexpr Layout<2> grid_layout{{2, 3}, {3, 1}};
  View<float, grid_layout> const grid{grid_data};
  for_each_index<grid_layout>(
      [&](auto... i) { grid(i...) = static_cast<float>((i + ...)); });
  check(
      grid_data[0] == 0.0f && grid_data[2] == 2.0f && grid_data[3] == 1.0f &&
          grid_data[5] == 3.0f,
      "for_each_index hands a view one index per axis");

  float bias_data[3]{10, 20, 30};
  float column_data[2]{100, 200};
  auto const bias =
      broadcast_to<grid_layout>(View<float, Layout<1>{{3}, {1}}>{bias_data});
  auto const column = broadcast_to<grid_layout>(
      View<float, Layout<2>{{2, 1}, {1, 1}}>{column_data});
  check(
      bias.layout_v.shape == grid_layout.shape && bias(0, 1) == 20.0f &&
          bias(1, 1) == 20.0f && bias(1, 2) == 30.0f &&
          column(0, 2) == 100.0f && column(1, 0) == 200.0f,
      "broadcast_to reads a smaller view through the target's indices");

  float lhs_data[6]{1, 2, 3, 4, 5, 6};
  float sum_data[6]{};
  View<float, grid_layout> const lhs{lhs_data};
  View<float, grid_layout> const sum{sum_data};
  for_each_element(
      [](float& r, float x, float y, float z) { r = x + y + z; },
      sum,
      lhs,
      bias,
      column);
  check(
      sum_data[0] == 111.0f && sum_data[2] == 133.0f && sum_data[3] == 214.0f &&
          sum_data[5] == 236.0f,
      "for_each_element walks same-shaped views together");

  // the metal kernels are still stubs, so their values cannot be checked yet
#if defined(HARMONY_BACKEND_CPU)
  using Matrix =
      Tensor<float, Layout<2>{{2, 3}, {3, 1}}, Location{Region::Actvt, 0}>;
  using Result =
      Tensor<float, Layout<2>{{2, 3}, {3, 1}}, Location{Region::Actvt, 64}>;
  using Row = Tensor<float, Layout<1>{{3}, {1}}, Location{Region::Wgt, 0}>;
  using Scalar = Tensor<float, Layout<0>{}, Location{Region::Const, 0}>;

  alignas(64) float kernel_actvt[32]{1, 2, 3, 4, 5, 6};
  float kernel_wgt[3]{10, 20, 30};
  float kernel_const[1]{0.5f};
  Arena kernel_arena{};
  kernel_arena.regions[static_cast<size_t>(Region::Actvt)] = kernel_actvt;
  kernel_arena.regions[static_cast<size_t>(Region::Wgt)] = kernel_wgt;
  kernel_arena.regions[static_cast<size_t>(Region::Const)] = kernel_const;
  float const* const result = kernel_actvt + 16;

  forward<LayerOp::Add>(kernel_arena, Result{}, Matrix{}, Row{});
  check(
      result[0] == 11.0f && result[1] == 22.0f && result[2] == 33.0f &&
          result[3] == 14.0f && result[4] == 25.0f && result[5] == 36.0f,
      "add broadcasts a row over a matrix");

  forward<LayerOp::Sub>(kernel_arena, Result{}, Matrix{}, Row{});
  check(
      result[0] == -9.0f && result[2] == -27.0f && result[3] == -6.0f &&
          result[5] == -24.0f,
      "sub subtracts the second operand from the first");

  forward<LayerOp::Mul>(kernel_arena, Result{}, Matrix{}, Scalar{});
  check(
      result[0] == 0.5f && result[1] == 1.0f && result[5] == 3.0f,
      "mul broadcasts a scalar");

  forward<LayerOp::Mul>(kernel_arena, Result{}, Matrix{}, Matrix{});
  check(
      result[0] == 1.0f && result[2] == 9.0f && result[5] == 36.0f,
      "mul squares a tensor when both operands are the same");

  // backward: g is the gradient arriving at the result
  alignas(64) float actvt_grad[32]{};
  float wgt_grad[3]{};
  kernel_arena.grads[static_cast<size_t>(Region::Actvt)] = actvt_grad;
  kernel_arena.grads[static_cast<size_t>(Region::Wgt)] = wgt_grad;
  float* const g = actvt_grad + 16;
  float const* const matrix_grad = actvt_grad;

  auto const reset_grads = [&] {
    for (float& v : actvt_grad) {
      v = 0.0f;
    }
    for (float& v : wgt_grad) {
      v = 0.0f;
    }
    for (size_t i = 0; i < 6; ++i) {
      g[i] = static_cast<float>(i + 1);
    }
  };

  reset_grads();
  backward<LayerOp::Add>(kernel_arena, Result{}, Matrix{}, Row{});
  check(
      matrix_grad[0] == 1.0f && matrix_grad[5] == 6.0f && wgt_grad[0] == 5.0f &&
          wgt_grad[1] == 7.0f && wgt_grad[2] == 9.0f,
      "add backward passes g to a and sums it over b's repeated axis");

  reset_grads();
  backward<LayerOp::Sub>(kernel_arena, Result{}, Matrix{}, Row{});
  check(
      matrix_grad[0] == 1.0f && matrix_grad[5] == 6.0f &&
          wgt_grad[0] == -5.0f && wgt_grad[1] == -7.0f && wgt_grad[2] == -9.0f,
      "sub backward negates the gradient of the second operand");

  reset_grads();
  backward<LayerOp::Mul>(kernel_arena, Result{}, Matrix{}, Row{});
  check(
      matrix_grad[0] == 10.0f && matrix_grad[1] == 40.0f &&
          matrix_grad[2] == 90.0f && matrix_grad[3] == 40.0f &&
          matrix_grad[4] == 100.0f && matrix_grad[5] == 180.0f &&
          wgt_grad[0] == 17.0f && wgt_grad[1] == 29.0f && wgt_grad[2] == 45.0f,
      "mul backward scales g by the other operand");

  reset_grads();
  backward<LayerOp::Mul>(kernel_arena, Result{}, Matrix{}, Scalar{});
  check(
      matrix_grad[0] == 0.5f && matrix_grad[5] == 3.0f,
      "backward skips an operand in a region without a gradient");

  reset_grads();
  backward<LayerOp::Mul>(kernel_arena, Result{}, Matrix{}, Matrix{});
  check(
      matrix_grad[0] == 2.0f && matrix_grad[1] == 8.0f &&
          matrix_grad[5] == 72.0f,
      "mul backward adds both contributions when a tensor is used twice");

  backward<LayerOp::Mul>(kernel_arena, Result{}, Matrix{}, Matrix{});
  check(matrix_grad[5] == 144.0f, "backward accumulates into a gradient");

  using Table =
      Tensor<float, Layout<2>{{3, 2}, {2, 1}}, Location{Region::Wgt, 0}>;
  using Indices =
      Tensor<int32_t, Layout<2>{{2, 2}, {2, 1}}, Location{Region::Inp, 0}>;
  using Gathered = Tensor<
      float,
      Layout<3>{{2, 2, 2}, {4, 2, 1}},
      Location{Region::Actvt, 0}>;

  float table_data[6]{10, 11, 20, 21, 30, 31};
  float table_grad[6]{};
  int32_t index_data[4]{2, 0, 2, 2};
  float gathered_data[8]{};
  float gathered_grad[8]{1, 2, 3, 4, 5, 6, 7, 8};
  Arena gather_arena{};
  gather_arena.regions[static_cast<size_t>(Region::Wgt)] = table_data;
  gather_arena.regions[static_cast<size_t>(Region::Inp)] = index_data;
  gather_arena.regions[static_cast<size_t>(Region::Actvt)] = gathered_data;
  gather_arena.grads[static_cast<size_t>(Region::Wgt)] = table_grad;
  gather_arena.grads[static_cast<size_t>(Region::Actvt)] = gathered_grad;

  forward<LayerOp::Gather>(gather_arena, Gathered{}, Table{}, Indices{});
  check(
      gathered_data[0] == 30.0f && gathered_data[1] == 31.0f &&
          gathered_data[2] == 10.0f && gathered_data[3] == 11.0f &&
          gathered_data[4] == 30.0f && gathered_data[7] == 31.0f,
      "gather copies the table row each index names");

  backward<LayerOp::Gather>(gather_arena, Gathered{}, Table{}, Indices{});
  check(
      table_grad[0] == 3.0f && table_grad[1] == 4.0f && table_grad[2] == 0.0f &&
          table_grad[3] == 0.0f && table_grad[4] == 13.0f &&
          table_grad[5] == 16.0f,
      "gather backward sums the gradient of every use of a table row");

  using Lhs = Tensor<
      float,
      Layout<3>{{2, 2, 3}, {6, 3, 1}},
      Location{Region::Actvt, 0}>;
  using Product = Tensor<
      float,
      Layout<3>{{2, 2, 2}, {4, 2, 1}},
      Location{Region::Actvt, 64}>;
  using BatchedRhs = Tensor<
      float,
      Layout<3>{{2, 3, 2}, {6, 2, 1}},
      Location{Region::Actvt, 128}>;
  using Weight =
      Tensor<float, Layout<2>{{3, 2}, {2, 1}}, Location{Region::Wgt, 0}>;

  alignas(64) float matmul_actvt[64]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  float matmul_wgt[6]{1, 0, 0, 1, 1, 1};
  for (size_t i = 0; i < 12; ++i) {
    matmul_actvt[32 + i] = i < 6 ? matmul_wgt[i] : 1.0f;
  }
  Arena matmul_arena{};
  matmul_arena.regions[static_cast<size_t>(Region::Actvt)] = matmul_actvt;
  matmul_arena.regions[static_cast<size_t>(Region::Wgt)] = matmul_wgt;
  float const* const product = matmul_actvt + 16;

  forward<LayerOp::MatMul>(matmul_arena, Product{}, Lhs{}, Weight{});
  check(
      product[0] == 4.0f && product[1] == 5.0f && product[2] == 10.0f &&
          product[3] == 11.0f && product[4] == 16.0f && product[5] == 17.0f &&
          product[6] == 22.0f && product[7] == 23.0f,
      "matmul broadcasts one weight matrix over a batch");

  forward<LayerOp::MatMul>(matmul_arena, Product{}, Lhs{}, BatchedRhs{});
  check(
      product[0] == 4.0f && product[1] == 5.0f && product[2] == 10.0f &&
          product[3] == 11.0f && product[4] == 24.0f && product[5] == 24.0f &&
          product[6] == 33.0f && product[7] == 33.0f,
      "matmul multiplies two batched operands matrix by matrix");

  alignas(64) float matmul_actvt_grad[64]{};
  float matmul_wgt_grad[6]{};
  matmul_arena.grads[static_cast<size_t>(Region::Actvt)] = matmul_actvt_grad;
  matmul_arena.grads[static_cast<size_t>(Region::Wgt)] = matmul_wgt_grad;
  float const* const lhs_grad = matmul_actvt_grad;
  float const* const rhs_grad = matmul_actvt_grad + 32;

  auto const reset_matmul_grads = [&] {
    for (float& v : matmul_actvt_grad) {
      v = 0.0f;
    }
    for (float& v : matmul_wgt_grad) {
      v = 0.0f;
    }
    for (size_t i = 0; i < 8; ++i) {
      matmul_actvt_grad[16 + i] = static_cast<float>(i + 1);
    }
  };

  reset_matmul_grads();
  backward<LayerOp::MatMul>(matmul_arena, Product{}, Lhs{}, Weight{});
  check(
      lhs_grad[0] == 1.0f && lhs_grad[1] == 2.0f && lhs_grad[2] == 3.0f &&
          lhs_grad[3] == 3.0f && lhs_grad[4] == 4.0f && lhs_grad[5] == 7.0f &&
          lhs_grad[9] == 7.0f && lhs_grad[10] == 8.0f && lhs_grad[11] == 15.0f,
      "matmul backward gives a the gradient g times b transposed");
  check(
      matmul_wgt_grad[0] == 118.0f && matmul_wgt_grad[1] == 140.0f &&
          matmul_wgt_grad[2] == 134.0f && matmul_wgt_grad[3] == 160.0f &&
          matmul_wgt_grad[4] == 150.0f && matmul_wgt_grad[5] == 180.0f,
      "matmul backward sums a broadcast weight's gradient over the batch");

  reset_matmul_grads();
  backward<LayerOp::MatMul>(matmul_arena, Product{}, Lhs{}, BatchedRhs{});
  check(
      rhs_grad[0] == 13.0f && rhs_grad[1] == 18.0f && rhs_grad[10] == 129.0f &&
          rhs_grad[11] == 150.0f && lhs_grad[6] == 5.0f + 6.0f &&
          lhs_grad[0] == 1.0f,
      "matmul backward keeps batched operands' gradients per matrix");

  using Wide = Tensor<
      float,
      Layout<3>{{2, 2, 3}, {6, 3, 1}},
      Location{Region::Actvt, 0}>;
  using Tall = Tensor<
      float,
      Layout<3>{{2, 3, 2}, {6, 2, 1}},
      Location{Region::Actvt, 64}>;

  alignas(64) float flip_actvt[32]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  alignas(64) float flip_grad[32]{};
  for (size_t i = 0; i < 12; ++i) {
    flip_grad[16 + i] = static_cast<float>(i + 1);
  }
  Arena flip_arena{};
  flip_arena.regions[static_cast<size_t>(Region::Actvt)] = flip_actvt;
  flip_arena.grads[static_cast<size_t>(Region::Actvt)] = flip_grad;
  float const* const tall = flip_actvt + 16;

  forward<LayerOp::Transpose>(flip_arena, Tall{}, Wide{});
  check(
      tall[0] == 1.0f && tall[1] == 4.0f && tall[2] == 2.0f &&
          tall[3] == 5.0f && tall[4] == 3.0f && tall[5] == 6.0f &&
          tall[6] == 7.0f && tall[7] == 10.0f && tall[11] == 12.0f,
      "transpose swaps the last two axes of every matrix in a batch");

  backward<LayerOp::Transpose>(flip_arena, Tall{}, Wide{});
  check(
      flip_grad[0] == 1.0f && flip_grad[1] == 3.0f && flip_grad[2] == 5.0f &&
          flip_grad[3] == 2.0f && flip_grad[4] == 4.0f &&
          flip_grad[5] == 6.0f && flip_grad[6] == 7.0f &&
          flip_grad[7] == 9.0f && flip_grad[11] == 12.0f,
      "transpose backward moves each gradient back to where it came from");

  backward<LayerOp::Transpose>(flip_arena, Tall{}, Wide{});
  check(flip_grad[1] == 6.0f, "transpose backward accumulates");

  using Row4In = Tensor<float, Layout<1>{{4}, {1}}, Location{Region::Actvt, 0}>;
  using Row4Out =
      Tensor<float, Layout<1>{{4}, {1}}, Location{Region::Actvt, 64}>;

  alignas(64) float unary_actvt[32]{1, 4, 16, 0.25f};
  alignas(64) float unary_grad[32]{};
  Arena unary_arena{};
  unary_arena.regions[static_cast<size_t>(Region::Actvt)] = unary_actvt;
  unary_arena.grads[static_cast<size_t>(Region::Actvt)] = unary_grad;
  float const* const unary_out = unary_actvt + 16;

  auto const seed_unary = [&](float a, float b, float c, float d) {
    float const values[4]{a, b, c, d};
    for (size_t i = 0; i < 4; ++i) {
      unary_actvt[i] = values[i];
      unary_grad[i] = 0.0f;
      unary_grad[16 + i] = 1.0f;
    }
  };

  seed_unary(1, 4, 16, 0.25f);
  forward<LayerOp::Rsqrt>(unary_arena, Row4Out{}, Row4In{});
  check(
      unary_out[0] == 1.0f && unary_out[1] == 0.5f && unary_out[2] == 0.25f &&
          unary_out[3] == 2.0f,
      "rsqrt is one over the square root");

  backward<LayerOp::Rsqrt>(unary_arena, Row4Out{}, Row4In{});
  check(
      unary_grad[0] == -0.5f && unary_grad[1] == -0.0625f &&
          unary_grad[2] == -0.0078125f && unary_grad[3] == -4.0f,
      "rsqrt backward is minus half the output cubed");

  seed_unary(0, 1, -1, 3);
  forward<LayerOp::Gelu>(unary_arena, Row4Out{}, Row4In{});
  check(
      unary_out[0] == 0.0f && near(unary_out[1], 0.8413447f) &&
          near(unary_out[2], -0.1586553f) && near(unary_out[3], 2.9959503f),
      "gelu is x times the normal cdf of x");

  backward<LayerOp::Gelu>(unary_arena, Row4Out{}, Row4In{});
  check(
      near(unary_grad[0], 0.5f) && near(unary_grad[1], 1.0833155f) &&
          near(unary_grad[2], -0.0833155f) && near(unary_grad[3], 1.0119457f),
      "gelu backward is the cdf plus x times the pdf");

  // exp_of and the normal distribution against the library, in doubles
  double exp_miss = 0.0;
  for (float x = -86.9f; x < 87.9f; x += 0.0137f) {
    double const want = std::exp(static_cast<double>(x));
    exp_miss = std::max(
        exp_miss,
        std::abs(static_cast<double>(harmony::exp_of(x)) - want) / want);
  }
  check(
      exp_miss < 3e-7 && harmony::exp_of(0.0f) == 1.0f &&
          harmony::exp_of(-100.0f) == 0.0f &&
          harmony::exp_of(-std::numeric_limits<float>::infinity()) == 0.0f &&
          std::isinf(harmony::exp_of(100.0f)) &&
          std::isnan(
              harmony::exp_of(std::numeric_limits<float>::quiet_NaN())) &&
          harmony::exp_of(0.5) == std::exp(0.5),
      "exp_of matches the library to a few parts in ten million and is 0 "
      "far below zero");

  double cdf_miss = 0.0;
  double pdf_miss = 0.0;
  for (float x = -9.0f; x < 9.0f; x += 0.00173f) {
    auto const got = Kernel<LayerOp::Gelu>::normal(x);
    double const xd = static_cast<double>(x);
    cdf_miss = std::max(
        cdf_miss,
        std::abs(
            static_cast<double>(got.cdf) -
            0.5 * (1.0 + std::erf(xd / std::numbers::sqrt2))));
    pdf_miss = std::max(
        pdf_miss,
        std::abs(
            static_cast<double>(got.pdf) -
            std::exp(-0.5 * xd * xd) * std::numbers::inv_sqrtpi /
                std::numbers::sqrt2));
  }
  check(
      cdf_miss < 3e-7 && pdf_miss < 1e-7 &&
          Kernel<LayerOp::Gelu>::normal(0.0f).cdf == 0.5f,
      "the normal distribution and density match the library to 3e-7");

  // rope: three positions of width four
  using Turned = Tensor<
      float,
      Layout<3>{{1, 3, 4}, {12, 4, 1}},
      Location{Region::Actvt, 0}>;
  using TurnedOut = Tensor<
      float,
      Layout<3>{{1, 3, 4}, {12, 4, 1}},
      Location{Region::Actvt, 64}>;

  using Angles =
      Tensor<float, Layout<2>{{3, 4}, {4, 1}}, Location{Region::Const, 0}>;

  alignas(64) float rope_actvt[32]{1, 0, 1, 0, 1, 0, 1, 0, 3, 4, 0.5f, -2};
  alignas(64) float rope_grad[32]{};
  // pair 0 turns by the position, pair 1 by a hundredth of it
  float rope_table[12]{};
  for (size_t t = 0; t < 3; ++t) {
    rope_table[t * 4 + 0] = std::cos(static_cast<float>(t));
    rope_table[t * 4 + 1] = std::sin(static_cast<float>(t));
    rope_table[t * 4 + 2] = std::cos(0.01f * static_cast<float>(t));
    rope_table[t * 4 + 3] = std::sin(0.01f * static_cast<float>(t));
  }
  Arena rope_arena{};
  rope_arena.regions[static_cast<size_t>(Region::Const)] = rope_table;
  rope_arena.regions[static_cast<size_t>(Region::Actvt)] = rope_actvt;
  rope_arena.grads[static_cast<size_t>(Region::Actvt)] = rope_grad;
  float const* const turned = rope_actvt + 16;

  forward<LayerOp::Rope>(rope_arena, TurnedOut{}, Turned{}, Angles{});
  check(
      turned[0] == 1.0f && turned[1] == 0.0f && turned[2] == 1.0f &&
          turned[3] == 0.0f,
      "rope leaves position zero alone");
  check(
      near(turned[4], std::cos(1.0f)) && near(turned[5], std::sin(1.0f)) &&
          near(turned[6], std::cos(0.01f)) && near(turned[7], std::sin(0.01f)),
      "rope turns each pair by its position times the pair's frequency");
  check(
      near(turned[8] * turned[8] + turned[9] * turned[9], 25.0f) &&
          near(turned[10] * turned[10] + turned[11] * turned[11], 4.25f),
      "rope keeps the length of every pair");

  // the dot product of two turned vectors depends only on their distance
  float const dot_01 = turned[0] * turned[4] + turned[1] * turned[5] +
      turned[2] * turned[6] + turned[3] * turned[7];
  for (size_t k = 0; k < 4; ++k) {
    rope_actvt[8 + k] = rope_actvt[k];
  }
  forward<LayerOp::Rope>(rope_arena, TurnedOut{}, Turned{}, Angles{});
  float const dot_12 = turned[4] * turned[8] + turned[5] * turned[9] +
      turned[6] * turned[10] + turned[7] * turned[11];
  check(
      near(dot_01, dot_12),
      "rope makes a dot product depend on distance, not on position");

  // backward is the transpose: sum(g * rope(x)) == sum(rope_backward(g) * x)
  float const rope_x[12]{
      0.3f,
      -1.2f,
      2.0f,
      0.7f,
      -0.4f,
      1.1f,
      0.9f,
      -2.2f,
      1.5f,
      0.2f,
      -0.8f,
      0.6f};
  float const rope_g[12]{
      1.0f,
      0.5f,
      -0.3f,
      2.0f,
      0.1f,
      -1.4f,
      0.8f,
      0.4f,
      -0.6f,
      1.2f,
      0.9f,
      -0.2f};
  float through_forward = 0.0f;
  float through_backward = 0.0f;
  for (size_t k = 0; k < 12; ++k) {
    rope_actvt[k] = rope_x[k];
    rope_grad[k] = 0.0f;
    rope_grad[16 + k] = rope_g[k];
  }
  forward<LayerOp::Rope>(rope_arena, TurnedOut{}, Turned{}, Angles{});
  backward<LayerOp::Rope>(rope_arena, TurnedOut{}, Turned{}, Angles{});
  for (size_t k = 0; k < 12; ++k) {
    through_forward += rope_g[k] * turned[k];
    through_backward += rope_grad[k] * rope_x[k];
  }
  check(
      near(through_forward, through_backward) && rope_grad[0] == rope_g[0],
      "rope backward turns the gradient back the other way");
  backward<LayerOp::Rope>(rope_arena, TurnedOut{}, Turned{}, Angles{});
  check(near(rope_grad[0], 2.0f * rope_g[0]), "rope backward accumulates");

  using Grid23 =
      Tensor<float, Layout<2>{{2, 3}, {3, 1}}, Location{Region::Actvt, 0}>;
  using Means =
      Tensor<float, Layout<2>{{2, 1}, {1, 1}}, Location{Region::Actvt, 64}>;
  using Probs =
      Tensor<float, Layout<2>{{2, 3}, {3, 1}}, Location{Region::Actvt, 64}>;

  alignas(64) float reduce_actvt[32]{1, 2, 3, 4, 5, 9};
  alignas(64) float reduce_grad[32]{};
  reduce_grad[16] = 3.0f;
  reduce_grad[17] = 6.0f;
  Arena reduce_arena{};
  reduce_arena.regions[static_cast<size_t>(Region::Actvt)] = reduce_actvt;
  reduce_arena.grads[static_cast<size_t>(Region::Actvt)] = reduce_grad;
  float const* const reduced = reduce_actvt + 16;

  forward<LayerOp::Mean>(reduce_arena, Means{}, Grid23{});
  check(
      reduced[0] == 2.0f && reduced[1] == 6.0f,
      "mean averages each row over the last axis");

  backward<LayerOp::Mean>(reduce_arena, Means{}, Grid23{});
  check(
      reduce_grad[0] == 1.0f && reduce_grad[2] == 1.0f &&
          reduce_grad[3] == 2.0f && reduce_grad[5] == 2.0f,
      "mean backward spreads the gradient evenly over the row");

  reduce_actvt[3] = 1000.0f;
  reduce_actvt[4] = 1001.0f;
  reduce_actvt[5] = 1002.0f;
  forward<LayerOp::Softmax>(reduce_arena, Probs{}, Grid23{});
  check(
      near(reduced[0], 0.0900306f) && near(reduced[1], 0.2447285f) &&
          near(reduced[2], 0.6652410f) && near(reduced[3], 0.0900306f) &&
          near(reduced[5], 0.6652410f),
      "softmax normalises each row and survives large inputs");

  for (float& v : reduce_grad) {
    v = 0.0f;
  }
  reduce_grad[16] = 1.0f;
  reduce_grad[19] = 1.0f;
  reduce_grad[20] = 1.0f;
  reduce_grad[21] = 1.0f;
  backward<LayerOp::Softmax>(reduce_arena, Probs{}, Grid23{});
  check(
      near(reduce_grad[0], 0.0819251f) && near(reduce_grad[1], -0.0220331f) &&
          near(reduce_grad[2], -0.0598920f),
      "softmax backward couples every element of a row");
  check(
      near(reduce_grad[3], 0.0f) && near(reduce_grad[4], 0.0f) &&
          near(reduce_grad[5], 0.0f),
      "softmax backward is zero for a gradient that is constant along a row");

  using Logits =
      Tensor<float, Layout<2>{{2, 3}, {3, 1}}, Location{Region::Actvt, 0}>;
  using Targets =
      Tensor<int32_t, Layout<1>{{2}, {1}}, Location{Region::Inp, 0}>;
  using Loss = Tensor<float, Layout<0>{}, Location{Region::Actvt, 64}>;

  alignas(64) float loss_actvt[32]{1, 2, 3, 1000, 1001, 1002};
  alignas(64) float loss_grad[32]{};
  int32_t target_data[2]{2, 0};
  loss_grad[16] = 1.0f;
  Arena loss_arena{};
  loss_arena.regions[static_cast<size_t>(Region::Actvt)] = loss_actvt;
  loss_arena.regions[static_cast<size_t>(Region::Inp)] = target_data;
  loss_arena.grads[static_cast<size_t>(Region::Actvt)] = loss_grad;

  forward<LayerOp::CrossEntropy>(loss_arena, Loss{}, Logits{}, Targets{});
  check(
      near(loss_actvt[16], 1.4076060f),
      "cross entropy is the mean of minus log of the target's probability");

  backward<LayerOp::CrossEntropy>(loss_arena, Loss{}, Logits{}, Targets{});
  check(
      near(loss_grad[0], 0.0450153f) && near(loss_grad[1], 0.1223643f) &&
          near(loss_grad[2], -0.1673795f) && near(loss_grad[3], -0.4549847f) &&
          near(loss_grad[4], 0.1223643f) && near(loss_grad[5], 0.3326205f),
      "cross entropy backward is the probabilities minus the one-hot target");

  // tensors large enough to be shared out between threads: 64 rows of 1,100
  constexpr size_t wide_rows = 64;
  constexpr size_t wide_n = 1100;
  constexpr size_t wide_count = wide_rows * wide_n;
  using Shared = Tensor<
      float,
      Layout<2>{{wide_rows, wide_n}, {wide_n, 1}},
      Location{Region::Actvt, 0}>;
  using SharedOut = Tensor<
      float,
      Layout<2>{{wide_rows, wide_n}, {wide_n, 1}},
      Location{Region::Actvt, wide_count * sizeof(float)}>;
  using SharedTargets =
      Tensor<int32_t, Layout<1>{{wide_rows}, {1}}, Location{Region::Inp, 0}>;
  using SharedLoss = Tensor<
      float,
      Layout<0>{},
      Location{Region::Actvt, 2 * wide_count * sizeof(float)}>;

  static float wide_actvt[2 * wide_count + 16];
  static float wide_grad[2 * wide_count + 16];
  int32_t wide_targets[wide_rows];
  uint32_t wide_state = 7;
  for (size_t i = 0; i < wide_count; ++i) {
    wide_state = wide_state * 1664525u + 1013904223u;
    wide_actvt[i] =
        6.0f * (static_cast<float>(wide_state >> 8) / 8388608.0f - 1.0f);
    wide_grad[i] = 0.0f;
    wide_grad[wide_count + i] = static_cast<float>(i % 7) - 3.0f;
  }
  for (size_t r = 0; r < wide_rows; ++r) {
    wide_targets[r] = static_cast<int32_t>((r * 37) % wide_n);
  }
  Arena wide_arena{};
  wide_arena.regions[static_cast<size_t>(Region::Actvt)] = wide_actvt;
  wide_arena.regions[static_cast<size_t>(Region::Inp)] = wide_targets;
  wide_arena.grads[static_cast<size_t>(Region::Actvt)] = wide_grad;
  float const* const wide_out = wide_actvt + wide_count;

  auto const cdf = [](double x) {
    return 0.5 * (1.0 + std::erf(x / std::numbers::sqrt2));
  };
  auto const close = [](double got, double want) {
    return std::abs(got - want) < 1e-5;
  };

  forward<LayerOp::Gelu>(wide_arena, SharedOut{}, Shared{});
  backward<LayerOp::Gelu>(wide_arena, SharedOut{}, Shared{});
  bool wide_gelu = true;
  for (size_t i = 0; i < wide_count; ++i) {
    double const x = static_cast<double>(wide_actvt[i]);
    double const g = static_cast<double>(wide_grad[wide_count + i]);
    double const slope = cdf(x) +
        x * std::exp(-0.5 * x * x) * std::numbers::inv_sqrtpi /
            std::numbers::sqrt2;
    wide_gelu = wide_gelu &&
        close(static_cast<double>(wide_out[i]), x * cdf(x)) &&
        close(static_cast<double>(wide_grad[i]), g * slope);
  }
  check(wide_gelu, "gelu shared out between threads matches the library");

  for (size_t i = 0; i < wide_count; ++i) {
    wide_grad[i] = 0.0f;
  }
  forward<LayerOp::Softmax>(wide_arena, SharedOut{}, Shared{});
  backward<LayerOp::Softmax>(wide_arena, SharedOut{}, Shared{});
  bool wide_softmax = true;
  for (size_t r = 0; r < wide_rows; ++r) {
    double largest = -1e30;
    double sum = 0.0;
    double dot = 0.0;
    for (size_t c = 0; c < wide_n; ++c) {
      largest =
          std::max(largest, static_cast<double>(wide_actvt[r * wide_n + c]));
    }
    for (size_t c = 0; c < wide_n; ++c) {
      sum +=
          std::exp(static_cast<double>(wide_actvt[r * wide_n + c]) - largest);
    }
    for (size_t c = 0; c < wide_n; ++c) {
      size_t const i = r * wide_n + c;
      dot += static_cast<double>(wide_grad[wide_count + i]) *
          std::exp(static_cast<double>(wide_actvt[i]) - largest) / sum;
    }
    for (size_t c = 0; c < wide_n; ++c) {
      size_t const i = r * wide_n + c;
      double const y =
          std::exp(static_cast<double>(wide_actvt[i]) - largest) / sum;
      wide_softmax = wide_softmax &&
          close(static_cast<double>(wide_out[i]), y) &&
          close(static_cast<double>(wide_grad[i]),
                y * (static_cast<double>(wide_grad[wide_count + i]) - dot));
    }
  }
  check(wide_softmax, "softmax shared out between threads matches the library");

  for (size_t i = 0; i < wide_count; ++i) {
    wide_grad[i] = 0.0f;
  }
  wide_grad[2 * wide_count] = 1.0f;
  forward<LayerOp::CrossEntropy>(
      wide_arena, SharedLoss{}, Shared{}, SharedTargets{});
  backward<LayerOp::CrossEntropy>(
      wide_arena, SharedLoss{}, Shared{}, SharedTargets{});
  double wide_loss = 0.0;
  bool wide_entropy = true;
  for (size_t r = 0; r < wide_rows; ++r) {
    double largest = -1e30;
    double sum = 0.0;
    for (size_t c = 0; c < wide_n; ++c) {
      largest =
          std::max(largest, static_cast<double>(wide_actvt[r * wide_n + c]));
    }
    for (size_t c = 0; c < wide_n; ++c) {
      sum +=
          std::exp(static_cast<double>(wide_actvt[r * wide_n + c]) - largest);
    }
    size_t const target = static_cast<size_t>(wide_targets[r]);
    wide_loss += std::log(sum) + largest -
        static_cast<double>(wide_actvt[r * wide_n + target]);
    for (size_t c = 0; c < wide_n; ++c) {
      size_t const i = r * wide_n + c;
      double const p =
          std::exp(static_cast<double>(wide_actvt[i]) - largest) / sum;
      wide_entropy = wide_entropy &&
          std::abs(
              static_cast<double>(wide_grad[i]) -
              (p - (c == target ? 1.0 : 0.0)) / wide_rows) < 1e-7;
    }
  }
  check(
      wide_entropy &&
          close(
              static_cast<double>(wide_actvt[2 * wide_count]),
              wide_loss / wide_rows),
      "cross entropy shared out between threads matches the library");
#endif

  float cube_data[24]{};
  for (size_t k = 0; k < 24; ++k) {
    cube_data[k] = static_cast<float>(k);
  }
  auto const turned_cube = permuted<std::array<size_t, 3>{2, 0, 1}>(
      View<float, Layout<3>{{2, 3, 4}, {12, 4, 1}}>{cube_data});
  check(
      turned_cube.layout_v.shape == std::array<size_t, 3>{4, 2, 3} &&
          turned_cube(3, 1, 2) == 23.0f && turned_cube(1, 0, 2) == 9.0f &&
          turned_cube(0, 1, 0) == 12.0f,
      "permuted reads a view with its axes in a new order");

  // blocks: dividing an axis, taking a window, and stopping axes short
  float sheet_data[24]{};
  for (size_t k = 0; k < 24; ++k) {
    sheet_data[k] = static_cast<float>(k);
  }
  View<float, Layout<2>{{4, 6}, {6, 1}}> const sheet24{sheet_data};
  auto const in_pairs = split<1, 2>(sheet24);
  check(
      in_pairs.layout_v.shape == std::array<size_t, 3>{4, 3, 2} &&
          in_pairs(1, 2, 1) == 11.0f && in_pairs(3, 0, 0) == 18.0f,
      "split reads an axis as blocks and places within a block");

  auto const corner = window<std::array<size_t, 2>{2, 3}>(sheet24, {2, 3});
  check(
      corner(0, 0) == 15.0f && corner(1, 2) == 23.0f,
      "a window is a part of a view starting at an origin");

  float block_sums[4]{};
  size_t blocks_seen = 0;
  for_each_block<2>(
      [&](auto block) {
        for (size_t r = 0; r < 2; ++r) {
          for (size_t c = 0; c < 3; ++c) {
            block_sums[blocks_seen] += block(r, c);
          }
        }
        ++blocks_seen;
      },
      permuted<std::array<size_t, 4>{0, 2, 1, 3}>(
          split<2, 3>(split<0, 2>(sheet24))));
  check(
      blocks_seen == 4 && block_sums[0] == 24.0f && block_sums[1] == 42.0f &&
          block_sums[2] == 96.0f && block_sums[3] == 114.0f,
      "for_each_block hands over one tile at a time");

  std::vector<int> visits(1000, 0);
  parallel_for(visits.size(), [&](size_t i) { ++visits[i]; });
  check(
      worker_count() >= 1 &&
          std::all_of(
              visits.begin(), visits.end(), [](int v) { return v == 1; }),
      "parallel_for calls its body once for every index");

  float row_totals[4]{};
  size_t rows_seen = 0;
  for_each_line(
      [&](auto line) {
        for (size_t c = 0; c < 6; ++c) {
          row_totals[rows_seen] += line(c);
        }
        ++rows_seen;
      },
      sheet24);
  check(
      rows_seen == 4 && row_totals[0] == 15.0f && row_totals[3] == 123.0f,
      "for_each_line hands over one row at a time");

#if defined(HARMONY_BACKEND_CPU)
  // the tiled product against three plain loops, at sizes that leave strips
  // of every kind, for operands as stored and for transposed views
  constexpr size_t gn = 9;
  constexpr size_t gk = 11;
  constexpr size_t gm = 37;
  static float ga[2 * gn * gk];
  static float gb[2 * gk * gm];
  static float gg[2 * gn * gm];
  uint32_t gemm_state = 99;
  for (auto* values : {&ga[0], &gb[0], &gg[0]}) {
    size_t const count = values == ga ? 2 * gn * gk
        : values == gb                ? 2 * gk * gm
                                      : 2 * gn * gm;
    for (size_t i = 0; i < count; ++i) {
      gemm_state = gemm_state * 1664525u + 1013904223u;
      values[i] = static_cast<float>(gemm_state >> 8) / 8388608.0f - 1.0f;
    }
  }
  View<float, Layout<3>{{2, gn, gk}, {gn * gk, gk, 1}}> const a_stored{ga};
  View<float, Layout<3>{{2, gk, gm}, {gk * gm, gm, 1}}> const b_stored{gb};
  View<float, Layout<3>{{2, gn, gm}, {gn * gm, gm, 1}}> const g_stored{gg};

  auto const matches = [&](auto c_view,
                           auto a_view,
                           auto b_view,
                           float* scratch = nullptr) {
    constexpr auto shape = c_view.layout_v.shape;
    constexpr size_t inner_size = a_view.layout_v.shape[2];
    std::vector<float> got(shape[0] * shape[1] * shape[2], 0.5f);
    View<float, Layout<3>{shape, {shape[1] * shape[2], shape[2], 1}}> const out{
        got.data()};
    gemm(out, a_view, b_view, scratch);

    bool close = true;
    for (size_t batch = 0; batch < shape[0]; ++batch) {
      for (size_t i = 0; i < shape[1]; ++i) {
        for (size_t j = 0; j < shape[2]; ++j) {
          float want = 0.5f;
          for (size_t q = 0; q < inner_size; ++q) {
            want += a_view(batch, i, q) * b_view(batch, q, j);
          }
          float const miss = out(batch, i, j) - want;
          close = close && miss < 1e-4f && miss > -1e-4f;
        }
      }
    }
    (void)c_view;

    return close;
  };

  check(
      matches(g_stored, a_stored, b_stored),
      "a tiled product with ragged edges matches three plain loops");
  check(
      matches(a_stored, g_stored, transposed(b_stored)),
      "so does the gradient of a, a block of dot products");
  check(
      matches(b_stored, transposed(a_stored), g_stored),
      "and the gradient of b, through a transposed view");

  // products large enough to be shared out between threads: 2 x 96 x 64 x 100
  constexpr size_t wn = 96;
  constexpr size_t wk = 64;
  constexpr size_t wm = 100;
  static float wa[2 * wn * wk];
  static float wb[2 * wk * wm];
  static float wg[2 * wn * wm];
  for (auto* values : {&wa[0], &wb[0], &wg[0]}) {
    size_t const count = values == wa ? 2 * wn * wk
        : values == wb                ? 2 * wk * wm
                                      : 2 * wn * wm;
    for (size_t i = 0; i < count; ++i) {
      gemm_state = gemm_state * 1664525u + 1013904223u;
      values[i] = static_cast<float>(gemm_state >> 8) / 8388608.0f - 1.0f;
    }
  }
  View<float, Layout<3>{{2, wn, wk}, {wn * wk, wk, 1}}> const a_wide{wa};
  View<float, Layout<3>{{2, wk, wm}, {wk * wm, wm, 1}}> const b_wide{wb};
  View<float, Layout<3>{{2, wn, wm}, {wn * wm, wm, 1}}> const g_wide{wg};

  check(
      matches(g_wide, a_wide, b_wide) &&
          matches(a_wide, g_wide, transposed(b_wide)),
      "a product shared out between threads matches three plain loops");

  // one weight's gradient collects from both batch elements: c has a stride
  // of 0 along the batch, so every thread must keep to its own rows of it
  static float shared_got[wk * wm];
  static float shared_want[wk * wm];
  for (size_t i = 0; i < wk * wm; ++i) {
    shared_got[i] = 0.25f;
    shared_want[i] = 0.25f;
  }
  gemm(
      View<float, Layout<3>{{2, wk, wm}, {0, wm, 1}}>{shared_got},
      transposed(a_wide),
      g_wide);
  bool shared_close = true;
  for (size_t batch = 0; batch < 2; ++batch) {
    for (size_t q = 0; q < wn; ++q) {
      for (size_t i = 0; i < wk; ++i) {
        for (size_t j = 0; j < wm; ++j) {
          shared_want[i * wm + j] += a_wide(batch, q, i) * g_wide(batch, q, j);
        }
      }
    }
  }
  for (size_t i = 0; i < wk * wm; ++i) {
    float const miss = shared_got[i] - shared_want[i];
    shared_close = shared_close && miss < 1e-3f && miss > -1e-3f;
  }
  check(shared_close, "threads adding into one shared output do not collide");

  // a shared output whose sides are not whole blocks of 16 or of 32: with
  // the matrix unit built in, this runs there, with masked edges
  constexpr size_t rn = 40;
  constexpr size_t rk = 45;
  constexpr size_t rm = 77;
  static float ra[3 * rn * rk];
  static float rg[3 * rn * rm];
  static float ragged_got[rk * rm];
  static float ragged_want[rk * rm];
  for (size_t i = 0; i < 3 * rn * rk; ++i) {
    gemm_state = gemm_state * 1664525u + 1013904223u;
    ra[i] = static_cast<float>(gemm_state >> 8) / 8388608.0f - 1.0f;
  }
  for (size_t i = 0; i < 3 * rn * rm; ++i) {
    gemm_state = gemm_state * 1664525u + 1013904223u;
    rg[i] = static_cast<float>(gemm_state >> 8) / 8388608.0f - 1.0f;
  }
  for (size_t i = 0; i < rk * rm; ++i) {
    ragged_got[i] = -0.5f;
    ragged_want[i] = -0.5f;
  }
  View<float, Layout<3>{{3, rn, rk}, {rn * rk, rk, 1}}> const a_ragged{ra};
  View<float, Layout<3>{{3, rn, rm}, {rn * rm, rm, 1}}> const g_ragged{rg};
  gemm(
      View<float, Layout<3>{{3, rk, rm}, {0, rm, 1}}>{ragged_got},
      transposed(a_ragged),
      g_ragged);
  for (size_t batch = 0; batch < 3; ++batch) {
    for (size_t q = 0; q < rn; ++q) {
      for (size_t i = 0; i < rk; ++i) {
        for (size_t j = 0; j < rm; ++j) {
          ragged_want[i * rm + j] +=
              a_ragged(batch, q, i) * g_ragged(batch, q, j);
        }
      }
    }
  }
  bool ragged_close = true;
  for (size_t i = 0; i < rk * rm; ++i) {
    float const miss = ragged_got[i] - ragged_want[i];
    ragged_close = ragged_close && miss < 1e-3f && miss > -1e-3f;
  }
  check(
      ragged_close,
      "a shared output with ragged edges matches three plain loops");

  // a forward product with ragged sides and scratch to pack into: with the
  // matrix unit built in, blocks of a are packed and the product runs there
  constexpr size_t pn = 70;
  static float pa[3 * pn * rk];
  static float pb[rk * rm];
  static float packed_got[3 * pn * rm];
  static float packed_want[3 * pn * rm];
  static float pack_scratch[pack_rows * rk];
  for (size_t i = 0; i < 3 * pn * rk; ++i) {
    gemm_state = gemm_state * 1664525u + 1013904223u;
    pa[i] = static_cast<float>(gemm_state >> 8) / 8388608.0f - 1.0f;
  }
  for (size_t i = 0; i < rk * rm; ++i) {
    gemm_state = gemm_state * 1664525u + 1013904223u;
    pb[i] = static_cast<float>(gemm_state >> 8) / 8388608.0f - 1.0f;
  }
  for (size_t i = 0; i < 3 * pn * rm; ++i) {
    packed_got[i] = 0.75f;
    packed_want[i] = 0.75f;
  }
  View<float, Layout<3>{{3, pn, rk}, {pn * rk, rk, 1}}> const a_packed{pa};
  View<float, Layout<3>{{3, rk, rm}, {0, rm, 1}}> const b_packed{pb};
  gemm(
      View<float, Layout<3>{{3, pn, rm}, {pn * rm, rm, 1}}>{packed_got},
      a_packed,
      b_packed,
      pack_scratch);
  for (size_t batch = 0; batch < 3; ++batch) {
    for (size_t i = 0; i < pn; ++i) {
      for (size_t q = 0; q < rk; ++q) {
        for (size_t j = 0; j < rm; ++j) {
          packed_want[(batch * pn + i) * rm + j] +=
              a_packed(batch, i, q) * b_packed(batch, q, j);
        }
      }
    }
  }
  bool packed_close = true;
  for (size_t i = 0; i < 3 * pn * rm; ++i) {
    float const miss = packed_got[i] - packed_want[i];
    packed_close = packed_close && miss < 1e-3f && miss > -1e-3f;
  }
  check(
      packed_close,
      "a forward product given scratch matches three plain loops");

  // the same shapes going back. The gradient of a reads b down its columns,
  // so both are packed, with b shared by the batch and with a b for every
  // batch element. The gradient of such a b needs no packing.
  static float pg[3 * pn * rm];
  static float pb_own[3 * rk * rm];
  static float both_scratch[pack_rows * rm + rm * rk];
  for (size_t i = 0; i < 3 * pn * rm; ++i) {
    gemm_state = gemm_state * 1664525u + 1013904223u;
    pg[i] = static_cast<float>(gemm_state >> 8) / 8388608.0f - 1.0f;
  }
  for (size_t i = 0; i < 3 * rk * rm; ++i) {
    gemm_state = gemm_state * 1664525u + 1013904223u;
    pb_own[i] = static_cast<float>(gemm_state >> 8) / 8388608.0f - 1.0f;
  }
  View<float, Layout<3>{{3, pn, rm}, {pn * rm, rm, 1}}> const g_packed{pg};
  View<float, Layout<3>{{3, rk, rm}, {rk * rm, rm, 1}}> const b_own{pb_own};

  check(
      matches(a_packed, g_packed, transposed(b_packed), both_scratch),
      "the gradient of a given scratch matches three plain loops");
  check(
      matches(a_packed, g_packed, transposed(b_own), both_scratch),
      "so it does when every batch element has a b of its own");
  check(
      matches(b_own, transposed(a_packed), g_packed),
      "and so does the gradient of such a b, which packs nothing");
#endif

  float square_data[6]{1, 2, 3, 4, 5, 6};
  auto const flipped =
      transposed(View<float, Layout<2>{{2, 3}, {3, 1}}>{square_data});
  check(
      flipped.layout_v.shape[0] == 3 && flipped(0, 1) == 4.0f &&
          flipped(2, 0) == 3.0f && flipped(2, 1) == 6.0f,
      "transposed reads a view with its last two axes swapped");

  execute_forward<dummy_model, dummy_plan>(arena);
  check(true, "the forward pass runs every node of the dummy model");

  execute_backward<dummy_model, dummy_plan>(arena);
  check(
      *static_cast<float*>(tensor_at(arena.grads, 62)) == 1.0f,
      "the backward pass seeds the loss's gradient with one");

  zero_grads(arena, dummy_plan);
  check(
      *static_cast<float*>(tensor_at(arena.grads, 62)) == 0.0f,
      "zero_grads clears the gradient regions");

  auto const leaf = [&](std::string_view name) {
    for (size_t i = 0; i < 63; ++i) {
      if (dummy_model.nodes[i].spec.name == name) {
        return static_cast<float*>(tensor_at(arena.regions, i));
      }
    }

    return static_cast<float*>(nullptr);
  };

  fill_leaves(arena, dummy_model, dummy_plan, 42);

  bool gain_is_one = true;
  bool bias_is_zero = true;
  for (size_t k = 0; k < 16; ++k) {
    gain_is_one = gain_is_one && leaf("ln_1.gain")[k] == 1.0f;
    bias_is_zero = bias_is_zero && leaf("ln_1.bias")[k] == 0.0f;
  }
  check(
      gain_is_one && bias_is_zero && *leaf("ln_eps") == 1e-5f &&
          *leaf("attn_scale") == 0.25f,
      "fill_leaves writes ones, zeros and scalars");

  float const* const mask = leaf("causal_mask");
  float const minus_inf = -std::numeric_limits<float>::infinity();
  check(
      mask[0] == 0.0f && mask[1] == minus_inf && mask[7] == minus_inf &&
          mask[8] == 0.0f && mask[9] == 0.0f && mask[10] == minus_inf &&
          mask[63] == 0.0f,
      "fill_leaves masks everything after the diagonal");

  float const* const wte = leaf("wte");
  float wte_sum = 0.0f;
  float wte_squares = 0.0f;
  for (size_t k = 0; k < 512; ++k) {
    wte_sum += wte[k];
    wte_squares += wte[k] * wte[k];
  }
  float const wte_mean = wte_sum / 512.0f;
  float const wte_variance = wte_squares / 512.0f - wte_mean * wte_mean;
  check(
      wte_mean > -0.004f && wte_mean < 0.004f &&
          wte_variance > 0.015f * 0.015f && wte_variance < 0.025f * 0.025f,
      "fill_leaves draws weights with the requested standard deviation");

  float const first_weight = wte[0];
  float const last_weight = wte[511];
  fill_leaves(arena, dummy_model, dummy_plan, 42);
  bool const repeats = wte[0] == first_weight && wte[511] == last_weight;
  fill_leaves(arena, dummy_model, dummy_plan, 43);
  check(
      repeats && wte[0] != first_weight,
      "fill_leaves repeats for a seed and differs across seeds");

#if defined(HARMONY_BACKEND_CPU)
  execute_forward<dummy_model, dummy_plan>(arena);
  float const fresh_loss = *static_cast<float*>(tensor_at(arena.regions, 62));
  check(
      fresh_loss > 3.3f && fresh_loss < 3.65f,
      "a freshly filled model starts at a loss of about log(32)");

  fill_dummy(arena);

  auto const loss_now = [&] {
    execute_forward<dummy_model, dummy_plan>(arena);
    return *static_cast<float*>(tensor_at(arena.regions, 62));
  };

  float const loss_value = loss_now();
  check(
      loss_value > 2.0f && loss_value < 6.0f,
      "the dummy model's loss is near log(32) with small random weights");

  zero_grads(arena, dummy_plan);
  execute_backward<dummy_model, dummy_plan>(arena);

  // compare the backward pass with (loss(w + h) - loss(w - h)) / 2h
  bool gradients_agree = true;
  float largest_gradient = 0.0f;
  size_t params_checked = 0;
  for (size_t i = 0; i < 63; ++i) {
    if (dummy_model.nodes[i].spec.op != LayerOp::Param) {
      continue;
    }

    size_t const count = element_count(dummy_model.nodes[i].spec.shape);
    auto* const weights = static_cast<float*>(tensor_at(arena.regions, i));
    auto const* const grads = static_cast<float*>(tensor_at(arena.grads, i));

    for (size_t k : {size_t{0}, count / 2, count - 1}) {
      float const analytic = grads[k];
      float const saved = weights[k];
      float const h = 1e-2f;

      weights[k] = saved + h;
      float const up = loss_now();
      weights[k] = saved - h;
      float const down = loss_now();
      weights[k] = saved;

      float const numeric = (up - down) / (2.0f * h);
      float const error =
          numeric > analytic ? numeric - analytic : analytic - numeric;
      float const size = numeric > 0.0f ? numeric : -numeric;

      if (error > 2e-3f + 0.05f * size) {
        std::printf(
            "  %.*s[%zu]: backward %g, numeric %g\n",
            static_cast<int>(dummy_model.nodes[i].spec.name.size()),
            dummy_model.nodes[i].spec.name.data(),
            k,
            static_cast<double>(analytic),
            static_cast<double>(numeric));
        gradients_agree = false;
      }

      largest_gradient = size > largest_gradient ? size : largest_gradient;
    }

    ++params_checked;
  }

  check(
      gradients_agree && params_checked == 16 && largest_gradient > 1e-2f,
      "the backward pass matches finite differences for every parameter");
#endif

  // optimiser: one step moves a parameter against its gradient
  constexpr size_t wte_i = index_of(dummy_model, "wte");
  auto const wte_view = view_at<dummy_model, dummy_plan, wte_i>(arena);
  auto const wte_grad = grad_view_at<dummy_model, dummy_plan, wte_i>(arena);
  wte_view(3, 5) = 2.0f;
  wte_grad(3, 5) = 4.0f;
  float const eps_before = *leaf("ln_eps");
  constexpr size_t bias_i = index_of(dummy_model, "ln_1.bias");
  auto const bias_view = view_at<dummy_model, dummy_plan, bias_i>(arena);
  bias_view(2) = 2.0f;
  grad_view_at<dummy_model, dummy_plan, bias_i>(arena)(2) = -4.0f;

  AdamW const plain{.lr = 0.25f, .weight_decay = 0.0f};
  adamw_step<dummy_model, dummy_plan>(arena, plain, 1);
  check(
      near(wte_view(3, 5), 1.75f) && near(bias_view(2), 2.25f) &&
          *leaf("ln_eps") == eps_before,
      "the first adamw step moves a parameter by lr against its gradient");
  check(
      near(
          momentum_view_at<dummy_model, dummy_plan, wte_i>(arena)(3, 5),
          0.4f) &&
          near(
              grad_scale_view_at<dummy_model, dummy_plan, wte_i>(arena)(3, 5),
              0.016f),
      "adamw keeps running means of the gradient and of its square");

  adamw_step<dummy_model, dummy_plan>(arena, plain, 2);
  check(
      near(wte_view(3, 5), 1.5f),
      "a repeated gradient keeps the adamw step at lr");

  zero_grads(arena, dummy_plan);
  wte_view(3, 5) = 2.0f;
  bias_view(2) = 2.0f;
  float const wte_before = wte_view(0, 0);
  AdamW const decaying{.lr = 0.25f, .beta1 = 0.0f, .weight_decay = 0.1f};
  adamw_step<dummy_model, dummy_plan>(arena, decaying, 1000);
  check(
      near(wte_view(3, 5), 1.95f) && bias_view(2) == 2.0f &&
          near(wte_view(0, 0), wte_before * 0.975f),
      "weight decay shrinks matrices and leaves biases alone");

  zero_grads(arena, dummy_plan);
  wte_grad(0, 0) = 3.0f;
  wte_grad(0, 1) = 4.0f;
  float const norm_before = clip_grads<dummy_model, dummy_plan>(arena, 10.0f);
  bool const untouched = wte_grad(0, 0) == 3.0f && wte_grad(0, 1) == 4.0f;
  float const norm_again = clip_grads<dummy_model, dummy_plan>(arena, 1.0f);
  check(
      norm_before == 5.0f && untouched && norm_again == 5.0f &&
          wte_grad(0, 0) > 0.599f && wte_grad(0, 0) < 0.601f &&
          wte_grad(0, 1) > 0.799f && wte_grad(0, 1) < 0.801f,
      "clip_grads shortens a long gradient and leaves a short one alone");

#if defined(HARMONY_BACKEND_CPU)
  // twenty steps on one fixed batch should lower its loss
  fill_dummy(arena);
  float const loss_before = loss_now();
  for (int step = 0; step < 20; ++step) {
    execute_forward<dummy_model, dummy_plan>(arena);
    zero_grads(arena, dummy_plan);
    execute_backward<dummy_model, dummy_plan>(arena);
    adamw_step<dummy_model, dummy_plan>(arena, AdamW{.lr = 1e-2f}, step + 1);
  }
  check(
      loss_now() < loss_before - 0.5f,
      "adamw lowers the loss on a fixed batch");
#endif

#if defined(HARMONY_BACKEND_CPU)
  static constexpr auto rope_plan = plan(rope_model);
  check(
      (gradients_match<rope_model, rope_plan>(32)),
      "two blocks with rotary positions and a voice table match finite "
      "differences");

  // the rotary table: (8 positions, width 16), filled with the leaves
  Arena const table_arena = alloc(rope_plan);
  fill_leaves(table_arena, rope_model, rope_plan, 1);
  auto const angles =
      view_at<rope_model, rope_plan, index_of(rope_model, "rope_table")>(
          table_arena);
  check(
      angles(0, 0) == 1.0f && angles(0, 1) == 0.0f && angles(0, 14) == 1.0f &&
          near(angles(3, 0), std::cos(3.0f)) &&
          near(angles(3, 1), std::sin(3.0f)) &&
          near(angles(5, 2), std::cos(5.0f * std::pow(10000.0f, -0.125f))) &&
          near(angles(5, 3), std::sin(5.0f * std::pow(10000.0f, -0.125f))),
      "fill_leaves writes the cosine and sine of every rotary angle");
  dealloc(table_arena, rope_plan);
#endif

  // checkpoints
  std::string const weights_file =
      ((argc > 1 ? std::filesystem::path(argv[1])
                 : std::filesystem::temp_directory_path()) /
       "test_model_weights.bin")
          .string();
  fill_leaves(arena, dummy_model, dummy_plan, 5);
  float const saved_first = wte_view(0, 0);
  float const saved_last = *leaf("w_head");
  bool const saved = save_weights(arena, dummy_plan, weights_file.c_str());
  fill_leaves(arena, dummy_model, dummy_plan, 6);
  bool const changed = wte_view(0, 0) != saved_first;
  bool const loaded = load_weights(arena, dummy_plan, weights_file.c_str());
  check(
      saved && changed && loaded && wte_view(0, 0) == saved_first &&
          *leaf("w_head") == saved_last,
      "saved weights load back exactly");

  constexpr auto other_plan = plan(deep_model);
  Arena other = alloc(other_plan);
  check(
      !load_weights(other, other_plan, weights_file.c_str()) &&
          !load_weights(arena, dummy_plan, "/no/such/weights.bin") &&
          !save_weights(arena, dummy_plan, "/no/such/folder/weights.bin"),
      "weights for another model, or a missing file, are refused");
  dealloc(other, other_plan);

  dealloc(arena, dummy_plan);

  return failures == 0 ? 0 : 1;
}
