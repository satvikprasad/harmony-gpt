#include <array>
#include <cstdio>
#include <string_view>
#include <utility>

#include "model/model.h"

/* Tests for build_model. The compile-time cases are static_asserts, so they
   are checked by building this file. The failure cases run in main, because a
   build_model call that throws cannot appear in a constant expression. */

namespace {

using Layer = std::pair<std::string_view, LayerSpec>;

constexpr LayerOp op{};

// a
// b <- a
// c <- a, b
// d <- c, a, b
constexpr std::array<Layer, 4> chain{{
    {"a", {op, {}, 0}},
    {"b", {op, {"a"}, 1}},
    {"c", {op, {"a", "b"}, 2}},
    {"d", {op, {"c", "a", "b"}, 3}},
}};

constexpr Model<4> chain_model = build_model(chain);

// one node per layer, in order, with its input count
static_assert(chain_model.nodes.size() == 4);
static_assert(chain_model.nodes[0].n_inputs == 0);
static_assert(chain_model.nodes[1].n_inputs == 1);
static_assert(chain_model.nodes[2].n_inputs == 2);
static_assert(chain_model.nodes[3].n_inputs == 3);

// each input name becomes the index of the layer with that name, in the order
// the inputs were written
static_assert(chain_model.nodes[1].inputs[0] == 0);
static_assert(chain_model.nodes[2].inputs[0] == 0);
static_assert(chain_model.nodes[2].inputs[1] == 1);
static_assert(chain_model.nodes[3].inputs[0] == 2);
static_assert(chain_model.nodes[3].inputs[1] == 0);
static_assert(chain_model.nodes[3].inputs[2] == 1);

// every input points at an earlier node, so the model is a DAG
constexpr bool inputs_point_backwards(Model<4> const& m) {
  for (size_t i = 0; i < 4; ++i) {
    for (size_t k = 0; k < m.nodes[i].n_inputs; ++k) {
      if (m.nodes[i].inputs[k] >= i) {
        return false;
      }
    }
  }

  return true;
}
static_assert(inputs_point_backwards(chain_model));

// the same layer may be named twice by one node
constexpr std::array<Layer, 2> repeated{{
    {"x", {op, {}, 0}},
    {"y", {op, {"x", "x"}, 2}},
}};
static_assert(build_model(repeated).nodes[1].inputs[0] == 0);
static_assert(build_model(repeated).nodes[1].inputs[1] == 0);

// when two layers share a name, an input resolves to the first of them
constexpr std::array<Layer, 3> duplicate_names{{
    {"x", {op, {}, 0}},
    {"x", {op, {}, 0}},
    {"y", {op, {"x"}, 1}},
}};
static_assert(build_model(duplicate_names).nodes[2].inputs[0] == 0);

// no layers at all is a valid, empty model
constexpr std::array<Layer, 0> none{};
static_assert(build_model(none).nodes.size() == 0);

// the dummy spec in model.h builds at compile time
constexpr Model<16> dummy_model = build_model(dummy_spec);

constexpr size_t index_of(std::string_view name) {
  for (size_t i = 0; i < dummy_spec.size(); ++i) {
    if (dummy_spec[i].first == name) {
      return i;
    }
  }

  throw "no such layer in dummy_spec";
}

constexpr Node const& dummy_node(std::string_view name) {
  return dummy_model.nodes[index_of(name)];
}

static_assert(dummy_node("tokens").op == LayerOp::Input);
static_assert(dummy_node("tokens").n_inputs == 0);

static_assert(dummy_node("embed").op == LayerOp::Add);
static_assert(dummy_node("embed").inputs[0] == index_of("tok_emb"));
static_assert(dummy_node("embed").inputs[1] == index_of("pos_emb"));

// both residual connections reach back past the sub-block they skip
static_assert(dummy_node("resid_1").inputs[0] == index_of("embed"));
static_assert(dummy_node("resid_1").inputs[1] == index_of("attn"));
static_assert(dummy_node("resid_2").inputs[0] == index_of("resid_1"));
static_assert(dummy_node("resid_2").inputs[1] == index_of("mlp_proj"));

static_assert(dummy_node("mlp_act").op == LayerOp::Gelu);
static_assert(dummy_node("mlp_act").inputs[0] == index_of("mlp_fc"));

// the loss is last and reads the logits and an input declared at the start
static_assert(index_of("loss") == 15);
static_assert(dummy_node("loss").op == LayerOp::CrossEntropy);
static_assert(dummy_node("loss").inputs[0] == index_of("logits"));
static_assert(dummy_node("loss").inputs[1] == index_of("targets"));

/* true if build_model rejects these layers by throwing */
template <size_t N>
bool rejects(std::array<Layer, N> const& layers) {
  try {
    build_model(layers);
  } catch (char const*) {
    return true;
  }

  return false;
}

int failures = 0;

void check(bool ok, char const* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  failures += ok ? 0 : 1;
}

} // namespace

int main() {
  // the compile-time result and a run-time call agree
  Model<4> const at_run_time = build_model(chain);
  bool same = true;
  for (size_t i = 0; i < 4; ++i) {
    same =
        same && at_run_time.nodes[i].n_inputs == chain_model.nodes[i].n_inputs;
    for (size_t k = 0; k < chain_model.nodes[i].n_inputs; ++k) {
      same = same &&
          at_run_time.nodes[i].inputs[k] == chain_model.nodes[i].inputs[k];
    }
  }
  check(same, "run-time result matches compile-time result");

  check(
      rejects(
          std::array<Layer, 2>{{
              {"a", {op, {}, 0}},
              {"b", {op, {"missing"}, 1}},
          }}),
      "rejects an input that names no layer");

  check(
      rejects(
          std::array<Layer, 2>{{
              {"a", {op, {"b"}, 1}},
              {"b", {op, {}, 0}},
          }}),
      "rejects an input that names a later layer");

  check(
      rejects(
          std::array<Layer, 1>{{
              {"a", {op, {"a"}, 1}},
          }}),
      "rejects a layer that names itself");

  check(
      rejects(
          std::array<Layer, 2>{{
              {"a", {op, {}, 0}},
              {"b", {op, {"a", ""}, 2}},
          }}),
      "rejects an empty input name that is counted in n_inputs");

  check(
      !rejects(
          std::array<Layer, 2>{{
              {"a", {op, {}, 0}},
              {"b", {op, {"a"}, 1}},
          }}),
      "accepts a valid pair of layers");

  return failures == 0 ? 0 : 1;
}
