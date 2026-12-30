#include <cstdio>
#include <cstring>
#include <string>

#include "execute.h"
#include "memory.h"
#include "model.h"
#include "planner.h"

using namespace harmony;

namespace {

int failures = 0;

void check(bool ok, char const* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  failures += ok ? 0 : 1;
}

constexpr auto model = build_model(dummy_spec);
constexpr auto memory_plan = plan(model);

static_assert(profiling);
static_assert(op_name(LayerOp::MatMul) == "matmul");
static_assert(op_name(LayerOp::CrossEntropy) == "cross_entropy");

} // namespace

int main() {
  Arena const arena = alloc(memory_plan);
  fill_leaves(arena, model, memory_plan, 1);

  for (int pass = 0; pass < 3; ++pass) {
    execute_forward<model, memory_plan>(arena);
    zero_grads(arena, memory_plan);
    execute_backward<model, memory_plan>(arena);
  }

  bool every_node_timed = true;
  double total = 0.0;
  for (auto const& clocks : kernel_clocks<model>) {
    every_node_timed = every_node_timed && clocks[0].calls == 3 &&
        clocks[1].calls == 3 && clocks[0].first >= 0.0 && clocks[0].rest >= 0.0;
    total += clocks[0].mean() + clocks[1].mean();
  }
  check(
      every_node_timed && total > 0.0 && total < 1.0,
      "every node's kernel is timed once per pass, in both directions");

  // logits = resid_2 (2, 8, 16) . w_head (16, 32)
  size_t const logits = index_of(model, "logits");
  KernelWork const forward_work = kernel_work(model, logits, Pass::Forward);
  KernelWork const backward_work = kernel_work(model, logits, Pass::Backward);
  check(
      forward_work.flops == 2.0 * 2 * 8 * 16 * 32 &&
          forward_work.bytes == 4.0 * (2 * 8 * 32 + 2 * 8 * 16 + 16 * 32),
      "a matmul's forward work is two operations per product term");
  check(
      backward_work.flops == 2.0 * forward_work.flops &&
          backward_work.bytes ==
              4.0 * (2 * 8 * 32 + 3 * (2 * 8 * 16 + 16 * 32)),
      "its backward work is one product for each trained input");

  // attn.scaled = attn.scores (2, 8, 8) * attn_scale, a constant
  size_t const scaled = index_of(model, "attn.scaled");
  check(
      kernel_work(model, scaled, Pass::Forward).flops == 0.0 &&
          kernel_work(model, scaled, Pass::Forward).bytes ==
              4.0 * (128 + 128 + 1) &&
          kernel_work(model, scaled, Pass::Backward).bytes ==
              4.0 * (128 + 3 * 128),
      "an elementwise kernel's work is the bytes it reads and writes");

  char report[8192]{};
  std::FILE* const file = fmemopen(report, sizeof report - 1, "w");
  print_profile<model>(file);
  std::fclose(file);
  check(
      std::strstr(report, "matmul") != nullptr &&
          std::strstr(report, "GFLOP/s") != nullptr &&
          std::strstr(report, "slowest kernel calls") != nullptr &&
          std::strstr(report, "mean of 2 passes") != nullptr,
      "the report lists kernels by time and names the slowest calls");
  std::printf("%s", report);

  reset_profile<model>();
  check(
      kernel_clocks<model>[logits][0].calls == 0,
      "resetting the profile forgets the times");

  dealloc(arena, memory_plan);

  return failures == 0 ? 0 : 1;
}
