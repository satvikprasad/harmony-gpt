#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include <utility>
#include <vector>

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

/*
 * Kernel timing. Configure with -DHARMONY_PROFILE=ON to time every kernel
 * call; print_profile then reports where a pass spends its time. Without it
 * the timers are not compiled in and cost nothing.
 */
#if defined(HARMONY_PROFILE)
inline constexpr bool profiling = true;
#else
inline constexpr bool profiling = false;
#endif

struct KernelClock {
  uint64_t calls = 0;
  double first = 0.0; // seconds; the first call pays for touching new memory
  double rest = 0.0; // seconds, every later call

  // seconds per call, leaving out the first when there are others
  double mean() const {
    return calls > 1 ? rest / static_cast<double>(calls - 1) : first;
  }
};

enum class Pass { Forward, Backward };

// one clock per node and pass, for each model the program runs
template <auto const& model>
inline std::array<std::array<KernelClock, 2>, model.nodes.size()>
    kernel_clocks{};

template <typename F>
void timed(KernelClock& clock, F&& kernel) {
  auto const started = std::chrono::steady_clock::now();
  kernel();
  double const seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();

  (clock.calls++ == 0 ? clock.first : clock.rest) += seconds;
}

template <auto const& model, auto const& plan, size_t I, size_t... K>
void forward_node(Arena const& arena, std::index_sequence<K...>) {
  auto const kernel = [&] {
    forward<model.nodes[I].spec.op>(
        arena,
        TensorAt<model, plan, I>{},
        TensorAt<model, plan, model.nodes[I].inputs[K]>{}...);
  };

  if constexpr (profiling) {
    timed(kernel_clocks<model>[I][static_cast<size_t>(Pass::Forward)], kernel);
  } else {
    kernel();
  }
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
  auto const kernel = [&] {
    backward<model.nodes[I].spec.op>(
        arena,
        TensorAt<model, plan, I>{},
        TensorAt<model, plan, model.nodes[I].inputs[K]>{}...);
  };

  if constexpr (profiling) {
    timed(kernel_clocks<model>[I][static_cast<size_t>(Pass::Backward)], kernel);
  } else {
    kernel();
  }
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

/*
 * What one call of a node's kernel has to do, worked out from its shapes:
 * the arithmetic of a matrix multiply, and for every kernel the bytes it must
 * read and write. Both are estimates of the minimum, not measurements.
 */
struct KernelWork {
  double flops = 0.0; // floating-point operations; matmul only
  double bytes = 0.0; // read or written
};

template <size_t N>
KernelWork kernel_work(Model<N> const& model, size_t i, Pass pass) {
  Node const& node = model.nodes[i];
  double const out_bytes = static_cast<double>(tensor_size(node.spec));
  KernelWork work{.bytes = out_bytes};

  for (size_t k = 0; k < input_count(node); ++k) {
    LayerAttributes const& in = model.nodes[node.inputs[k]].spec;
    double const in_bytes = static_cast<double>(tensor_size(in));
    bool const trained = has_grad(region_of(in.op));

    if (pass == Pass::Forward) {
      work.bytes += in_bytes;
    } else if (trained) {
      // its value, and its gradient read and written
      work.bytes += 3.0 * in_bytes;
    }

    // c += a . b costs two operations for every element of c and of the
    // inner dimension; backward runs one such product per trained input
    if (node.spec.op == LayerOp::MatMul && k == 0 &&
        (pass == Pass::Forward || trained)) {
      double const inner =
          static_cast<double>(in.shape.dims[in.shape.rank - 1]);
      double const product =
          2.0 * static_cast<double>(element_count(node.spec.shape)) * inner;

      work.flops += product;
    } else if (
        node.spec.op == LayerOp::MatMul && k == 1 && pass == Pass::Backward &&
        trained) {
      LayerAttributes const& a = model.nodes[node.inputs[0]].spec;
      work.flops += 2.0 * static_cast<double>(element_count(node.spec.shape)) *
          static_cast<double>(a.shape.dims[a.shape.rank - 1]);
    }
  }

  return work;
}

/*
 * @brief prints where the forward and backward passes spend their time: a
 * line per kind of kernel, then the slowest nodes. Times are the mean of
 * every call after the first. A matrix multiply's rate is in GFLOP/s, any
 * other kernel's in GB/s of memory moved.
 */
template <auto const& model>
void print_profile(std::FILE* out, size_t slowest = 12) {
  if (!profiling) {
    std::fprintf(
        out, "kernel timing is off; configure with -DHARMONY_PROFILE=ON\n");
    return;
  }

  constexpr size_t N = model.nodes.size();
  constexpr size_t op_count = static_cast<size_t>(LayerOp::CrossEntropy) + 1;

  struct Line {
    size_t nodes = 0;
    double seconds[2]{};
    KernelWork work[2]{};
  };
  std::array<Line, op_count> by_op{};
  double total = 0.0;
  uint64_t passes = 0;

  for (size_t i = 0; i < N; ++i) {
    Line& line = by_op[static_cast<size_t>(model.nodes[i].spec.op)];
    ++line.nodes;

    for (Pass const pass : {Pass::Forward, Pass::Backward}) {
      size_t const p = static_cast<size_t>(pass);
      KernelClock const& clock = kernel_clocks<model>[i][p];
      KernelWork const work = kernel_work(model, i, pass);

      line.seconds[p] += clock.mean();
      line.work[p].flops += work.flops;
      line.work[p].bytes += work.bytes;
      total += clock.mean();
      passes = std::max(passes, clock.calls);
    }
  }

  auto const rate = [](double seconds, KernelWork const& work) {
    return seconds <= 0.0  ? 0.0
        : work.flops > 0.0 ? work.flops / seconds / 1e9
                           : work.bytes / seconds / 1e9;
  };

  std::fprintf(
      out,
      "\nkernel times: mean of %llu passes after the first, %.1f ms a pass "
      "in both directions\n"
      "%-14s %5s %12s %12s %7s %10s %10s\n",
      static_cast<unsigned long long>(passes > 1 ? passes - 1 : passes),
      total * 1e3,
      "kernel",
      "nodes",
      "forward ms",
      "backward ms",
      "share",
      "forward",
      "backward");

  std::array<size_t, op_count> order{};
  for (size_t op = 0; op < op_count; ++op) {
    order[op] = op;
  }
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return by_op[a].seconds[0] + by_op[a].seconds[1] >
        by_op[b].seconds[0] + by_op[b].seconds[1];
  });

  for (size_t const op : order) {
    Line const& line = by_op[op];
    double const both = line.seconds[0] + line.seconds[1];
    // leaves have nothing to compute
    if (line.nodes == 0 || both <= 0.0 ||
        static_cast<LayerOp>(op) <= LayerOp::Const) {
      continue;
    }

    char const* const unit = line.work[0].flops > 0.0 ? "GFLOP/s" : "GB/s";
    std::string_view const name = op_name(static_cast<LayerOp>(op));
    std::fprintf(
        out,
        "%-14.*s %5zu %12.2f %12.2f %6.1f%% %10.1f %10.1f %s\n",
        static_cast<int>(name.size()),
        name.data(),
        line.nodes,
        line.seconds[0] * 1e3,
        line.seconds[1] * 1e3,
        100.0 * both / total,
        rate(line.seconds[0], line.work[0]),
        rate(line.seconds[1], line.work[1]),
        unit);
  }

  struct Slow {
    size_t node;
    Pass pass;
    double seconds;
  };
  std::vector<Slow> calls;
  for (size_t i = 0; i < N; ++i) {
    for (Pass const pass : {Pass::Forward, Pass::Backward}) {
      calls.push_back(
          {i, pass, kernel_clocks<model>[i][static_cast<size_t>(pass)].mean()});
    }
  }
  std::sort(calls.begin(), calls.end(), [](Slow const& a, Slow const& b) {
    return a.seconds > b.seconds;
  });

  std::fprintf(out, "\nslowest kernel calls\n");
  for (size_t n = 0; n < std::min(slowest, calls.size()); ++n) {
    Slow const& call = calls[n];
    LayerAttributes const& spec = model.nodes[call.node].spec;
    KernelWork const work = kernel_work(model, call.node, call.pass);

    std::fprintf(
        out,
        "  %-22.*s %-8s %8.2f ms %5.1f%% %8.1f %s\n",
        static_cast<int>(spec.name.size()),
        spec.name.data(),
        call.pass == Pass::Forward ? "forward" : "backward",
        call.seconds * 1e3,
        100.0 * call.seconds / total,
        rate(call.seconds, work),
        work.flops > 0.0 ? "GFLOP/s" : "GB/s");
  }
}

// forgets every time measured so far
template <auto const& model>
void reset_profile() {
  kernel_clocks<model> = {};
}

} // namespace harmony
