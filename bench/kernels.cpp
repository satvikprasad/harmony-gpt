#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

#include "backend.h"
#include "execute.h"
#include "memory.h"
#include "planner.h"
#include "tensor.h"

using namespace harmony;

/*
 * Times the engine's kernels on their own, at a range of sizes, against what
 * this machine can do.
 *
 * usage: kernel-bench [filter] [csv file] [seconds per measurement]
 *
 * Only measurements whose name contains the filter are run; "" runs them
 * all. The defaults are everything, bench.csv and 0.2 seconds. The csv is
 * drawn by scripts/plot_roofline.py.
 *
 * Every measurement is the best time of many calls. For a matrix multiply
 * the work is counted in floating-point operations, and for any kernel in
 * the bytes it must read and write, so that a rate can be set against two
 * ceilings measured at the start: the arithmetic one core can do, and the
 * memory it can move.
 *
 * To try a change to a kernel: edit it, rebuild this target, and run it
 * with a filter, for example `kernel-bench "matmul backward"`.
 */
namespace {

using clock_type = std::chrono::steady_clock;

double seconds_since(clock_type::time_point start) {
  return std::chrono::duration<double>(clock_type::now() - start).count();
}

// the best time of one call of f, measured in batches for `budget` seconds.
// The batches double in size, and one counts only once it runs for a
// millisecond: the clock ticks every 42 ns, so a single short call can read
// as taking no time at all.
template <typename F>
double best_time(double budget, F&& f) {
  f();

  double best = 1e30;
  double spent = 0.0;
  for (size_t calls = 1; spent < budget || best == 1e30; calls *= 2) {
    auto const start = clock_type::now();
    for (size_t n = 0; n < calls; ++n) {
      f();
    }
    double const took = seconds_since(start);

    if (took >= 1e-3) {
      best = std::min(best, took / static_cast<double>(calls));
    }
    spent += took;
  }

  return best;
}

struct Report {
  std::string_view filter;
  double budget;
  std::FILE* csv;

  bool wants(std::string const& name) const {
    return name.find(filter) != std::string::npos;
  }

  // one line of the csv and of the table on screen
  void add(
      char const* kernel,
      char const* pass,
      std::string const& label,
      size_t n,
      size_t k,
      size_t m,
      double flops,
      double bytes,
      double seconds) const {
    std::fprintf(
        csv,
        "%s,%s,%s,%zu,%zu,%zu,%.0f,%.0f,%.9g\n",
        kernel,
        pass,
        label.c_str(),
        n,
        k,
        m,
        flops,
        bytes,
        seconds);

    if (flops > 0.0) {
      std::printf(
          "%-10s %-9s %-22s %9.2f GFLOP/s\n",
          kernel,
          pass,
          label.c_str(),
          flops / seconds / 1e9);
    } else {
      std::printf(
          "%-10s %-9s %-22s %9.2f GB/s\n",
          kernel,
          pass,
          label.c_str(),
          bytes / seconds / 1e9);
    }
    std::fflush(stdout);
  }
};

// floating-point operations a second for one core doing nothing but
// multiply-adds on values held in registers: sixteen sums at once, which is
// four units with four in flight each. The best of several runs is taken,
// since anything else the machine does can only make a run slower.
double peak_flops() {
  size_t const rounds = 20'000'000;
  double best = 0.0;

  for (int rep = 0; rep < 8; ++rep) {
    auto const start = clock_type::now();

#if defined(__ARM_NEON)
    float32x4_t acc[16];
    for (float32x4_t& a : acc) {
      a = vdupq_n_f32(0.0f);
    }
    float32x4_t const x = vdupq_n_f32(1.000001f);
    float32x4_t const y = vdupq_n_f32(0.999999f);
    for (size_t i = 0; i < rounds; ++i) {
      for (float32x4_t& a : acc) {
        a = vfmaq_f32(a, x, y);
      }
    }
    volatile float sink = 0.0f;
    for (float32x4_t const& a : acc) {
      sink = sink + vgetq_lane_f32(a, 0);
    }
    double const flops = static_cast<double>(rounds) * 16 * 4 * 2;
#else
    volatile float sink = 0.0f;
    float acc[16]{};
    for (size_t i = 0; i < rounds; ++i) {
      for (float& a : acc) {
        a = a + 1.000001f * 0.999999f;
      }
    }
    sink = acc[0];
    double const flops = static_cast<double>(rounds) * 16 * 2;
#endif

    best = std::max(best, flops / seconds_since(start));
  }

  return best;
}

// bytes a second for one core reading two large arrays and writing a third
double bandwidth() {
  size_t const n = 32'000'000;
  std::vector<float> a(n, 1.0f);
  std::vector<float> b(n, 2.0f);
  std::vector<float> c(n, 3.0f);

  // the result is read back, or the compiler would drop the loop
  volatile float sink = 0.0f;
  double best = 1e30;
  for (int rep = 0; rep < 4; ++rep) {
    float const scale = 3.0f + static_cast<float>(rep);
    auto const start = clock_type::now();
    for (size_t i = 0; i < n; ++i) {
      a[i] = b[i] + scale * c[i];
    }
    best = std::min(best, seconds_since(start));
    sink = sink + a[static_cast<size_t>(rep) * 1000];
  }

  return 3.0 * static_cast<double>(n) * sizeof(float) / best;
}

// a float tensor of the given shape at an offset of the activation region
template <size_t... D>
inline constexpr Layout<sizeof...(D)> dense = [] {
  Layout<sizeof...(D)> layout{.shape = {D...}, .stride = {}};
  size_t step = 1;
  for (size_t k = sizeof...(D); k-- > 0;) {
    layout.stride[k] = step;
    step *= layout.shape[k];
  }

  return layout;
}();

template <size_t Offset, size_t... D>
using At = Tensor<float, dense<D...>, Location{Region::Actvt, Offset}>;

template <StaticTensor T>
inline constexpr size_t bytes_of = [] {
  size_t count = sizeof(float);
  for (size_t const d : T::layout_v.shape) {
    count *= d;
  }

  return count;
}();

// where the next tensor can start
template <StaticTensor T>
inline constexpr size_t after =
    align_up(T::location_v.offset + bytes_of<T>, tensor_align);

/*
 * Memory for a kernel's tensors and their gradients, filled with values
 * between -1 and 1. `Last` is the tensor placed furthest along.
 */
template <StaticTensor Last>
struct Workspace {
  std::vector<float> values;
  std::vector<float> grads;
  // more than any product here packs: a block of one operand and the whole
  // of the other
  std::vector<float> scratch = std::vector<float>(size_t{1} << 20);
  Arena arena{};

  Workspace()
      : values(after<Last> / sizeof(float) + tensor_align),
        grads(values.size(), 0.01f) {
    uint32_t state = 12345;
    for (float& v : values) {
      state = state * 1664525u + 1013904223u;
      v = static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    }

    arena.regions[static_cast<size_t>(Region::Actvt)] = values.data();
    arena.grads[static_cast<size_t>(Region::Actvt)] = grads.data();
    arena.regions[static_cast<size_t>(Region::Scratch)] = scratch.data();
  }
};

// times a kernel in both directions
template <LayerOp op, StaticTensor Out, StaticTensor... In>
void measure(
    Report const& report,
    char const* kernel,
    std::string const& label,
    size_t n,
    size_t k,
    size_t m,
    double flops) {
  double const moved =
      static_cast<double>((bytes_of<Out> + ... + bytes_of<In>));

  if (report.wants(std::string{kernel} + " forward " + label)) {
    Workspace<Out> space;
    double const seconds = best_time(
        report.budget, [&] { forward<op>(space.arena, Out{}, In{}...); });
    report.add(kernel, "forward", label, n, k, m, flops, moved, seconds);
  }

  if (report.wants(std::string{kernel} + " backward " + label)) {
    Workspace<Out> space;
    forward<op>(space.arena, Out{}, In{}...);

    // every input is trained: its value is read, its gradient read and written
    double const backward_bytes =
        static_cast<double>(bytes_of<Out> + 3 * (bytes_of<In> + ... + 0));
    double const seconds = best_time(
        report.budget, [&] { backward<op>(space.arena, Out{}, In{}...); });
    report.add(
        kernel,
        "backward",
        label,
        n,
        k,
        m,
        flops * static_cast<double>(sizeof...(In)),
        backward_bytes,
        seconds);
  }
}

// c(n, m) = a(n, k) . b(k, m)
template <size_t N, size_t K, size_t M>
void matmul(Report const& report, std::string const& label) {
  using A = At<0, N, K>;
  using B = At<after<A>, K, M>;
  using Out = At<after<B>, N, M>;
  double const flops = 2.0 * N * K * M;

  measure<LayerOp::MatMul, Out, A, B>(report, "matmul", label, N, K, M, flops);

#if defined(__APPLE__)
  if (report.wants("library forward " + label)) {
    Workspace<Out> space;
    float* const base = space.values.data();
    float const* const a = base + A::location_v.offset / sizeof(float);
    float const* const b = base + B::location_v.offset / sizeof(float);
    float* const c = base + Out::location_v.offset / sizeof(float);

    double const seconds = best_time(report.budget, [&] {
      cblas_sgemm(
          CblasRowMajor,
          CblasNoTrans,
          CblasNoTrans,
          N,
          M,
          K,
          1.0f,
          a,
          K,
          b,
          M,
          0.0f,
          c,
          M);
    });
    report.add(
        "library",
        "forward",
        label,
        N,
        K,
        M,
        flops,
        static_cast<double>(bytes_of<A> + bytes_of<B> + bytes_of<Out>),
        seconds);
  }
#endif
}

// c(batch, n, m) = a(batch, n, k) . w(k, m): one weight shared by a batch
template <size_t Batch, size_t N, size_t K, size_t M>
void matmul_weight(Report const& report, std::string const& label) {
  using A = At<0, Batch, N, K>;
  using W = At<after<A>, K, M>;
  using Out = At<after<W>, Batch, N, M>;

  measure<LayerOp::MatMul, Out, A, W>(
      report, "matmul", label, Batch * N, K, M, 2.0 * Batch * N * K * M);
}

// c(batch, n, m) = a(batch, n, k) . b(batch, k, m)
template <size_t Batch, size_t N, size_t K, size_t M>
void matmul_batched(Report const& report, std::string const& label) {
  using A = At<0, Batch, N, K>;
  using B = At<after<A>, Batch, K, M>;
  using Out = At<after<B>, Batch, N, M>;

  measure<LayerOp::MatMul, Out, A, B>(
      report, "matmul", label, Batch * N, K, M, 2.0 * Batch * N * K * M);
}

// kernels that do a fixed amount of work per element, on rows of 256
template <size_t Rows>
void elementwise(Report const& report) {
  using A = At<0, Rows, 256>;
  using B = At<after<A>, Rows, 256>;
  using Out = At<after<B>, Rows, 256>;
  std::string const label = std::to_string(Rows * 256) + " elements";

  measure<LayerOp::Add, Out, A, B>(report, "add", label, Rows, 256, 0, 0.0);
  measure<LayerOp::Mul, Out, A, B>(report, "mul", label, Rows, 256, 0, 0.0);
  measure<LayerOp::Gelu, Out, A>(report, "gelu", label, Rows, 256, 0, 0.0);
  measure<LayerOp::Softmax, Out, A>(
      report, "softmax", label, Rows, 256, 0, 0.0);
  measure<LayerOp::Rope, Out, A, B>(report, "rope", label, Rows, 256, 0, 0.0);
}

template <size_t... N>
void square_matmuls(Report const& report) {
  (matmul<N, N, N>(report, "square " + std::to_string(N)), ...);
}

template <size_t... Rows>
void elementwise_sizes(Report const& report) {
  (elementwise<Rows>(report), ...);
}

} // namespace

int main(int argc, char** argv) {
  std::string_view const filter = argc > 1 ? argv[1] : "";
  char const* const csv_path = argc > 2 ? argv[2] : "bench.csv";
  double const budget = argc > 3 ? std::atof(argv[3]) : 0.2;

  std::FILE* const csv = std::fopen(csv_path, "w");
  if (csv == nullptr) {
    std::fprintf(stderr, "cannot write %s\n", csv_path);
    return 1;
  }
  std::fprintf(csv, "kernel,pass,label,n,k,m,flops,bytes,seconds\n");

  // the ceilings are written as work done in one second
  double const peak = peak_flops();
  double const moved = bandwidth();
  std::fprintf(csv, "ceiling,,peak,0,0,0,%.0f,0,1\n", peak);
  std::fprintf(csv, "ceiling,,bandwidth,0,0,0,0,%.0f,1\n", moved);
  std::printf(
      "one core: %.1f GFLOP/s of arithmetic, %.1f GB/s of memory\n\n",
      peak / 1e9,
      moved / 1e9);

  Report const report{filter, budget, csv};

  square_matmuls<8, 16, 32, 64, 92, 128, 192, 256, 384, 512>(report);

  // the products of the pretraining model: batch 8, context 192, width 92
  matmul_weight<8, 192, 92, 92>(report, "model attention weights");
  matmul_weight<8, 192, 92, 368>(report, "model mlp in");
  matmul_weight<8, 192, 368, 92>(report, "model mlp out");
  matmul_weight<8, 192, 92, 485>(report, "model logits");
  matmul_batched<8, 192, 92, 192>(report, "model attention scores");
  matmul_batched<8, 192, 192, 92>(report, "model attention mix");

  elementwise_sizes<4, 64, 1024, 16384>(report);

  std::fclose(csv);
  std::printf(
      "\nwritten to %s; draw it with\n  uv run scripts/plot_roofline.py %s\n",
      csv_path,
      csv_path);

  return 0;
}
