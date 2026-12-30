#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "execute.h"
#include "memory.h"
#include "model.h"
#include "optimizer.h"
#include "planner.h"

using namespace harmony;

/*
 * A toy task that checks the training engine end to end: repeated motifs.
 * Every sequence is one random motif of `motif` tokens played over and over.
 * The first pass through the motif cannot be predicted, but every token after
 * it is a copy of the token `motif` steps back, which one attention head can
 * learn to look up.
 *
 * A model that has learned this predicts every token from the second pass on
 * and guesses the first motif - 1, so its loss settles at
 * (motif - 1) / context * log(vocab) and its accuracy on the repeats is 100%.
 *
 * usage: motifs [steps] [learning rate] [gradient clip, 0 for none]
 *               [loss csv]
 *
 * The loss of every step is written to the csv, loss.csv by default;
 * scripts/plot_loss.py draws it.
 *
 * Training uses AdamW. Clipping is off by default; AdamW does not need it
 * here.
 */
namespace {
constexpr uint32_t batch = 32;
constexpr uint32_t context = 32;
constexpr uint32_t width = 32;
constexpr uint32_t vocab = 32;
constexpr uint32_t motif = 8;

constexpr auto spec = make_gpt_spec(batch, context, width, vocab);
constexpr auto model = build_model(spec);
constexpr auto memory_plan = plan(model);

template <size_t I>
auto at(Arena const& arena) {
  return view_at<model, memory_plan, I>(arena);
}

constexpr size_t tokens_i = index_of(model, "tokens");
constexpr size_t targets_i = index_of(model, "targets");
constexpr size_t positions_i = index_of(model, "positions");
constexpr size_t logits_i = index_of(model, "logits");
constexpr size_t loss_i = index_of(model, "loss");

void write_positions(Arena const& arena) {
  auto const positions = at<positions_i>(arena);

  for (uint32_t t = 0; t < context; ++t) {
    positions(t) = static_cast<int32_t>(t);
  }
}

void write_batch(Arena const& arena, std::mt19937_64& rng) {
  auto const tokens = at<tokens_i>(arena);
  auto const targets = at<targets_i>(arena);
  std::uniform_int_distribution<int32_t> any_token{0, vocab - 1};

  for (uint32_t b = 0; b < batch; ++b) {
    int32_t notes[motif];
    for (int32_t& note : notes) {
      note = any_token(rng);
    }

    for (uint32_t t = 0; t < context; ++t) {
      tokens(b, t) = notes[t % motif];
      targets(b, t) = notes[(t + 1) % motif];
    }
  }
}

int32_t predicted(Arena const& arena, uint32_t b, uint32_t t) {
  auto const logits = at<logits_i>(arena);

  uint32_t best = 0;
  for (uint32_t v = 1; v < vocab; ++v) {
    best = logits(b, t, v) > logits(b, t, best) ? v : best;
  }

  return static_cast<int32_t>(best);
}

// the share of repeated tokens the model predicts correctly
float repeat_accuracy(Arena const& arena) {
  auto const targets = at<targets_i>(arena);

  uint32_t right = 0;
  uint32_t total = 0;
  for (uint32_t b = 0; b < batch; ++b) {
    for (uint32_t t = motif - 1; t < context; ++t) {
      right += predicted(arena, b, t) == targets(b, t) ? 1 : 0;
      ++total;
    }
  }

  return static_cast<float>(right) / static_cast<float>(total);
}

void print_sample(Arena const& arena) {
  auto const tokens = at<tokens_i>(arena);

  std::printf("heard:     ");
  for (uint32_t t = 0; t < context; ++t) {
    std::printf("%3d", tokens(0, t));
  }

  std::printf("\npredicted:    ");
  for (uint32_t t = 0; t + 1 < context; ++t) {
    std::printf(t + 1 < motif ? "  ." : "%3d", predicted(arena, 0, t));
  }
  std::printf("\n");
}
} // namespace

int main(int argc, char** argv) {
  int const steps = argc > 1 ? std::atoi(argv[1]) : 3000;
  float const lr = argc > 2 ? static_cast<float>(std::atof(argv[2])) : 3e-3f;
  float const max_norm =
      argc > 3 ? static_cast<float>(std::atof(argv[3])) : 0.0f;
  char const* const csv_path = argc > 4 ? argv[4] : "loss.csv";
  int const report_every = 250;

  float const floor = static_cast<float>(motif - 1) /
      static_cast<float>(context) * std::log(static_cast<float>(vocab));
  std::printf(
      "repeated motifs: batch %u, context %u, width %u, vocab %u, motif %u\n"
      "%d adamw steps at learning rate %g, gradient clip %g (0 is none)\n"
      "the loss of a perfect model is %.3f\n\n",
      batch,
      context,
      width,
      vocab,
      motif,
      steps,
      static_cast<double>(lr),
      static_cast<double>(max_norm),
      static_cast<double>(floor));

  std::FILE* const csv = std::fopen(csv_path, "w");
  if (csv == nullptr) {
    std::fprintf(stderr, "cannot write %s\n", csv_path);
    return 1;
  }
  std::fprintf(csv, "step,loss\n");

  std::mt19937_64 rng{7};
  auto arena = alloc(memory_plan);
  fill_leaves(arena, model, memory_plan, 1);
  write_positions(arena);

  auto const started = std::chrono::steady_clock::now();
  float running_loss = 0.0f;

  for (int step = 1; step <= steps; ++step) {
    write_batch(arena, rng);

    execute_forward<model, memory_plan>(arena);
    float const loss = at<loss_i>(arena)();
    running_loss += loss;
    std::fprintf(csv, "%d,%.6f\n", step, static_cast<double>(loss));

    zero_grads(arena, memory_plan);
    execute_backward<model, memory_plan>(arena);
    if (max_norm > 0.0f) {
      clip_grads<model, memory_plan>(arena, max_norm);
    }
    adamw_step<model, memory_plan>(arena, AdamW{.lr = lr}, step);

    if (step % report_every == 0 || step == steps) {
      int const since =
          step % report_every == 0 ? report_every : step % report_every;
      std::chrono::duration<double> const elapsed =
          std::chrono::steady_clock::now() - started;

      std::printf(
          "step %6d  loss %.4f  repeats right %5.1f%%  %6.1fs\n",
          step,
          static_cast<double>(running_loss / static_cast<float>(since)),
          static_cast<double>(100.0f * repeat_accuracy(arena)),
          elapsed.count());
      std::fflush(stdout);
      running_loss = 0.0f;
    }
  }

  write_batch(arena, rng);
  execute_forward<model, memory_plan>(arena);
  std::printf(
      "\nfresh batch: loss %.4f, repeats right %.1f%%\n",
      static_cast<double>(at<loss_i>(arena)()),
      static_cast<double>(100.0f * repeat_accuracy(arena)));
  print_sample(arena);

  std::fclose(csv);
  std::printf(
      "\nloss per step written to %s; plot it with\n"
      "  uv run scripts/plot_loss.py %s --perfect %.4f --guess %.4f\n",
      csv_path,
      csv_path,
      static_cast<double>(floor),
      static_cast<double>(std::log(static_cast<float>(vocab))));

  dealloc(arena, memory_plan);

  return 0;
}
