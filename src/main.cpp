#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numbers>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "corpus.h"
#include "execute.h"
#include "memory.h"
#include "model.h"
#include "notes.h"
#include "optimizer.h"
#include "planner.h"
#include "timbre.h"

using namespace harmony;

/*
 * Pretrains the model on Bach's chorales with their harmony removed.
 *
 * usage: harmony-gpt [steps] [learning rate] [run folder] [corpus file]
 *                    [resume]
 *
 * The defaults are 2000 steps, a peak learning rate of 0.001, the folder
 * run/ and data/chorales.txt, which scripts/extract_chorales.py writes.
 *
 * Every tenth chorale is held out and never trained on. The run folder gets
 *
 *   loss.csv     the training loss of every step, and the held-out loss
 *                whenever it is measured; scripts/plot_loss.py draws it
 *   weights.bin  the weights with the lowest held-out loss so far
 *
 * With `resume` as the fifth argument, training starts from the weights
 * already in the run folder.
 *
 * The model's size is fixed at compile time by the constants below.
 */
namespace {
constexpr uint32_t batch = 8;
constexpr uint32_t context = 192; // tokens; one step of music is three
constexpr uint32_t width = 92;
constexpr size_t blocks = 4;

constexpr int32_t pitches = audio::fine_steps_per_octave * 4 + 1;
constexpr uint32_t vocab =
    static_cast<uint32_t>(audio::vocabulary_size(pitches));

// rotary positions inside attention, and a learned vector per voice: without
// them the model could not find the note a voice last played
constexpr GptFeatures features{.rope = true, .voices = true};

constexpr auto spec =
    make_gpt_spec<blocks, features>(batch, context, width, vocab);
constexpr auto model = build_model(spec);
constexpr auto memory_plan = plan(model);

constexpr int32_t no_voice = 3;
constexpr uint32_t excerpt_steps = 64; // always more than `context` tokens
constexpr int warmup_steps = 100;
constexpr float max_grad_norm = 1.0f;
constexpr int report_every = 10;
constexpr int validate_every = 100;
constexpr int validation_batches = 4;

template <size_t I>
auto at(Arena const& arena) {
  return view_at<model, memory_plan, I>(arena);
}

constexpr size_t tokens_i = index_of(model, "tokens");
constexpr size_t targets_i = index_of(model, "targets");
constexpr size_t voices_i = index_of(model, "voices");
constexpr size_t loss_i = index_of(model, "loss");

struct Corpus {
  std::vector<audio::SourcePiece> train;
  std::vector<audio::SourcePiece> held_out;
};

// every tenth chorale is held out; ones too short for an excerpt are dropped
Corpus split(std::vector<audio::SourcePiece> const& pieces) {
  Corpus corpus;
  size_t usable = 0;

  for (audio::SourcePiece const& piece : pieces) {
    if (piece.steps < excerpt_steps) {
      continue;
    }

    (usable++ % 10 == 9 ? corpus.held_out : corpus.train).push_back(piece);
  }

  return corpus;
}

// fills `tokens` and `targets` with excerpts, each target one token ahead,
// and `voices` with the voice each token belongs to
void write_batch(
    Arena const& arena,
    std::mt19937_64& rng,
    std::vector<audio::SourcePiece> const& pieces,
    audio::Tuning const& tuning) {
  auto const tokens = at<tokens_i>(arena);
  auto const targets = at<targets_i>(arena);
  auto const voices = at<voices_i>(arena);
  std::uniform_int_distribution<size_t> any_piece{0, pieces.size() - 1};

  for (uint32_t b = 0; b < batch; ++b) {
    std::vector<audio::Token> const sequence = audio::excerpt(
        rng, pieces[any_piece(rng)], tuning, {.steps = excerpt_steps});

    // voice tokens cycle bass, middle, top; BOS and BAR belong to no voice
    int32_t voice = 0;
    for (uint32_t t = 0; t < context; ++t) {
      bool const control =
          sequence[t] == audio::bos_token || sequence[t] == audio::bar_token;

      tokens(b, t) = sequence[t];
      targets(b, t) = sequence[t + 1];
      voices(b, t) = control ? no_voice : voice;
      voice = control ? voice
                      : (voice + 1) % static_cast<int32_t>(audio::voice_count);
    }
  }
}

// the mean loss over the same held-out excerpts every time it is called
float held_out_loss(
    Arena const& arena,
    std::vector<audio::SourcePiece> const& pieces,
    audio::Tuning const& tuning) {
  std::mt19937_64 rng{2024};
  float total = 0.0f;

  for (int n = 0; n < validation_batches; ++n) {
    write_batch(arena, rng, pieces, tuning);
    execute_forward<model, memory_plan>(arena);
    total += at<loss_i>(arena)();
  }

  return total / static_cast<float>(validation_batches);
}

// rises linearly over the warmup, then falls along a cosine to a tenth
float learning_rate(float peak, int step, int steps) {
  if (step <= warmup_steps) {
    return peak * static_cast<float>(step) / static_cast<float>(warmup_steps);
  }

  float const done = static_cast<float>(step - warmup_steps) /
      static_cast<float>(std::max(1, steps - warmup_steps));

  return peak *
      (0.1f + 0.45f * (1.0f + std::cos(std::numbers::pi_v<float> * done)));
}
} // namespace

int main(int argc, char** argv) {
  int const steps = argc > 1 ? std::atoi(argv[1]) : 2000;
  float const peak_lr =
      argc > 2 ? static_cast<float>(std::atof(argv[2])) : 1e-3f;
  std::filesystem::path const folder = argc > 3 ? argv[3] : "run";
  char const* const corpus_path = argc > 4 ? argv[4] : "data/chorales.txt";
  bool const resume = argc > 5 && std::string_view{argv[5]} == "resume";

  Corpus const corpus = split(audio::load_corpus(corpus_path));
  if (corpus.train.empty() || corpus.held_out.empty()) {
    std::fprintf(
        stderr,
        "no chorales in %s; write it with\n"
        "  uv run scripts/extract_chorales.py %s\n",
        corpus_path,
        corpus_path);
    return 1;
  }

  std::error_code failed;
  std::filesystem::create_directories(folder, failed);
  std::string const csv_path = (folder / "loss.csv").string();
  std::string const weights_path = (folder / "weights.bin").string();

  size_t bytes = 0;
  for (size_t i = 0; i < region_count; ++i) {
    size_t const copies = has_moments(static_cast<Region>(i)) ? 4
        : has_grad(static_cast<Region>(i))                    ? 2
                                                              : 1;
    bytes += copies * memory_plan.region_sz[i];
  }

  std::printf(
      "model: %zu blocks, width %u, context %u, vocabulary %u: %zu parameters "
      "in %zu nodes, %.0f MB\n"
      "data:  %zu chorales to train on, %zu held out; batches of %u excerpts\n"
      "run:   %d steps, peak learning rate %g, into %s\n"
      "a model that guesses evenly has a loss of %.3f\n\n",
      blocks,
      width,
      context,
      vocab,
      param_count(model),
      model.nodes.size(),
      static_cast<double>(bytes) / 1e6,
      corpus.train.size(),
      corpus.held_out.size(),
      batch,
      steps,
      static_cast<double>(peak_lr),
      folder.string().c_str(),
      std::log(static_cast<double>(vocab)));

  audio::Tuning const tuning = audio::fine_grid();
  Arena const arena = alloc(memory_plan);
  fill_leaves(arena, model, memory_plan, 1);

  if (resume && !load_weights(arena, memory_plan, weights_path.c_str())) {
    std::fprintf(stderr, "cannot resume from %s\n", weights_path.c_str());
    return 1;
  }

  std::FILE* const csv = std::fopen(csv_path.c_str(), "w");
  if (csv == nullptr) {
    std::fprintf(stderr, "cannot write %s\n", csv_path.c_str());
    return 1;
  }
  std::fprintf(csv, "step,loss,held_out_loss\n");

  std::mt19937_64 rng{7};
  auto const started = std::chrono::steady_clock::now();
  float running_loss = 0.0f;
  float best = held_out_loss(arena, corpus.held_out, tuning);
  std::printf("step %6d  held-out loss %.4f\n", 0, static_cast<double>(best));

  for (int step = 1; step <= steps; ++step) {
    write_batch(arena, rng, corpus.train, tuning);

    execute_forward<model, memory_plan>(arena);
    float const loss = at<loss_i>(arena)();
    running_loss += loss;

    zero_grads(arena, memory_plan);
    execute_backward<model, memory_plan>(arena);
    clip_grads<model, memory_plan>(arena, max_grad_norm);
    adamw_step<model, memory_plan>(
        arena, AdamW{.lr = learning_rate(peak_lr, step, steps)}, step);

    bool const validate = step % validate_every == 0 || step == steps;
    float const held_out =
        validate ? held_out_loss(arena, corpus.held_out, tuning) : 0.0f;

    if (validate) {
      std::fprintf(
          csv,
          "%d,%.6f,%.6f\n",
          step,
          static_cast<double>(loss),
          static_cast<double>(held_out));
    } else {
      std::fprintf(csv, "%d,%.6f,\n", step, static_cast<double>(loss));
    }

    if (step % report_every == 0 || validate) {
      int const since =
          step % report_every == 0 ? report_every : step % report_every;
      std::chrono::duration<double> const elapsed =
          std::chrono::steady_clock::now() - started;

      std::printf(
          "step %6d  loss %.4f  %6.0fs  %5.2fs a step",
          step,
          static_cast<double>(running_loss / static_cast<float>(since)),
          elapsed.count(),
          elapsed.count() / step);
      running_loss = 0.0f;

      if (validate) {
        bool const improved = held_out < best;
        if (improved) {
          best = held_out;
          save_weights(arena, memory_plan, weights_path.c_str());
        }

        std::printf(
            "  held-out loss %.4f%s",
            static_cast<double>(held_out),
            improved ? ", saved" : "");
      }

      std::printf("\n");
      std::fflush(stdout);
      std::fflush(csv);
    }
  }

  std::fclose(csv);
  if (profiling) {
    print_profile<model>(stdout);
  }
  std::printf(
      "\nbest held-out loss %.4f, weights in %s\n"
      "plot the losses with\n"
      "  uv run scripts/plot_loss.py %s --guess %.4f\n",
      static_cast<double>(best),
      weights_path.c_str(),
      csv_path.c_str(),
      std::log(static_cast<double>(vocab)));

  dealloc(arena, memory_plan);

  return 0;
}
