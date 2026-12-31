#include <algorithm>
#include <array>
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
#include "roughness.h"
#include "synth.h"
#include "timbre.h"
#include "wav.h"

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
 * usage: harmony-gpt sweep [steps] [sweep folder] [learning rates]
 *                          [weight decays] [corpus file]
 *
 * Trains one model for every pairing of a learning rate with a weight decay,
 * each given as a list such as 0.0003,0.001,0.003. The defaults are 100000
 * steps, the folder sweep/, those three rates and the decays 0.01,0.1. Every
 * run starts from the same weights and sees the same batches. The sweep
 * folder gets a folder per run, such as lr0.001-wd0.01/, and results.csv
 * with a line for every run that has ended. Running the same sweep again
 * skips those runs.
 *
 * usage: harmony-gpt sample [run folder] [out folder] [seed] [temperature]
 *
 * Writes music with the weights in the run folder, run/ by default. The
 * model starts each piece from nothing and draws one token at a time from
 * what it predicts. The out folder, samples/ by default, gets a folder per
 * piece, 0/ to 7/, with all.wav and one file per voice: bass.wav, middle.wav
 * and top.wav. A temperature below 1 makes the model keep to its likelier
 * choices; the default is 1.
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
constexpr size_t logits_i = index_of(model, "logits");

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
// draws a token from the model's prediction after position t of piece b
audio::Token draw(
    Arena const& arena,
    uint32_t b,
    uint32_t t,
    float temperature,
    std::mt19937_64& rng) {
  auto const logits = at<logits_i>(arena);

  float highest = logits(b, t, 0);
  for (uint32_t v = 1; v < vocab; ++v) {
    highest = std::max(highest, logits(b, t, v));
  }

  std::array<double, vocab> weights;
  for (uint32_t v = 0; v < vocab; ++v) {
    weights[v] =
        std::exp(static_cast<double>(logits(b, t, v) - highest) / temperature);
  }

  return static_cast<audio::Token>(std::discrete_distribution<uint32_t>{
      weights.begin(), weights.end()}(rng));
}

/*
 * Writes `batch` pieces at once, one token at a time. Every position is
 * predicted from the ones before it only, so the tokens not yet written can
 * hold anything; the whole context is run again for each new token.
 */
int sample(
    std::filesystem::path const& run,
    std::filesystem::path const& out,
    uint64_t seed,
    float temperature) {
  Arena const arena = alloc(memory_plan);
  fill_leaves(arena, model, memory_plan, 1);

  std::string const weights_path = (run / "weights.bin").string();
  if (!load_weights(arena, memory_plan, weights_path.c_str())) {
    std::fprintf(stderr, "cannot read weights from %s\n", weights_path.c_str());
    return 1;
  }

  auto const tokens = at<tokens_i>(arena);
  auto const targets = at<targets_i>(arena);
  auto const voices = at<voices_i>(arena);
  std::array<int32_t, batch> voice{};

  for (uint32_t b = 0; b < batch; ++b) {
    for (uint32_t t = 0; t < context; ++t) {
      tokens(b, t) = t == 0 ? audio::bos_token : audio::rest_token;
      targets(b, t) = audio::rest_token;
      voices(b, t) = no_voice;
    }
  }

  std::mt19937_64 rng{seed};
  auto const started = std::chrono::steady_clock::now();

  for (uint32_t t = 0; t + 1 < context; ++t) {
    execute_forward<model, memory_plan>(arena);

    for (uint32_t b = 0; b < batch; ++b) {
      audio::Token const next = draw(arena, b, t, temperature, rng);
      bool const control = next == audio::bos_token || next == audio::bar_token;

      tokens(b, t + 1) = next;
      voices(b, t + 1) = control ? no_voice : voice[b];
      voice[b] = control
          ? voice[b]
          : (voice[b] + 1) % static_cast<int32_t>(audio::voice_count);
    }
  }

  std::chrono::duration<double> const took =
      std::chrono::steady_clock::now() - started;
  std::printf(
      "%u pieces of %u tokens at temperature %g, seed %llu, in %.0f s\n\n",
      batch,
      context,
      static_cast<double>(temperature),
      static_cast<unsigned long long>(seed),
      took.count());

  audio::Tuning const tuning = audio::fine_grid();
  audio::Timbre const timbre = audio::make_timbre(1.0, 0.88);
  audio::PitchTable const table = audio::make_pitch_table(timbre, tuning);
  audio::RenderSettings const settings;
  char const* const parts[] = {"bass", "middle", "top", "all"};

  // how often each interval between two voices occurs, by 100-cent band
  // within the octave, counted from the lower-numbered voice up
  std::array<size_t, 12> bands{};
  size_t intervals = 0;
  double roughness = 0.0;
  size_t pairs = 0;

  std::printf(
      "%-6s %6s %6s %10s %10s\n",
      "piece",
      "notes",
      "steps",
      "malformed",
      "roughness");
  for (uint32_t b = 0; b < batch; ++b) {
    std::vector<audio::Token> sequence(context);
    for (uint32_t t = 0; t < context; ++t) {
      sequence[t] = tokens(b, t);
    }

    audio::Piece const piece = audio::decode(sequence, tuning.pitch_count);
    audio::Score const scored = audio::score(piece, table);
    roughness += scored.roughness;
    pairs += scored.sounding_pairs;

    for (audio::Step const& step : piece.steps) {
      for (size_t i = 0; i < audio::voice_count; ++i) {
        for (size_t j = i + 1; j < audio::voice_count; ++j) {
          if (step[i] != audio::silent && step[j] != audio::silent) {
            int32_t const octave = audio::fine_steps_per_octave;
            ++bands[static_cast<size_t>(
                ((step[j] - step[i]) % octave + octave) % octave * 12 /
                octave)];
            ++intervals;
          }
        }
      }
    }

    std::filesystem::path const folder = out / std::to_string(b);
    std::error_code failed;
    std::filesystem::create_directories(folder, failed);

    for (size_t v = 0; v <= audio::voice_count; ++v) {
      audio::Piece const part =
          v == audio::voice_count ? piece : audio::only_voice(piece, v);
      std::string const file =
          (folder / (std::string{parts[v]} + ".wav")).string();

      if (!audio::write_wav(
              file.c_str(),
              audio::render(part, timbre, tuning, settings),
              settings.sample_rate)) {
        std::fprintf(stderr, "cannot write %s\n", file.c_str());
        return 1;
      }
    }

    std::printf(
        "%-6u %6zu %6zu %10zu %10.3f   %s\n",
        b,
        piece.notes.size(),
        piece.steps.size(),
        piece.malformed,
        scored.sounding_pairs == 0
            ? 0.0
            : scored.roughness / static_cast<double>(scored.sounding_pairs),
        (folder / "all.wav").string().c_str());
  }

  std::printf(
      "\nroughness per sounding pair, harmonic instrument: %.3f\n"
      "intervals between voices by 100-cent band (even would be 8.3%% each):\n ",
      pairs == 0 ? 0.0 : roughness / static_cast<double>(pairs));
  for (size_t const count : bands) {
    std::printf(
        " %.1f%%",
        intervals == 0 ? 0.0
                       : 100.0 * static_cast<double>(count) /
                static_cast<double>(intervals));
  }
  std::printf("\n");

  dealloc(arena, memory_plan);

  return 0;
}
struct Run {
  int steps = 2000;
  float peak_lr = 1e-3f;
  float weight_decay = 0.01f;
  std::filesystem::path folder = "run";
  bool resume = false;
  int report_every = 10; // steps between lines printed
};

struct Outcome {
  bool ok = false;
  float best = 0.0f; // lowest held-out loss
  int best_step = 0;
  float last_loss = 0.0f; // training loss, mean of the last steps reported
  double seconds = 0.0;
};

// trains one model from scratch, or from the weights in the run's folder
Outcome train(Run const& run, Corpus const& corpus) {
  std::error_code failed;
  std::filesystem::create_directories(run.folder, failed);
  std::string const csv_path = (run.folder / "loss.csv").string();
  std::string const weights_path = (run.folder / "weights.bin").string();

  std::printf(
      "run:   %d steps, peak learning rate %g, weight decay %g, into %s\n",
      run.steps,
      static_cast<double>(run.peak_lr),
      static_cast<double>(run.weight_decay),
      run.folder.string().c_str());

  audio::Tuning const tuning = audio::fine_grid();
  Arena const arena = alloc(memory_plan);
  fill_leaves(arena, model, memory_plan, 1);

  if (run.resume && !load_weights(arena, memory_plan, weights_path.c_str())) {
    std::fprintf(stderr, "cannot resume from %s\n", weights_path.c_str());
    dealloc(arena, memory_plan);
    return {};
  }

  std::FILE* const csv = std::fopen(csv_path.c_str(), "w");
  if (csv == nullptr) {
    std::fprintf(stderr, "cannot write %s\n", csv_path.c_str());
    dealloc(arena, memory_plan);
    return {};
  }
  std::fprintf(csv, "step,loss,held_out_loss\n");

  std::mt19937_64 rng{7};
  auto const started = std::chrono::steady_clock::now();
  float running_loss = 0.0f;
  int running_steps = 0;
  Outcome outcome{.ok = true};
  outcome.best = held_out_loss(arena, corpus.held_out, tuning);
  std::printf(
      "step %6d  held-out loss %.4f\n", 0, static_cast<double>(outcome.best));

  for (int step = 1; step <= run.steps; ++step) {
    write_batch(arena, rng, corpus.train, tuning);

    execute_forward<model, memory_plan>(arena);
    float const loss = at<loss_i>(arena)();
    running_loss += loss;
    ++running_steps;

    zero_grads(arena, memory_plan);
    execute_backward<model, memory_plan>(arena);
    clip_grads<model, memory_plan>(arena, max_grad_norm);
    adamw_step<model, memory_plan>(
        arena,
        AdamW{
            .lr = learning_rate(run.peak_lr, step, run.steps),
            .weight_decay = run.weight_decay},
        step);

    bool const validate = step % validate_every == 0 || step == run.steps;
    float const held_out =
        validate ? held_out_loss(arena, corpus.held_out, tuning) : 0.0f;

    if (validate) {
      std::fprintf(
          csv,
          "%d,%.6f,%.6f\n",
          step,
          static_cast<double>(loss),
          static_cast<double>(held_out));

      if (held_out < outcome.best) {
        outcome.best = held_out;
        outcome.best_step = step;
        save_weights(arena, memory_plan, weights_path.c_str());
      }
    } else {
      std::fprintf(csv, "%d,%.6f,\n", step, static_cast<double>(loss));
    }

    if (step % run.report_every == 0 || step == run.steps) {
      std::chrono::duration<double> const elapsed =
          std::chrono::steady_clock::now() - started;
      outcome.last_loss = running_loss / static_cast<float>(running_steps);

      std::printf(
          "step %6d  loss %.4f  %6.0fs  %5.2fs a step",
          step,
          static_cast<double>(outcome.last_loss),
          elapsed.count(),
          elapsed.count() / step);
      running_loss = 0.0f;
      running_steps = 0;

      if (validate) {
        std::printf(
            "  held-out loss %.4f, best %.4f at step %d",
            static_cast<double>(held_out),
            static_cast<double>(outcome.best),
            outcome.best_step);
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

  outcome.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();
  dealloc(arena, memory_plan);

  return outcome;
}

// the numbers in a list such as "0.0003,0.001,0.003"
std::vector<float> numbers(std::string_view list) {
  std::vector<float> values;

  while (!list.empty()) {
    size_t const comma = list.find(',');
    std::string const item{list.substr(0, comma)};
    if (!item.empty()) {
      values.push_back(static_cast<float>(std::atof(item.c_str())));
    }
    list = comma == std::string_view::npos ? "" : list.substr(comma + 1);
  }

  return values;
}

/*
 * Trains one model for every pairing of a learning rate with a weight decay,
 * one after another, each from the same start and on the same batches. Each
 * run gets a folder of its own inside the sweep's, and a line in the
 * sweep's results.csv when it ends. A run that already has its line is
 * skipped, so a sweep that was stopped carries on where it was.
 */
int sweep(
    int steps,
    std::filesystem::path const& folder,
    std::vector<float> const& rates,
    std::vector<float> const& decays,
    Corpus const& corpus) {
  struct Result {
    std::string name;
    float rate;
    float decay;
    float best;
    int best_step;
    float last_loss;
    double seconds;
  };

  if (rates.empty() || decays.empty()) {
    std::fprintf(stderr, "a sweep needs a learning rate and a weight decay\n");
    return 1;
  }

  std::error_code failed;
  std::filesystem::create_directories(folder, failed);
  std::string const results_path = (folder / "results.csv").string();
  char const* const columns =
      "run,learning_rate,weight_decay,best_held_out_loss,best_step,"
      "last_loss,seconds\n";

  std::vector<Result> results;
  if (std::FILE* const before = std::fopen(results_path.c_str(), "r")) {
    char line[512];
    while (std::fgets(line, sizeof line, before) != nullptr) {
      char name[256];
      Result r{};
      if (std::sscanf(
              line,
              "%255[^,],%f,%f,%f,%d,%f,%lf",
              name,
              &r.rate,
              &r.decay,
              &r.best,
              &r.best_step,
              &r.last_loss,
              &r.seconds) == 7) {
        r.name = name;
        results.push_back(r);
      }
    }
    std::fclose(before);
  } else if (std::FILE* const fresh = std::fopen(results_path.c_str(), "w")) {
    std::fputs(columns, fresh);
    std::fclose(fresh);
  }

  size_t const runs = rates.size() * decays.size();
  size_t at_run = 0;

  for (float const rate : rates) {
    for (float const decay : decays) {
      ++at_run;

      char name[64];
      std::snprintf(
          name,
          sizeof name,
          "lr%g-wd%g",
          static_cast<double>(rate),
          static_cast<double>(decay));

      bool done = false;
      for (Result const& r : results) {
        done = done || r.name == name;
      }

      std::printf("\nsweep: run %zu of %zu, %s", at_run, runs, name);
      if (done) {
        std::printf(", already in %s\n", results_path.c_str());
        continue;
      }
      std::printf("\n");

      Outcome const outcome = train(
          Run{.steps = steps,
              .peak_lr = rate,
              .weight_decay = decay,
              .folder = folder / name,
              .report_every = 1000},
          corpus);
      if (!outcome.ok) {
        return 1;
      }

      Result const r{
          name,
          rate,
          decay,
          outcome.best,
          outcome.best_step,
          outcome.last_loss,
          outcome.seconds};
      results.push_back(r);

      if (std::FILE* const out = std::fopen(results_path.c_str(), "a")) {
        std::fprintf(
            out,
            "%s,%g,%g,%.6f,%d,%.6f,%.0f\n",
            r.name.c_str(),
            static_cast<double>(r.rate),
            static_cast<double>(r.decay),
            static_cast<double>(r.best),
            r.best_step,
            static_cast<double>(r.last_loss),
            r.seconds);
        std::fclose(out);
      }
    }
  }

  std::sort(
      results.begin(), results.end(), [](Result const& x, Result const& y) {
        return x.best < y.best;
      });

  std::printf(
      "\nsweep: %zu runs, lowest held-out loss first\n"
      "%-18s %10s %10s %10s %10s %8s\n",
      results.size(),
      "run",
      "held out",
      "at step",
      "training",
      "gap",
      "minutes");
  for (Result const& r : results) {
    std::printf(
        "%-18s %10.4f %10d %10.4f %10.4f %8.0f\n",
        r.name.c_str(),
        static_cast<double>(r.best),
        r.best_step,
        static_cast<double>(r.last_loss),
        static_cast<double>(r.best - r.last_loss),
        r.seconds / 60.0);
  }
  if (!results.empty()) {
    std::printf(
        "\nthe best weights are in %s\n"
        "plot every run with\n"
        "  uv run scripts/plot_loss.py %s/*/loss.csv\n",
        (folder / results.front().name / "weights.bin").string().c_str(),
        folder.string().c_str());
  }

  return 0;
}
} // namespace

int main(int argc, char** argv) {
  std::string_view const command = argc > 1 ? argv[1] : "";

  if (command == "sample") {
    return sample(
        argc > 2 ? argv[2] : "run",
        argc > 3 ? argv[3] : "samples",
        argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 1,
        argc > 5 ? static_cast<float>(std::atof(argv[5])) : 1.0f);
  }

  bool const sweeping = command == "sweep";
  char const* const corpus_path = sweeping
      ? (argc > 6 ? argv[6] : "data/chorales.txt")
      : (argc > 4 ? argv[4] : "data/chorales.txt");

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
      "a model that guesses evenly has a loss of %.3f\n",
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
      std::log(static_cast<double>(vocab)));

  if (sweeping) {
    return sweep(
        argc > 2 ? std::atoi(argv[2]) : 100'000,
        argc > 3 ? argv[3] : "sweep",
        numbers(argc > 4 ? argv[4] : "0.0003,0.001,0.003"),
        numbers(argc > 5 ? argv[5] : "0.01,0.1"),
        corpus);
  }

  Run const run{
      .steps = argc > 1 ? std::atoi(argv[1]) : 2000,
      .peak_lr = argc > 2 ? static_cast<float>(std::atof(argv[2])) : 1e-3f,
      .folder = argc > 3 ? argv[3] : "run",
      .resume = argc > 5 && std::string_view{argv[5]} == "resume"};

  Outcome const outcome = train(run, corpus);
  if (!outcome.ok) {
    return 1;
  }

  std::printf(
      "\nbest held-out loss %.4f at step %d, weights in %s\n"
      "plot the losses with\n"
      "  uv run scripts/plot_loss.py %s --guess %.4f\n",
      static_cast<double>(outcome.best),
      outcome.best_step,
      (run.folder / "weights.bin").string().c_str(),
      (run.folder / "loss.csv").string().c_str(),
      std::log(static_cast<double>(vocab)));

  return 0;
}
