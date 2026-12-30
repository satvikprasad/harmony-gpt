#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "corpus.h"
#include "generator.h"
#include "notes.h"
#include "roughness.h"
#include "synth.h"
#include "timbre.h"
#include "wav.h"

using namespace harmony;

/*
 * Renders music to wav files, to hear what the audio engine and the
 * pretraining data sound like. Written with AI assistance.
 *
 * usage: listen play [wav file]
 *
 * Renders a short piece for three voices, written by hand below, to
 * piece.wav by default, and two more versions on an instrument whose partials
 * are stretched:
 *
 *   piece_stretched.wav          every interval stretched to match the
 *                                instrument, which is where it sounds smooth
 *   piece_stretched_untuned.wav  the ordinary notes, which clash
 *
 * usage: listen generate [seed] [folder]
 *
 * Renders eight bars from the rule-based generator: rhythm, contour and
 * repetition, with no harmony between the voices. The folder, generated/ by
 * default, gets all.wav and one file per voice: bass.wav, middle.wav and
 * top.wav.
 *
 * usage: listen chorale [seed] [folder] [corpus file]
 *
 * Renders eight bars of a Bach chorale from data/chorales.txt, which
 * scripts/extract_chorales.py writes. The folder, chorale/ by default, gets
 * original.wav, the excerpt as Bach wrote it, and the same excerpt with its
 * harmony removed as all.wav, bass.wav, middle.wav and top.wav.
 */
namespace {
// one voice of the piece: a pitch and a length in 16th notes, in order
using Line = std::vector<std::pair<int32_t, uint32_t>>;

// lays three lines out as the token sequence the model would emit
std::vector<audio::Token> to_tokens(std::vector<Line> const& lines) {
  std::vector<std::vector<audio::Token>> voices;
  for (Line const& line : lines) {
    std::vector<audio::Token>& voice = voices.emplace_back();
    for (auto const& [pitch, length] : line) {
      voice.push_back(audio::pitch_token(pitch));
      voice.insert(voice.end(), length - 1, audio::hold_token);
    }
  }

  std::vector<audio::Token> tokens{audio::bos_token};
  for (size_t step = 0; step < voices[0].size(); ++step) {
    if (step % 16 == 0) {
      tokens.push_back(audio::bar_token);
    }
    for (std::vector<audio::Token> const& voice : voices) {
      tokens.push_back(voice[step]);
    }
  }

  return tokens;
}

// A minor, F, C, G, twice, then a held A minor chord. Pitch 0 is C2.
int play(std::string const& path) {
  // ten steps of the fine grid make a semitone
  enum : int32_t {
    F2 = 50,
    G2 = 70,
    A2 = 90,
    C3 = 120,
    D3 = 140,
    E3 = 160,
    G3 = 190,
    A3 = 210,
    B3 = 230,
    C4 = 240,
    D4 = 260,
    E4 = 280,
    F4 = 290,
    A4 = 330,
    B4 = 350,
    C5 = 360,
    D5 = 380,
    E5 = 400,
    F5 = 410,
    G5 = 430,
    A5 = 450,
    B5 = 470,
    C6 = 480,
  };

  Line bass;
  Line middle;
  for (int pass = 0; pass < 2; ++pass) {
    bass.insert(
        bass.end(),
        {{A2, 8},
         {E3, 8},
         {F2, 8},
         {C3, 8},
         {C3, 8},
         {G2, 8},
         {G2, 8},
         {D3, 8}});

    for (auto const& [low, mid, high] :
         {std::array{A3, C4, E4},
          std::array{A3, C4, F4},
          std::array{G3, C4, E4},
          std::array{G3, B3, D4}}) {
      for (int half = 0; half < 2; ++half) {
        middle.insert(middle.end(), {{low, 2}, {mid, 2}, {high, 2}, {mid, 2}});
      }
    }
  }
  bass.push_back({A2, 16});
  middle.push_back({E4, 16});

  Line const melody{
      {E5, 6}, {D5, 2}, {C5, 4}, {B4, 2}, {A4, 2}, {C5, 8},  {A4, 4}, {C5, 4},
      {E5, 6}, {G5, 2}, {E5, 4}, {D5, 2}, {C5, 2}, {D5, 8},  {B4, 4}, {D5, 4},
      {A5, 4}, {G5, 4}, {E5, 4}, {C5, 4}, {F5, 6}, {E5, 2},  {C5, 8}, {E5, 4},
      {G5, 4}, {C6, 8}, {B5, 8}, {G5, 4}, {D5, 4}, {C5, 16},
  };

  // five octaves, so that the stretched notes still fit
  audio::Tuning const tuning = audio::fine_grid(65.4064, 5);
  audio::RenderSettings const settings;

  // every interval widened by `stretch`, to the nearest step of the grid
  auto const tokens_at = [&](double stretch) {
    std::vector<Line> lines{bass, middle, melody};
    for (Line& line : lines) {
      for (auto& [pitch, length] : line) {
        pitch = static_cast<int32_t>(std::lround(pitch * stretch));
      }
    }

    return to_tokens(lines);
  };

  size_t const dot = path.rfind('.');
  auto const named = [&](char const* suffix) {
    return path.substr(0, dot) + suffix +
        (dot == std::string::npos ? "" : path.substr(dot));
  };

  struct Version {
    char const* what;
    double alpha; // of the instrument
    double stretch; // of the notes
    std::string file;
  };
  double const stretched = 1.1;

  for (Version const& version : {
           Version{"harmonic instrument", 1.0, 1.0, path},
           Version{
               "stretched instrument, intervals stretched to match",
               stretched,
               stretched,
               named("_stretched")},
           Version{
               "stretched instrument, ordinary intervals",
               stretched,
               1.0,
               named("_stretched_untuned")},
       }) {
    audio::Piece const piece =
        audio::decode(tokens_at(version.stretch), tuning.pitch_count);
    audio::Timbre const timbre = audio::make_timbre(version.alpha, 0.88);
    audio::Score const scored =
        audio::score(piece, audio::make_pitch_table(timbre, tuning));

    if (piece.malformed != 0 ||
        !audio::write_wav(
            version.file.c_str(),
            audio::render(piece, timbre, tuning, settings),
            settings.sample_rate)) {
      std::fprintf(stderr, "cannot write %s\n", version.file.c_str());
      return 1;
    }

    std::printf(
        "%-52s roughness %.3f per sounding pair  %s\n",
        version.what,
        scored.roughness / static_cast<double>(scored.sounding_pairs),
        version.file.c_str());
  }

  return 0;
}
// writes the piece and each of its voices to the folder as wav files
bool write_parts(
    audio::Piece const& piece,
    audio::Tuning const& tuning,
    std::string const& folder) {
  audio::Timbre const timbre = audio::make_timbre(1.0, 0.88);
  audio::RenderSettings const settings;
  char const* const names[] = {"bass", "middle", "top", "all"};

  for (size_t v = 0; v <= audio::voice_count; ++v) {
    audio::Piece const part =
        v == audio::voice_count ? piece : audio::only_voice(piece, v);
    std::string const file =
        (std::filesystem::path{folder} / (std::string{names[v]} + ".wav"))
            .string();

    if (!audio::write_wav(
            file.c_str(),
            audio::render(part, timbre, tuning, settings),
            settings.sample_rate)) {
      std::fprintf(stderr, "cannot write %s\n", file.c_str());
      return false;
    }

    std::printf(
        "  %-6s %3zu notes  %s\n", names[v], part.notes.size(), file.c_str());
  }

  return true;
}

double roughness_per_pair(
    audio::Piece const& piece,
    audio::Tuning const& tuning) {
  audio::Score const scored = audio::score(
      piece, audio::make_pitch_table(audio::make_timbre(1.0, 0.88), tuning));

  return scored.roughness / static_cast<double>(scored.sounding_pairs);
}

int generate(uint64_t seed, std::string const& folder) {
  audio::Tuning const tuning = audio::fine_grid();
  audio::GeneratorSettings style = audio::generator_settings(tuning);
  style.bars = 8;

  std::mt19937_64 rng{seed};
  std::vector<audio::Token> const tokens = audio::generate(rng, style);
  audio::Piece const piece = audio::decode(tokens, tuning.pitch_count);

  std::error_code failed;
  std::filesystem::create_directories(folder, failed);

  std::printf(
      "seed %llu: %zu tokens, %zu notes over %zu steps\n"
      "roughness %.3f per sounding pair on the harmonic instrument\n",
      static_cast<unsigned long long>(seed),
      tokens.size(),
      piece.notes.size(),
      piece.steps.size(),
      roughness_per_pair(piece, tuning));

  return write_parts(piece, tuning, folder) ? 0 : 1;
}

int chorale(uint64_t seed, std::string const& folder, char const* corpus_path) {
  std::vector<audio::SourcePiece> const corpus =
      audio::load_corpus(corpus_path);
  if (corpus.empty()) {
    std::fprintf(
        stderr,
        "no chorales in %s; write it with\n"
        "  uv run scripts/extract_chorales.py %s\n",
        corpus_path,
        corpus_path);
    return 1;
  }

  audio::Tuning const tuning = audio::fine_grid();
  std::mt19937_64 rng{seed};
  audio::SourcePiece const& source =
      corpus[std::uniform_int_distribution<size_t>{0, corpus.size() - 1}(rng)];

  // the same excerpt twice: the generator state is copied, not advanced
  audio::ExcerptSettings as_written{.steps = 128, .remove_harmony = false};
  audio::ExcerptSettings without_harmony{.steps = 128};
  std::mt19937_64 twin = rng;
  audio::Piece const original = audio::decode(
      audio::excerpt(twin, source, tuning, as_written), tuning.pitch_count);
  audio::Piece const piece = audio::decode(
      audio::excerpt(rng, source, tuning, without_harmony), tuning.pitch_count);

  std::error_code failed;
  std::filesystem::create_directories(folder, failed);
  std::string const original_file =
      (std::filesystem::path{folder} / "original.wav").string();
  audio::RenderSettings const settings;

  std::printf(
      "seed %llu: %s, %zu notes over %zu steps\n"
      "roughness per sounding pair on the harmonic instrument: "
      "%.3f as written, %.3f with the harmony removed\n",
      static_cast<unsigned long long>(seed),
      source.name.c_str(),
      piece.notes.size(),
      piece.steps.size(),
      roughness_per_pair(original, tuning),
      roughness_per_pair(piece, tuning));

  if (!audio::write_wav(
          original_file.c_str(),
          audio::render(
              original, audio::make_timbre(1.0, 0.88), tuning, settings),
          settings.sample_rate)) {
    std::fprintf(stderr, "cannot write %s\n", original_file.c_str());
    return 1;
  }
  std::printf("  as written         %s\n", original_file.c_str());

  return write_parts(piece, tuning, folder) ? 0 : 1;
}
} // namespace

int main(int argc, char** argv) {
  std::string_view const mode = argc > 1 ? argv[1] : "";

  if (mode == "play") {
    return play(argc > 2 ? argv[2] : "piece.wav");
  }

  if (mode == "generate") {
    return generate(
        argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1,
        argc > 3 ? argv[3] : "generated");
  }

  if (mode == "chorale") {
    return chorale(
        argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1,
        argc > 3 ? argv[3] : "chorale",
        argc > 4 ? argv[4] : "data/chorales.txt");
  }

  std::fprintf(
      stderr,
      "usage: listen play [wav file]\n"
      "       listen generate [seed] [folder]\n"
      "       listen chorale [seed] [folder] [corpus file]\n");

  return 1;
}
