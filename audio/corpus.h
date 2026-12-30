#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "notes.h"
#include "timbre.h"

namespace harmony::audio {

/*
 * A piece of real music as plain notes, before it becomes tokens. Voice 0 is
 * the lowest; a source may have more voices than the model has.
 */
struct SourceNote {
  uint32_t voice;
  uint32_t start; // step on the 16th-note grid
  uint32_t length; // in steps
  int32_t midi; // 60 is middle c, one unit is a semitone
};

struct SourcePiece {
  std::string name;
  uint32_t steps = 0;
  std::vector<uint32_t> bars; // the step each bar begins at
  std::vector<SourceNote> notes;
};

/*
 * @brief reads the file scripts/extract_chorales.py writes: for each piece a
 * `piece` line, a `bars` line and one `note` line per note.
 *
 * @returns the pieces, or none if the file cannot be read
 */
inline std::vector<SourcePiece> load_corpus(char const* path) {
  std::vector<SourcePiece> pieces;
  std::ifstream file{path};

  for (std::string line; std::getline(file, line);) {
    std::istringstream words{line};
    std::string kind;
    words >> kind;

    if (kind == "piece") {
      SourcePiece& piece = pieces.emplace_back();
      words >> piece.name >> piece.steps;
    } else if (kind == "bars" && !pieces.empty()) {
      for (uint32_t bar; words >> bar;) {
        pieces.back().bars.push_back(bar);
      }
    } else if (kind == "note" && !pieces.empty()) {
      SourceNote note{};
      words >> note.voice >> note.start >> note.length >> note.midi;
      pieces.back().notes.push_back(note);
    }
  }

  return pieces;
}

struct ExcerptSettings {
  uint32_t steps = 64; // length of the excerpt
  bool remove_harmony = true;
  double min_stretch = 0.8; // range the melodic intervals are scaled by
  double max_stretch = 1.25;
};

/*
 * @brief cuts an excerpt from a piece and writes it as the token sequence
 * the decoder reads, for three voices: the lowest, the highest and one
 * between them chosen at random.
 *
 * The excerpt starts at a bar line. Rhythm, contour and the bar lines are
 * kept exactly. With remove_harmony, the pitches are changed in two ways so
 * that nothing remains of which notes sound good together:
 *
 *   - every voice is moved by its own random amount, anywhere within an
 *     octave, so the interval between two voices is as likely to be one
 *     size as another;
 *   - every melodic interval is scaled by one random factor for the
 *     excerpt, so the steps of a voice no longer fall on a scale.
 *
 * Without it the notes are placed on the tuning's grid as written.
 *
 * @param tuning the grid the pitches are placed on; a pitch that would fall
 * outside it is moved to its edge
 */
template <typename Rng>
std::vector<Token> excerpt(
    Rng& rng,
    SourcePiece const& piece,
    Tuning const& tuning,
    ExcerptSettings const& settings = {}) {
  uint32_t top_voice = 0;
  for (SourceNote const& note : piece.notes) {
    top_voice = std::max(top_voice, note.voice);
  }
  uint32_t const middle = top_voice < 2
      ? top_voice
      : std::uniform_int_distribution<uint32_t>{1, top_voice - 1}(rng);
  std::array<uint32_t, voice_count> const source{0, middle, top_voice};

  uint32_t const length = std::min(settings.steps, piece.steps);
  std::vector<uint32_t> starts;
  for (uint32_t const bar : piece.bars) {
    if (bar + length <= piece.steps) {
      starts.push_back(bar);
    }
  }
  uint32_t const first = starts.empty()
      ? 0
      : starts[std::uniform_int_distribution<size_t>{
            0, starts.size() - 1}(rng)];

  double const per_semitone = 1.0 / (12.0 * std::log2(tuning.ratio));
  double const base_midi = 69.0 + 12.0 * std::log2(tuning.base / 440.0);
  double const stretch = settings.remove_harmony
      ? std::uniform_real_distribution<
            double>{settings.min_stretch, settings.max_stretch}(rng)
      : 1.0;
  int32_t const octave = static_cast<int32_t>(std::lround(12.0 * per_semitone));

  std::array<std::vector<Token>, voice_count> lines;
  for (size_t v = 0; v < voice_count; ++v) {
    lines[v].assign(length, rest_token);

    std::vector<SourceNote> inside;
    double total = 0.0;
    for (SourceNote const& note : piece.notes) {
      if (note.voice == source[v] && note.start < first + length &&
          note.start + note.length > first) {
        inside.push_back(note);
        total += note.midi;
      }
    }
    if (inside.empty()) {
      continue;
    }

    // stretch around the voice's own middle, so it stays in its register
    double const centre = total / static_cast<double>(inside.size());
    int32_t const shift = settings.remove_harmony
        ? std::uniform_int_distribution<int32_t>{-octave / 2, octave / 2}(rng)
        : 0;

    for (SourceNote const& note : inside) {
      double const semitones =
          centre - base_midi + (note.midi - centre) * stretch;
      int32_t const pitch = std::clamp(
          static_cast<int32_t>(std::lround(semitones * per_semitone)) + shift,
          0,
          tuning.pitch_count - 1);

      uint32_t const from = std::max(note.start, first) - first;
      uint32_t const to =
          std::min(note.start + note.length, first + length) - first;
      lines[v][from] = pitch_token(pitch);
      std::fill(lines[v].begin() + from + 1, lines[v].begin() + to, hold_token);
    }
  }

  std::vector<Token> tokens{bos_token};
  for (uint32_t step = 0; step < length; ++step) {
    if (std::find(piece.bars.begin(), piece.bars.end(), first + step) !=
        piece.bars.end()) {
      tokens.push_back(bar_token);
    }
    for (std::vector<Token> const& line : lines) {
      tokens.push_back(line[step]);
    }
  }

  return tokens;
}

} // namespace harmony::audio
