#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "notes.h"
#include "timbre.h"

namespace harmony::audio {

/*
 * @brief the roughness of two pure tones sounding together: zero when they
 * match, largest when they are close without matching, and fading as they
 * move apart. The order of the two tones does not matter.
 */
inline double partial_roughness(double f1, double a1, double f2, double a2) {
  double const low = std::min(f1, f2);
  double const gap = std::max(f1, f2) - low;
  double const s = 0.24 / (0.021 * low + 19.0);

  return a1 * a2 * (std::exp(-3.5 * s * gap) - std::exp(-5.75 * s * gap));
}

// every partial of a note at base_a against every partial of one at base_b
inline double
note_roughness(Timbre const& timbre, double base_a, double base_b) {
  double total = 0.0;

  for (Partial const& a : timbre.partials) {
    for (Partial const& b : timbre.partials) {
      total += partial_roughness(
          base_a * a.ratio, a.amplitude, base_b * b.ratio, b.amplitude);
    }
  }

  return total;
}

/*
 * The roughness of every pair of pitches for one timbre and tuning. Build it
 * once per timbre and reuse it; scoring a piece is then only lookups.
 */
struct PitchTable {
  int32_t pitch_count = 0;
  std::vector<double> values;

  double operator()(int32_t p, int32_t q) const {
    return values
        [static_cast<size_t>(p) * static_cast<size_t>(pitch_count) +
         static_cast<size_t>(q)];
  }
};

inline PitchTable make_pitch_table(Timbre const& timbre, Tuning const& tuning) {
  size_t const n = static_cast<size_t>(tuning.pitch_count);
  PitchTable table{tuning.pitch_count, std::vector<double>(n * n)};

  for (int32_t p = 0; p < tuning.pitch_count; ++p) {
    for (int32_t q = p; q < tuning.pitch_count; ++q) {
      double const value =
          note_roughness(timbre, tuning.frequency(p), tuning.frequency(q));

      table.values[static_cast<size_t>(p) * n + static_cast<size_t>(q)] = value;
      table.values[static_cast<size_t>(q) * n + static_cast<size_t>(p)] = value;
    }
  }

  return table;
}

struct Score {
  double roughness = 0.0; // summed over every sounding pair at every step
  size_t sounding_pairs = 0; // how many pairs that sum covers
  double note_density = 0.0; // share of voice-steps in which a voice sounds
  double distinct_pitches_per_bar = 0.0; // mean over the piece's bars
};

/*
 * @brief scores one piece against a pitch table. Silent voices contribute
 * nothing, so an all-rest piece scores zero with zero sounding pairs.
 *
 * Steps before the first bar line, or a piece with no bar lines, count as a
 * bar of their own.
 */
inline Score score(Piece const& piece, PitchTable const& table) {
  Score result;
  size_t sounding = 0;

  for (Step const& step : piece.steps) {
    for (size_t i = 0; i < voice_count; ++i) {
      if (step[i] == silent) {
        continue;
      }
      ++sounding;

      for (size_t j = i + 1; j < voice_count; ++j) {
        if (step[j] != silent) {
          result.roughness += table(step[i], step[j]);
          ++result.sounding_pairs;
        }
      }
    }
  }

  if (piece.steps.empty()) {
    return result;
  }

  result.note_density = static_cast<double>(sounding) /
      static_cast<double>(piece.steps.size() * voice_count);

  std::vector<uint32_t> starts;
  if (piece.bars.empty() || piece.bars.front() != 0) {
    starts.push_back(0);
  }
  for (uint32_t const bar : piece.bars) {
    if (bar < piece.steps.size() && (starts.empty() || bar > starts.back())) {
      starts.push_back(bar);
    }
  }

  size_t distinct = 0;
  for (size_t b = 0; b < starts.size(); ++b) {
    size_t const end =
        b + 1 < starts.size() ? starts[b + 1] : piece.steps.size();

    std::vector<int32_t> seen;
    for (size_t t = starts[b]; t < end; ++t) {
      for (int32_t const pitch : piece.steps[t]) {
        if (pitch != silent &&
            std::find(seen.begin(), seen.end(), pitch) == seen.end()) {
          seen.push_back(pitch);
        }
      }
    }

    distinct += seen.size();
  }

  result.distinct_pitches_per_bar =
      static_cast<double>(distinct) / static_cast<double>(starts.size());

  return result;
}

/*
 * @brief scores a batch of pieces in one call, each against its own table.
 * Pieces that share a timbre pass the same table.
 */
inline std::vector<Score> score(
    std::span<Piece const> pieces,
    std::span<PitchTable const* const> tables) {
  std::vector<Score> results;
  results.reserve(pieces.size());

  for (size_t i = 0; i < pieces.size(); ++i) {
    results.push_back(score(pieces[i], *tables[i]));
  }

  return results;
}

} // namespace harmony::audio
