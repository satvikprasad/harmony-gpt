#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "notes.h"
#include "timbre.h"

namespace harmony::audio {

/*
 * How one voice moves: its range, its rhythm and the size of its leaps.
 */
struct VoiceStyle {
  int32_t low; // lowest pitch index it plays
  int32_t high; // highest
  std::vector<uint32_t> lengths; // note lengths to draw from, in steps
  double rest_chance; // share of its notes that are silences
  int32_t max_leap; // largest move between neighbouring notes, in pitches
};

struct GeneratorSettings {
  uint32_t bars = 4;
  uint32_t steps_per_bar = 16;
  double repeat_chance = 0.6; // a bar reuses an earlier bar's motif
  double transpose_chance = 0.5; // a reused motif starts on a new pitch
  std::array<VoiceStyle, voice_count> voices;
};

/*
 * @brief settings for a tuning: a slow bass, a moving middle voice and a
 * quicker top voice, each in its own third of the range with some overlap.
 * A leap is at most a ninth of the range, counted in pitches, so the
 * settings scale with the grid.
 */
inline GeneratorSettings generator_settings(Tuning const& tuning) {
  int32_t const top = tuning.pitch_count - 1;
  int32_t const third = top / 3;
  int32_t const overlap = third / 4;
  int32_t const leap = std::max(1, third / 3);

  return {
      .voices = {
          VoiceStyle{0, third + overlap, {4, 8, 8, 16}, 0.05, leap},
          VoiceStyle{
              third - overlap,
              2 * third + overlap,
              {2, 2, 4, 4, 8},
              0.10,
              leap},
          VoiceStyle{2 * third - overlap, top, {1, 2, 2, 2, 4, 4}, 0.15, leap},
      }};
}

namespace detail {

// one note or silence of a motif, placed relative to the motif's first pitch
struct Element {
  bool rest;
  int32_t offset;
  uint32_t length;
};

using Motif = std::vector<Element>;

template <typename Rng>
Motif make_motif(Rng& rng, VoiceStyle const& style, uint32_t steps) {
  std::uniform_int_distribution<size_t> any_length{0, style.lengths.size() - 1};
  std::uniform_int_distribution<int32_t> any_leap{
      -style.max_leap, style.max_leap};
  std::bernoulli_distribution rests{style.rest_chance};
  int32_t const reach = (style.high - style.low) / 2;

  Motif motif;
  int32_t offset = 0;
  for (uint32_t used = 0; used < steps;) {
    uint32_t const length =
        std::min(style.lengths[any_length(rng)], steps - used);

    motif.push_back({rests(rng), offset, length});
    offset = std::clamp(offset + any_leap(rng), -reach, reach);
    used += length;
  }

  return motif;
}

} // namespace detail

/*
 * @brief writes a piece as the token sequence the decoder reads: structure
 * without harmony, for pretraining.
 *
 * Each voice is made of one-bar motifs, a rhythm and a contour. A bar either
 * invents a motif or reuses an earlier one, on the same pitch or moved to a
 * new one, so pieces have rhythm, contour and repetition to learn.
 *
 * The voices never look at each other, and a motif may start on any pitch of
 * the tuning, so every interval between voices is as likely as any other.
 * Nothing in the data says which pitches sound good together.
 *
 * The same generator state gives the same piece.
 */
template <typename Rng>
std::vector<Token> generate(Rng& rng, GeneratorSettings const& settings) {
  uint32_t const steps = settings.bars * settings.steps_per_bar;
  std::array<std::vector<Token>, voice_count> lines;
  std::bernoulli_distribution repeats{settings.repeat_chance};
  std::bernoulli_distribution transposes{settings.transpose_chance};

  for (size_t v = 0; v < voice_count; ++v) {
    VoiceStyle const& style = settings.voices[v];
    int32_t const quarter = (style.high - style.low) / 4;
    std::uniform_int_distribution<int32_t> any_origin{
        style.low + quarter, style.high - quarter};

    std::vector<detail::Motif> motifs;
    std::vector<int32_t> origins;

    for (uint32_t bar = 0; bar < settings.bars; ++bar) {
      size_t which = motifs.size();
      int32_t origin = any_origin(rng);

      if (!motifs.empty() && repeats(rng)) {
        which =
            std::uniform_int_distribution<size_t>{0, motifs.size() - 1}(rng);
        origin = transposes(rng) ? origin : origins[which];
      } else {
        motifs.push_back(
            detail::make_motif(rng, style, settings.steps_per_bar));
        origins.push_back(origin);
      }

      for (detail::Element const& element : motifs[which]) {
        Token const first = element.rest
            ? rest_token
            : pitch_token(
                  std::clamp(origin + element.offset, style.low, style.high));

        lines[v].push_back(first);
        lines[v].insert(
            lines[v].end(),
            element.length - 1,
            element.rest ? rest_token : hold_token);
      }
    }
  }

  std::vector<Token> tokens{bos_token};
  for (uint32_t step = 0; step < steps; ++step) {
    if (step % settings.steps_per_bar == 0) {
      tokens.push_back(bar_token);
    }
    for (std::vector<Token> const& line : lines) {
      tokens.push_back(line[step]);
    }
  }

  return tokens;
}

} // namespace harmony::audio
