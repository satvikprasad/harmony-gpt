#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace harmony::audio {

inline constexpr size_t voice_count = 3;

using Token = int32_t;

// token vocab
inline constexpr Token bos_token = 0; // start of a piece
inline constexpr Token bar_token = 1; // a bar begins at the next step
inline constexpr Token rest_token = 2; // the voice is silent for this step
inline constexpr Token hold_token = 3; // the voice's note lasts one more step
inline constexpr Token first_pitch_token = 4;

constexpr Token pitch_token(int32_t pitch) {
  return first_pitch_token + pitch;
}

constexpr size_t vocabulary_size(int32_t pitch_count) {
  return static_cast<size_t>(first_pitch_token + pitch_count);
}

struct NoteEvent {
  uint32_t voice;
  int32_t pitch; // index into the tuning
  uint32_t start; // step on the 16th-note grid
  uint32_t length; // in steps

  bool operator==(NoteEvent const&) const = default;
};

inline constexpr int32_t silent = -1;

// the pitch sounding in each voice during one step, or silent
using Step = std::array<int32_t, voice_count>;

struct Piece {
  std::vector<NoteEvent> notes; // ordered by start, then by voice
  std::vector<Step> steps;
  std::vector<uint32_t> bars; // the step each bar begins at
  size_t malformed = 0; // tokens that broke the format
};

/*
 * @brief turns a token sequence into note events and a per-step grid.
 *
 * After an optional BOS, every step is one token per voice, in voice order.
 * A pitch token starts a note, each HOLD that follows it in the same voice
 * extends that note by one step, and REST is silence. A HOLD with no note
 * sounding in its voice is a rest. BAR sits between steps.
 *
 * Any sequence decodes, nothing throws. A token that breaks the format is
 * counted in `malformed` and handled as follows: an id outside the
 * vocabulary fills its voice's slot as a rest, and a BOS after the first
 * token or a BAR in the middle of a step is skipped. If the sequence ends in
 * the middle of a step, the remaining voices rest and nothing is counted.
 *
 * @param pitch_count the number of valid pitch indices in the tuning
 */
inline Piece decode(std::span<Token const> tokens, int32_t pitch_count) {
  Piece piece;

  std::array<size_t, voice_count> sounding{}; // index into notes, plus one
  Step step;
  step.fill(silent);
  size_t voice = 0;

  auto const finish_step = [&] {
    piece.steps.push_back(step);
    step.fill(silent);
    voice = 0;
  };

  for (size_t i = 0; i < tokens.size(); ++i) {
    Token const token = tokens[i];

    if (token == bos_token) {
      piece.malformed += i == 0 ? 0 : 1;
      continue;
    }

    if (token == bar_token) {
      if (voice == 0) {
        piece.bars.push_back(static_cast<uint32_t>(piece.steps.size()));
      } else {
        ++piece.malformed;
      }
      continue;
    }

    if (token >= first_pitch_token && token < pitch_token(pitch_count)) {
      piece.notes.push_back({
          .voice = static_cast<uint32_t>(voice),
          .pitch = token - first_pitch_token,
          .start = static_cast<uint32_t>(piece.steps.size()),
          .length = 1,
      });
      sounding[voice] = piece.notes.size();
      step[voice] = token - first_pitch_token;
    } else if (token == hold_token && sounding[voice] != 0) {
      NoteEvent& note = piece.notes[sounding[voice] - 1];
      ++note.length;
      step[voice] = note.pitch;
    } else {
      piece.malformed += token == rest_token || token == hold_token ? 0 : 1;
      sounding[voice] = 0;
    }

    if (++voice == voice_count) {
      finish_step();
    }
  }

  if (voice != 0) {
    finish_step();
  }

  return piece;
}

// the piece with every voice but one silenced
inline Piece only_voice(Piece const& piece, size_t voice) {
  Piece solo;
  solo.steps = piece.steps;
  solo.bars = piece.bars;

  for (NoteEvent const& note : piece.notes) {
    if (note.voice == voice) {
      solo.notes.push_back(note);
    }
  }
  for (Step& step : solo.steps) {
    for (size_t v = 0; v < voice_count; ++v) {
      step[v] = v == voice ? step[v] : silent;
    }
  }

  return solo;
}

} // namespace harmony::audio
