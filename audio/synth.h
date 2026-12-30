#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

#include "notes.h"
#include "timbre.h"

namespace harmony::audio {

struct RenderSettings {
  uint32_t sample_rate = 44'100; // samples per second
  double step_seconds = 0.125; // duration of one grid step: the tempo
  double attack_seconds = 0.005; // linear fade-in
  double decay_seconds = 1.0; // time for a note to fall to 1/e
  double release_seconds = 0.010; // linear fade-out at the note's end
  double peak = 0.9; // largest magnitude of the finished audio
};

// the loudness of a note `t` seconds after it starts, from 0 to 1
inline double
envelope(double t, double length, RenderSettings const& settings) {
  double const attack = std::min(1.0, t / settings.attack_seconds);
  double const release =
      std::clamp((length - t) / settings.release_seconds, 0.0, 1.0);

  return attack * release * std::exp(-t / settings.decay_seconds);
}

/*
 * @brief renders a piece to mono samples. Each note is the sum of its
 * partials, shaped by the envelope and added at its place on the grid;
 * overlapping notes add. A partial at or above half the sample rate is left
 * out. The result is scaled so that its largest magnitude is settings.peak;
 * a piece with no sound stays at zero.
 */
inline std::vector<float> render(
    Piece const& piece,
    Timbre const& timbre,
    Tuning const& tuning,
    RenderSettings const& settings = {}) {
  double const rate = static_cast<double>(settings.sample_rate);
  auto const sample_at = [&](size_t step) {
    return static_cast<size_t>(
        std::llround(static_cast<double>(step) * settings.step_seconds * rate));
  };

  std::vector<double> mix(sample_at(piece.steps.size()), 0.0);

  for (NoteEvent const& note : piece.notes) {
    size_t const first = sample_at(note.start);
    size_t const last =
        std::min(sample_at(note.start + note.length), mix.size());
    double const length = static_cast<double>(last - first) / rate;
    double const base = tuning.frequency(note.pitch);

    for (Partial const& partial : timbre.partials) {
      double const frequency = base * partial.ratio;
      if (frequency >= rate / 2.0) {
        continue;
      }

      double const turn = 2.0 * std::numbers::pi * frequency / rate;
      for (size_t i = first; i < last; ++i) {
        double const t = static_cast<double>(i - first);
        mix[i] += partial.amplitude * std::sin(turn * t) *
            envelope(t / rate, length, settings);
      }
    }
  }

  double loudest = 0.0;
  for (double const sample : mix) {
    loudest = std::max(loudest, std::abs(sample));
  }
  double const gain = loudest > 0.0 ? settings.peak / loudest : 0.0;

  std::vector<float> samples(mix.size());
  for (size_t i = 0; i < mix.size(); ++i) {
    samples[i] = static_cast<float>(mix[i] * gain);
  }

  return samples;
}

} // namespace harmony::audio
