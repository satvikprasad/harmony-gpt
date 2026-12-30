#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace harmony::audio {

struct Partial {
  double ratio; // frequency relative to the note's base frequency
  double amplitude;
};

/*
 * The tones an instrument produces when it plays one note. A timbre can be
 * built from any list of partials, or from make_timbre.
 */
struct Timbre {
  std::vector<Partial> partials;
};

/*
 * @brief the parametric timbre: partial k has ratio k^alpha and amplitude
 * decay^k, for k = 1..count.
 *
 * @param alpha the stretch of the partial series; 1 is harmonic
 * @param decay the amplitude lost per partial
 */
inline Timbre make_timbre(double alpha, double decay, size_t count = 6) {
  Timbre timbre;

  for (size_t k = 1; k <= count; ++k) {
    double const n = static_cast<double>(k);
    timbre.partials.push_back({std::pow(n, alpha), std::pow(decay, n)});
  }

  return timbre;
}

/*
 * Maps a pitch index to a base frequency: base * ratio^pitch.
 */
struct Tuning {
  double base; // frequency of pitch index 0, in Hz
  double ratio; // between adjacent pitch indices
  int32_t pitch_count; // number of valid pitch indices

  double frequency(int32_t pitch) const {
    return base * std::pow(ratio, static_cast<double>(pitch));
  }
};

// a tuning that divides the octave into equal steps; 12 is the standard one
inline Tuning
equal_steps(double base, int32_t per_octave, int32_t pitch_count) {
  return {
      .base = base,
      .ratio = std::pow(2.0, 1.0 / static_cast<double>(per_octave)),
      .pitch_count = pitch_count,
  };
}

} // namespace harmony::audio
