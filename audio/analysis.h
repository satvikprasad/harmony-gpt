#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "roughness.h"
#include "timbre.h"

namespace harmony::audio {

// roughness of the interval `cents` above a note at `base`
inline double
interval_roughness(Timbre const& timbre, double base, double cents) {
  return note_roughness(timbre, base, base * std::pow(2.0, cents / 1200.0));
}

/*
 * @brief the dissonance curve of a timbre: the roughness of two notes
 * against the interval between them. Entry c is the roughness at c cents,
 * for c from 0 to max_cents.
 */
inline std::vector<double>
dissonance_curve(Timbre const& timbre, double base, int32_t max_cents) {
  std::vector<double> curve(static_cast<size_t>(max_cents) + 1);

  for (size_t c = 0; c < curve.size(); ++c) {
    curve[c] = interval_roughness(timbre, base, static_cast<double>(c));
  }

  return curve;
}

// a smooth interval: a local minimum of the dissonance curve
struct Dip {
  int32_t cents;
  double roughness;
  double depth; // how far it lies below the lower of its two shoulders
};

/*
 * @brief the consonant intervals a timbre predicts: the local minima of its
 * dissonance curve, lowest interval first.
 *
 * A point counts if nothing within 25 cents is lower and it lies at least
 * min_depth below the highest point within 60 cents on each side.
 */
inline std::vector<Dip> consonant_intervals(
    std::span<double const> curve,
    double min_depth = 0.03) {
  std::vector<Dip> dips;
  int32_t const top = static_cast<int32_t>(curve.size()) - 1;
  auto const at = [&](int32_t c) { return curve[static_cast<size_t>(c)]; };

  for (int32_t c = 30; c + 30 <= top; ++c) {
    bool lowest = true;
    for (int32_t d = 1; d <= 25; ++d) {
      lowest = lowest && at(c) <= at(c - d) && at(c) <= at(c + d);
    }
    if (!lowest) {
      continue;
    }

    double left = at(c);
    double right = at(c);
    for (int32_t d = 1; d <= 60; ++d) {
      left = std::max(left, at(std::max(c - d, 0)));
      right = std::max(right, at(std::min(c + d, top)));
    }

    double const depth = std::min(left, right) - at(c);
    if (depth >= min_depth) {
      dips.push_back({c, at(c), depth});
    }
  }

  return dips;
}

/*
 * @brief how much of a dip a grid of equal steps can reach: the share of the
 * dip's depth still present at the grid step nearest to it, from 0 to 1.
 */
inline double kept_on_grid(
    Timbre const& timbre,
    double base,
    Dip const& dip,
    int32_t per_octave) {
  double const step = 1200.0 / static_cast<double>(per_octave);
  double const nearest = std::round(dip.cents / step) * step;
  double const shoulder = dip.roughness + dip.depth;

  return std::clamp(
      (shoulder - interval_roughness(timbre, base, nearest)) / dip.depth,
      0.0,
      1.0);
}

} // namespace harmony::audio
