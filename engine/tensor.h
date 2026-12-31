#pragma once

#include <array>
#include <cstddef>

namespace harmony {

/*
 * NOTE(satvik): CuTe-inspired abstractions, layouts and shapes at compile time
 */

enum class Region { Wgt, Const, Inp, Actvt, Scratch, None };
constexpr inline size_t region_count = static_cast<size_t>(Region::None);

struct Location {
  Region reg = Region::None;
  size_t offset; // offset into memory region
};

template <size_t R>
struct Layout {
  static constexpr size_t rank_v = R;

  std::array<size_t, R> shape;
  std::array<size_t, R> stride;
};

template <typename T, Layout layout, Location location>
struct Tensor {
  using element = T;
  static constexpr auto layout_v = layout;
  static constexpr auto location_v = location;
};

} // namespace harmony
