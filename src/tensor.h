#pragma once

#include <cstddef>

namespace harmony {

/*
 * NOTE(satvik): CuTe-inspired abstractions, layouts and shapes at compile time
 */

template <size_t R>
struct Layout {
  size_t shape[R];
  size_t stride[R];
};

template <typename T, Layout layout>
struct Tensor {
  T* ptr;
};

} // namespace harmony
