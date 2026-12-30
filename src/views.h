#pragma once

#include <concepts>
#include <cstddef>

#include "memory.h"
#include "tensor.h"

namespace harmony {

// non-owning view that resolves Tensor's ptr
template <typename T, Layout layout>
struct View {
  static constexpr auto layout_v = layout;
  T* ptr;

  template <std::integral... I>
    requires(sizeof...(I) == layout.rank_v)
  T& operator()(I... i) const {
    size_t k = 0;
    size_t offset = 0;
    ((offset += static_cast<size_t>(i) * layout.stride[k++]), ...);
    return ptr[offset];
  }
};

template <typename T, Layout layout, Location location>
View<T, layout> view(Arena const& arena, Tensor<T, layout, location> t) {
  return {data(arena, t)};
}

} // namespace harmony
