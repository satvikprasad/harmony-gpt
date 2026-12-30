#pragma once

#include <unistd.h>
#include <array>
#include <cstddef>
#include <cstring>

#include "planner.h"

namespace harmony {

struct Arena {
  std::array<void*, region_count> regions{};
  std::array<void*, region_count> grads{};
};

constexpr bool has_grad(Region reg) {
  return reg == Region::Wgt || reg == Region::Actvt;
}

void* map_region(size_t bytes);
void unmap_region(void* p, size_t bytes);

inline constexpr size_t page_round(size_t n) {
  size_t const page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  return (n + page - 1) & ~(page - 1);
}

template <size_t N>
Arena alloc(Plan<N> const& plan) {
  Arena a{};

  for (size_t i = 0; i < region_count; ++i) {
    a.regions[i] = map_region(plan.region_sz[i]);
    if (a.regions[i] == nullptr) {
      throw "failed to allocate region.";
    }

    if (!has_grad(static_cast<Region>(i))) {
      continue;
    }

    a.grads[i] = map_region(plan.region_sz[i]);
    if (a.grads[i] == nullptr) {
      throw "failed to allocate gradient region.";
    }
  }

  return a;
}

template <size_t N>
void dealloc(Arena const& a, Plan<N> const& plan) {
  for (size_t i = 0; i < region_count; ++i) {
    unmap_region(a.regions[i], plan.region_sz[i]);

    if (a.grads[i] != nullptr) {
      unmap_region(a.grads[i], plan.region_sz[i]);
    }
  }
}

template <size_t N>
void zero_grads(Arena const& a, Plan<N> const& plan) {
  for (size_t i = 0; i < region_count; ++i) {
    if (a.grads[i] != nullptr) {
      std::memset(a.grads[i], 0, plan.region_sz[i]);
    }
  }
}

template <typename T, Layout layout, Location location>
T* data(Arena const& arena, Tensor<T, layout, location>) {
  auto* const region =
      static_cast<std::byte*>(arena.regions[static_cast<size_t>(location.reg)]);

  return reinterpret_cast<T*>(region + location.offset);
}

template <typename T, Layout layout, Location location>
T* grad(Arena const& arena, Tensor<T, layout, location>) {
  auto* const region =
      static_cast<std::byte*>(arena.grads[static_cast<size_t>(location.reg)]);

  return region == nullptr ? nullptr
                           : reinterpret_cast<T*>(region + location.offset);
}

} // namespace harmony
