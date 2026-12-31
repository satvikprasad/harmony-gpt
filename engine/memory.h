#pragma once

#include <unistd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <random>
#include <vector>

#include "planner.h"

namespace harmony {

struct Arena {
  std::array<void*, region_count> regions{};
  std::array<void*, region_count> grads{};
  std::array<void*, region_count> momentum{}; // running mean of gradients
  std::array<void*, region_count> grad_scale{}; // of squared gradients
};

constexpr bool has_grad(Region reg) {
  return reg == Region::Wgt || reg == Region::Actvt;
}

constexpr bool has_moments(Region reg) {
  return reg == Region::Wgt;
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
    if (plan.region_sz[i] == 0) {
      continue;
    }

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

    if (!has_moments(static_cast<Region>(i))) {
      continue;
    }

    a.momentum[i] = map_region(plan.region_sz[i]);
    a.grad_scale[i] = map_region(plan.region_sz[i]);
    if (a.momentum[i] == nullptr || a.grad_scale[i] == nullptr) {
      throw "failed to allocate optimizer regions.";
    }
  }

  return a;
}

template <size_t N>
void dealloc(Arena const& a, Plan<N> const& plan) {
  for (size_t i = 0; i < region_count; ++i) {
    unmap_region(a.regions[i], plan.region_sz[i]);

    for (void* twin : {a.grads[i], a.momentum[i], a.grad_scale[i]}) {
      if (twin != nullptr) {
        unmap_region(twin, plan.region_sz[i]);
      }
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

/*
 * @brief writes the initial value of every leaf that has a fill: zeros,
 * ones, a scalar, normal samples with the fill's standard deviation, or a
 * causal mask (0 on and below the diagonal of the last two axes, -inf above).
 *
 * Leaves without a fill, such as inputs, are left alone. The same seed gives
 * the same weights.
 */
template <size_t N>
void fill_leaves(
    Arena const& a,
    Model<N> const& model,
    Plan<N> const& plan,
    uint64_t seed) {
  std::mt19937_64 rng{seed};

  for (size_t i = 0; i < N; ++i) {
    LayerAttributes const& spec = model.nodes[i].spec;
    if (spec.fill.kind == Fill::None) {
      continue;
    }

    if (spec.dtype != DType::F32) {
      throw "only f32 leaves can be filled.";
    }

    Location const loc = plan.locations[i];
    auto* const values = reinterpret_cast<float*>(
        static_cast<std::byte*>(a.regions[static_cast<size_t>(loc.reg)]) +
        loc.offset);
    size_t const count = element_count(spec.shape);

    switch (spec.fill.kind) {
      case Fill::Zeros:
        std::fill_n(values, count, 0.0f);
        break;
      case Fill::Ones:
        std::fill_n(values, count, 1.0f);
        break;
      case Fill::Scalar:
        std::fill_n(values, count, spec.fill.value);
        break;
      case Fill::Normal: {
        std::normal_distribution<float> normal{0.0f, spec.fill.value};
        for (size_t k = 0; k < count; ++k) {
          values[k] = normal(rng);
        }
        break;
      }
      case Fill::CausalMask: {
        if (spec.shape.rank < 2) {
          throw "a causal mask needs at least two axes.";
        }

        size_t const columns = spec.shape.dims[spec.shape.rank - 1];
        size_t const rows = spec.shape.dims[spec.shape.rank - 2];
        for (size_t k = 0; k < count; ++k) {
          size_t const column = k % columns;
          size_t const row = k / columns % rows;
          values[k] =
              column > row ? -std::numeric_limits<float>::infinity() : 0.0f;
        }
        break;
      }
      case Fill::Rotary: {
        if (spec.shape.rank < 2 ||
            spec.shape.dims[spec.shape.rank - 1] % 2 != 0) {
          throw "a rotary table needs positions and an even width.";
        }

        // (position, width): pair i of position t holds the cosine and the
        // sine of t * base^(-2i / width)
        size_t const width = spec.shape.dims[spec.shape.rank - 1];
        size_t const positions = spec.shape.dims[spec.shape.rank - 2];
        for (size_t k = 0; k < count; ++k) {
          size_t const pair = k % width / 2;
          double const angle = static_cast<double>(k / width % positions) *
              std::pow(static_cast<double>(spec.fill.value),
                       -2.0 * static_cast<double>(pair) /
                           static_cast<double>(width));

          values[k] = static_cast<float>(
              k % 2 == 0 ? std::cos(angle) : std::sin(angle));
        }
        break;
      }
      case Fill::None:
        break;
    }
  }
}

/*
 * @brief writes the weight region to a file: its size, then its bytes.
 *
 * @returns false if the file could not be written
 */
template <size_t N>
bool save_weights(Arena const& a, Plan<N> const& plan, char const* path) {
  std::FILE* const file = std::fopen(path, "wb");
  if (file == nullptr) {
    return false;
  }

  size_t const wgt = static_cast<size_t>(Region::Wgt);
  uint64_t const size = plan.region_sz[wgt];
  bool const written = std::fwrite(&size, sizeof size, 1, file) == 1 &&
      std::fwrite(a.regions[wgt], 1, size, file) == size;

  return std::fclose(file) == 0 && written;
}

/*
 * @brief reads weights that save_weights wrote for a model with the same
 * plan.
 *
 * @returns false, leaving the weights alone, if the file is missing or was
 * written for a weight region of another size
 */
template <size_t N>
bool load_weights(Arena const& a, Plan<N> const& plan, char const* path) {
  std::FILE* const file = std::fopen(path, "rb");
  if (file == nullptr) {
    return false;
  }

  size_t const wgt = static_cast<size_t>(Region::Wgt);
  uint64_t size = 0;
  std::vector<std::byte> bytes(plan.region_sz[wgt]);
  bool const read = std::fread(&size, sizeof size, 1, file) == 1 &&
      size == bytes.size() &&
      std::fread(bytes.data(), 1, bytes.size(), file) == bytes.size() &&
      std::fgetc(file) == EOF;
  std::fclose(file);

  if (read) {
    std::memcpy(a.regions[wgt], bytes.data(), bytes.size());
  }

  return read;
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

template <typename T, Layout layout, Location location>
T* momentum(Arena const& arena, Tensor<T, layout, location>) {
  auto* const region = static_cast<std::byte*>(
      arena.momentum[static_cast<size_t>(location.reg)]);

  return region == nullptr ? nullptr
                           : reinterpret_cast<T*>(region + location.offset);
}

template <typename T, Layout layout, Location location>
T* grad_scale(Arena const& arena, Tensor<T, layout, location>) {
  auto* const region = static_cast<std::byte*>(
      arena.grad_scale[static_cast<size_t>(location.reg)]);

  return region == nullptr ? nullptr
                           : reinterpret_cast<T*>(region + location.offset);
}

} // namespace harmony
