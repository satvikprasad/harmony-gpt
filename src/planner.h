#pragma once

#include <array>
#include "model.h"

namespace harmony {

enum class Region { Wgt, Const, Inp, Actvt, None };
constexpr inline size_t region_count = static_cast<size_t>(Region::None);

struct Location {
  Region reg = Region::None;
  size_t offset; // offset into memory region
};

template <size_t N>
struct Plan {
  std::array<Location, N> locations{};
  std::array<size_t, region_count> region_sz{};
};

inline constexpr size_t tensor_align = 64;

constexpr size_t align_up(size_t n, size_t align) {
  return (n + align - 1) & ~(align - 1);
}

constexpr Region region_of(LayerOp op) {
  switch (op) {
    case LayerOp::Param:
      return Region::Wgt;
    case LayerOp::Const:
      return Region::Const;
    case LayerOp::Input:
      return Region::Inp;
    case LayerOp::Gather:
    case LayerOp::Transpose:
    case LayerOp::MatMul:
    case LayerOp::Add:
    case LayerOp::Sub:
    case LayerOp::Mul:
    case LayerOp::Rsqrt:
    case LayerOp::Gelu:
    case LayerOp::Mean:
    case LayerOp::Softmax:
    case LayerOp::CrossEntropy:
      return Region::Actvt;
  }

  return Region::None;
}

template <size_t N>
constexpr Plan<N> plan(Model<N> const& model) {
  Plan<N> p{};

  size_t wgt = 0;
  size_t cnst = 0;
  size_t inp = 0;
  size_t actvt = 0;

  auto const used_in = [&](Region reg) -> size_t& {
    switch (reg) {
      case Region::Wgt:
        return wgt;
      case Region::Const:
        return cnst;
      case Region::Inp:
        return inp;
      case Region::Actvt:
        return actvt;
      case Region::None:
        break;
    }

    throw "layer op has no memory region.";
  };

  for (size_t i = 0; i < N; ++i) {
    LayerAttributes const& spec = model.nodes[i].spec;
    Region const reg = region_of(spec.op);
    size_t& used = used_in(reg);

    size_t const offset = align_up(used, tensor_align);
    p.locations[i] = {reg, offset};
    used = offset + tensor_size(spec);
  }

  for (size_t i = 0; i < region_count; ++i) {
    p.region_sz[i] = used_in(static_cast<Region>(i));
  }

  return p;
}

} // namespace harmony
