#pragma once

#include <array>
#include "model.h"
#include "tensor.h"

namespace harmony {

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
    case LayerOp::Rope:
    case LayerOp::Mean:
    case LayerOp::Softmax:
    case LayerOp::CrossEntropy:
      return Region::Actvt;
  }

  return Region::None;
}

// rows of a matrix product's first operand that a kernel packs at a time
inline constexpr size_t pack_rows = 32;

/*
 * @brief bytes of scratch a node's kernel may use while it runs. Scratch
 * belongs to no tensor: a kernel may write anything there and must not
 * expect to find it again.
 *
 * A matrix product packs what it cannot read in order, so that numbers it
 * needs side by side are side by side in memory. For a (..., n, k) and
 * b (..., k, m), going forward that is a block of a, pack_rows by k. Going
 * back, the gradient of a is the output's gradient times b turned on its
 * side: a block of the output's gradient, pack_rows by m, and after it the
 * whole of b turned, m by k.
 */
template <size_t N>
constexpr size_t scratch_size(Model<N> const& model, size_t i) {
  Node const& node = model.nodes[i];

  if (node.spec.op != LayerOp::MatMul) {
    return 0;
  }

  LayerAttributes const& a = model.nodes[node.inputs[0]].spec;
  LayerAttributes const& b = model.nodes[node.inputs[1]].spec;
  size_t const k = a.shape.dims[a.shape.rank - 1];
  size_t const m = b.shape.dims[b.shape.rank - 1];

  size_t const forward = pack_rows * k;
  size_t const backward = pack_rows * m + m * k;

  return (forward > backward ? forward : backward) * dtype_size(a.dtype);
}

template <size_t N>
constexpr Plan<N> plan(Model<N> const& model) {
  Plan<N> p{};

  size_t wgt = 0;
  size_t cnst = 0;
  size_t inp = 0;
  size_t actvt = 0;
  size_t scratch = 0;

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
      case Region::Scratch:
        return scratch;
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

    // one kernel runs at a time, so the scratch region is as large as the
    // largest any of them asks for
    size_t const wanted = scratch_size(model, i);
    scratch = wanted > scratch ? wanted : scratch;
  }

  for (size_t i = 0; i < region_count; ++i) {
    p.region_sz[i] = used_in(static_cast<Region>(i));
  }

  return p;
}

} // namespace harmony
