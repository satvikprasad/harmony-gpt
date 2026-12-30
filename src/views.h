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

/*
 * @brief Whether rows_layout can describe a layout: it needs at least one
 * axis, and each outer axis must step by a whole sweep of the next one.
 *
 * @tparam layout the layout to check
 */
template <Layout layout>
constexpr bool folds_to_rows() {
  size_t const rank = layout.rank_v;
  if (rank == 0) {
    return false;
  }

  for (size_t k = 0; k + 2 < rank; ++k) {
    if (layout.stride[k] != layout.stride[k + 1] * layout.shape[k + 1]) {
      return false;
    }
  }

  return true;
}

/*
 * @brief Converts a rank-R layout into a rank-2 layout that coalesces
 * all outer axes into a single axis, guaranteeing that rows are
 * visited in the same order.
 *
 * Assume our stride looks something like [..., outer_stride, inner_stride].
 * Elements in each row are strided by inner_stride, and each consecutive row
 * is strided by outer_stride, as long as each outer axis steps by a whole
 * sweep of the next one: stride[k] == stride[k + 1] * shape[k + 1] for every
 * k < R - 2. The innermost axis is not part of this check.
 *
 * Otherwise, no rank-2 layout describes these rows in the same order.
 *
 * A rank-1 layout becomes a single row, (1, n). A scalar has no last axis and
 * is rejected.
 *
 * @tparam layout the layout to fold
 * @returns new layout
 */
template <Layout layout>
constexpr Layout<2> rows_layout() {
  static_assert(
      folds_to_rows<layout>(),
      "rows_layout: needs at least one axis, and leading axes that fold");

  size_t const R = layout.rank_v;

  // compute shape
  std::array<size_t, 2> out_shape{1, layout.shape[R - 1]};
  // for a rank-1 layout, just add an outer dimension
  for (size_t i = 0; i < R - 1; ++i) {
    out_shape[0] *= layout.shape[i];
  }

  // compute strides; a rank-1 layout has no outer axis to take one from
  std::array<size_t, 2> const out_stride{
      R > 1 ? layout.stride[R - 2] : 0, layout.stride[R - 1]};

  return {
      .shape = out_shape,
      .stride = out_stride,
  };
}

template <typename T, Layout layout>
View<T, rows_layout<layout>()> rows(View<T, layout> view) {
  return {view.ptr};
}

/*
 * @brief calls f(i, j, ...) once for every index of a layout, in row-major
 * order: the outermost axis varies slowest. A scalar gets one call, f().
 *
 * @tparam layout the layout whose shape is walked
 * @tparam Axis the axis this level loops over; leave it at 0
 */
template <Layout layout, size_t Axis = 0, typename F, std::integral... I>
constexpr void for_each_index(F&& f, I... i) {
  if constexpr (Axis == layout.rank_v) {
    f(i...);
  } else {
    for (size_t n = 0; n < layout.shape[Axis]; ++n) {
      for_each_index<layout, Axis + 1>(f, i..., n);
    }
  }
}

} // namespace harmony
