#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>

#include "memory.h"
#include "parallel.h"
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

// the same view over the tensor's gradient; only valid if its region has one
template <typename T, Layout layout, Location location>
View<T, layout> grad_view(Arena const& arena, Tensor<T, layout, location> t) {
  return {grad(arena, t)};
}

// the optimizer's two running means; only valid for a tensor of weights
template <typename T, Layout layout, Location location>
View<T, layout> momentum_view(
    Arena const& arena,
    Tensor<T, layout, location> t) {
  return {momentum(arena, t)};
}

template <typename T, Layout layout, Location location>
View<T, layout> grad_scale_view(
    Arena const& arena,
    Tensor<T, layout, location> t) {
  return {grad_scale(arena, t)};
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
 * @brief Whether matrices_layout can describe a layout: it needs at least
 * two axes, and each batch axis must step by a whole sweep of the next one.
 *
 * @tparam layout the layout to check
 */
template <Layout layout>
constexpr bool folds_to_matrices() {
  size_t const rank = layout.rank_v;
  if (rank < 2) {
    return false;
  }

  for (size_t k = 0; k + 3 < rank; ++k) {
    if (layout.stride[k] != layout.stride[k + 1] * layout.shape[k + 1]) {
      return false;
    }
  }

  return true;
}

/*
 * @brief Converts a rank-R layout into a rank-3 layout (batch, row, column)
 * that keeps the last two axes and coalesces every axis before them into a
 * single batch axis, visiting the matrices in the same order.
 *
 * The same condition as rows_layout, one axis further out. A rank-2 layout
 * becomes a single matrix, (1, n, m).
 *
 * @tparam layout the layout to fold
 * @returns new layout
 */
template <Layout layout>
constexpr Layout<3> matrices_layout() {
  static_assert(
      folds_to_matrices<layout>(),
      "matrices_layout: needs at least two axes, and batch axes that fold");

  size_t const R = layout.rank_v;

  std::array<size_t, 3> out_shape{1, layout.shape[R - 2], layout.shape[R - 1]};
  for (size_t i = 0; i + 2 < R; ++i) {
    out_shape[0] *= layout.shape[i];
  }

  std::array<size_t, 3> const out_stride{
      R > 2 ? layout.stride[R - 3] : 0,
      layout.stride[R - 2],
      layout.stride[R - 1]};

  return {
      .shape = out_shape,
      .stride = out_stride,
  };
}

template <typename T, Layout layout>
View<T, matrices_layout<layout>()> matrices(View<T, layout> view) {
  return {view.ptr};
}

/*
 * @brief swaps the last two axes of a layout, so (..., i, j) of the result
 * is (..., j, i) of the original. Nothing is copied.
 *
 * @tparam layout the layout to transpose; needs at least two axes
 */
template <Layout layout>
constexpr Layout<layout.rank_v> transpose_layout() {
  static_assert(layout.rank_v >= 2, "transpose_layout: needs two axes");

  size_t const R = layout.rank_v;

  auto out = layout;
  out.shape[R - 2] = layout.shape[R - 1];
  out.shape[R - 1] = layout.shape[R - 2];
  out.stride[R - 2] = layout.stride[R - 1];
  out.stride[R - 1] = layout.stride[R - 2];

  return out;
}

template <typename T, Layout layout>
View<T, transpose_layout<layout>()> transposed(View<T, layout> view) {
  return {view.ptr};
}

/*
 * @brief reorders the axes of a layout: axis k of the result is axis
 * order[k] of the original. Nothing is copied; an element keeps its place in
 * memory and is reached through its indices in the new order.
 *
 * Transposing a matrix is the order {1, 0}.
 *
 * @tparam layout the layout to reorder
 * @tparam order every axis of the layout, once each
 */
template <Layout layout, std::array<size_t, layout.rank_v> order>
constexpr Layout<layout.rank_v> permute_layout() {
  Layout<layout.rank_v> out{};
  std::array<bool, layout.rank_v> used{};

  for (size_t k = 0; k < layout.rank_v; ++k) {
    if (order[k] >= layout.rank_v || used[order[k]]) {
      throw "a permutation must name every axis exactly once.";
    }
    used[order[k]] = true;

    out.shape[k] = layout.shape[order[k]];
    out.stride[k] = layout.stride[order[k]];
  }

  return out;
}

template <auto order, typename T, Layout layout>
View<T, permute_layout<layout, order>()> permuted(View<T, layout> view) {
  return {view.ptr};
}

/*
 * @brief compute broadcasted layout when broadcasting B -> A
 *
 * Line up both shapes starting at innermost dimension, and assert that
 * at least one dim is 1, or both dims are equal
 */
template <Layout a_layout, Layout b_layout>
constexpr Layout<a_layout.rank_v> broadcast_to_layout() {
  if (b_layout.rank_v > a_layout.rank_v)
    throw "cannot broadcast to a layout of lower rank.";

  const size_t out_rank = a_layout.rank_v;

  std::array<size_t, out_rank> out_shape{};
  std::array<size_t, out_rank> out_stride{};

  for (size_t b_dim = 0; b_dim < b_layout.rank_v; ++b_dim) {
    size_t const a_dim = a_layout.rank_v - b_layout.rank_v + b_dim;

    size_t const a = a_layout.shape[a_dim], b = b_layout.shape[b_dim];
    if (b != 1 && a != b)
      throw "broadcast dims must be equal, or 1 in the layout being broadcast.";

    out_shape[a_dim] = a_layout.shape[a_dim];
    out_stride[a_dim] = b == 1 && a > b ? 0 : b_layout.stride[b_dim];
  }

  for (size_t rem = 0; rem < out_rank - b_layout.rank_v; ++rem) {
    out_shape[rem] = a_layout.shape[rem], out_stride[rem] = 0;
  }

  return {.shape = out_shape, .stride = out_stride};
}

template <Layout a_layout, typename T, Layout b_layout>
View<T, broadcast_to_layout<a_layout, b_layout>()> broadcast_to(
    View<T, b_layout> b) {
  return {b.ptr};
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

/*
 * @brief walks several views together: calls f(first(i...), rest(i...)...)
 * once for every index. Each argument is a reference to that view's element,
 * so f can write through any of them.
 *
 * All views must have the same shape; broadcast the smaller ones first.
 */
template <typename F, typename V, typename... Vs>
void for_each_element(F&& f, V first, Vs... rest) {
  static_assert(
      ((V::layout_v.shape == Vs::layout_v.shape) && ...),
      "for_each_element: views must have the same shape");

  for_each_index<V::layout_v>(
      [&](auto... i) { f(first(i...), rest(i...)...); });
}

/*
 * @brief divides one axis into blocks: the axis becomes two, a block index
 * followed by an index within the block. An axis of length n and stride s
 * split by r becomes (n / r, r) with strides (r * s, s). Nothing is copied.
 *
 * @tparam Axis the axis to divide; its length must be a multiple of Size
 * @tparam Size the length of a block
 */
template <Layout layout, size_t Axis, size_t Size>
constexpr Layout<layout.rank_v + 1> split_layout() {
  static_assert(Axis < layout.rank_v, "split_layout: no such axis");
  static_assert(
      Size > 0 && layout.shape[Axis] % Size == 0,
      "split_layout: the axis must divide into whole blocks");

  Layout<layout.rank_v + 1> out{};
  for (size_t k = 0; k < layout.rank_v; ++k) {
    size_t const to = k <= Axis ? k : k + 1;
    out.shape[to] = layout.shape[k];
    out.stride[to] = layout.stride[k];
  }

  out.shape[Axis] = layout.shape[Axis] / Size;
  out.stride[Axis] = layout.stride[Axis] * Size;
  out.shape[Axis + 1] = Size;
  out.stride[Axis + 1] = layout.stride[Axis];

  return out;
}

template <size_t Axis, size_t Size, typename T, Layout layout>
View<T, split_layout<layout, Axis, Size>()> split(View<T, layout> view) {
  return {view.ptr};
}

/*
 * @brief a part of a view: the same strides and a smaller shape, starting
 * at `origin`. The caller keeps the window inside the view.
 */
template <auto shape, typename T, Layout layout>
View<T, Layout<layout.rank_v>{shape, layout.stride}> window(
    View<T, layout> view,
    std::array<size_t, layout.rank_v> origin = {}) {
  size_t offset = 0;
  for (size_t k = 0; k < layout.rank_v; ++k) {
    offset += origin[k] * layout.stride[k];
  }

  return {view.ptr + offset};
}

// the last Count axes of a layout
template <Layout layout, size_t Count>
constexpr Layout<Count> trailing_layout() {
  static_assert(Count <= layout.rank_v, "trailing_layout: too many axes");

  Layout<Count> out{};
  for (size_t k = 0; k < Count; ++k) {
    out.shape[k] = layout.shape[layout.rank_v - Count + k];
    out.stride[k] = layout.stride[layout.rank_v - Count + k];
  }

  return out;
}

// every axis but the last Count
template <Layout layout, size_t Count = 1>
constexpr Layout<layout.rank_v - Count> leading_layout() {
  Layout<layout.rank_v - Count> out{};
  for (size_t k = 0; k + Count < layout.rank_v; ++k) {
    out.shape[k] = layout.shape[k];
    out.stride[k] = layout.stride[k];
  }

  return out;
}

/*
 * @brief walks several views together, stopping Count axes short: calls
 * f(block of first, block of each of the rest) for every index of the
 * leading axes, where a block is the view's last Count axes at that index,
 * as a view with those axes' shape and strides.
 *
 * The inner Count loops are left to f. It sees every element of a block at
 * once, and from the strides in each block's type how that view moves along
 * each axis: 1 in order, 0 not at all.
 */
template <size_t Count, typename F, typename V, typename... Vs>
void for_each_block(F&& f, V first, Vs... rest) {
  static_assert(
      ((V::layout_v.shape == Vs::layout_v.shape) && ...),
      "for_each_block: views must have the same shape");

  auto const block = []<typename T, Layout layout>(
                         View<T, layout> v, auto... i) {
    std::array<size_t, sizeof...(i)> const at{static_cast<size_t>(i)...};

    size_t offset = 0;
    for (size_t k = 0; k < at.size(); ++k) {
      offset += at[k] * layout.stride[k];
    }

    return View<T, trailing_layout<layout, Count>()>{v.ptr + offset};
  };

  for_each_index<leading_layout<V::layout_v, Count>()>(
      [&](auto... i) { f(block(first, i...), block(rest, i...)...); });
}

// a layout without its first axis
template <Layout layout>
constexpr Layout<layout.rank_v - 1> rest_layout() {
  static_assert(layout.rank_v >= 1, "rest_layout: needs an axis");

  return trailing_layout<layout, layout.rank_v - 1>();
}

// the part of a view at one index of its first axis
template <typename T, Layout layout>
View<T, rest_layout<layout>()> at_first(View<T, layout> view, size_t i) {
  return {view.ptr + i * layout.stride[0]};
}

/*
 * @brief for_each_block with the first axis split across threads. Blocks at
 * different indices of the first axis must not share memory that f writes;
 * blocks at the same index are walked by one thread, in order.
 */
template <size_t Count, typename F, typename V, typename... Vs>
void parallel_for_each_block(F&& f, V first, Vs... rest) {
  static_assert(
      ((V::layout_v.shape == Vs::layout_v.shape) && ...),
      "parallel_for_each_block: views must have the same shape");

  parallel_for(V::layout_v.shape[0], [&](size_t i) {
    for_each_block<Count>(f, at_first(first, i), at_first(rest, i)...);
  });
}

/*
 * @brief for_each_element with the first axis split across threads. f must
 * not write, at one index of the first axis, memory that it reads or writes
 * at another.
 */
template <typename F, typename V, typename... Vs>
void parallel_for_each_element(F&& f, V first, Vs... rest) {
  static_assert(
      ((V::layout_v.shape == Vs::layout_v.shape) && ...),
      "parallel_for_each_element: views must have the same shape");

  parallel_for(V::layout_v.shape[0], [&](size_t i) {
    for_each_element(f, at_first(first, i), at_first(rest, i)...);
  });
}

// for_each_block one axis short: a block is one line of each view
template <typename F, typename V, typename... Vs>
void for_each_line(F&& f, V first, Vs... rest) {
  for_each_block<1>(f, first, rest...);
}

} // namespace harmony
