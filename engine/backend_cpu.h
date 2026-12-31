#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numbers>
#include <ranges>
#include <type_traits>
#if defined(HARMONY_SME)
#include <arm_sme.h>
#endif

#include "backend.h"
#include "tensor.h"
#include "views.h"

namespace harmony {

namespace {
/*
 * @brief copies every element of src into dst; the views share a shape
 */
template <typename T, Layout dst_layout, Layout src_layout>
void copy(View<T, dst_layout> dst, View<T, src_layout> src) {
  for_each_element([](T& r, T x) { r = x; }, dst, src);
}

/*
 * @brief folds f over the innermost axis of one row of a (rows, n) view:
 * f(...f(f(init, v(row, 0)), v(row, 1))..., v(row, n - 1))
 */
template <typename T, Layout layout, typename F>
T reduce(View<T, layout> v, size_t row, T init, F f) {
  static_assert(layout.rank_v == 2, "reduce: view must be (rows, n)");

  for (size_t c = 0; c < layout.shape[1]; ++c) {
    init = f(init, v(row, c));
  }

  return init;
}

/*
 * @brief reduce for a fold that may be taken in any order, such as a sum or a
 * maximum. Sixteen folds run side by side, each over every sixteenth element,
 * and are joined at the end, so the row is read several elements at a time.
 *
 * @param init must leave f and join unchanged: 0 for a sum
 * @param f f(acc, x) folds one element into a running value
 * @param join join(acc, acc) joins two running values
 */
template <typename T, Layout layout, typename F, typename Join>
T reduce_lanes(View<T, layout> v, size_t row, T init, F f, Join join) {
  static_assert(layout.rank_v == 2, "reduce_lanes: view must be (rows, n)");

  constexpr size_t lanes = 16;
  constexpr size_t n = layout.shape[1];

  T acc[lanes];
  for (T& a : acc) {
    a = init;
  }

  size_t c = 0;
  for (; c + lanes <= n; c += lanes) {
    for (size_t lane = 0; lane < lanes; ++lane) {
      acc[lane] = f(acc[lane], v(row, c + lane));
    }
  }
  for (; c < n; ++c) {
    acc[0] = f(acc[0], v(row, c));
  }

  T joined = acc[0];
  for (size_t lane = 1; lane < lanes; ++lane) {
    joined = join(joined, acc[lane]);
  }

  return joined;
}

/*
 * @brief e^x. For a float it is plain arithmetic, with no branch and no call
 * to the library, so a loop over it is compiled to work on several elements
 * at once. It is within a few parts in ten million of the library, 0 below
 * -87 and infinity above 88. Any other type goes to the library.
 *
 * x is n ln 2 + r with r no larger than half of ln 2, so e^x is 2^n e^r:
 * e^r is a short polynomial, and 2^n is written into the exponent's bits.
 */
template <std::floating_point T>
T exp_of(T x) {
  if constexpr (!std::is_same_v<T, float>) {
    return std::exp(x);
  } else {
    constexpr float lowest = -87.0f;
    constexpr float highest = 88.0f;

    float const clamped = std::fmin(std::fmax(x, lowest), highest);
    float const whole = std::rint(clamped * std::numbers::log2e_v<float>);
    int32_t const n = static_cast<int32_t>(whole);

    // ln 2 in two parts, so that taking n of it away loses nothing
    float const r = (clamped - whole * 0.693359375f) + whole * 2.12194440e-4f;

    float tail = 1.9875691500e-4f;
    tail = tail * r + 1.3981999507e-3f;
    tail = tail * r + 8.3334519073e-3f;
    tail = tail * r + 4.1665795894e-2f;
    tail = tail * r + 1.6666665459e-1f;
    tail = tail * r + 5.0000001201e-1f;

    float const power =
        std::bit_cast<float>(static_cast<uint32_t>(n + 127) << 23);
    float const value = (tail * r * r + r + 1.0f) * power;

    return x != x     ? x
        : x < lowest  ? 0.0f
        : x > highest ? std::numeric_limits<float>::infinity()
                      : value;
  }
}

/*
 * @brief whether a walk over every element of a layout is long enough to be
 * worth sharing between threads, and has a first axis to share it along.
 * Handing work to another core costs about as much as ten thousand elements
 * of arithmetic.
 */
template <Layout layout>
constexpr bool shared_walk() {
  size_t count = 1;
  for (size_t extent : layout.shape) {
    count *= extent;
  }

  return layout.rank_v >= 2 && layout.shape[0] >= 2 &&
      count >= (size_t{1} << 16);
}

/*
 * @brief calls body(row) for every row of a (rows, n) layout, on several
 * threads when the layout is large. body must write only its own row.
 */
template <Layout layout, typename F>
void for_each_row(F&& body) {
  static_assert(layout.rank_v == 2, "for_each_row: layout must be (rows, n)");

  if constexpr (shared_walk<layout>()) {
    parallel_for(layout.shape[0], body);
  } else {
    for (size_t row = 0; row < layout.shape[0]; ++row) {
      body(row);
    }
  }
}

/*
 * @brief unary elementwise operation: out = f(a), on several threads when
 * the tensors are large
 */
template <StaticTensor Out, StaticTensor A, typename F>
void unary(Arena const& arena, Out out, A a, F f) {
  static_assert(
      std::is_same_v<typename Out::element, typename A::element>,
      "unary: out and a must have the same element type");

  auto const each = [&](auto& r, auto x) { r = f(x); };

  if constexpr (shared_walk<A::layout_v>()) {
    parallel_for_each_element(each, view(arena, out), view(arena, a));
  } else {
    for_each_element(each, view(arena, out), view(arena, a));
  }
}

/*
 * @brief backward of a unary operation. With g the gradient of out, x the
 * input and y the output, adds g * da(x, y) into a's gradient.
 */
template <StaticTensor Out, StaticTensor A, typename Da>
void unary_backward(Arena const& arena, Out out, A a, Da da) {
  if constexpr (has_grad(A::location_v.reg)) {
    auto const each = [&](auto& ga, auto g, auto x, auto y) {
      ga += g * da(x, y);
    };

    if constexpr (shared_walk<A::layout_v>()) {
      parallel_for_each_element(
          each,
          grad_view(arena, a),
          grad_view(arena, out),
          view(arena, a),
          view(arena, out));
    } else {
      for_each_element(
          each,
          grad_view(arena, a),
          grad_view(arena, out),
          view(arena, a),
          view(arena, out));
    }
  }
}

/*
 * @brief binary operation between a and b, broadcasting b to a if required
 */
template <StaticTensor Out, StaticTensor A, StaticTensor B, typename F>
void binary(Arena const& arena, Out out, A a, B b, F f) {
  static_assert(a.layout_v.shape == out.layout_v.shape);

  auto const out_view = view(arena, out);
  auto const a_view = view(arena, a);
  auto const b_view = broadcast_to<A::layout_v>(view(arena, b));

  for_each_element(
      [&](auto& r, auto x, auto y) { r = f(x, y); }, out_view, a_view, b_view);
}

/*
 * @brief backward of a binary operation. With g the gradient of out, adds
 * da(g, a, b) into a's gradient and db(g, a, b) into b's.
 *
 * b's gradient is written through the same broadcast as its value, so the
 * contributions along a repeated axis add up into one element. An operand
 * whose region has no gradient is skipped.
 */
template <
    StaticTensor Out,
    StaticTensor A,
    StaticTensor B,
    typename Da,
    typename Db>
void binary_backward(Arena const& arena, Out out, A a, B b, Da da, Db db) {
  static_assert(a.layout_v.shape == out.layout_v.shape);

  auto const g_view = grad_view(arena, out);
  auto const a_view = view(arena, a);
  auto const b_view = broadcast_to<A::layout_v>(view(arena, b));

  if constexpr (has_grad(A::location_v.reg)) {
    for_each_element(
        [&](auto& ga, auto g, auto x, auto y) { ga += da(g, x, y); },
        grad_view(arena, a),
        g_view,
        a_view,
        b_view);
  }

  if constexpr (has_grad(B::location_v.reg)) {
    for_each_element(
        [&](auto& gb, auto g, auto x, auto y) { gb += db(g, x, y); },
        broadcast_to<A::layout_v>(grad_view(arena, b)),
        g_view,
        a_view,
        b_view);
  }
}

/*
 * @brief the layout an operand of a batched matrix op is broadcast to: out's
 * batch axes followed by the operand's own last two axes
 */
template <Layout out_layout, Layout in_layout>
constexpr Layout<out_layout.rank_v> batched_layout() {
  size_t const R = out_layout.rank_v;

  Layout<R> layout{};
  for (size_t k = 0; k + 2 < R; ++k) {
    layout.shape[k] = out_layout.shape[k];
  }
  layout.shape[R - 2] = in_layout.shape[in_layout.rank_v - 2];
  layout.shape[R - 1] = in_layout.shape[in_layout.rank_v - 1];

  return layout;
}

/*
 * @brief c += a * b over one tile of a matrix product, for views over
 * (p, row, column): the whole summed index, then a small block of c.
 * c does not move along p, a has no column and b has no row.
 *
 * The block of c is held in local sums for the whole walk over p and written
 * back once. Each step reads one run of b and one number of a per row, and
 * every number read is used once for each row or column of the block.
 */
template <typename T, Layout c_tile, Layout a_tile, Layout b_tile>
void add_scaled_tile(View<T, c_tile> c, View<T, a_tile> a, View<T, b_tile> b) {
  constexpr size_t k = c_tile.shape[0];
  constexpr size_t rows = c_tile.shape[1];
  constexpr size_t columns = c_tile.shape[2];

  T sums[rows][columns];
  for (size_t r = 0; r < rows; ++r) {
    for (size_t j = 0; j < columns; ++j) {
      sums[r][j] = c(0, r, j);
    }
  }

  for (size_t p = 0; p < k; ++p) {
    for (size_t r = 0; r < rows; ++r) {
      T const scale = a(p, r, 0);
      for (size_t j = 0; j < columns; ++j) {
        sums[r][j] += scale * b(p, 0, j);
      }
    }
  }

  for (size_t r = 0; r < rows; ++r) {
    for (size_t j = 0; j < columns; ++j) {
      c(0, r, j) = sums[r][j];
    }
  }
}

// four values side by side in one register, with arithmetic on all at once
template <typename T>
using Lanes = T __attribute__((ext_vector_type(4)));

/*
 * @brief c += a * b over one tile of a matrix product, for views over
 * (row, column, p): a small block of c, then the whole summed index, along
 * which a and b are both read in order. Every element of the block is a dot
 * product.
 *
 * Each dot product is summed four values at a time, so a block of 4 by 4
 * keeps sixteen registers of sums going at once, which is as many
 * multiply-adds as the core can have under way. A row of a and a row of b
 * are each loaded once per step and used for four of the dot products.
 */
template <typename T, Layout c_tile, Layout a_tile, Layout b_tile>
void add_dots_tile(View<T, c_tile> c, View<T, a_tile> a, View<T, b_tile> b) {
  static_assert(
      a_tile.stride[2] == 1 && b_tile.stride[2] == 1,
      "add_dots_tile: a and b must be read in order along the summed index");

  constexpr size_t rows = c_tile.shape[0];
  constexpr size_t columns = c_tile.shape[1];
  constexpr size_t k = c_tile.shape[2];
  constexpr size_t width = 4;

  auto const load = [](T const* from) {
    Lanes<T> lanes;
    std::memcpy(&lanes, from, sizeof lanes);
    return lanes;
  };

  Lanes<T> sums[rows][columns]{};
  size_t p = 0;
  for (; p + width <= k; p += width) {
    Lanes<T> from_a[rows];
    Lanes<T> from_b[columns];
    for (size_t r = 0; r < rows; ++r) {
      from_a[r] = load(&a(r, 0, p));
    }
    for (size_t j = 0; j < columns; ++j) {
      from_b[j] = load(&b(0, j, p));
    }

    for (size_t r = 0; r < rows; ++r) {
      for (size_t j = 0; j < columns; ++j) {
        sums[r][j] += from_a[r] * from_b[j];
      }
    }
  }

  for (size_t r = 0; r < rows; ++r) {
    for (size_t j = 0; j < columns; ++j) {
      T sum = sums[r][j][0] + sums[r][j][1] + sums[r][j][2] + sums[r][j][3];
      for (size_t q = p; q < k; ++q) {
        sum += a(r, 0, q) * b(0, j, q);
      }

      c(r, j, 0) += sum;
    }
  }
}

#if defined(HARMONY_SME)
/*
 * @brief turns lines of numbers on their side. There are `count` lines of
 * `length` numbers, each read in order and `line_stride` apart. Out come,
 * for every position along a line, the `count` numbers there, side by side,
 * `out_stride` apart.
 *
 * Sixteen lines at a time are loaded across a tile of the matrix unit, one
 * line to a row, and the tile is stored back out column by column.
 */
__attribute__((target("sme"))) void transpose_lines(
    float* out,
    size_t out_stride,
    float const* lines,
    size_t line_stride,
    size_t count,
    size_t length) __arm_streaming __arm_inout("za") {
  constexpr size_t side = 16;

  for (size_t first = 0; first < count; first += side) {
    svbool_t const down = svwhilelt_b32_u64(first, count);

    for (size_t at = 0; at < length; at += side) {
      svbool_t const across = svwhilelt_b32_u64(at, length);

      for (size_t r = first; r < count && r < first + side; ++r) {
        svld1_hor_za32(
            0,
            static_cast<uint32_t>(r - first),
            across,
            lines + r * line_stride + at);
      }
      for (size_t q = at; q < length && q < at + side; ++q) {
        svst1_ver_za32(
            0,
            static_cast<uint32_t>(q - at),
            down,
            out + q * out_stride + first);
      }
    }
  }
}

// transpose_lines for a caller outside the unit's mode
[[maybe_unused]] __arm_locally_streaming __arm_new("za")
    __attribute__((target("sme"))) void pack_lines(
        float* out,
        size_t out_stride,
        float const* lines,
        size_t line_stride,
        size_t count,
        size_t length) {
  transpose_lines(out, out_stride, lines, line_stride, count, length);
}

/*
 * @brief c += a * b on the matrix unit, for views over
 * (outer, p, row, column): an axis outside the sum, the summed index, then
 * a block of c of up to 32 by 32. a is read in order along its rows and b
 * along its columns.
 *
 * The block of c is held in the unit's four 16 by 16 tiles. Each step of p
 * loads up to 32 numbers of a and 32 of b, and four instructions add every
 * product of one with the other into the block: 1,024 multiply-adds. A
 * block at an edge is the same code with shorter masks.
 *
 * The outer axis is whatever the walk leaves to this kernel so that the
 * unit's mode, which costs something to enter and leave, is entered once
 * for all of it. Where c has a stride of 0 along it, as a weight's gradient
 * has along the batch, one block gathers the sum over the whole axis.
 * Otherwise every index is a block of its own, as along a row of tiles.
 *
 * Where a is stored row by row, the numbers a step needs lie apart. Its
 * block, the same for every outer index, is first packed into scratch with
 * each step's numbers side by side, by transpose_lines.
 *
 * @param scratch room for 32 floats for every step of p, when a is packed
 */
template <Layout c_tile, Layout a_tile, Layout b_tile>
__attribute__((target("sme"))) __arm_locally_streaming __arm_new("za") void add_outer_tile(
    View<float, c_tile> c,
    View<float, a_tile> a,
    View<float, b_tile> b,
    float* scratch = nullptr) {
  constexpr size_t outers = c_tile.shape[0];
  constexpr size_t k = c_tile.shape[1];
  constexpr size_t rows = c_tile.shape[2];
  constexpr size_t columns = c_tile.shape[3];
  constexpr size_t side = 16;
  constexpr bool gathered = c_tile.stride[0] == 0;

  static_assert(
      rows <= 2 * side && columns <= 2 * side,
      "add_outer_tile: a block is at most 32 by 32");
  static_assert(
      c_tile.stride[1] == 0 && c_tile.stride[3] == 1,
      "add_outer_tile: c must stay put along the summed index and be read "
      "in order along its columns");
  constexpr bool packs = a_tile.stride[2] != 1;
  static_assert(
      b_tile.stride[3] == 1,
      "add_outer_tile: b must be read in order along its columns");
  static_assert(
      !packs || (a_tile.stride[0] == 0 && a_tile.stride[1] == 1),
      "add_outer_tile: an a that is packed must be the same block for every "
      "outer index and be read in order along the summed index");

  if (packs) {
    transpose_lines(scratch, 2 * side, a.ptr, a_tile.stride[2], rows, k);
  }

  svbool_t const top = svwhilelt_b32_u64(0, rows);
  svbool_t const bottom = svwhilelt_b32_u64(side, rows);
  svbool_t const left = svwhilelt_b32_u64(0, columns);
  svbool_t const right = svwhilelt_b32_u64(side, columns);

  for (size_t outer = 0; outer < outers; ++outer) {
    float* const block = c.ptr + outer * c_tile.stride[0];

    if (!gathered || outer == 0) {
      for (size_t r = 0; r < rows && r < side; ++r) {
        float const* const row = block + r * c_tile.stride[2];
        svld1_hor_za32(0, static_cast<uint32_t>(r), left, row);
        svld1_hor_za32(1, static_cast<uint32_t>(r), right, row + side);
      }
      for (size_t r = side; r < rows; ++r) {
        float const* const row = block + r * c_tile.stride[2];
        svld1_hor_za32(2, static_cast<uint32_t>(r - side), left, row);
        svld1_hor_za32(3, static_cast<uint32_t>(r - side), right, row + side);
      }
    }

    float const* from_a = packs ? scratch : a.ptr + outer * a_tile.stride[0];
    float const* from_b = b.ptr + outer * b_tile.stride[0];

    for (size_t p = 0; p < k; ++p) {
      svfloat32_t const a_top = svld1_f32(top, from_a);
      svfloat32_t const a_bottom = svld1_f32(bottom, from_a + side);
      svfloat32_t const b_left = svld1_f32(left, from_b);
      svfloat32_t const b_right = svld1_f32(right, from_b + side);

      svmopa_za32_f32_m(0, top, left, a_top, b_left);
      svmopa_za32_f32_m(1, top, right, a_top, b_right);
      svmopa_za32_f32_m(2, bottom, left, a_bottom, b_left);
      svmopa_za32_f32_m(3, bottom, right, a_bottom, b_right);

      from_a += packs ? 2 * side : a_tile.stride[1];
      from_b += b_tile.stride[1];
    }

    if (!gathered || outer + 1 == outers) {
      for (size_t r = 0; r < rows && r < side; ++r) {
        float* const row = block + r * c_tile.stride[2];
        svst1_hor_za32(0, static_cast<uint32_t>(r), left, row);
        svst1_hor_za32(1, static_cast<uint32_t>(r), right, row + side);
      }
      for (size_t r = side; r < rows; ++r) {
        float* const row = block + r * c_tile.stride[2];
        svst1_hor_za32(2, static_cast<uint32_t>(r - side), left, row);
        svst1_hor_za32(3, static_cast<uint32_t>(r - side), right, row + side);
      }
    }
  }
}
#endif

// what a tile of a matrix product is: a block of c that scaled runs of b
// are added into, a block of dot products, a block held in the matrix unit
// that gathers the whole batch, or a row of blocks held there in turn
enum class Tile { Scaled, Dots, Outer, Rows };

/*
 * @brief whether a product over (batch, i, p, j) can be walked by tiles held
 * in the matrix unit: the build has the unit, the output is one matrix that
 * the whole batch adds into, as a weight's gradient is, all three views are
 * read in order within a tile, and there is enough work to be worth entering
 * the unit's mode.
 */
template <typename T, Layout c, Layout a, Layout b>
constexpr bool outer_tile_fits() {
#if defined(HARMONY_SME)
  size_t products = 1;
  for (size_t extent : c.shape) {
    products *= extent;
  }

  return std::is_same_v<T, float> && c.stride[0] == 0 && c.stride[3] == 1 &&
      a.stride[1] == 1 && b.stride[3] == 1 && products >= (size_t{1} << 16);
#else
  return false;
#endif
}

/*
 * @brief whether a product over (batch, i, p, j) can be walked on the matrix
 * unit by rows of tiles. At each step of p the unit needs the numbers of a
 * down a block of rows and the numbers of b along a block of columns. Each
 * operand must either lie that way in memory already or be read in order
 * along the summed index, so that it can be packed.
 */
template <typename T, Layout c, Layout a, Layout b>
constexpr bool rows_tile_fits() {
#if defined(HARMONY_SME)
  size_t products = 1;
  for (size_t extent : c.shape) {
    products *= extent;
  }

  return std::is_same_v<T, float> && c.stride[3] == 1 &&
      (a.stride[1] == 1 || a.stride[2] == 1) &&
      (b.stride[3] == 1 || b.stride[2] == 1) && products >= (size_t{1} << 16);
#else
  return false;
#endif
}

// a stretch of one axis to walk in blocks: where it starts, how long it is,
// and the length of a block, which divides it
struct Span {
  size_t from;
  size_t count;
  size_t tile;
};

/*
 * @brief walks one part of views over (batch, i, p, j) by tiles of the
 * output: `rows` of i by `columns` of j. Within the part, i and j are each
 * divided into blocks, the blocks are moved to the outside, and the walk
 * stops three axes short, leaving one tile to a kernel: the whole summed
 * index and one block of c. An empty part is nothing to do.
 *
 * @tparam kind what a tile is. Scaled: c moves along j, so a tile adds
 * scaled runs of b into it. Dots: c stays put along the summed index, so a
 * tile is a block of dot products. Outer: the tile is held in the matrix
 * unit and takes the batch with it, which c does not move along either.
 * Rows: a row of tiles is held in the matrix unit one after another. If the
 * rows of a they share are not stored side by side, they are packed into
 * scratch first.
 * @param scratch room for a block of a, for Rows that pack: pack_rows by
 * the length of the summed index
 */
template <
    Tile kind,
    Span rows,
    Span columns,
    typename C,
    typename A,
    typename B>
void walk_tiles(C c, A a, B b, void* scratch = nullptr) {
  if constexpr (rows.count > 0 && columns.count > 0) {
    using Axes = std::array<size_t, 4>;
    using Blocked = std::array<size_t, 6>;
    static constexpr Axes part{
        C::layout_v.shape[0], rows.count, C::layout_v.shape[2], columns.count};
    static constexpr Axes from{0, rows.from, 0, columns.from};

    // (batch, i block, i, p, j block, j)
    auto const blocked = [](auto v) {
      return split<4, columns.tile>(split<1, rows.tile>(window<part>(v, from)));
    };

    // the blocks outside, rows of tiles first, then the axes a kernel walks
    static constexpr Blocked tiles = kind == Tile::Scaled
        ? Blocked{1, 0, 4, 3, 2, 5} // (p, i, j)
        : kind == Tile::Dots  ? Blocked{1, 0, 4, 2, 5, 3} // (i, j, p)
        : kind == Tile::Outer ? Blocked{1, 4, 0, 3, 2, 5} // (batch, p, i, j)
                              : Blocked{1, 0, 4, 3, 2, 5}; // (j block, p, i, j)
    constexpr size_t walked = kind == Tile::Outer || kind == Tile::Rows ? 4 : 3;

    auto const kernel = [scratch](auto c_tile, auto a_tile, auto b_tile) {
      static_cast<void>(scratch);

      if constexpr (kind == Tile::Scaled) {
        add_scaled_tile(c_tile, a_tile, b_tile);
      } else if constexpr (kind == Tile::Dots) {
        add_dots_tile(c_tile, a_tile, b_tile);
      } else {
#if defined(HARMONY_SME)
        if constexpr (kind == Tile::Outer) {
          add_outer_tile(c_tile, a_tile, b_tile);
        } else {
          static_assert(
              a_tile.layout_v.shape[2] <= pack_rows,
              "walk_tiles: a row of tiles is taller than the scratch");

          add_outer_tile(c_tile, a_tile, b_tile, static_cast<float*>(scratch));
        }
#endif
      }
    };

    // Rows of tiles are shared out between threads. Two rows of tiles
    // never write the same element of c, even when c is one matrix shared
    // by a batch, so the threads cannot collide. A small product stays on
    // one thread: handing it out would cost more than it saves. So do tiles
    // in the matrix unit: the cores share one unit, and four threads
    // waiting on it measured slower than one.
    constexpr size_t products = part[0] * part[1] * part[2] * part[3];
    constexpr size_t worth_sharing = size_t{1} << 20;

    if constexpr (
        kind != Tile::Outer && kind != Tile::Rows &&
        products >= worth_sharing) {
      parallel_for_each_block<walked>(
          kernel,
          permuted<tiles>(blocked(c)),
          permuted<tiles>(blocked(a)),
          permuted<tiles>(blocked(b)));
    } else {
      for_each_block<walked>(
          kernel,
          permuted<tiles>(blocked(c)),
          permuted<tiles>(blocked(a)),
          permuted<tiles>(blocked(b)));
    }
  }
}

/*
 * @brief walks a whole product over (batch, i, p, j) by tiles of one kind.
 * Where the rows or columns of c do not divide into whole tiles, the strips
 * left along its bottom and right edges get narrower tiles.
 */
template <Tile kind, typename C, typename A, typename B>
void walk_product(C c, A a, B b, void* scratch = nullptr) {
  constexpr size_t n = C::layout_v.shape[1];
  constexpr size_t m = C::layout_v.shape[3];
  constexpr bool in_unit = kind == Tile::Outer || kind == Tile::Rows;

  constexpr size_t tile_rows = in_unit ? pack_rows : 4;
  constexpr size_t tile_columns = in_unit ? 32 : kind == Tile::Scaled ? 16 : 4;
  constexpr Span rows{0, n - n % tile_rows, tile_rows};
  constexpr Span rows_left{rows.count, n % tile_rows, n % tile_rows};
  constexpr Span columns{0, m - m % tile_columns, tile_columns};
  constexpr Span columns_left{
      columns.count, m % tile_columns, m % tile_columns};

  walk_tiles<kind, rows, columns>(c, a, b, scratch);
  walk_tiles<kind, rows, columns_left>(c, a, b, scratch);
  walk_tiles<kind, rows_left, columns>(c, a, b, scratch);
  walk_tiles<kind, rows_left, columns_left>(c, a, b, scratch);
}

/*
 * The order to walk c += a * b in, for three views over one space whose
 * first axis is the batch. Along the innermost axis a stride of 1 is memory
 * read in order, 0 is a value that stays in a register, and anything larger
 * jumps through memory. So the innermost axis is the one with the fewest
 * strides above 1, and of the other two the outer is the one the views step
 * furthest along, which reads them in the order they are stored.
 *
 * @returns the axes from outermost to innermost, batch first
 */
template <Layout c, Layout a, Layout b>
constexpr std::array<size_t, 4> walk_order() {
  auto const jumps = [](size_t axis) {
    return (c.stride[axis] > 1 ? 1 : 0) + (a.stride[axis] > 1 ? 1 : 0) +
        (b.stride[axis] > 1 ? 1 : 0);
  };
  auto const reach = [](size_t axis) {
    return c.stride[axis] + a.stride[axis] + b.stride[axis];
  };

  size_t inner = 3;
  for (size_t axis : {size_t{2}, size_t{1}}) {
    inner = jumps(axis) < jumps(inner) ? axis : inner;
  }

  size_t const first = inner == 1 ? 2 : 1;
  size_t const second = inner == 3 ? 2 : 3;
  bool const first_outside = reach(first) >= reach(second);

  return {
      0, first_outside ? first : second, first_outside ? second : first, inner};
}

/*
 * @brief c += a . b, matrix by matrix, on (batch, row, column) views:
 * c(batch, i, j) += a(batch, i, p) * b(batch, p, j)
 *
 * That is one statement at every point of the space (batch, i, p, j). Each
 * view is broadcast over the space, with a stride of 0 along the index it
 * lacks, the space's axes are permuted into the order that suits these
 * strides, and the product is then elementwise: c += a * b.
 *
 * The views may be transposed. A product and its two gradients are the same
 * call, and each is walked along the rows of what it reads.
 *
 * A contraction over any named indices is the same three steps with more
 * axes in the space.
 *
 * @param scratch the arena's scratch region, if the caller has one. With it,
 * a product that would suit the matrix unit but for the order its operands
 * are stored in is packed and run there. It holds pack_rows by k for a,
 * then k by m for b.
 */
template <typename T, Layout c_layout, Layout a_layout, Layout b_layout>
void gemm(
    View<T, c_layout> c,
    View<T, a_layout> a,
    View<T, b_layout> b,
    [[maybe_unused]] void* scratch = nullptr) {
  static_assert(
      c_layout.rank_v == 3 && a_layout.rank_v == 3 && b_layout.rank_v == 3,
      "gemm: views must be (batch, row, column)");
  static_assert(
      a_layout.shape[0] == c_layout.shape[0] &&
          b_layout.shape[0] == c_layout.shape[0],
      "gemm: views must have the same batch count");
  static_assert(
      a_layout.shape[2] == b_layout.shape[1] &&
          c_layout.shape[1] == a_layout.shape[1] &&
          c_layout.shape[2] == b_layout.shape[2],
      "gemm: needs c (n, m), a (n, k), b (k, m)");

  constexpr size_t batches = c_layout.shape[0];
  constexpr size_t n = c_layout.shape[1];
  constexpr size_t m = c_layout.shape[2];
  constexpr size_t k = a_layout.shape[2];
  using Axes = std::array<size_t, 4>;

  // broadcast adds the missing index in front; the permutation puts it in
  // its place in (batch, i, p, j)
  auto const c_space = permuted<Axes{1, 2, 0, 3}>(
      broadcast_to<Layout<4>{{k, batches, n, m}, {}}>(c));
  auto const a_space = permuted<Axes{1, 2, 3, 0}>(
      broadcast_to<Layout<4>{{m, batches, n, k}, {}}>(a));
  auto const b_space = permuted<Axes{1, 0, 2, 3}>(
      broadcast_to<Layout<4>{{n, batches, k, m}, {}}>(b));

  constexpr Axes order =
      walk_order<c_space.layout_v, a_space.layout_v, b_space.layout_v>();

  // A tile is a block of c held in registers while the summed index passes
  // through it: 4 rows of 16 when c moves along the innermost index, j, and
  // 4 dot products by 4 when c stays put and the summed index is innermost.
  // A product that fits the matrix unit gets blocks of 32 by 32 there, as
  // it stands or, given scratch to pack a into, after packing.
  constexpr size_t inner = order[3];

  if constexpr (
      outer_tile_fits<
          T,
          c_space.layout_v,
          a_space.layout_v,
          b_space.layout_v>()) {
    walk_product<Tile::Outer>(c_space, a_space, b_space);
    return;
  }

  if constexpr (
      rows_tile_fits<
          T,
          c_space.layout_v,
          a_space.layout_v,
          b_space.layout_v>()) {
#if defined(HARMONY_SME)
    constexpr bool packs_a = a_space.layout_v.stride[1] != 1;
    constexpr bool packs_b = b_space.layout_v.stride[3] != 1;

    if constexpr (!packs_a && !packs_b) {
      walk_product<Tile::Rows>(c_space, a_space, b_space);
      return;
    } else if (scratch != nullptr) {
      float* const a_room = static_cast<float*>(scratch);

      if constexpr (!packs_b) {
        walk_product<Tile::Rows>(c_space, a_space, b_space, a_room);
      } else {
        // b is read down its columns, as a weight is in the gradient of
        // what it multiplied. It is packed whole, (p, j) with j in order,
        // after the room for a block of a: once if the batch shares it,
        // and otherwise once for each batch element, walked on its own.
        float* const b_room = a_room + pack_rows * k;
        constexpr size_t repeats =
            b_space.layout_v.stride[0] == 0 ? 1 : batches;
        static constexpr Axes one{batches / repeats, n, k, m};

        for (size_t r = 0; r < repeats; ++r) {
          pack_lines(
              b_room,
              m,
              b_space.ptr + r * b_space.layout_v.stride[0],
              b_space.layout_v.stride[3],
              m,
              k);

          walk_product<Tile::Rows>(
              window<one>(c_space, {r, 0, 0, 0}),
              window<one>(a_space, {r, 0, 0, 0}),
              View<float, Layout<4>{one, {0, 0, m, 1}}>{b_room},
              a_room);
        }
      }

      return;
    }
#endif
  }

  static_assert(
      inner != 1,
      "gemm: no tile is written for a product whose operands are both read "
      "against their rows");

  if constexpr (inner == 3) {
    walk_product<Tile::Scaled>(c_space, a_space, b_space);
  } else {
    walk_product<Tile::Dots>(c_space, a_space, b_space);
  }
}
} // namespace

// input: filled from outside before the pass, nothing to compute
template <>
struct Kernel<LayerOp::Input> {
  template <StaticTensor Out>
  static void forward(Arena const&, Out) {}

  template <StaticTensor Out>
  static void backward(Arena const&, Out) {}
};

// param: a learned tensor, nothing to compute
template <>
struct Kernel<LayerOp::Param> {
  template <StaticTensor Out>
  static void forward(Arena const&, Out) {}

  template <StaticTensor Out>
  static void backward(Arena const&, Out) {}
};

// const: a fixed tensor, nothing to compute and no gradient
template <>
struct Kernel<LayerOp::Const> {
  template <StaticTensor Out>
  static void forward(Arena const&, Out) {}

  template <StaticTensor Out>
  static void backward(Arena const&, Out) {}
};

// gather(table, indices): out[..., :] = table[indices[...], :]
// table (rows, width), indices int32 of any shape, out indices' shape + (width)
template <>
struct Kernel<LayerOp::Gather> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void check_shapes() {
    constexpr auto out_layout = Out::layout_v;
    constexpr auto table_layout = A::layout_v;
    constexpr auto idx_layout = B::layout_v;

    static_assert(
        std::is_same_v<typename B::element, int32_t>,
        "gather: indices must be int32");
    static_assert(
        std::is_same_v<typename Out::element, typename A::element>,
        "gather: out and table must have the same element type");
    static_assert(
        table_layout.rank_v == 2, "gather: table must be (rows, width)");
    static_assert(
        out_layout.rank_v == idx_layout.rank_v + 1,
        "gather: out has one more axis than indices");
    static_assert(
        out_layout.shape.back() == table_layout.shape[1],
        "gather: out's last axis must be the table's width");
    static_assert(
        std::ranges::equal(
            out_layout.shape | std::views::take(idx_layout.rank_v),
            idx_layout.shape),
        "gather: out's leading axes must match indices");
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    constexpr auto table_layout = A::layout_v;
    constexpr auto idx_layout = B::layout_v;

    check_shapes<Out, A, B>();

    auto const out_view = rows(view(arena, out));
    auto const table_view = view(arena, a);
    auto const idx_view = view(arena, b);

    size_t const width = table_layout.shape[1];
    size_t r = 0;

    // for each entry in the indices table, compute the corresponding
    // row, and find it in the table -> use row view of out to fill it
    // correctly
    for_each_index<idx_layout>([&](auto... i) {
      auto const row = static_cast<size_t>(idx_view(i...));
      assert(row < table_layout.shape[0] && "gather: index out of range");

      for (size_t c = 0; c < width; ++c) {
        out_view(r, c) = table_view(row, c);
      }

      r++;
    });
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    constexpr auto table_layout = A::layout_v;
    constexpr auto idx_layout = B::layout_v;

    check_shapes<Out, A, B>();

    if constexpr (has_grad(A::location_v.reg)) {
      auto const g_view = rows(grad_view(arena, out));
      auto const table_grad = grad_view(arena, a);
      auto const idx_view = view(arena, b);

      size_t const width = table_layout.shape[1];
      size_t r = 0;

      // each out row hands its gradient back to the table row it was copied
      // from; a row gathered more than once collects every contribution
      for_each_index<idx_layout>([&](auto... i) {
        auto const row = static_cast<size_t>(idx_view(i...));
        assert(row < table_layout.shape[0] && "gather: index out of range");

        for (size_t c = 0; c < width; ++c) {
          table_grad(row, c) += g_view(r, c);
        }

        r++;
      });
    }
  }
};

// transpose(a): swaps the last two axes
// a (..., n, m), out (..., m, n)
template <>
struct Kernel<LayerOp::Transpose> {
  template <StaticTensor Out, StaticTensor A>
  static void check_shapes() {
    static_assert(
        std::is_same_v<typename Out::element, typename A::element>,
        "transpose: out and a must have the same element type");
    static_assert(
        Out::layout_v.rank_v >= 2 && A::layout_v.rank_v == Out::layout_v.rank_v,
        "transpose: out and a need the same rank, at least two");
    static_assert(
        Out::layout_v.shape == transpose_layout<A::layout_v>().shape,
        "transpose: out must be a's shape with the last two axes swapped");
  }

  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const& arena, Out out, A a) {
    check_shapes<Out, A>();

    copy(view(arena, out), transposed(view(arena, a)));
  }

  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const& arena, Out out, A a) {
    check_shapes<Out, A>();

    if constexpr (has_grad(A::location_v.reg)) {
      for_each_element(
          [](auto& ga, auto g) { ga += g; },
          transposed(grad_view(arena, a)),
          grad_view(arena, out));
    }
  }
};

// matmul(a, b): matrix product over the last two axes
// a (..., n, k), b (..., k, m), out (..., n, m), leading axes broadcast
template <>
struct Kernel<LayerOp::MatMul> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void check_shapes() {
    constexpr auto out_layout = Out::layout_v;
    constexpr auto a_layout = A::layout_v;
    constexpr auto b_layout = B::layout_v;

    static_assert(
        std::is_same_v<typename Out::element, typename A::element> &&
            std::is_same_v<typename Out::element, typename B::element>,
        "matmul: out, a and b must have the same element type");
    static_assert(
        out_layout.rank_v >= 2 && a_layout.rank_v >= 2 && b_layout.rank_v >= 2,
        "matmul: out, a and b need at least two axes");
    static_assert(
        a_layout.rank_v <= out_layout.rank_v &&
            b_layout.rank_v <= out_layout.rank_v,
        "matmul: a and b cannot have more axes than out");
    static_assert(
        a_layout.shape[a_layout.rank_v - 1] ==
            b_layout.shape[b_layout.rank_v - 2],
        "matmul: a's last axis must match b's second-to-last axis");
    static_assert(
        out_layout.shape[out_layout.rank_v - 2] ==
            a_layout.shape[a_layout.rank_v - 2],
        "matmul: out must have as many rows as a");
    static_assert(
        out_layout.shape[out_layout.rank_v - 1] ==
            b_layout.shape[b_layout.rank_v - 1],
        "matmul: out must have as many columns as b");
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    using T = typename Out::element;

    check_shapes<Out, A, B>();

    constexpr auto a_batched = batched_layout<Out::layout_v, A::layout_v>();
    constexpr auto b_batched = batched_layout<Out::layout_v, B::layout_v>();

    auto const out_view = matrices(view(arena, out));
    auto const a_view = matrices(broadcast_to<a_batched>(view(arena, a)));
    auto const b_view = matrices(broadcast_to<b_batched>(view(arena, b)));

    for_each_element([](T& r) { r = T{}; }, out_view);
    gemm(
        out_view,
        a_view,
        b_view,
        arena.regions[static_cast<size_t>(Region::Scratch)]);
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    check_shapes<Out, A, B>();

    constexpr auto a_batched = batched_layout<Out::layout_v, A::layout_v>();
    constexpr auto b_batched = batched_layout<Out::layout_v, B::layout_v>();

    auto const g_view = matrices(grad_view(arena, out));
    auto const a_view = matrices(broadcast_to<a_batched>(view(arena, a)));
    auto const b_view = matrices(broadcast_to<b_batched>(view(arena, b)));

    // a_grad += g . b^T
    if constexpr (has_grad(A::location_v.reg)) {
      gemm(
          matrices(broadcast_to<a_batched>(grad_view(arena, a))),
          g_view,
          transposed(b_view),
          arena.regions[static_cast<size_t>(Region::Scratch)]);
    }

    // b_grad += a^T . g
    if constexpr (has_grad(B::location_v.reg)) {
      gemm(
          matrices(broadcast_to<b_batched>(grad_view(arena, b))),
          transposed(a_view),
          g_view);
    }
  }
};

// add(a, b): out = a + b, elementwise
// a and b broadcast to out's shape
template <>
struct Kernel<LayerOp::Add> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    binary(arena, out, a, b, std::plus<>{});
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    binary_backward(
        arena,
        out,
        a,
        b,
        [](auto g, auto, auto) { return g; },
        [](auto g, auto, auto) { return g; });
  }
};

// sub(a, b): out = a - b, elementwise
// a and b broadcast to out's shape
template <>
struct Kernel<LayerOp::Sub> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    binary(arena, out, a, b, std::minus<>{});
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    binary_backward(
        arena,
        out,
        a,
        b,
        [](auto g, auto, auto) { return g; },
        [](auto g, auto, auto) { return -g; });
  }
};

// mul(a, b): out = a * b, elementwise
// a and b broadcast to out's shape
template <>
struct Kernel<LayerOp::Mul> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    binary(arena, out, a, b, std::multiplies<>{});
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    binary_backward(
        arena,
        out,
        a,
        b,
        [](auto g, auto, auto y) { return g * y; },
        [](auto g, auto x, auto) { return g * x; });
  }
};

// rsqrt(a): out = 1 / sqrt(a), elementwise
// out has a's shape
template <>
struct Kernel<LayerOp::Rsqrt> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    unary(arena, out, a, [](T x) { return T{1} / std::sqrt(x); });
  }

  // d/dx x^(-1/2) = -1/2 x^(-3/2) = -y^3 / 2
  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    unary_backward(arena, out, a, [](T, T y) { return T(-0.5) * y * y * y; });
  }
};

// gelu(a): out = a * cdf(a), elementwise, cdf the standard normal's
// out has a's shape
template <>
struct Kernel<LayerOp::Gelu> {
  template <std::floating_point T>
  struct Normal {
    T pdf;
    T cdf;
  };

  /*
   * @brief the standard normal's density and distribution at x.
   *
   * For a float both come from one exponential, with no call to the
   * library. The chance of landing beyond |x| is a polynomial in
   * 1 / (1 + p |x| / sqrt 2) times e^(-x^2 / 2), to within 1.5e-7
   * (Abramowitz and Stegun, 7.1.26), and the distribution is that chance
   * below 0 and what is left of 1 above it.
   */
  template <std::floating_point T>
  static Normal<T> normal(T x) {
    constexpr T inv_sqrt_2pi =
        std::numbers::inv_sqrtpi_v<T> / std::numbers::sqrt2_v<T>;

    if constexpr (!std::is_same_v<T, float>) {
      return {
          std::exp(T(-0.5) * x * x) * inv_sqrt_2pi,
          T(0.5) * (T{1} + std::erf(x / std::numbers::sqrt2_v<T>))};
    } else {
      float const density = exp_of(-0.5f * x * x);
      float const z = (x < 0.0f ? -x : x) / std::numbers::sqrt2_v<float>;
      float const t = 1.0f / (1.0f + 0.3275911f * z);

      float series = 1.061405429f;
      series = series * t - 1.453152027f;
      series = series * t + 1.421413741f;
      series = series * t - 0.284496736f;
      series = series * t + 0.254829592f;

      float const beyond = 0.5f * series * t * density;

      return {density * inv_sqrt_2pi, x < 0.0f ? beyond : 1.0f - beyond};
    }
  }

  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    unary(arena, out, a, [](T x) { return x * normal(x).cdf; });
  }

  // d/dx x cdf(x) = cdf(x) + x pdf(x)
  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    unary_backward(arena, out, a, [](T x, T) {
      Normal<T> const at = normal(x);

      return at.cdf + x * at.pdf;
    });
  }
};

// rope(a, table): rotary position encoding. a (..., positions, width), out
// the same shape, table (positions, width). Each position's vector is split
// into pairs (2i, 2i + 1), and the pair at position t is turned by an angle
// that grows with t, so the dot product of two rotated vectors depends on how
// far apart their positions are and not on where they are. The table holds
// the cosine and the sine of every angle, written once when leaves are filled.
template <>
struct Kernel<LayerOp::Rope> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void check_shapes() {
    constexpr auto a_layout = A::layout_v;
    constexpr auto table_layout = B::layout_v;

    static_assert(
        std::floating_point<typename A::element> &&
            std::is_same_v<typename Out::element, typename A::element> &&
            std::is_same_v<typename B::element, typename A::element>,
        "rope: out, a and the table must share a floating-point type");
    static_assert(
        a_layout.rank_v >= 2 && Out::layout_v.shape == a_layout.shape,
        "rope: out must have a's shape, with at least two axes");
    static_assert(
        a_layout.shape.back() % 2 == 0, "rope: the width must be even");
    static_assert(
        table_layout.rank_v == 2 &&
            table_layout.shape[0] == a_layout.shape[a_layout.rank_v - 2] &&
            table_layout.shape[1] == a_layout.shape.back(),
        "rope: the table must be (positions, width)");
  }

  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    using T = typename A::element;

    check_shapes<Out, A, B>();

    auto const out_view = matrices(view(arena, out));
    auto const a_view = matrices(view(arena, a));
    auto const table = view(arena, b);
    constexpr auto shape = a_view.layout_v.shape;

    for (size_t batch = 0; batch < shape[0]; ++batch) {
      for (size_t t = 0; t < shape[1]; ++t) {
        for (size_t i = 0; i < shape[2]; i += 2) {
          T const x = a_view(batch, t, i);
          T const y = a_view(batch, t, i + 1);
          T const c = table(t, i);
          T const s = table(t, i + 1);

          out_view(batch, t, i) = x * c - y * s;
          out_view(batch, t, i + 1) = x * s + y * c;
        }
      }
    }
  }

  // a rotation's transpose turns the other way: a_grad += g turned by -angle
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    using T = typename A::element;

    check_shapes<Out, A, B>();

    if constexpr (has_grad(A::location_v.reg)) {
      auto const g_view = matrices(grad_view(arena, out));
      auto const a_grad = matrices(grad_view(arena, a));
      auto const table = view(arena, b);
      constexpr auto shape = g_view.layout_v.shape;

      for (size_t batch = 0; batch < shape[0]; ++batch) {
        for (size_t t = 0; t < shape[1]; ++t) {
          for (size_t i = 0; i < shape[2]; i += 2) {
            T const gx = g_view(batch, t, i);
            T const gy = g_view(batch, t, i + 1);
            T const c = table(t, i);
            T const s = table(t, i + 1);

            a_grad(batch, t, i) += gx * c + gy * s;
            a_grad(batch, t, i + 1) += -gx * s + gy * c;
          }
        }
      }
    }
  }
};

// mean(a): mean over the last axis, which is kept with size 1
// a (..., n), out (..., 1)
template <>
struct Kernel<LayerOp::Mean> {
  template <StaticTensor Out, StaticTensor A>
  static void check_shapes() {
    constexpr auto out_layout = Out::layout_v;
    constexpr auto a_layout = A::layout_v;

    static_assert(
        std::is_same_v<typename Out::element, typename A::element>,
        "mean: out and a must have the same element type");
    static_assert(
        a_layout.rank_v >= 1 && out_layout.rank_v == a_layout.rank_v,
        "mean: out and a need the same rank, at least one");
    static_assert(
        out_layout.shape.back() == 1, "mean: out's last axis must be 1");
    static_assert(
        std::ranges::equal(
            out_layout.shape | std::views::take(out_layout.rank_v - 1),
            a_layout.shape | std::views::take(a_layout.rank_v - 1)),
        "mean: out's leading axes must match a's");
  }

  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    check_shapes<Out, A>();

    auto const out_rows = rows(view(arena, out));
    auto const a_rows = rows(view(arena, a));
    T const n = static_cast<T>(a_rows.layout_v.shape[1]);

    for (size_t r = 0; r < a_rows.layout_v.shape[0]; ++r) {
      out_rows(r, 0) = reduce(a_rows, r, T{}, std::plus<>{}) / n;
    }
  }

  // every element of a row contributed 1 / n of its mean
  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const& arena, Out out, A a) {
    using T = typename A::element;

    check_shapes<Out, A>();

    if constexpr (has_grad(A::location_v.reg)) {
      T const n = static_cast<T>(A::layout_v.shape.back());

      for_each_element(
          [n](T& ga, T g) { ga += g / n; },
          grad_view(arena, a),
          broadcast_to<A::layout_v>(grad_view(arena, out)));
    }
  }
};

// softmax(a): over the last axis
// out has a's shape
template <>
struct Kernel<LayerOp::Softmax> {
  template <StaticTensor Out, StaticTensor A>
  static void forward(Arena const& arena, Out out_tensor, A a_tensor) {
    static_assert(
        std::is_same_v<typename A::element, typename Out::element>,
        "softmax: out must have a's dtype");
    static_assert(
        a_tensor.layout_v.shape == out_tensor.layout_v.shape,
        "softmax: out must have a's shape");

    using T = typename A::element;

    auto const a_view = view(arena, a_tensor);
    auto const out_view = view(arena, out_tensor);

    auto const a_rows = rows(a_view), out_rows = rows(out_view);
    size_t const inner = a_rows.layout_v.shape[1];

    for_each_row<a_rows.layout_v>([&](size_t i) {
      auto const larger = [](T x, T y) { return x < y ? y : x; };
      T const global_max = reduce_lanes(
          a_rows, i, std::numeric_limits<T>::lowest(), larger, larger);

      for (size_t j = 0; j < inner; ++j) {
        out_rows(i, j) = exp_of(a_rows(i, j) - global_max);
      }

      T const denom =
          reduce_lanes(out_rows, i, T{}, std::plus<>{}, std::plus<>{});

      // divide by denominator
      for (size_t j = 0; j < inner; ++j) {
        out_rows(i, j) /= denom;
      }
    });
  }

  // with y the output, a_grad += y * (g - sum over the row of g * y)
  template <StaticTensor Out, StaticTensor A>
  static void backward(Arena const& arena, Out out_tensor, A a_tensor) {
    static_assert(
        std::is_same_v<typename A::element, typename Out::element>,
        "softmax: out must have a's dtype");
    static_assert(
        a_tensor.layout_v.shape == out_tensor.layout_v.shape,
        "softmax: out must have a's shape");

    using T = typename A::element;

    if constexpr (has_grad(A::location_v.reg)) {
      auto const out_rows = rows(view(arena, out_tensor));
      auto const g_rows = rows(grad_view(arena, out_tensor));
      auto const a_grad_rows = rows(grad_view(arena, a_tensor));

      size_t const inner = out_rows.layout_v.shape[1];

      for_each_row<out_rows.layout_v>([&](size_t i) {
        T dot{};

        for (size_t j = 0; j < inner; ++j) {
          dot += g_rows(i, j) * out_rows(i, j);
        }

        for (size_t j = 0; j < inner; ++j) {
          a_grad_rows(i, j) += out_rows(i, j) * (g_rows(i, j) - dot);
        }
      });
    }
  }
};

// cross_entropy(logits, targets): mean loss over every position
// logits (..., classes), targets int32 (...), out a scalar
template <>
struct Kernel<LayerOp::CrossEntropy> {
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void check_shapes() {
    constexpr auto logits_layout = A::layout_v;
    constexpr auto targets_layout = B::layout_v;

    static_assert(
        std::floating_point<typename A::element> &&
            std::is_same_v<typename Out::element, typename A::element>,
        "cross_entropy: out and logits must share a floating-point type");
    static_assert(
        std::is_same_v<typename B::element, int32_t>,
        "cross_entropy: targets must be int32");
    static_assert(Out::layout_v.rank_v == 0, "cross_entropy: out is a scalar");
    static_assert(
        logits_layout.rank_v == targets_layout.rank_v + 1,
        "cross_entropy: logits have one more axis than targets");
    static_assert(
        std::ranges::equal(
            logits_layout.shape | std::views::take(targets_layout.rank_v),
            targets_layout.shape),
        "cross_entropy: logits' leading axes must match targets");
  }

  // loss = mean over rows of -log(softmax(logits)[target])
  //      = mean of log(sum of exp(logit - largest)) + largest - logits[target]
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void forward(Arena const& arena, Out out, A a, B b) {
    using T = typename A::element;

    check_shapes<Out, A, B>();

    auto const logits = rows(view(arena, a));
    auto const targets = rows(view(arena, b));
    constexpr size_t count = logits.layout_v.shape[0];
    constexpr size_t across = targets.layout_v.shape[1];

    // each row's loss is kept and the rows are added up in order afterwards,
    // so the total does not depend on how the rows were shared out
    std::array<T, count> losses;

    for_each_row<logits.layout_v>([&](size_t r) {
      auto const target = static_cast<size_t>(targets(r / across, r % across));
      assert(
          target < logits.layout_v.shape[1] &&
          "cross_entropy: target out of range");

      auto const larger = [](T x, T y) { return x < y ? y : x; };
      T const largest = reduce_lanes(
          logits, r, std::numeric_limits<T>::lowest(), larger, larger);
      T const sum = reduce_lanes(
          logits,
          r,
          T{},
          [largest](T acc, T x) { return acc + exp_of(x - largest); },
          std::plus<>{});
      losses[r] = std::log(sum) + largest - logits(r, target);
    });

    T total{};
    for (T loss : losses) {
      total += loss;
    }

    view(arena, out)() = total / static_cast<T>(logits.layout_v.shape[0]);
  }

  // logits_grad += g * (softmax(logits) - one_hot(target)) / rows
  template <StaticTensor Out, StaticTensor A, StaticTensor B>
  static void backward(Arena const& arena, Out out, A a, B b) {
    using T = typename A::element;

    check_shapes<Out, A, B>();

    if constexpr (has_grad(A::location_v.reg)) {
      auto const logits = rows(view(arena, a));
      auto const logits_grad = rows(grad_view(arena, a));
      auto const targets = rows(view(arena, b));

      size_t const classes = logits.layout_v.shape[1];
      constexpr size_t across = targets.layout_v.shape[1];
      T const scale =
          grad_view(arena, out)() / static_cast<T>(logits.layout_v.shape[0]);

      for_each_row<logits.layout_v>([&](size_t r) {
        auto const target =
            static_cast<size_t>(targets(r / across, r % across));
        assert(target < classes && "cross_entropy: target out of range");

        auto const larger = [](T x, T y) { return x < y ? y : x; };
        T const largest = reduce_lanes(
            logits, r, std::numeric_limits<T>::lowest(), larger, larger);
        T const sum = reduce_lanes(
            logits,
            r,
            T{},
            [largest](T acc, T x) { return acc + exp_of(x - largest); },
            std::plus<>{});

        T const share = scale / sum;
        for (size_t c = 0; c < classes; ++c) {
          logits_grad(r, c) += share * exp_of(logits(r, c) - largest);
        }
        logits_grad(r, target) -= scale;
      });
    }
  }
};

} // namespace harmony
