#pragma once

#include "memory.h"
#include "model.h"
#include "tensor.h"

namespace harmony {

template <typename T>
inline constexpr bool is_static_tensor = false;

template <typename T, Layout layout, Location location>
inline constexpr bool is_static_tensor<Tensor<T, layout, location>> = true;

template <typename T>
concept StaticTensor = is_static_tensor<T>;

template <LayerOp op>
struct Kernel;

template <LayerOp op, StaticTensor Out, StaticTensor... In>
  requires requires(Arena const& arena, Out out, In... in) {
    Kernel<op>::forward(arena, out, in...);
  }
void forward(Arena const& arena, Out out, In... in) {
  Kernel<op>::forward(arena, out, in...);
}

template <LayerOp op, StaticTensor Out, StaticTensor... In>
  requires requires(Arena const& arena, Out out, In... in) {
    Kernel<op>::backward(arena, out, in...);
  }
void backward(Arena const& arena, Out out, In... in) {
  Kernel<op>::backward(arena, out, in...);
}

} // namespace harmony

#if defined(HARMONY_BACKEND_METAL)
#include "backend_metal.h"
#elif defined(HARMONY_BACKEND_CPU)
#include "backend_cpu.h"
#else
#error "set HARMONY_BACKEND to cpu or metal when configuring with CMake"
#endif
