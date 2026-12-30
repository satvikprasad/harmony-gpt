# harmony-gpt

A GPT written from scratch in C++23. The model is described as a graph of
single-kernel ops and resolved at compile time, so names, shapes and dtypes can
be checked before anything runs.

![The dummy model's graph](docs/model.png)

The graph above is `dummy_spec` in `src/model.h`: a one-block,
single-head GPT from token ids to a loss.

## Build

Needs CMake 3.24+ and Homebrew LLVM (`brew install llvm`).

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build
```

`cmake --build build --target fix-includes` removes unused `#include`s.

## Layout

| Path | Contents |
|---|---|
| `src/model.h` | model spec, makers, `build_model` |
| `src/planner.h` | memory planner |
| `src/tensor.h` | tensor and layout types |
| `src/memory.h` | memory allocation for a plan |
| `tests` | compile-time and run-time tests |
