# harmony-gpt

A GPT written from scratch in C++23. The model is described as a graph of
single-kernel ops and resolved at compile time, so names, shapes and dtypes can
be checked before anything runs.

![The dummy model's graph](docs/model.png)

The graph above is `dummy_spec` in `engine/model.h`: a one-block,
single-head GPT from token ids to a loss. Every kernel in it has a forward and
a backward implementation on the CPU, and the backward pass is checked against
finite differences for every parameter.

## Build

Needs CMake 3.24+ and Homebrew LLVM (`brew install llvm`).

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build
```

`cmake --build build --target fix-includes` removes unused `#include`s.

The backend is chosen when configuring, with `-DHARMONY_BACKEND=cpu` (the
default) or `-DHARMONY_BACKEND=metal`. The Metal kernels are still stubs.

## Train

```sh
./build/harmony-gpt
uv run scripts/plot_loss.py loss.csv --perfect 0.7581 --guess 3.4657
```

The program trains the model on repeated motifs. Every sequence is one random
motif of 8 tokens repeated across 32 positions, so the first pass through the
motif cannot be predicted and every later token is a copy of the token 8
positions back. A model that has learned this guesses the first 7 targets and
predicts the remaining 25, which puts its loss at `7/32 * log(32) = 0.758`.

The arguments are `harmony-gpt [steps] [learning rate] [gradient clip] [loss
csv]`, with defaults of 3,000 steps, a learning rate of 0.003, no clipping, and
`loss.csv`. The optimiser is AdamW. The batch size, context, width, vocabulary and motif length are
constants at the top of `src/main.cpp`, because every shape is fixed at compile
time.

## Preliminary results

![Training loss per step](docs/loss.png)

The model has one block, one attention head, a width of 32 and 15,680
parameters. On an Apple M4, one step on a batch of 32 sequences takes about
20 ms on a single core, so the default run finishes in about a minute.

With AdamW, the loss leaves the guessing level of 3.466 within the first few
dozen steps, drops below 1.0 by step 66, and settles at 0.759 against a minimum
of 0.758. On a fresh batch after training, the model predicts 100% of the
repeated tokens. Every batch is drawn at random, so the model never sees a
sequence twice and the training loss is also a held-out loss.

### Clipped gradient descent and AdamW

![Clipped gradient descent against AdamW](docs/optimizers.png)

The first optimiser was plain gradient descent. Without gradient clipping it
did not train this model: the loss became `nan` at learning rates of 0.3 and
above, and training froze at 92% or 76% of repeats below that. With the
gradient clipped to a length of 1 it reached 100%, after a plateau of about
300 steps.

AdamW divides each gradient by its recent size, so every weight moves by about
the learning rate however small its gradient is. It therefore skips the
plateau, reaching a loss of 1.0 at step 66 where clipped gradient descent
needed 499, and it trained without clipping at every learning rate tried, from
0.001 to 0.03. It is less steady once it has converged, with the loss briefly
rising to 1.0 around step 1,200. Both end at the same loss.

The two learning rates differ because they scale different things: the
gradient itself in gradient descent, and a gradient normalised to about 1 in
AdamW. These results come from one seed per setting. The task can also be
solved from positions alone, because the motif length is fixed, so it tests the
training loop and not much of the model's capacity.

## Layout

The training engine is a CMake project of its own in `engine/`, built as the
library `harmony::engine`. The trainer in `src/` is a program that links
against it. The audio engine has its own project in `audio/`, as
`harmony::audio`. It decodes tokens into notes, scores their roughness and
renders them to samples, and does not depend on the training engine. The code
in `audio/` was written with AI assistance.

| Path | Contents |
|---|---|
| `engine/model.h` | model spec, makers, `build_model` |
| `engine/planner.h` | memory planner |
| `engine/tensor.h` | tensor and layout types |
| `engine/memory.h` | memory regions, gradient and optimiser twins, leaf fills |
| `engine/views.h` | views over tensors and layout transforms |
| `engine/backend.h` | kernel interface and backend selection |
| `engine/backend_cpu.h` | CPU kernels |
| `engine/backend_metal.h` | Metal kernel stubs |
| `engine/execute.h` | forward and backward passes over a model |
| `engine/optimizer.h` | AdamW and gradient clipping |
| `src/main.cpp` | the repeated-motif task and the training loop |
| `scripts/plot_loss.py` | plots the loss curve |
| `engine/tests` | compile-time and run-time tests |
