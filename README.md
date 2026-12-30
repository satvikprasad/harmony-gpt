# harmony-gpt

A GPT written from scratch in C++23. The model is described as a graph of
single-kernel ops and resolved at compile time, so names, shapes and dtypes can
be checked before anything runs.

![The dummy model's graph](docs/model.png)

The graph above is `dummy_spec` in `src/model.h`: a one-block,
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
csv]`, with defaults of 3,000 steps, a learning rate of 1, a clip of 1, and
`loss.csv`. The batch size, context, width, vocabulary and motif length are
constants at the top of `src/main.cpp`, because every shape is fixed at compile
time.

## Preliminary results

![Training loss per step](docs/loss.png)

The model has one block, one attention head, a width of 32 and 15,680
parameters. On an Apple M4, one step on a batch of 32 sequences takes about
20 ms on a single core, so the default run finishes in about a minute.

The loss stays at the guessing level of 3.466 for roughly 300 steps, falls
steeply over the next 500 as the model finds the pattern, and settles at 0.759
against a minimum of 0.758. On a fresh batch after training, the model predicts
100% of the repeated tokens. Every batch is drawn at random, so the model never
sees a sequence twice and the training loss is also a held-out loss.

Plain gradient descent does not train this model without gradient clipping.
With a learning rate of 0.3 or more, the loss becomes `nan` as soon as the
model starts to learn. With lower learning rates, training freezes with a few
positions permanently wrong, at 92% of repeats for a learning rate of 0.2 and
at 76% for 0.1 and 0.05. With the gradient clipped to a length of 1, learning
rates of 0.5, 1 and 2 all reach 100%.

These results come from one seed per setting. The task can also be solved from
positions alone, because the motif length is fixed, so it tests the training
loop and not much of the model's capacity.

## Layout

| Path | Contents |
|---|---|
| `src/model.h` | model spec, makers, `build_model` |
| `src/planner.h` | memory planner |
| `src/tensor.h` | tensor and layout types |
| `src/memory.h` | memory regions, gradient twins, leaf fills |
| `src/views.h` | views over tensors and layout transforms |
| `src/backend.h` | kernel interface and backend selection |
| `src/backend_cpu.h` | CPU kernels |
| `src/backend_metal.h` | Metal kernel stubs |
| `src/execute.h` | forward and backward passes over a model |
| `src/optimizer.h` | gradient descent and gradient clipping |
| `src/main.cpp` | the repeated-motif task and the training loop |
| `scripts/plot_loss.py` | plots the loss curve |
| `tests` | compile-time and run-time tests |
