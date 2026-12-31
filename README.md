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

## Pretrain

```sh
uv run scripts/extract_chorales.py data/chorales.txt
./build/harmony-gpt
uv run scripts/plot_loss.py run/loss.csv --guess 6.1841
```

`harmony-gpt` pretrains a model of 499,560 parameters (4 blocks, width 92, a
context of 192 tokens and a vocabulary of 485) on Bach's chorales with their
harmony removed. Positions are encoded by rotating queries and keys inside
attention, and each token also carries a learned vector for its voice. The first command writes the chorales, from the corpus that
ships with `music21`, to a file that is not kept in the repository.

Every tenth chorale is held out and never trained on. The run folder, `run/`
by default, gets `loss.csv`, with the training loss of every step and the
held-out loss every 100 steps, and `weights.bin`, the weights with the lowest
held-out loss so far.

The arguments are `harmony-gpt [steps] [learning rate] [run folder] [corpus
file] [resume]`, with defaults of 2,000 steps and a peak learning rate of
0.001. `resume` as the fifth argument starts from the weights already in the
run folder. The optimiser is AdamW with a warmup, a cosine decay and gradient
clipping. On an Apple M4 a step takes about 0.055 s, so the default run takes
about two minutes. The model's size is set by constants at the top of
`src/main.cpp`, because every shape is fixed at compile time.

Large matrix products are split across the machine's performance cores.
Setting `HARMONY_THREADS=1` keeps everything on one thread.

## Sample

```sh
./build/harmony-gpt sample run samples
afplay samples/0/all.wav
```

`harmony-gpt sample [run folder] [out folder] [seed] [temperature]` writes
eight pieces with the weights in the run folder, drawing one token at a time
from what the model predicts. Each piece gets a folder with `all.wav` and one
file per voice. It also prints how many tokens broke the format, the roughness
of the pieces, and how the intervals between voices are spread.

## Sweep

```sh
caffeinate -i ./build/harmony-gpt sweep
uv run scripts/plot_loss.py sweep/*/loss.csv
```

`harmony-gpt sweep [steps] [sweep folder] [learning rates] [weight decays]
[corpus file]` trains one model for every pairing of a learning rate with a
weight decay, one after another. The defaults are 100,000 steps, the folder
`sweep/`, the rates `0.0003,0.001,0.003` and the decays `0.01,0.1`: six runs
of about half an hour each on an Apple M4. Every run starts from the same
weights and sees the same batches, so the runs differ only in what is swept.

Each run gets a folder such as `sweep/lr0.001-wd0.01/` with its own
`loss.csv` and `weights.bin`, and a line in `sweep/results.csv` when it ends.
The sweep ends with a table of the runs, lowest held-out loss first. Running
the same command again skips the runs already in `results.csv`, so a sweep
that was stopped carries on, and a list can be widened later.

## Pretrained model

![Training and held-out loss over 143,290 steps](docs/pretrain.png)

The curve is two runs end to end: 100,000 steps at a peak learning rate of
0.001, then 43,290 more from those weights at 0.0003, with the schedule and
the optimiser's state started again.

| | Held-out loss |
|---|---|
| uniform guess over 485 tokens | 6.184 |
| after 2,000 steps | 1.428 |
| after 10,000 steps | 1.235 |
| best of the first run, at step 93,900 | 0.829 |
| best of the second run, at step 35,000 | 0.832 |

The second run did not improve on the first. Its training loss kept falling,
from 0.845 to 0.818, while its held-out loss stayed between 0.83 and 0.86, so
with 363 chorales the model had started to learn the training pieces
themselves. The pretrained model is therefore the first run's weights at step
93,900.

The weights are not kept in the repository. The commands under Pretrain
reproduce them: `./build/harmony-gpt 100000 0.001 run`.

## Profile

```sh
cmake -S . -B build-profile -DHARMONY_PROFILE=ON
cmake --build build-profile
./build-profile/harmony-gpt 20
```

With `HARMONY_PROFILE` on, every kernel call is timed, and the trainer ends
with a table of where a step goes: time by kind of kernel, in each direction,
and the slowest nodes. A matrix multiply's rate is given in GFLOP/s and any
other kernel's in GB/s of memory moved, both worked out from the shapes.

```sh
./build/kernel-bench
uv run scripts/plot_roofline.py bench.csv
```

`kernel-bench` times kernels on their own, at a range of sizes and at the
model's shapes, against two ceilings it measures first: the arithmetic one core
can do and the memory it can move. Its arguments are `kernel-bench [filter]
[csv file] [seconds per measurement]`; a filter such as `"matmul backward"`
runs only matching measurements, in about a second. The script draws the
rates against the roofline.

## Examples

```sh
./build/motifs
uv run scripts/plot_loss.py loss.csv --perfect 0.7581 --guess 3.4657
```

`motifs` trains a one-block model on a toy task that checks the engine end to
end. Every sequence is one random motif of 8 tokens repeated across 32
positions, so the first pass through the motif cannot be predicted and every
later token is a copy of the token 8 positions back. A model that has learned
this guesses the first 7 targets and predicts the remaining 25, which puts its
loss at `7/32 * log(32) = 0.758`. Its arguments are `motifs [steps] [learning
rate] [gradient clip] [loss csv]`.

```sh
./build/listen play
./build/listen generate
./build/listen chorale
```

`listen` renders music to wav files: a hand-written piece on a harmonic and a
stretched instrument, eight bars from the rule-based generator, and eight bars
of a chorale as written and with its harmony removed. The last two write a
folder with the full piece and each voice on its own.

## Preliminary results

These are from the `motifs` example.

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
| `engine/parallel.h` | splitting a loop across the performance cores |
| `engine/backend.h` | kernel interface and backend selection |
| `engine/backend_cpu.h` | CPU kernels |
| `engine/backend_metal.h` | Metal kernel stubs |
| `engine/execute.h` | forward and backward passes over a model |
| `engine/optimizer.h` | AdamW and gradient clipping |
| `src/main.cpp` | pretraining on the chorales |
| `examples/motifs.cpp` | the repeated-motif task |
| `examples/listen.cpp` | renders music to wav files |
| `bench/kernels.cpp` | times kernels against the machine's ceilings |
| `scripts/plot_roofline.py` | draws those times against the roofline |
| `audio/` | tokens to notes, roughness, rendering, the generator and the corpus |
| `scripts/extract_chorales.py` | writes the chorales as note lists |
| `scripts/plot_loss.py` | plots the loss curve |
| `engine/tests` | compile-time and run-time tests |
