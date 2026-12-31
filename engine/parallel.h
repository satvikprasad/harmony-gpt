#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif

namespace harmony {

/*
 * @brief how many threads work is split across: the machine's performance
 * cores, where it tells them apart, and every core otherwise. Setting the
 * HARMONY_THREADS environment variable overrides it; 1 keeps all work on the
 * calling thread.
 */
inline size_t worker_count() {
  static size_t const count = [] {
    if (char const* const asked = std::getenv("HARMONY_THREADS")) {
      return static_cast<size_t>(std::max(1L, std::atol(asked)));
    }

#if defined(__APPLE__)
    int cores = 0;
    size_t size = sizeof cores;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &size, nullptr, 0) ==
            0 &&
        cores > 0) {
      return static_cast<size_t>(cores);
    }
#endif

    return static_cast<size_t>(
        std::max(1u, std::thread::hardware_concurrency()));
  }();

  return count;
}

/*
 * @brief calls body(i) for every i from 0 to count - 1, split across the
 * workers in runs of neighbouring i. It returns when every call has. The
 * calls for different i must not write the same memory.
 */
template <typename F>
void parallel_for(size_t count, F&& body) {
  size_t const runs = std::min(count, worker_count());
  if (runs <= 1) {
    for (size_t i = 0; i < count; ++i) {
      body(i);
    }
    return;
  }

  struct Work {
    F& body;
    size_t count;
    size_t runs;
  } work{body, count, runs};

  auto const run = [](void* context, size_t r) {
    Work const& w = *static_cast<Work*>(context);
    size_t const from = w.count * r / w.runs;
    size_t const to = w.count * (r + 1) / w.runs;
    for (size_t i = from; i < to; ++i) {
      w.body(i);
    }
  };

#if defined(__APPLE__)
  // a queue of the highest class keeps the runs on the performance cores
  dispatch_apply_f(
      runs,
      dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
      &work,
      run);
#else
  std::vector<std::thread> threads;
  for (size_t r = 1; r < runs; ++r) {
    threads.emplace_back(run, &work, r);
  }
  run(&work, 0);
  for (std::thread& thread : threads) {
    thread.join();
  }
#endif
}

} // namespace harmony
