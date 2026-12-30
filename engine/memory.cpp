#include <sys/mman.h>

#include "memory.h"

namespace harmony {

void* map_region(size_t bytes) {
  size_t const len = page_round(bytes);

  void* p =
      mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);

  if (p == MAP_FAILED)
    return nullptr;

  return p;
}

void unmap_region(void* p, size_t bytes) {
  munmap(p, page_round(bytes));
}

} // namespace harmony
