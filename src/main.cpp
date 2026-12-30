#include <cstdio>

#include "execute.h"
#include "memory.h"
#include "model.h"
#include "planner.h"

using namespace harmony;

namespace {
constexpr auto model = build_model(dummy_spec);
constexpr auto memory_plan = plan(model);

constexpr char const* region_name(Region reg) {
  switch (reg) {
    case Region::Wgt:
      return "wgt";
    case Region::Const:
      return "const";
    case Region::Inp:
      return "inp";
    case Region::Actvt:
      return "actvt";
    case Region::None:
      break;
  }

  return "none";
}
} // namespace

int main() {
  for (size_t i = 0; i < model.nodes.size(); ++i) {
    LayerAttributes const& spec = model.nodes[i].spec;
    Location const& loc = memory_plan.locations[i];

    std::printf(
        "%-14.*s %-5s offset %6zu size %6zu\n",
        static_cast<int>(spec.name.size()),
        spec.name.data(),
        region_name(loc.reg),
        loc.offset,
        tensor_size(spec));
  }

  for (size_t i = 0; i < region_count; ++i) {
    std::printf(
        "%-5s %6zu bytes\n",
        region_name(static_cast<Region>(i)),
        memory_plan.region_sz[i]);
  }

  auto arena = alloc(memory_plan);
  execute_forward<model, memory_plan>(arena);
  dealloc(arena, memory_plan);

  return 0;
}
