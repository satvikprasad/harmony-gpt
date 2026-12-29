add_library(arena STATIC
  arena.cpp
)

# headers are included relative to src/, e.g. #include "arena/arena.h"
target_include_directories(arena PUBLIC ${PROJECT_SOURCE_DIR}/src)
