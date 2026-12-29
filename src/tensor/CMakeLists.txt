add_library(tensor STATIC
  tensor.cpp
)

# headers are included relative to src/, e.g. #include "tensor/tensor.h"
target_include_directories(tensor PUBLIC ${PROJECT_SOURCE_DIR}/src)

target_link_libraries(tensor PUBLIC arena)
