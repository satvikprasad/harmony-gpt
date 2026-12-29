add_library(model STATIC
  model.cpp
)

# headers are included relative to src/, e.g. #include "model/model.h"
target_include_directories(model PUBLIC ${PROJECT_SOURCE_DIR}/src)

target_link_libraries(model PUBLIC tensor)
