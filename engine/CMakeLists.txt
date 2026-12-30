cmake_minimum_required(VERSION 3.24)

# The training engine: model specs resolved at compile time, the memory
# planner, tensors and views, the kernels of one backend, the forward and
# backward passes, and the optimiser. Link against harmony::engine.
project(harmony_engine LANGUAGES CXX)

# -DHARMONY_BACKEND=cpu or -DHARMONY_BACKEND=metal
set(HARMONY_BACKEND cpu CACHE STRING "Backend the ops run on: cpu or metal")
set_property(CACHE HARMONY_BACKEND PROPERTY STRINGS cpu metal)

if(HARMONY_BACKEND STREQUAL "cpu")
  set(harmony_backend_definition HARMONY_BACKEND_CPU)
elseif(HARMONY_BACKEND STREQUAL "metal")
  set(harmony_backend_definition HARMONY_BACKEND_METAL)
else()
  message(FATAL_ERROR
    "HARMONY_BACKEND must be cpu or metal, got '${HARMONY_BACKEND}'")
endif()

add_library(harmony_engine STATIC memory.cpp model.cpp tensor.cpp)
add_library(harmony::engine ALIAS harmony_engine)

target_include_directories(harmony_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(harmony_engine PUBLIC cxx_std_23)
target_compile_definitions(harmony_engine PUBLIC ${harmony_backend_definition})

# -DHARMONY_PROFILE=ON times every kernel call; see print_profile.
option(HARMONY_PROFILE "Time every kernel call" OFF)
if(HARMONY_PROFILE)
  target_compile_definitions(harmony_engine PUBLIC HARMONY_PROFILE)
endif()

add_subdirectory(tests)
