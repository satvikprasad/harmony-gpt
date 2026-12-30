cmake_minimum_required(VERSION 3.24)

# Build with Homebrew LLVM in place of the Xcode toolchain. The unversioned
# formula is used when installed, otherwise llvm@20. To choose another
# compiler, pass -DCMAKE_CXX_COMPILER=... on a fresh build directory.
if(NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  foreach(llvm_prefix /opt/homebrew/opt/llvm /opt/homebrew/opt/llvm@20)
    if(EXISTS ${llvm_prefix}/bin/clang++)
      set(CMAKE_CXX_COMPILER ${llvm_prefix}/bin/clang++)
      break()
    endif()
  endforeach()
endif()

# Keep Apple's archive tools. CMake would otherwise pair Homebrew clang with
# llvm-ranlib, which rewrites static libraries in a format Apple's linker
# rejects.
if(CMAKE_HOST_APPLE)
  set(CMAKE_AR /usr/bin/ar CACHE FILEPATH "Archiver")
  set(CMAKE_RANLIB /usr/bin/ranlib CACHE FILEPATH "Archive indexer")
endif()

project(harmony-gpt LANGUAGES CXX)

# Homebrew clang compiles against its own libc++ headers. Link and run against
# the matching libc++ too; by default it would pick up the system one.
cmake_path(GET CMAKE_CXX_COMPILER PARENT_PATH compiler_bin)
cmake_path(GET compiler_bin PARENT_PATH compiler_prefix)
if(EXISTS ${compiler_prefix}/lib/c++/libc++.dylib)
  add_link_options(
    -L${compiler_prefix}/lib/c++
    -Wl,-rpath,${compiler_prefix}/lib/c++)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# clangd reads build/compile_commands.json
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

# -DHARMONY_BACKEND=cpu or -DHARMONY_BACKEND=metal
set(HARMONY_BACKEND cpu CACHE STRING "Backend the ops run on: cpu or metal")
set_property(CACHE HARMONY_BACKEND PROPERTY STRINGS cpu metal)

if(HARMONY_BACKEND STREQUAL "cpu")
  add_compile_definitions(HARMONY_BACKEND_CPU)
elseif(HARMONY_BACKEND STREQUAL "metal")
  add_compile_definitions(HARMONY_BACKEND_METAL)
else()
  message(FATAL_ERROR
    "HARMONY_BACKEND must be cpu or metal, got '${HARMONY_BACKEND}'")
endif()

add_library(tensor STATIC src/tensor.cpp)
target_include_directories(tensor PUBLIC ${PROJECT_SOURCE_DIR}/src)

add_library(model STATIC src/model.cpp)
target_link_libraries(model PUBLIC tensor)

add_library(memory STATIC src/memory.cpp)
target_link_libraries(memory PUBLIC model)

add_executable(harmony-gpt src/main.cpp)
target_link_libraries(harmony-gpt PRIVATE memory)

enable_testing()
add_subdirectory(tests)

# Removes unused #includes from every source and header:
#   cmake --build build --target fix-includes
# clang-format cannot do this; it only sorts includes.
find_program(CLANG_INCLUDE_CLEANER clang-include-cleaner HINTS ${compiler_bin})
if(CLANG_INCLUDE_CLEANER)
  file(GLOB_RECURSE fix_includes_files CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/src/*.h
    ${PROJECT_SOURCE_DIR}/src/*.cpp
    ${PROJECT_SOURCE_DIR}/tests/*.h
    ${PROJECT_SOURCE_DIR}/tests/*.cpp)

  add_custom_target(fix-includes
    COMMAND ${CLANG_INCLUDE_CLEANER}
            -p ${CMAKE_BINARY_DIR} --edit --disable-insert ${fix_includes_files}
    COMMENT "Removing unused #includes"
    VERBATIM)
endif()
