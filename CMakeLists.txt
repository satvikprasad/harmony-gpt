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

# The engine's tests register with ctest: ctest --test-dir build
enable_testing()

# The training engine, as the library harmony::engine. The backend is chosen
# there, with -DHARMONY_BACKEND=cpu or -DHARMONY_BACKEND=metal.
add_subdirectory(engine)

# The audio engine, as the library harmony::audio.
add_subdirectory(audio)

# The trainer: pretrains the model on music from the audio engine.
add_executable(harmony-gpt src/main.cpp)
target_link_libraries(harmony-gpt PRIVATE harmony::engine harmony::audio)

# A toy task that checks the engine end to end, and a program for hearing
# what the audio engine produces.
add_executable(motifs examples/motifs.cpp)
target_link_libraries(motifs PRIVATE harmony::engine)

add_executable(listen examples/listen.cpp)
target_link_libraries(listen PRIVATE harmony::audio)

# Times the engine's kernels on their own, against the machine's ceilings.
# Apple's matrix multiply is linked in as a reference to compare with.
add_executable(kernel-bench bench/kernels.cpp)
target_link_libraries(kernel-bench PRIVATE harmony::engine)
if(APPLE)
  target_link_libraries(kernel-bench PRIVATE "-framework Accelerate")
  target_compile_definitions(kernel-bench PRIVATE ACCELERATE_NEW_LAPACK)
endif()

# Removes unused #includes from every source and header:
#   cmake --build build --target fix-includes
# clang-format cannot do this; it only sorts includes.
find_program(CLANG_INCLUDE_CLEANER clang-include-cleaner HINTS ${compiler_bin})
if(CLANG_INCLUDE_CLEANER)
  file(GLOB_RECURSE fix_includes_files CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/engine/*.h
    ${PROJECT_SOURCE_DIR}/engine/*.cpp
    ${PROJECT_SOURCE_DIR}/audio/*.h
    ${PROJECT_SOURCE_DIR}/audio/*.cpp
    ${PROJECT_SOURCE_DIR}/src/*.h
    ${PROJECT_SOURCE_DIR}/src/*.cpp
    ${PROJECT_SOURCE_DIR}/examples/*.cpp
    ${PROJECT_SOURCE_DIR}/bench/*.cpp)

  add_custom_target(fix-includes
    COMMAND ${CLANG_INCLUDE_CLEANER}
            -p ${CMAKE_BINARY_DIR} --edit --disable-insert ${fix_includes_files}
    COMMENT "Removing unused #includes"
    VERBATIM)
endif()
