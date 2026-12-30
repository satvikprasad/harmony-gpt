cmake_minimum_required(VERSION 3.24)

# The audio engine: turns note events into a roughness score and into sound,
# from one description of an instrument. It is plain C++ and does not depend
# on the training engine. Link against harmony::audio.
#
# Everything in this folder was written with AI assistance.
project(harmony_audio LANGUAGES CXX)

# Header-only until it has a source file of its own.
add_library(harmony_audio INTERFACE)
add_library(harmony::audio ALIAS harmony_audio)

target_include_directories(harmony_audio INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(harmony_audio INTERFACE cxx_std_23)

add_subdirectory(tests)
