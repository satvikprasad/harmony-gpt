# Each test is a plain executable that returns non-zero on failure.
# Run them with: ctest --test-dir build

add_executable(test_audio test_audio.cpp)
target_link_libraries(test_audio PRIVATE harmony::audio)
add_test(NAME test_audio COMMAND test_audio)
