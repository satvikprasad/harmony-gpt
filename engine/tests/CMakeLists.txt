# Each test is a plain executable that returns non-zero on failure.
# Run them with: ctest --test-dir build

add_executable(test_model test_model.cpp)
target_link_libraries(test_model PRIVATE harmony::engine)
# The argument is where the test writes its weight file.
add_test(NAME test_model COMMAND test_model ${CMAKE_CURRENT_BINARY_DIR})

# The kernel timers are compiled in only for this test.
add_executable(test_profile test_profile.cpp)
target_link_libraries(test_profile PRIVATE harmony::engine)
target_compile_definitions(test_profile PRIVATE HARMONY_PROFILE)
add_test(NAME test_profile COMMAND test_profile)
